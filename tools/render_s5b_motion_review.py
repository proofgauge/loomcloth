"""S5B stored-pose 144-frame silent visual review, not new simulation.

Stream unchanged actual display poses at 24 fps. Only exact adjacent
positions may reuse their already-rendered pixels. Every source/decoded
frame is checked; no crossfade, warm-up, duplication of unequal poses,
interpolation or audio. Raw local frames used solely for lossy-codec QA.
"""
from __future__ import annotations
import argparse,hashlib,json,resource,subprocess,time
from fractions import Fraction
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from loomcloth import tear
from loomcloth.render import vertex_normals
STATE_SHA="c91297aa54529e3401786368da029f06f8462039264ea39ca9f792988310d5e9"
MAT_SHA="d5836cb1b7568c55c6ce72847876ed19955ac806f1e5dcb983c59db29c0ca76b"
W=256;H=288;FPS=24;N=144;TICKS_PER_FRAME=6
def sha_data(x):return hashlib.sha256(x).hexdigest()
def file_sha(p):
    d=hashlib.sha256()
    with p.open("rb") as f:
        while (b:=f.read(1<<20)):d.update(b)
    return d.hexdigest()
def probe(path):
    r=subprocess.run(["ffprobe","-v","error","-show_streams","-show_format","-show_frames","-of","json",str(path)],
                     capture_output=True,text=True,timeout=10,check=True)
    return json.loads(r.stdout)
def read_exact(f,n):
    buf=bytearray()
    while len(buf)<n:
        x=f.read(n-len(buf))
        if not x:break
        buf.extend(x)
    return bytes(buf)
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--actual",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    t0=time.monotonic();cpu0=time.process_time();s=args.actual
    assert file_sha(s/"states.npz")==STATE_SHA and file_sha(s/"material.npz")==MAT_SHA
    with np.load(s/"states.npz",allow_pickle=False) as z:p=z["gust_positions"].copy()
    with np.load(s/"material.npz",allow_pickle=False) as z:
        faces=z["faces"].copy();uv=z["uv"].copy();heading=z["heading"].copy()
    assert p.shape==(865,651,3) and np.array_equal(p[:,:21],heading)
    mp4=out/"s5b-motion-review.mp4";raw=out/"temporary-actual-display.rgb"
    pixbytes=W*H*3
    cmd=["ffmpeg","-v","warning","-nostdin","-f","rawvideo","-pixel_format","rgb24","-video_size",f"{W}x{H}","-framerate",str(FPS),
         "-i","pipe:0","-an","-c:v","libx264","-preset","veryfast","-crf","20","-pix_fmt","yuv420p","-threads","1",
         "-movflags","+faststart","-y",str(mp4)]
    manifest=[];fresh=0;render_wall=0.;reused=0;failure=None
    with (out/"encoder.log").open("wb") as log,raw.open("wb") as rf:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=log,stderr=log)
        prev=None;rgb=None
        try:
            for i in range(N):
                if time.monotonic()-t0>155:
                    failure="internal render time cap, no retry";break
                x=p[i*TICKS_PER_FRAME]
                ph=sha_data(np.ascontiguousarray(x).tobytes())
                if prev is not None and np.array_equal(prev,x):
                    reused+=1;cache=True
                else:
                    tr=time.monotonic()
                    mesh=tear.MeshFrame(x,faces,vertex_normals(x,faces),uv,np.arange(len(x)),np.arange(len(faces)),np.zeros(len(faces),bool))
                    im=tear.render_frame(mesh,W,H,oblique=False)
                    rgb=np.uint8(np.clip(im,0.,1.)*255+.5).tobytes()
                    assert len(rgb)==pixbytes;fresh+=1;cache=False;render_wall+=time.monotonic()-tr
                assert rgb is not None
                rf.write(rgb);proc.stdin.write(rgb)
                manifest.append(dict(index=i,tick=i*TICKS_PER_FRAME,time=f"{i}/24",source_position_sha256=ph,
                                     raw_rgb_sha256=sha_data(rgb),reused_byte_equal_previous_pose=cache))
                prev=x.copy()
                if (i+1)%24==0:print("FRAMES",i+1,"fresh",fresh,"wall",time.monotonic()-t0,flush=True)
        except (ValueError,RuntimeError,BrokenPipeError) as e:failure=f"render/encode failed {type(e).__name__}: {e}"
        finally:
            try:proc.stdin.close()
            except BrokenPipeError:pass
            try:rc=proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill();rc=proc.wait();failure="encoder flush timeout"
    if rc!=0:failure=failure or f"encoder exit {rc}"
    count=len(manifest)
    proof=None
    try:
        if rc==0 and count:
            tcheck=time.monotonic()
            info=probe(mp4)
            streams=info["streams"];vid=[x for x in streams if x["codec_type"]=="video"]
            assert len(vid)==1 and len(streams)==1
            st=vid[0];tb=Fraction(st["time_base"]);fr=info["frames"]
            timestamps=[int(x["best_effort_timestamp"])*tb for x in fr]
            timestamps_exact=(timestamps==[Fraction(i,FPS) for i in range(count)])
            assert st["width"]==W and st["height"]==H and Fraction(st["avg_frame_rate"])==FPS
            assert len(fr)==count and timestamps_exact
            assert int(st["duration_ts"])*tb==Fraction(count,FPS)
            # Decode ALL actual recorded RGB frames and compare to original
            # render input, accounting for legitimate H.264/YUV coding loss.
            dcmd=["ffmpeg","-v","error","-nostdin","-threads","1","-i",str(mp4),"-map","0:v:0","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
            dec=subprocess.Popen(dcmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            hashes=[];maes=[];mchanges=[];thumb=[];prev_dec=None
            with raw.open("rb") as rf:
                for i in range(count):
                    a=read_exact(rf,pixbytes);b=read_exact(dec.stdout,pixbytes)
                    if len(a)!=pixbytes or len(b)!=pixbytes:raise RuntimeError("decoded/raw frame byte length")
                    assert sha_data(a)==manifest[i]["raw_rgb_sha256"]
                    ba=np.frombuffer(b,np.uint8).astype(np.int16)
                    aa=np.frombuffer(a,np.uint8).astype(np.int16)
                    digest=sha_data(b);hashes.append(digest);maes.append(float(np.abs(aa-ba).mean()))
                    if prev_dec is not None:mchanges.append(float(np.abs(ba-prev_dec).mean()))
                    prev_dec=ba
                    manifest[i]["decoded_rgb_sha256"]=digest;manifest[i]["raw_decoded_MAE_255"]=maes[-1]
                    if i in (0,48,96,108,120,143):thumb.append((i,Image.fromarray(ba.astype(np.uint8).reshape(H,W,3))))
                if dec.stdout.read(1) or rf.read(1):raise RuntimeError("unexpected extra frame bytes")
            derr=dec.stderr.read();drc=dec.wait(timeout=10)
            if drc:raise RuntimeError("decoder exit")
            proof=dict(video_frame_count=count,all_pts_exact=timestamps_exact,first_pts=str(timestamps[0]),last_pts=str(timestamps[-1]),
                       stream_duration_s=float(int(st["duration_ts"])*tb),fps=str(Fraction(st["avg_frame_rate"])),width=W,height=H,
                       stream_count=len(streams),audio_stream_count=0,codec=st["codec_name"],pix_fmt=st["pix_fmt"],decoded_frame_count=len(hashes),
                       distinct_source_pose_hashes=len({x["source_position_sha256"] for x in manifest}),
                       distinct_raw_RGB_hashes=len({x["raw_rgb_sha256"] for x in manifest}),distinct_decoded_RGB_hashes=len(set(hashes)),
                       decoded_vs_raw_MAE_mean_255=float(np.mean(maes)),decoded_vs_raw_MAE_max_255=float(np.max(maes)),
                       decoded_adjacent_MAE_max_255=float(np.max(mchanges)) if mchanges else 0.,
                       decoded_adjacent_MAE_p95_255=float(np.quantile(mchanges,.95)) if mchanges else 0.,
                       source_rgb_sha256=file_sha(raw),mp4_sha256=file_sha(mp4),mp4_bytes=mp4.stat().st_size,
                       probe_decode_wall_s=time.monotonic()-tcheck)
            # Preserve selected decoded images in a small contact sheet, not
            # a second render. No arbitrary captions inside the video.
            if thumb:
                sheet=Image.new("RGB",(3*W,math_rows(len(thumb))* (H+20)),(245,245,245));dr=ImageDraw.Draw(sheet)
                for j,(i,img) in enumerate(thumb):
                    x=j%3*W;y=j//3*(H+20)
                    dr.text((x+5,y+3),f"{i}/144  t={i/24:.3f}s",fill=(0,0,0));sheet.paste(img,(x,y+20))
                sheet.save(out/"decoded-contact-sheet.jpg",quality=92)
            # The original per-frame raw hashes and codec proof suffice;
            # keep the local raw byte stream only to avoid destroying source
            # evidence until the parent chooses. Not exported or uploaded.
    except (RuntimeError,AssertionError,KeyError,ValueError,subprocess.SubprocessError) as ex:
        failure=failure or f"verification failure: {type(ex).__name__}: {ex}"
    complete=bool(failure is None and count==N and proof is not None)
    report=dict(status="actual complete movie; art unqualified" if complete else "HOLD incomplete or encoding failure",
                requested_frames=N,rendered_source_display_count=count,complete=complete,stop_reason=failure,
                source_states_sha256=STATE_SHA,source_material_sha256=MAT_SHA,actual_fresh_renders=fresh,
                exact_previous_pose_cache_reuses=reused,render_wall_s=render_wall,wall_s=time.monotonic()-t0,
                python_cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                encoder_exit=rc,raw_path_not_uploaded=True,proof=proof,manifest=manifest)
    (out/"video-evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps({k:v for k,v in report.items() if k!="manifest"},allow_nan=False),flush=True)
def math_rows(n):return (n+2)//3
if __name__=="__main__":run()
