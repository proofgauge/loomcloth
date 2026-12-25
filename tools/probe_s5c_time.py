"""S5C same static-approved geometry procedure evaluated at 48 display
poses of the original S5B gust, t4..5.9583s; no tuning or physics.
Exact source-parent interpolation and same fine mapping, then same C1
row root. Audit all rendered endpoints and inter-display linear chords
before rendering a single silent 2-second 256×288 review.
"""
from __future__ import annotations
import argparse,hashlib,json,resource,subprocess,time
from fractions import Fraction
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from loomcloth import tear
from loomcloth.render import vertex_normals
from probe_b0_loomcloth import ExactGraphGuard,metric
from probe_s5c_fine_fold import c1_pose,TOL,STATE_SHA,MAT_SHA,NX,NY
from probe_s7_convergence import window_motion
from render_s5b_motion_review import file_sha,sha_data,probe,read_exact,math_rows
STATIC_SHA="6403590c35f506e46f00aab2d2c5c4395c22ff60e4a53ba8d8122cd45f3ca628"
W=256;H=288;FPS=24;N=48;START_FRAME=96
def n(x):return np.linalg.norm(x,axis=-1)
def ssha(x):return sha_data(np.ascontiguousarray(x).tobytes())
def stats(a):
    return dict(max=float(np.max(a)),p95=float(np.quantile(a,.95)))
def render_video(out,pp,faces,uv,start):
    mp4=out/"s5c-gust-review.mp4";raw=out/"temporary-actual-display.rgb"
    pixbytes=W*H*3
    cmd=["ffmpeg","-v","warning","-nostdin","-f","rawvideo","-pixel_format","rgb24","-video_size",f"{W}x{H}","-framerate",str(FPS),
         "-i","pipe:0","-an","-c:v","libx264","-preset","veryfast","-crf","20","-pix_fmt","yuv420p","-threads","1","-movflags","+faststart","-y",str(mp4)]
    manifest=[];failure=None;render_s=0.;fresh=reused=0
    with (out/"encoder.log").open("wb") as log,raw.open("wb") as rf:
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=log,stderr=log)
        prev=None;rgb=None
        try:
            for i,x in enumerate(pp):
                if time.monotonic()-start>155.:
                    failure="internal video safe time cap";break
                cache=prev is not None and np.array_equal(prev,x)
                if cache:reused+=1
                else:
                    t=time.monotonic();frame=tear.MeshFrame(x,faces,vertex_normals(x,faces),uv,np.arange(len(x)),np.arange(len(faces)),np.zeros(len(faces),bool))
                    im=tear.render_frame(frame,W,H,oblique=False)
                    rgb=np.uint8(np.clip(im,0,1)*255+.5).tobytes()
                    assert len(rgb)==pixbytes
                    fresh+=1;render_s+=time.monotonic()-t
                assert rgb is not None
                rf.write(rgb);proc.stdin.write(rgb)
                manifest.append(dict(index=i,source_display_index=START_FRAME+i,source_tick=(START_FRAME+i)*6,
                                     source_time_s=(START_FRAME+i)/FPS,preview_pts=f"{i}/24",source_pos_sha256=ssha(x),
                                     raw_rgb_sha256=sha_data(rgb),reused_equal_previous_pose=cache))
                prev=x.copy()
                if (i+1)%12==0:print("VIDEO",i+1,"wall",time.monotonic()-start,flush=True)
        except (ValueError,RuntimeError,BrokenPipeError) as e:failure=f"render encode: {type(e).__name__} {e}"
        finally:
            try:proc.stdin.close()
            except BrokenPipeError:pass
            try:rc=proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();rc=proc.wait();failure="encoder flush timeout"
    if rc:failure=failure or f"encoder exit {rc}"
    count=len(manifest);proof=None
    try:
        if rc==0 and count:
            info=probe(mp4);st=info["streams"];fr=info["frames"]
            assert len(st)==1 and st[0]["codec_type"]=="video"
            st=st[0];tb=Fraction(st["time_base"])
            pts=[int(x["best_effort_timestamp"])*tb for x in fr]
            assert pts==[Fraction(i,FPS) for i in range(count)]
            assert int(st["duration_ts"])*tb==Fraction(count,FPS) and Fraction(st["avg_frame_rate"])==FPS
            assert st["width"]==W and st["height"]==H
            dc=["ffmpeg","-v","error","-nostdin","-threads","1","-i",str(mp4),"-map","0:v:0","-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
            dec=subprocess.Popen(dc,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            ma=[];hashes=[];thumb=[];prev=None;changes=[]
            with raw.open("rb") as rf:
                for i in range(count):
                    a=read_exact(rf,pixbytes);b=read_exact(dec.stdout,pixbytes)
                    assert len(a)==len(b)==pixbytes and sha_data(a)==manifest[i]["raw_rgb_sha256"]
                    aa=np.frombuffer(a,np.uint8).astype(np.int16);bb=np.frombuffer(b,np.uint8).astype(np.int16)
                    dh=sha_data(b);hashes.append(dh);ma.append(float(np.abs(aa-bb).mean()))
                    if prev is not None:changes.append(float(np.abs(bb-prev).mean()))
                    prev=bb
                    manifest[i].update(decoded_rgb_sha256=dh,decoded_raw_MAE_255=ma[-1])
                    if i in (0,12,24,36,47):thumb.append((i,Image.fromarray(bb.astype(np.uint8).reshape(H,W,3))))
                assert not dec.stdout.read(1) and not rf.read(1)
            dec.stderr.read();assert dec.wait(timeout=10)==0
            proof=dict(frames=count,decoded_frames=len(hashes),fps=FPS,preview_pts_exact=True,first_pts=str(pts[0]),
                       last_pts=str(pts[-1]),duration_s=float(int(st["duration_ts"])*tb),audio_streams=0,width=W,height=H,
                       encoded_bytes=mp4.stat().st_size,encoded_sha256=file_sha(mp4),raw_sha256=file_sha(raw),
                       source_pose_unique=len({x["source_pos_sha256"] for x in manifest}),
                       raw_unique=len({x["raw_rgb_sha256"] for x in manifest}),decoded_unique=len(set(hashes)),
                       decoded_raw_MAE_mean_255=float(np.mean(ma)),decoded_raw_MAE_max_255=float(np.max(ma)),
                       decoded_adjacent_MAE_max_255=max(changes) if changes else 0.)
            if thumb:
                sh=Image.new("RGB",(3*W,math_rows(len(thumb))*(H+20)),(245,245,245));dr=ImageDraw.Draw(sh)
                for j,(i,im) in enumerate(thumb):
                    x=j%3*W;y=j//3*(H+20);dr.text((x+5,y+3),f"source {(i+96)/24:.3f}s",fill=(0,0,0));sh.paste(im,(x,y+20))
                sh.save(out/"decoded-contact-sheet.jpg",quality=92)
    except (AssertionError,RuntimeError,ValueError,KeyError,subprocess.SubprocessError) as ex:
        failure=failure or f"decode/probe {type(ex).__name__}: {ex}"
    return dict(complete=bool(failure is None and count==N and proof is not None),failure=failure,frames_written=count,
                fresh=fresh,reused_equal_pose=reused,render_wall_s=render_s,proof=proof,manifest=manifest)
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--s5b",type=Path,required=True);ap.add_argument("--s5c-static",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();cpu0=time.process_time()
    assert file_sha(args.s5b/"states.npz")==STATE_SHA and file_sha(args.s5b/"material.npz")==MAT_SHA
    assert file_sha(args.s5c_static/"actual.npz")==STATIC_SHA
    with np.load(args.s5b/"states.npz",allow_pickle=False) as z:source=z["gust_positions"].copy()
    with np.load(args.s5b/"material.npz",allow_pickle=False) as z:oldF=z["faces"].copy()
    with np.load(args.s5c_static/"actual.npz",allow_pickle=False) as z:
        R=z["rest"].copy();C0=z["C0"].copy();C1=z["C1"].copy();F=z["faces"].copy();E=z["edges"].copy();UV=z["uv"].copy()
        pid=z["source_face_id"].copy();bary=z["parent_barycentric"].copy();xy=z["material_xy"].copy()
        reg=z["regular"].copy();aux=z["aux"].copy()
    assert R.shape==(6141,3) and F.shape==(12000,3) and reg.shape==(NY+1,NX+1)
    # In source order, the first parent containing each vertex defined
    # its original C0 point. Repeat that identical matmul arithmetic,
    # including source parent ID; all repeated-parent relations checked.
    _,indices=np.unique(F.ravel(),return_index=True)
    flat_weights=bary.reshape(-1,3);flat_old=np.repeat(oldF[pid],3,axis=0)
    vv=F.ravel()[indices];assert np.array_equal(vv,np.arange(len(R)))
    Wfirst=flat_weights[indices];Pfirst=flat_old[indices]
    def transfer(p):
        return np.stack([w@p[f] for w,f in zip(Wfirst,Pfirst,strict=True)])
    L=n(R[E[:,1]]-R[E[:,0]]);A=tear._areas(R,F);guard=ExactGraphGuard(F)
    q0=transfer(source[START_FRAME*6]);q1,rr=c1_pose(R,q0,reg,aux,xy)
    assert np.array_equal(q0,C0) and np.array_equal(q1,C1)
    PP0=[];PP1=[];rows=[];scales=[];failure=None
    construct_s=guard_s=0.
    for i in range(N):
        if time.monotonic()-start>90:
            failure="numerical time cap";break
        k=(START_FRAME+i)*6;src=source[k];t=time.monotonic()
        try:
            a=transfer(src);b,rs=c1_pose(R,a,reg,aux,xy)
        except ValueError as ex:failure=f"C1 same-root construction: {ex}";break
        construct_s+=time.monotonic()-t
        t=time.monotonic()
        old0=PP0[-1] if i else a;old1=PP1[-1] if i else b
        m0=metric(old0,a,F,E,L,A);m1=metric(old1,b,F,E,L,A)
        g0=guard.verify(old0,a);g1=guard.verify(old1,b)
        # C0 direct barycentric PL subdivision at this actual display pose.
        mapped=np.einsum("fij,fjk->fik",bary,src[oldF[pid]])
        parent_error=float(np.max(n(mapped-a[F])))
        sums=np.bincount(pid,weights=tear._areas(a,F),minlength=len(oldF))
        source_area_error=float(np.max(abs(sums-tear._areas(src,oldF))))
        top_exact=bool(np.array_equal(a[reg[0]],b[reg[0]]) and np.array_equal(a[reg[0]],C0[reg[0]]))
        arc=max(r["max_arc_edge_relative_error"] for r in rs);wi=max(abs(r["width_actual_m"]-r["width_target_m"]) for r in rs)
        md=max(abs(r["mean_depth_actual_m"]-r["mean_depth_target_m"]) for r in rs)
        sy=float(np.max(abs(a[:,1]-b[:,1])))
        al=np.array([r["scale"] for r in rs])
        if i:scale_step=float(np.max(abs(al-scales[-1])))
        else:scale_step=0.
        # Between display rows any linear representation has a chord
        # length that need not equal the true generation-time arc; all
        # original edge/face chord material bounds are still enforced.
        ok=(m0["material_gate"] and m1["material_gate"] and g0["certified"] and g1["certified"] and top_exact
            and max(arc,wi,md,sy,parent_error,source_area_error)<=TOL)
        r=dict(display_index=START_FRAME+i,source_tick=k,time_s=k/144,C0_metric=m0,C1_metric=m1,C0_graph=g0,C1_graph=g1,
               parent_point_error_m=parent_error,parent_area_error_m2=source_area_error,top_exact=top_exact,
               row_arc_relative_error=arc,width_error_m=wi,mean_depth_error_m=md,height_error_m=sy,
               scale_min=float(al.min()),scale_max=float(al.max()),scale_step_max=scale_step,passed=bool(ok),
               C1_row_selected=[rs[j] for j in (0,12,24,36,48,60)])
        guard_s+=time.monotonic()-t
        PP0.append(a);PP1.append(b);rows.append(r);scales.append(al)
        if (i+1)%12==0:print("AUDITED",i+1,"wall",time.monotonic()-start,flush=True)
        if not ok:failure=f"unchanged geometry/chord gate at source display {START_FRAME+i}";break
    P0=np.asarray(PP0);P1=np.asarray(PP1)
    np.savez(out/"actual.npz",C0=P0,C1=P1,source_display_indices=np.arange(START_FRAME,START_FRAME+len(P1)),scales=np.asarray(scales))
    complete=len(P1)==N and failure is None;video=None
    if complete:
        print("GEOMETRY",json.dumps(dict(complete=True,frames=N,construct_s=construct_s,guard_s=guard_s),allow_nan=False),flush=True)
        video=render_video(out,P1,F,UV,start)
        if not video["complete"]:failure=video["failure"] or "video not complete"
    def bounds(key):
        rr=[r[key] for r in rows]
        return dict(edge_min=min(x["material_chord_edge_min_bound"] for x in rr),edge_max=max(x["material_chord_edge_max_bound"] for x in rr),
                    face_min=min(x["material_chord_face_min_bound"] for x in rr),face_max=max(x["material_chord_face_max_bound"] for x in rr),
                    area_min=min(x["total_area_ratio"] for x in rr),area_max=max(x["total_area_ratio"] for x in rr))
    summary=dict(complete_geometry=complete,complete_video=bool(video and video["complete"]),failure=failure,actual_display_count=len(P1),
                 source_first_time_s=START_FRAME/FPS,source_last_time_s=(START_FRAME+len(P1)-1)/FPS,
                 t4_C0_C1_byteexact=True,all_saved_static_and_interdisplay_gates_pass=all(r["passed"] for r in rows),
                 C0_bounds=bounds("C0_metric") if rows else {},C1_bounds=bounds("C1_metric") if rows else {},
                 max_scale_step=max((r["scale_step_max"] for r in rows),default=None),
                 max_parent_point_error_m=max((r["parent_point_error_m"] for r in rows),default=None),
                 max_row_arc_relative=max((r["row_arc_relative_error"] for r in rows),default=None),
                 max_width_error_m=max((r["width_error_m"] for r in rows),default=None),
                 max_mean_depth_error_m=max((r["mean_depth_error_m"] for r in rows),default=None),
                 C0_motion=window_motion(P0,FPS),C1_motion=window_motion(P1,FPS),
                 construct_wall_s=construct_s,guard_wall_s=guard_s,
                 wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 raw_states_sha256=file_sha(out/"actual.npz"))
    report=dict(status="authored 48 source display frames, no new physics/calibration",summary=summary,records=rows,video=video,
                original_states_sha256=STATE_SHA,static_exact_mesh_sha256=STATIC_SHA)
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps(dict(summary=summary,video={k:v for k,v in video.items() if k!="manifest"} if video else None),allow_nan=False),flush=True)
if __name__=="__main__":run()
