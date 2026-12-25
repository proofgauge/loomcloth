"""Actual small silent side-by-side V4 vs released-row view comparison.

No simulation, shape interpolation, image crossfade or duplicate-frame
shortcut: each display frame uses its exact stored physical base state
and declared authored mapping. Equal geometry may reuse its raster
between the two views for that very frame only.
"""
from __future__ import annotations
import argparse,hashlib,json,subprocess,time
from pathlib import Path
from fractions import Fraction
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from loomcloth import tear
from loomcloth.tear_post_release import OutputAudit
from probe_released_row_translation import TaperAudit, transform, shifts
from loomcloth.render import Camera,Light,Lighting,Material,rasterize,shade

def src_state(a,b,w,t):
    return tear._state_hash(a,b,w)
def mesh_at(audit,tick,x,v,w):
    f=tear.FrameState(tick//tear.STEPS_PER_FRAME,tick,x,v,w,src_state(x,v,w,tick))
    return audit.mesh(f)
def close_render(mesh,target,width=640,height=480):
    eye=(target[0]+1.6,target[1]+.2,target[2]+5.0)
    cam=Camera(eye=eye,target=tuple(target),fov=29)
    lighting=Lighting(key=Light((-.50,.73,.55),(1.,.88,.71),1.7),fill=Light((.72,.12,.60),(.68,.78,1.),.34),
         rim=Light((.25,.45,-.84),(1.,.75,.51),.42),ambient_top=(.18,.17,.19),ambient_bottom=(.09,.085,.09),exposure=1.05)
    mat=Material(name="plain heavy woven cloth",base=(.24,.045,.027),roughness=.88,specular=.035,sheen=.16,
                 sheen_color=(.8,.50,.38),weave=.1,weave_freq=900.,weave_kind="plain",fuzz=.025)
    attrs=np.concatenate([mesh.normals,mesh.uv,np.ones((len(mesh.positions),1)),mesh.positions],axis=1).astype(np.float32)
    a,cov,depth=rasterize(mesh.positions,mesh.faces,attrs,cam,width,height)
    rgb=shade(a,cov,cam,mat,lighting,None,tear.MATERIAL_WIDTH_M/tear.HEIGHT_M)
    y=np.linspace(0,1,height,dtype=np.float32)[:,None,None]
    bg=np.broadcast_to(np.array([.145,.135,.13],np.float32)[None,None,:]*(1-.28*y),(height,width,3)).copy()
    bg[cov]=rgb[cov]
    return np.clip(bg,0,1)
def as_rgb(a):return np.asarray(np.clip(a,0,1)*255+.5,np.uint8)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--base",type=Path,required=True);ap.add_argument("--v4",type=Path,required=True);ap.add_argument("--numeric",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    p=args.base;q=args.v4
    base=json.loads((p/"evidence.json").read_text());v4=json.loads((q/"evidence.json").read_text())
    numeric=json.loads((args.numeric/"evidence.json").read_text())
    if base["material_hold_ticks"] or v4["material_hold_ticks"] or numeric["material_hold_ticks"] or numeric["graph_failure"]:
        raise RuntimeError("material/geometry gate HOLD")
    bp=np.load(p/"tick_positions.npy",mmap_mode="r",allow_pickle=False)
    bv=np.load(p/"tick_velocities.npy",mmap_mode="r",allow_pickle=False)
    bw=np.load(p/"tick_welds.npy",mmap_mode="r",allow_pickle=False)
    vp=np.load(q/"tick_positions.npy",mmap_mode="r",allow_pickle=False)
    vv=np.load(q/"tick_velocities.npy",mmap_mode="r",allow_pickle=False)
    vw=np.load(q/"tick_welds.npy",mmap_mode="r",allow_pickle=False)
    view=TaperAudit();control=OutputAudit()
    assert np.array_equal(bw,vw)
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    # Generate four stills first, independent of encoding.
    def actual_pair(index):
        k=index*tear.STEPS_PER_FRAME
        if src_state(bp[k],bv[k],bw[k],k)!=base["frames"][index]["state_sha256"] or src_state(vp[k],vv[k],vw[k],k)!=v4["frames"][index]["state_sha256"]:
            raise RuntimeError("input frame state digest mismatch")
        x=transform(bp[k],k,view.rows,view.cols)
        old=transform(bp[max(0,k-1)],max(0,k-1),view.rows,view.cols)
        vel=(x-old)/(1/tear.TICK_HZ) if k else bv[k].copy()
        if np.array_equal(x,bp[k]) and np.array_equal(old,bp[max(0,k-1)]):vel=bv[k].copy()
        view.tick=k;view.active_weld=bw[k].copy()
        rec=view._audit(x,old)
        if not rec["material_gate"]:raise RuntimeError("display material changed")
        return mesh_at(control,k,vp[k],vv[k],vw[k]),mesh_at(view,k,x,vel,bw[k]),rec,x
    stills=[]
    for i in (48,72,96):
        old,cur,rec,x=actual_pair(i)
        t=time.monotonic();im=tear.render_frame(cur);name=f"row_{i:03d}.png";Image.fromarray(as_rgb(im)).save(out/name)
        stills.append(dict(index=i,name=name,elapsed_s=time.monotonic()-t,sha256=hashlib.sha256((out/name).read_bytes()).hexdigest()))
        if i==72:
            # Actual crack frontier is first still-welded row. Target
            # just above it (toward open side) on the actual seam.
            k=i*tear.STEPS_PER_FRAME;r=int(np.flatnonzero(bw[k])[0]);row=max(0,r-2)
            target=.5*(x[view.left_seam[row]]+x[view.right_seam[row]])
            im=close_render(cur,target);name="row_072_crack_tip_close.png";Image.fromarray(as_rgb(im)).save(out/name)
            stills.append(dict(index=i,name=name,target=target.tolist(),sha256=hashlib.sha256((out/name).read_bytes()).hexdigest()))
        print("STILL",i,rec["max_release_gap_m"],time.monotonic()-start,flush=True)
    width,height=256,288;outw=2*width;outh=height+24
    video=out/"curtain-row-v4-comparison.mp4"
    cmd=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{outw}x{outh}",
         "-framerate","24","-i","pipe:0","-an","-c:v","libx264","-preset","veryfast","-crf","22",
         "-pix_fmt","yuv420p","-threads","1","-movflags","+faststart",str(video)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    labels=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",13)
    hashes=[];rtime=0.;vstart=time.monotonic()
    try:
        for i in range(tear.FRAMES):
            t=time.monotonic();old,cur,rec,_=actual_pair(i)
            a=as_rgb(tear.render_frame(old,width,height))
            b=a if np.array_equal(old.positions,cur.positions) and np.array_equal(old.faces,cur.faces) else as_rgb(tear.render_frame(cur,width,height))
            sheet=Image.new("RGB",(outw,outh),(28,26,25))
            sheet.paste(Image.fromarray(a),(0,24));sheet.paste(Image.fromarray(b),(width,24))
            d=ImageDraw.Draw(sheet);d.text((6,5),"V4 post-cut",font=labels,fill=(240,234,224))
            d.text((width+6,5),"Row-age opening (authored)",font=labels,fill=(240,234,224))
            d.text((width-45,5),f"{i/24:.2f}s",font=labels,fill=(240,234,224))
            data=sheet.tobytes();assert len(data)==outw*outh*3
            proc.stdin.write(data)
            hashes.append(hashlib.sha256(data).hexdigest());rtime+=time.monotonic()-t
            if i%24==0:print("VIDEO",i,time.monotonic()-vstart,flush=True)
        proc.stdin.close()
        stderr=proc.stderr.read();code=proc.wait()
        if code:raise RuntimeError(stderr.decode(errors="replace")[:1000])
    finally:
        if proc.poll() is None:proc.terminate();proc.wait()
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-show_frames","-of","json",str(video)]))
    stream=[x for x in probe["streams"] if x["codec_type"]=="video"][0]
    frames=[x for x in probe["frames"] if x["media_type"]=="video"]
    tb=Fraction(stream["time_base"])
    if len(frames)!=144 or Fraction(stream["avg_frame_rate"])!=24 or any(Fraction(int(f["pts"]))*tb!=Fraction(i,24) for i,f in enumerate(frames)) or Fraction(int(stream["duration_ts"]))*tb!=6:
        raise RuntimeError("encoded frame clock mismatch")
    report=dict(frames=144,fps=24,duration_s=6,actual_render_each_state=True,video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
       video_bytes=video.stat().st_size,encoded_width=outw,encoded_height=outh,no_audio=not any(s["codec_type"]=="audio" for s in probe["streams"]),
       ffprobe_pts_exact=True,raw_frame_hash_sha256_chain=hashlib.sha256("".join(hashes).encode()).hexdigest(),unique_raw_sha=len(set(hashes)),
       actual_cpu_render_and_encode_wall_s=time.monotonic()-vstart,total_wall_s=time.monotonic()-start,render_plus_feed_s=rtime,
       stills=stills,art_physics_hold=True,authored_view_only=True)
    (out/"video-evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("DONE",json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":main()

