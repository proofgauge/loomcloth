"""Verify V4 output against an existing complete, fixed-heading V2 run.
No re-simulation. All shape files newly generated; original states are read-only.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,resource,sys,time
from pathlib import Path
import numpy as np
from PIL import Image

def sha(x):return hashlib.sha256(x).hexdigest()
def mod(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
 sys.modules[name]=m;spec.loader.exec_module(m)
 import loomcloth;setattr(loomcloth,name.split(".")[-1],m)
 return m

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--base",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
 ap.add_argument("--tear-source",type=Path,required=True);ap.add_argument("--view-source",type=Path,required=True)
 args=ap.parse_args()
 t=mod("loomcloth.tear",args.tear_source);m=mod("loomcloth.tear_post_release",args.view_source)
 source=args.base
 base=json.loads((source/"evidence.json").read_text())
 if (base["source_sha256"]!=sha(args.tear_source.read_bytes()) or base["moving_heading"] or base["invalid"] is not None or
     base["material_hold_ticks"] or base["final_internal_tick"]!=t.END_TICK or len(base["frames"])!=t.FRAMES):
  raise ValueError("not a complete material-gate-fixed-heading source")
 bp=np.load(source/"tick_positions.npy",mmap_mode="r",allow_pickle=False)
 bv=np.load(source/"tick_velocities.npy",mmap_mode="r",allow_pickle=False)
 bw=np.load(source/"tick_welds.npy",mmap_mode="r",allow_pickle=False)
 view=m.PostReleaseView();c=view.fixture
 with np.load(source/"material.npz",allow_pickle=False) as material:
  for k,x in (("rest",c.rest),("faces",c.faces),("material_ids",c.material_ids),("mass",c.mass),("pin_mask",c.pin_mask),
              ("weld_pairs",c.weld_pairs),("release_ticks",c.release_ticks),("initial_pos",c.initial_pos),("uv",c.uv)):
   if not np.array_equal(material[k],x):raise ValueError("source material mismatch "+k)
 out=args.output;out.mkdir(parents=True,exist_ok=False)
 # Exact V2 material and release instant snapshots are inherited, not
 # regenerated. No changes occur to those states, verified below.
 for name in ("material.npz","release_instants.npz"):
  (out/name).write_bytes((source/name).read_bytes())
 pos=np.lib.format.open_memmap(out/"tick_positions.npy",mode="w+",dtype=np.float64,shape=bp.shape)
 vel=np.lib.format.open_memmap(out/"tick_velocities.npy",mode="w+",dtype=np.float64,shape=bv.shape)
 weld=np.lib.format.open_memmap(out/"tick_welds.npy",mode="w+",dtype=np.bool_,shape=bw.shape)
 records=[];audits=[];invalid=None;last_tick=-1
 times={k:0. for k in ("audit_transform","mesh","topology","obj","glb","file_write","render","png")}
 start=time.monotonic()
 try:
  for tick in range(t.END_TICK+1):
   if t._state_hash(bp[tick],bv[tick],bw[tick])!=base["all_tick_audits"][tick]["state_sha256"]:
    raise RuntimeError("base actual state hash mismatch")
   s=time.monotonic()
   x,v,rec=view.transform(tick,bp[tick],bv[tick],bw[tick],bp[max(0,tick-1)])
   times["audit_transform"]+=time.monotonic()-s
   if tick<=m.CUT_TICK and not (np.array_equal(x,bp[tick]) and np.array_equal(v,bv[tick])):
    raise RuntimeError("motion changed before or at full release")
   pos[tick]=x;vel[tick]=v;weld[tick]=bw[tick];last_tick=tick
   rec["state_sha256"]=t._state_hash(x,v,bw[tick]);audits.append(rec)
   if tick%t.STEPS_PER_FRAME or tick//t.STEPS_PER_FRAME>=t.FRAMES:continue
   f=view.frame(tick,x,v,bw[tick])
   s=time.monotonic();q=view.mesh(f);times["mesh"]+=time.monotonic()-s
   s=time.monotonic();top=t.topology_report(q,1 if f.active_weld.any() else 2);times["topology"]+=time.monotonic()-s
   s=time.monotonic();ob=t.obj_bytes(q,f);times["obj"]+=time.monotonic()-s
   s=time.monotonic();gb=t.glb_bytes(q,f);times["glb"]+=time.monotonic()-s
   row=dict(index=f.index,tick=tick,time_s=tick/t.TICK_HZ,state_sha256=f.state_sha256,
            active_welds=int(f.active_weld.sum()),topology=top,audit=rec,
            geometry_sha256=sha(q.positions.tobytes()+q.faces.tobytes()),
            obj=dict(bytes=len(ob),sha256=sha(ob)),glb=dict(bytes=len(gb),sha256=sha(gb)),
            material_face_ids_sha256=sha(q.face_ids.tobytes()))
   if tick<=m.CUT_TICK:
    r=base["frames"][f.index]
    if any(row[k]!=r[k] for k in ("state_sha256","geometry_sha256","obj","glb","topology","material_face_ids_sha256")):
     raise RuntimeError("pre-release frame changed")
   s=time.monotonic();(out/f"frame_{f.index:03d}.obj").write_bytes(ob);(out/f"frame_{f.index:03d}.glb").write_bytes(gb)
   times["file_write"]+=time.monotonic()-s
   if f.index in (0,72,108,120,143):
    for oblique in ((False,True) if f.index==143 else (False,)):
     s=time.monotonic();im=t.render_frame(q,oblique=oblique);dt=time.monotonic()-s;times["render"]+=dt
     s=time.monotonic();name=f"frame_{f.index:03d}"+("_oblique" if oblique else "")+".png"
     Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(out/name);times["png"]+=time.monotonic()-s
     row.setdefault("images",[]).append(dict(path=name,sha256=sha((out/name).read_bytes()),render_wall_s=dt))
     print("IMAGE",f.index,oblique,dt,name,flush=True)
   records.append(row)
   if f.index%24==0:print("FRAME",f.index,rec["max_release_gap_m"],rec["shift_each_m"],time.monotonic()-start,flush=True)
 except Exception as exc:
  invalid=f"{type(exc).__name__}: {exc}";print("HOLD",invalid,last_tick,flush=True)
 finally:
  pos.flush();vel.flush();weld.flush()
  report=dict(source_sha256=sha(args.tear_source.read_bytes()),view_source_sha256=sha(args.view_source.read_bytes()),
              source_v2_evidence_sha256=sha((source/"evidence.json").read_bytes()),
              moving_heading=False,post_release_view=True,frames=records,all_tick_audits=audits,
              events=base["events"],release_instant_records=base["release_instant_records"],
              inherited_release_instant_source_bytes_unchanged=True,material_hold_ticks=[] if not invalid else None,
              final_internal_tick=last_tick,material_hash=c._material_hash(),initial_material_hash=c._initial_material_hash,
              invalid=invalid,time_s=times,wall_s=time.monotonic()-start,
              maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              status="HOLD" if invalid else "GEOMETRIC/MATERIAL RESEARCH PASS; ART/PHYSICS HOLD; POST-CUT AUTHORING")
  (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
  print("DONE",len(records),len(audits),report["wall_s"],invalid,flush=True)
 if invalid:raise SystemExit(2)
if __name__=="__main__":main()

