"""Bounded actual 144-frame verification; writes research evidence only.

Run in a fresh output directory; does not publish artifacts or require
network. Source model is pinned by SHA-256 and import path by caller.
"""
import argparse
import hashlib
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

def sha(x): return hashlib.sha256(x).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--moving-heading",action="store_true")
    ap.add_argument("--no-mesh-files",action="store_true",help="still generate and hash each OBJ/GLB in memory")
    args=ap.parse_args()
    source=args.source.read_bytes()
    spec=importlib.util.spec_from_file_location("loomcloth.tear",args.source)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    out=args.output;out.mkdir(exist_ok=False,parents=True)
    c=m.Curtain(moving_heading=args.moving_heading)
    N=len(c.rest)
    np.savez(out/"material.npz",rest=c.rest,faces=c.faces,material_ids=c.material_ids,mass=c.mass,
             sim_ids=c.sim_ids,material_face_ids=c.material_face_ids,pin_mask=c.pin_mask,weld_pairs=c.weld_pairs,
             weld_ids=c.weld_ids,release_ticks=c.release_ticks,uv=c.uv,initial_pos=c.initial_pos,
             tick_hz=np.array(m.TICK_HZ),moving_heading=np.array(args.moving_heading))
    pos=np.lib.format.open_memmap(out/"tick_positions.npy",mode="w+",dtype=np.float64,shape=(m.END_TICK+1,N,3))
    vel=np.lib.format.open_memmap(out/"tick_velocities.npy",mode="w+",dtype=np.float64,shape=pos.shape)
    ww=np.lib.format.open_memmap(out/"tick_welds.npy",mode="w+",dtype=np.bool_,shape=(len(pos),len(c.weld_pairs)))
    evp0=[];evp1=[];evv0=[];evv1=[];evt=[];evw0=[];evw1=[]
    original=c._events_now
    def watch():
        due=np.flatnonzero((c.release_ticks==c.tick)&c.active_weld)
        if len(due):
            p0=c.positions();v0=c.velocities();w0=c.active_weld.copy()
            original()
            p1=c.positions();v1=c.velocities();w1=c.active_weld.copy()
            evp0.append(p0);evp1.append(p1);evv0.append(v0);evv1.append(v1);evw0.append(w0);evw1.append(w1)
            evt.append(dict(tick=c.tick,ids=due.tolist(),before_after_pos_exact=bool(np.array_equal(p0,p1)),
                            before_after_vel_exact=bool(np.array_equal(v0,v1))))
            assert np.array_equal(p0,p1) and np.array_equal(v0,v1)
        else:
            original()
    c._events_now=watch
    records=[];audits=[];times={k:0. for k in ("step","mesh","topology","obj","glb","file_write","render","png")}
    invalid=None;start=time.monotonic();last_tick=-1
    try:
        for k in range(m.END_TICK+1):
            if k:
                t=time.monotonic();rec=c.step_tick();times["step"]+=time.monotonic()-t
            else:
                rec=c.last_tick_audit.copy()
            pos[k]=c.positions();vel[k]=c.velocities();ww[k]=c.active_weld;last_tick=k
            rec=dict(rec);rec["state_sha256"]=m._state_hash(pos[k],vel[k],ww[k]);audits.append(rec)
            if k % m.STEPS_PER_FRAME or k//m.STEPS_PER_FRAME>=m.FRAMES:continue
            f=c.frame();assert f.state_sha256==rec["state_sha256"]
            t=time.monotonic();q=c.mesh(f);times["mesh"]+=time.monotonic()-t
            t=time.monotonic();top=m.topology_report(q,1 if f.active_weld.any() else 2);times["topology"]+=time.monotonic()-t
            t=time.monotonic();ob=m.obj_bytes(q,f);times["obj"]+=time.monotonic()-t
            t=time.monotonic();gb=m.glb_bytes(q,f);times["glb"]+=time.monotonic()-t
            row=dict(index=f.index,tick=f.tick,time_s=f.tick/m.TICK_HZ,state_sha256=f.state_sha256,
                     active_welds=int(f.active_weld.sum()),topology=top,audit=rec,geometry_sha256=sha(q.positions.tobytes()+q.faces.tobytes()),
                     obj=dict(bytes=len(ob),sha256=sha(ob)),glb=dict(bytes=len(gb),sha256=sha(gb)),
                     material_face_ids_sha256=sha(q.face_ids.tobytes()))
            if not args.no_mesh_files:
                t=time.monotonic();(out/f"frame_{f.index:03d}.obj").write_bytes(ob);(out/f"frame_{f.index:03d}.glb").write_bytes(gb)
                times["file_write"]+=time.monotonic()-t
            if f.index in (0,72,143):
                for oblique in ((False,True) if f.index==143 else (False,)):
                    t=time.monotonic();im=m.render_frame(q,oblique=oblique);dt=time.monotonic()-t;times["render"]+=dt
                    t=time.monotonic();name=f"frame_{f.index:03d}"+("_oblique" if oblique else "")+".png"
                    Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(out/name);times["png"]+=time.monotonic()-t
                    row.setdefault("images",[]).append(dict(path=name,sha256=sha((out/name).read_bytes()),render_wall_s=dt))
                    print("IMAGE",f.index,oblique,dt,name,flush=True)
            records.append(row)
            if f.index % 24 == 0: print("FRAME",f.index,rec["max_release_gap_m"],len(c.metric_hold_ticks),time.monotonic()-start,flush=True)
    except Exception as exc:
        invalid=f"{type(exc).__name__}: {exc}"
        print("HOLD",invalid,"last tick",last_tick,flush=True)
    finally:
        pos.flush();vel.flush();ww.flush()
        np.savez(out/"release_instants.npz",positions_before=np.asarray(evp0),positions_after=np.asarray(evp1),
                 velocities_before=np.asarray(evv0),velocities_after=np.asarray(evv1),weld_before=np.asarray(evw0),
                 weld_after=np.asarray(evw1),ticks=np.asarray([x["tick"] for x in evt]))
        report=dict(source_sha256=sha(source),moving_heading=args.moving_heading,frames=records,all_tick_audits=audits,
                    events=c.events,release_instant_records=evt,solver_stats=c.scalar_stats,
                    material_hold_ticks=c.metric_hold_ticks,final_internal_tick=last_tick,
                    material_hash=c._material_hash(),initial_material_hash=c._initial_material_hash,
                    invalid=invalid,time_s=times,wall_s=time.monotonic()-start,
                    maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    mesh_files_written=not args.no_mesh_files,
                    status="RESEARCH-HOLD" if invalid or c.metric_hold_ticks else "TECHNICAL-METRIC-PASS; ART/PHYSICS-HOLD")
        (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
        print("DONE",len(records),len(audits),len(c.metric_hold_ticks),len(c.events),report["wall_s"],invalid,flush=True)
    if invalid:raise SystemExit(2)
if __name__=="__main__":main()

