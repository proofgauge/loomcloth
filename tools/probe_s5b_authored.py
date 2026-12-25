"""S5B ordinary far-drape pose comparator, deliberately authored geometry.

Same original material (21 by 31), exact recorded S4 heading at every
tick. Direct row angle integration, delayed top angle source and bounded
smooth profile variation. No cloth dynamics, gravity, damping, energy,
force calibration, thickness or tearing. No production changes.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from PIL import Image
from loomcloth import tear
from loomcloth.render import vertex_normals
from probe_b0_loomcloth import ExactGraphGuard,metric,COLS,ROWS,HZ,END,FRAMES,FPS,SAMPLE_INDICES
from probe_s7_convergence import window_motion
S4_SHA="13d53cc295379dbc17f7cd9bd3417af493b94c1804550fab6ac0ce3fc642c15c"
S2_DATA_SHA="8239b7093f759899cdb54d541fba0ebafb30f30f09420446e75ff3def7cd0c71"
S4_DATA_SHA="1d35594f6516c3a8056e40b24e24960d4d8f2a6543274994b836c6a4619bf20f"
ARC_TOL=1e-12
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def n(v):return np.linalg.norm(v,axis=-1)
def smooth(x):
    x=np.clip(x,0.,1.);return x*x*(3.-2.*x)

class Shape:
    def __init__(self,path):
        assert sha(path)==S4_SHA
        with np.load(path,allow_pickle=False) as d:
            self.rest=d["rest"].copy();self.F=d["faces"].copy();self.E=d["edges"].copy();self.uv=d["uv"].copy()
            self.mass=d["mass"].copy();self.pins=d["pins"].copy();self.head=d["heading_targets"].copy()
        assert self.rest.shape==(651,3) and self.F.shape==(1200,3) and self.head.shape==(865,21,3)
        assert np.array_equal(self.pins,np.arange(COLS))
        assert np.array_equal(self.head[0],self.rest[:COLS]) and np.array_equal(self.head[288:],np.broadcast_to(self.head[288],self.head[288:].shape))
        self.horiz=np.diff(self.rest.reshape(ROWS,COLS,3),axis=1)
        self.arc=n(self.horiz)
        assert np.allclose(self.arc,.54,rtol=0,atol=1e-12)
        dd=np.diff(self.head,axis=1)
        assert np.all(dd[:,:,0]>0)
        self.angles=np.arctan2(dd[:,:,2],dd[:,:,0]);self.zmean=self.head[:,:,2].mean(1)
        self.eta=np.arange(ROWS)/(ROWS-1.)
        self.u=(np.arange(COLS-1)+.5)/(COLS-1)
        self.i=np.arange(COLS-1)
        self.warp=self.i[None,:]+.35*self.eta[:,None]*np.sin(np.pi*self.u)[None,:]
        self.amplitude=1.-.20*self.eta[:,None]+.08*self.eta[:,None]*np.sin(2*np.pi*self.u[None,:]+np.pi*self.eta[:,None])
        self.secondary=.07*self.eta[:,None]*np.sin(2*np.pi*5*self.u[None,:]+np.pi*self.eta[:,None])
    def pose(self,k,gust):
        if k==0:return self.rest.copy()
        tau=np.maximum(0.,k-.4*self.eta*HZ);lo=np.floor(tau).astype(int);hi=np.minimum(lo+1,END);f=tau-lo
        theta=(1-f[:,None])*self.angles[lo]+f[:,None]*self.angles[hi]
        source_depth=(1-f)*self.zmean[lo]+f*self.zmean[hi]
        # Deterministic material-space phase warp and small harmonic; no
        # per-frame random noise, no added polys. Values are authored.
        warped=np.stack([np.interp(self.warp[i],self.i,theta[i]) for i in range(ROWS)])
        form=smooth(tau/(2*HZ))
        angle=self.amplitude*warped+form[:,None]*self.secondary
        t=k/HZ
        env=smooth(t-4.-.35*self.eta)*(1-smooth((t-5.-.35*self.eta)/.8)) if gust else np.zeros(ROWS)
        angle+=.07*self.eta[:,None]*env[:,None]*np.sin(2*pi_u(self.u)[None,:]+.5*np.pi*self.eta[:,None])
        if not np.isfinite(angle).all() or np.max(np.abs(angle))>=np.pi/2:
            raise ValueError("angle leaves strictly monotone-X domain")
        steps=self.arc[:,:,None]*np.stack((np.cos(angle),np.sin(angle)),axis=2)
        xz=np.concatenate([np.zeros((ROWS,1,2)),np.cumsum(steps,axis=1)],axis=1)
        xz[:,:,0]-=.5*xz[:,-1:,0]
        xz[:,:,1]-=xz[:,:,1].mean(1,keepdims=True)
        xz[:,:,1]+=source_depth[:,None]+(.33*self.eta**1.3*env)[:,None]
        q=self.rest.reshape(ROWS,COLS,3).copy()
        q[:,:,0]=xz[:,:,0];q[:,:,2]=xz[:,:,1]
        q[0]=self.head[k]   # exact saved boundary at every tick
        q=q.reshape(-1,3)
        if not np.array_equal(q[:,1],self.rest[:,1]):raise ValueError("vertical material row changed")
        return q

def pi_u(u):return np.pi*u
def record(S,g,k,q,old,edgeL,A):
    if not np.isfinite(q).all():raise ValueError("nonfinite authored pose")
    ar=n(np.diff(q.reshape(ROWS,COLS,3),axis=1))/S.arc
    mx=float(np.max(abs(ar-1.)))
    p=float(n(q[:COLS]-S.head[k]).max())
    rr=metric(old,q,S.F,S.E,edgeL,A);gr=g.verify(old,q)
    if not np.array_equal(q[:COLS],S.head[k]):raise ValueError("actual heading not byte-identical")
    qr=q.reshape(ROWS,COLS,3)
    rr.update(tick=k,time_s=k/HZ,graph=gr,pin_error_m=p,arc_max_edge_relative_error=mx,
              horizontal_arc_max_row_length_error_m=float(np.max(abs((ar*S.arc).sum(1)-S.arc.sum(1)))),
              row_arc_gate=mx<=ARC_TOL,pin_pass=p<=.0001,
              max_step_m=float(n(q-old).max()),
              max_speed_m_s_equiv=float(n(q-old).max()*HZ),
              fold_vertical_station_depth_ranges_m=[float(np.ptp(qr[i,:,2])) for i in (6,15,24)],
              fold_vertical_station_widths_m=[float(np.ptp(qr[i,:,0])) for i in (6,15,24)],
              hem_depth_mean_m=float(q[-COLS:,2].mean()),mean_depth_m=float(q[:,2].mean()),
              hem_height_range_m=float(np.ptp(q[-COLS:,1])),top_sag_m=float(-q[:COLS,1].min()))
    return rr
def get_summary(rows):
    return dict(tick_count=len(rows),material_hold_ticks=[r["tick"] for r in rows if not r["material_gate"]],
                graph_hold_ticks=[r["tick"] for r in rows if not r["graph"]["certified"]],
                arc_hold_ticks=[r["tick"] for r in rows if not r["row_arc_gate"]],
                pin_hold_ticks=[r["tick"] for r in rows if not r["pin_pass"]],
                max_arc_relative=max(r["arc_max_edge_relative_error"] for r in rows),
                max_row_arc_error_m=max(r["horizontal_arc_max_row_length_error_m"] for r in rows),
                max_pin_error_m=max(r["pin_error_m"] for r in rows),
                minimum_edge_bound=min(r["material_chord_edge_min_bound"] for r in rows),
                maximum_edge_bound=max(r["material_chord_edge_max_bound"] for r in rows),
                minimum_face_bound=min(r["material_chord_face_min_bound"] for r in rows),
                maximum_face_bound=max(r["material_chord_face_max_bound"] for r in rows),
                minimum_total_area=min(r["total_area_ratio"] for r in rows),
                maximum_total_area=max(r["total_area_ratio"] for r in rows),
                max_step_m=max(r["max_step_m"] for r in rows),final=rows[-1])
def gates(r):return r["material_gate"] and r["graph"]["certified"] and r["row_arc_gate"] and r["pin_pass"]
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--s4-material",type=Path,required=True)
    ap.add_argument("--s4-data",type=Path,required=True);ap.add_argument("--s2-data",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    start=time.monotonic();cpu0=time.process_time();out=args.output;out.mkdir(parents=True,exist_ok=False)
    S=Shape(args.s4_material)
    assert sha(args.s4_data)==S4_DATA_SHA and sha(args.s2_data)==S2_DATA_SHA
    with np.load(args.s4_data,allow_pickle=False) as d:s4=d["positions"].copy()
    with np.load(args.s2_data,allow_pickle=False) as d:s2=d["positions"].copy()
    assert s4.shape==(865,651,3) and s2.shape==s4.shape and np.array_equal(s4[:,:COLS],S.head)
    assert np.array_equal(s2[0],S.rest) and np.array_equal(s4[0],S.rest)
    L=n(S.rest[S.E[:,1]]-S.rest[S.E[:,0]]);A=tear._areas(S.rest,S.F)
    guard=ExactGraphGuard(S.F)
    data={name:[] for name in ("control","gust")};row={name:[] for name in data}
    pose_s=guard_s=0.;fail=None;shared=0
    for k in range(END+1):
        if time.monotonic()-start>95.:fail="95 s internal safe cap";break
        t=time.monotonic()
        try:qs={name:S.pose(k,name=="gust") for name in data}
        except ValueError as e:fail=f"authored pose gate: {e}";break
        pose_s+=time.monotonic()-t
        old={name:data[name][-1] if k else qs[name] for name in data}
        t=time.monotonic()
        try:
            r=record(S,guard,k,qs["control"],old["control"],L,A)
            if np.array_equal(qs["control"],qs["gust"]) and np.array_equal(old["control"],old["gust"]):
                g=copy_record(r);shared+=1  # byte-identical represented chord has same proof
            else:g=record(S,guard,k,qs["gust"],old["gust"],L,A)
        except (ValueError,RuntimeError) as e:fail=f"numeric gate: {e}";break
        guard_s+=time.monotonic()-t
        data["control"].append(qs["control"]);row["control"].append(r)
        data["gust"].append(qs["gust"]);row["gust"].append(g)
        if k in (0,144,288,576,648,720,858,864):
            print("TICK",k,json.dumps(dict(control=r,gust=g),allow_nan=False),flush=True)
        if not gates(r) or not gates(g):fail=f"unchanged geometry guard at tick {k}";break
    images=[];complete=fail is None and len(data["control"])==END+1
    pp=np.asarray(data["gust"]);cc=np.asarray(data["control"])
    if complete:
        # Same 640px width renderer/camera/light as S2/S4; no render-only
        # geometry subdivision. Do not export 144 visual frames.
        for i in SAMPLE_INDICES:
            x=pp[i*6]
            frame=tear.MeshFrame(x,S.F,vertex_normals(x,S.F),S.uv,np.arange(len(x)),np.arange(len(S.F)),np.zeros(len(S.F),bool))
            for ob in ((False,True) if i==96 else (False,)):
                t=time.monotonic()
                im=tear.render_frame(frame,oblique=ob)
                name=f"gust_{i:03d}"+("_oblique" if ob else "")+".png"
                Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(out/name)
                images.append(dict(frame=i,oblique=ob,name=name,sha256=sha(out/name),wall_s=time.monotonic()-t))
                print("IMAGE",name,images[-1]["wall_s"],flush=True)
    np.savez(out/"material.npz",rest=S.rest,faces=S.F,edges=S.E,uv=S.uv,mass=S.mass,pins=S.pins,heading=S.head)
    np.savez(out/"states.npz",control_positions=cc,gust_positions=pp)
    last=len(pp);samples=[i for i in SAMPLE_INDICES if i*6<last]
    if last:
        d=pp-cc
        causal=dict(prefix_equal_through_tick576=bool(last>=577 and np.array_equal(pp[:577],cc[:577])),
                    first_nonzero_tick=int(np.flatnonzero(np.max(abs(d),axis=(1,2))>1e-10)[0]) if np.any(abs(d)>1e-10) else None,
                    samples={str(i):dict(hem_depth_delta_m=float(d[i*6,-COLS:,2].mean()),mean_depth_delta_m=float(d[i*6,:,2].mean()),
                                        rms_delta_m=float(np.sqrt(np.mean(np.sum(d[i*6]**2,axis=1))))) for i in samples})
        stats={name:window_motion(p[::6],24) for name,p in (("S2",s2[:last]),("S4",s4[:last]),("S5B",pp))}
    else:causal={};stats={}
    summary={name:get_summary(x) for name,x in row.items() if x}
    report=dict(status="authored far-drape research only",complete=complete,stop_reason=fail,tick_count=last,
                s4_material_sha256=S4_SHA,s4_data_sha256=sha(args.s4_data),s2_data_sha256=sha(args.s2_data),
                rest_same=True,heading_same_each_tick=True,physical_force_or_energy_claim=False,
                profile=dict(formation_lag_s_at_hem=.4,gust_lag_s_at_hem=.35,phase_warp_segments=.35,
                            amplitude_decrease_at_hem=.20,amplitude_modulation=.08,secondary_angle=.07,
                            gust_angle=.07,gust_depth_drift_max_m=.33,gust_rise_s=1.,gust_decay_s=.8),
                exact_arc_gate_relative=ARC_TOL,identical_control_gust_chords_shared_proof_count=shared,
                summary=summary,causal=causal,display_fd_motion=stats,images=images,outcomes=row,
                actual_state_sha256=sha(out/"states.npz"),actual_material_sha256=sha(out/"material.npz"),
                pose_generation_wall_s=pose_s,verification_wall_s=guard_s,
                render_wall_s=sum(x["wall_s"] for x in images),wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps({k:report[k] for k in ("complete","stop_reason","summary","causal","display_fd_motion","pose_generation_wall_s","verification_wall_s","render_wall_s","wall_s","maxrss_KiB")},allow_nan=False),flush=True)
def copy_record(r):return dict(r)
if __name__=="__main__":run()
