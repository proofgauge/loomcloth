"""S5D authored differential transport on existing S5C static fine folds.

Single combination only: fixed C1(t4) and exact material-ID coarse
differential C0(t)-C0(t4). Reproject each regular row by one angle scale
root to match observed C0 width and mean depth, exact rest arc. The
first sample is literally static C1. Same 48 source displays t4..5.958,
not a full trajectory, no physics, extra winds or parameter tuning.
"""
from __future__ import annotations
import argparse,json,time,resource
from pathlib import Path
import numpy as np
from loomcloth import tear
from probe_b0_loomcloth import ExactGraphGuard,metric
from probe_s5c_fine_fold import TOL,NX,NY
from probe_s7_convergence import window_motion
from render_s5b_motion_review import file_sha
STATIC_SHA="6403590c35f506e46f00aab2d2c5c4395c22ff60e4a53ba8d8122cd45f3ca628"
TIME_SHA="332bb4e7e134f952bde1cd65fe036c21ee7c20b1bdc124cb003164dbd9a039fb"
RETENTION_MIN=.5
def n(a):return np.linalg.norm(a,axis=-1)
def s1_shape(R,base,C0start,C0,reg,aux,xy,first):
    d=C0-C0start
    # Direct actual source displacement at each regular material ID.
    want=base[reg]+d[reg]
    q=want.copy();r=R[reg];record=[]
    for j in range(NY+1):
        L=n(np.diff(r[j],axis=0))
        w=float(C0[reg[j,-1],0]-C0[reg[j,0],0]);mean=float(C0[reg[j],2].mean())
        if first or j==0:
            q[j]=base[reg[j]];amp=1.
        else:
            edge=np.diff(want[j],axis=0)
            if min(edge[:,0])<=0 or np.any(n(edge)<=1e-12):raise ValueError(f"row {j}: transported desired edges not monotone")
            theta=np.arctan2(edge[:,2],edge[:,0]);ma=float(abs(theta).max())
            if ma<=0:raise ValueError(f"row {j}: unrepresentable flat branch")
            hi=(np.pi/2-1e-6)/ma;lo=0.
            if not (np.sum(L*np.cos(hi*theta))<w<np.sum(L)):raise ValueError(f"row {j}: width outside original monotone root")
            for _ in range(64):
                mid=(lo+hi)*.5
                if np.sum(L*np.cos(mid*theta))>w:lo=mid
                else:hi=mid
            amp=(lo+hi)*.5
            step=L[:,None]*np.column_stack([np.cos(amp*theta),np.sin(amp*theta)])
            xz=np.vstack([np.zeros(2),np.cumsum(step,axis=0)])
            xz[:,0]+=C0[reg[j,0],0];xz[:,1]+=mean-xz[:,1].mean()
            q[j,:,0]=xz[:,0];q[j,:,2]=xz[:,1]
        if np.max(abs(q[j,:,1]-base[reg[j],1]))>TOL:raise ValueError("static height changed")
        rel=float(np.max(abs(n(np.diff(q[j],axis=0))/L-1.)))
        wa=float(q[j,-1,0]-q[j,0,0]);md=float(q[j,:,2].mean())
        if max(rel,abs(wa-w),abs(md-mean))>TOL or np.min(np.diff(q[j,:,0]))<=0:
            raise ValueError(f"row {j}: exact row width/arc/mean gate")
        record.append(dict(row=j,scale=amp,row_arc_edge_relative_error=rel,width_error_m=abs(wa-w),
                           mean_depth_error_m=abs(md-mean),arc_m=float(np.sum(n(np.diff(q[j],axis=0)))),
                           target_width_m=w,depth_mean_m=md,
                           desired_to_projected_max_m=float(n(q[j]-want[j]).max())))
    out=base.copy();out[reg.ravel()]=q.reshape(-1,3)
    if not first:
        # Same fine topology and aux interpolation as approved static C1.
        for i in aux:
            x,y=xy[i];j=y//2
            out[i]=.5*(q[j,x]+q[j+1,x])
    if not np.array_equal(out[reg[0]],base[reg[0]]) or np.max(abs(out[:,1]-base[:,1]))>TOL:
        raise ValueError("top/height difference")
    if first and not np.array_equal(out,base):raise ValueError("static t4 not byte-identical")
    return out,record
def response(C0,C1,D,reg):
    result={}
    for j in (12,24,36,48,60):
        row={}
        ds={}
        for name,Z in (("C0",C0),("prior_C1",C1),("S5D",D)):
            a=Z[:,reg[j],2];delta=a-a[0];u=delta-delta.mean(1,keepdims=True)
            rms=np.sqrt(np.mean(u*u,axis=1));tot=float(np.sum(delta*delta));common=float(np.sum(np.broadcast_to(delta.mean(1,keepdims=True),delta.shape)**2))
            row[name]=dict(peak_centered_depth_RMS_m=float(rms.max()),peak_centered_depth_display_offset=int(np.argmax(rms)),
                           common_depth_displacement_sq_fraction=common/tot if tot else None,
                           peak_row_mean_depth_delta_m=float(abs(delta.mean(1)).max()))
            ds[name]=u
        ref=row["C0"]["peak_centered_depth_RMS_m"];new=row["S5D"]["peak_centered_depth_RMS_m"]
        dot=float(np.sum(ds["C0"]*ds["S5D"]));den=float(np.sqrt(np.sum(ds["C0"]**2)*np.sum(ds["S5D"]**2)))
        row["retention_ratio"]=new/ref if ref>0 else None
        row["space_time_centered_direction_cosine"]=dot/den if den>0 else None
        row["peak_time_offset_frames"]=row["S5D"]["peak_centered_depth_display_offset"]-row["C0"]["peak_centered_depth_display_offset"]
        result[str(j)]=row
    return result
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--static",type=Path,required=True);ap.add_argument("--time",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic();cpu0=time.process_time()
    assert file_sha(args.static/"actual.npz")==STATIC_SHA and file_sha(args.time/"actual.npz")==TIME_SHA
    with np.load(args.static/"actual.npz",allow_pickle=False) as z:
        R=z["rest"].copy();base=z["C1"].copy();C0start=z["C0"].copy();F=z["faces"].copy();E=z["edges"].copy();reg=z["regular"].copy()
        aux=z["aux"].copy();xy=z["material_xy"].copy();uv=z["uv"].copy()
    with np.load(args.time/"actual.npz",allow_pickle=False) as z:
        C0=z["C0"].copy();C1=z["C1"].copy();indices=z["source_display_indices"].copy()
    assert C0.shape==C1.shape==(48,6141,3) and np.array_equal(indices,np.arange(96,144))
    assert np.array_equal(C0[0],C0start) and np.array_equal(C1[0],base)
    assert np.array_equal(C0[:,reg[0]],np.broadcast_to(C0start[reg[0]],C0[:,reg[0]].shape))
    L=n(R[E[:,1]]-R[E[:,0]]);A=tear._areas(R,F);guard=ExactGraphGuard(F)
    PP=[];records=[];scales=[];failure=None;construct_s=guard_s=0.
    for i in range(48):
        if time.monotonic()-start>=110.:
            failure="numeric wall cap";break
        t=time.monotonic()
        try:q,rr=s1_shape(R,base,C0start,C0[i],reg,aux,xy,i==0)
        except ValueError as ex:failure=f"transport row gate source {i+96}: {ex}";break
        construct_s+=time.monotonic()-t
        t=time.monotonic();old=PP[-1] if i else q
        m=metric(old,q,F,E,L,A);g=guard.verify(old,q)
        top=bool(np.array_equal(q[reg[0]],base[reg[0]]))
        arcs=max(r["row_arc_edge_relative_error"] for r in rr);width=max(r["width_error_m"] for r in rr)
        depth=max(r["mean_depth_error_m"] for r in rr);sy=float(np.max(abs(q[:,1]-base[:,1])))
        sc=np.array([r["scale"] for r in rr]);ss=float(abs(sc-scales[-1]).max()) if i else 0.
        ok=m["material_gate"] and g["certified"] and top and max(arcs,width,depth,sy)<=TOL
        r=dict(display_index=int(indices[i]),source_tick=int(indices[i])*6,time_s=int(indices[i])/24,
               metric=m,graph=g,top_exact=top,arc_error_relative=arcs,width_error_m=width,mean_depth_error_m=depth,height_error_m=sy,
               scale_step_max=ss,scale_min=float(sc.min()),scale_max=float(sc.max()),passed=bool(ok),selected_rows=[rr[j] for j in (0,12,24,36,48,60)])
        guard_s+=time.monotonic()-t;PP.append(q);records.append(r);scales.append(sc)
        if (i+1)%12==0:print("AUDITED",i+1,"wall",time.monotonic()-start,flush=True)
        if not ok:failure=f"unchanged material/graph/row/heading gate at display {i+96}";break
    complete=len(PP)==48 and failure is None
    dd=np.asarray(PP);nr=len(dd)
    resp=response(C0[:nr],C1[:nr],dd,reg) if nr else {}
    retention=bool(complete and all(resp[str(j)]["retention_ratio"]>=RETENTION_MIN for j in (48,60)))
    gate=bool(complete and retention)
    if complete and not retention:failure="predeclared 80% and hem local retention ratio below .5"
    mo={name:window_motion(z[:nr],24) for name,z in (("C0",C0),("prior_C1",C1),("S5D",dd))}
    summary=dict(complete_geometry=complete,retention_pass=retention,allow_single_video=gate,stop_reason=failure,
                 actual_displays=nr,source_t0=4.,source_last_time_s=(96+nr-1)/24,exact_static_bytes=bool(nr and np.array_equal(dd[0],base)),
                 same_coarse_source=TIME_SHA,all_geometry_gates=all(r["passed"] for r in records),
                 max_arc_relative=max((r["arc_error_relative"] for r in records),default=None),
                 max_width_error_m=max((r["width_error_m"] for r in records),default=None),
                 max_mean_depth_error_m=max((r["mean_depth_error_m"] for r in records),default=None),
                 max_scale_step=max((r["scale_step_max"] for r in records),default=None),
                 edge_min=min((r["metric"]["material_chord_edge_min_bound"] for r in records),default=None),
                 edge_max=max((r["metric"]["material_chord_edge_max_bound"] for r in records),default=None),
                 face_min=min((r["metric"]["material_chord_face_min_bound"] for r in records),default=None),
                 face_max=max((r["metric"]["material_chord_face_max_bound"] for r in records),default=None),
                 area_min=min((r["metric"]["total_area_ratio"] for r in records),default=None),
                 area_max=max((r["metric"]["total_area_ratio"] for r in records),default=None),
                 motion=mo,local_response=resp,construction_wall_s=construct_s,guard_wall_s=guard_s,
                 wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez(out/"actual.npz",positions=dd,source_display_indices=indices[:nr],scale=np.asarray(scales),faces=F,uv=uv)
    report=dict(status="authored local motion retention comparator only; no physics claim",summary=summary,records=records,
                required_local_RMS_retention=RETENTION_MIN,reference_material_sha256=STATIC_SHA,
                raw_actual_sha256=file_sha(out/"actual.npz"))
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps(summary,allow_nan=False),flush=True)
if __name__=="__main__":run()
