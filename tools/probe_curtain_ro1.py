"""RO1: one frozen, numerical-only gravity-tension row-mode experiment.

This is an authored fine-mesh transport using a physically motivated
one-dimensional linearized common-depth dynamics, NOT a cloth solver,
calibrated airflow, full nonlinear mechanics, or contact certification.
No render, no fit, no tuning, no changes to existing candidates.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from loomcloth import tear
from probe_b0_loomcloth import ExactGraphGuard,metric,pulse

SHA={
 "s5d-transport/actual-s5d/actual.npz":"d45ff51124921e6163e35237b0471a205d5e61355238dbdfcdb7f060af0d5fc6",
 "s5c-fine-fold/actual-s5c/actual.npz":"6403590c35f506e46f00aab2d2c5c4395c22ff60e4a53ba8d8122cd45f3ca628",
 "s4-heading/actual-s4/material.npz":"13d53cc295379dbc17f7cd9bd3417af493b94c1804550fab6ac0ce3fc642c15c",
 "s4-heading/actual-s4/control-actual.npz":"38df8937cec46af19e5f60ba4f5025eb4326971f323a4d810c98cd176b579e41",
 "s4-heading/actual-s4/pulse-actual.npz":"1d35594f6516c3a8056e40b24e24960d4d8f2a6543274994b836c6a4619bf20f",
 "b0-s2/actual-s2/material.npz":"8142bdbaaeea505fccfaeef79bd4898c4b305c355aeb3c17ab9b0015e2886903",
 "b0-s2/actual-s2/control-actual.npz":"2fc801ddef442b29efe70332a050966ba2e0d3be3b7e46072c367fa6ffbbe174",
 "b0-s2/actual-s2/pulse-actual.npz":"8239b7093f759899cdb54d541fba0ebafb30f30f09420446e75ff3def7cd0c71",
}
ROW_COUNT=31; G=9.81; HZ=144; SEC=2; DAMPING=1.3; CD=1.1; CT=.04
RANK=3; DR=.6; TOL=1e-12; LIMIT=30.; CONV=.05; SLOPE=.2
STATIONS=np.array([6,15,24,30]); INDICES=np.arange(96,144); TIME=np.arange(289)/HZ+4.
DISPLAY_TICKS=np.arange(0,288,6)
def norm(x):return np.linalg.norm(x,axis=-1)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def check(s,x): 
    if not s:raise ValueError(x)
def point_stats(v):
    return dict(max=float(np.max(v)),p95=float(np.quantile(v,.95)))
def window(p,hz):
    v=np.diff(p,axis=0)*hz
    a=np.diff(v,axis=0)*hz; j=np.diff(a,axis=0)*hz
    return dict(step_m=point_stats(norm(np.diff(p,axis=0))),speed_m_s=point_stats(norm(v)),
                accel_m_s2=point_stats(norm(a)),jerk_m_s3=point_stats(norm(j)))
def mass_rms(x,m):
    return float(np.sqrt(np.mean(np.sum(x*x*m,axis=-1)/m.sum())))
def measure_compare(z,ref,m):
    rmse=mass_rms(z-ref,m)
    scale=mass_rms(ref,m)
    return dict(weighted_rmse_m=rmse,reference_weighted_rms_m=scale,
                relative_weighted_rmse=rmse/scale,per_row_peak_time_error_s=(np.abs(np.argmax(abs(z),axis=0)-np.argmax(abs(ref),axis=0))/HZ).tolist(),
                max_peak_time_error_s=float(np.max(np.abs(np.argmax(abs(z),axis=0)-np.argmax(abs(ref),axis=0)))/HZ),
                maximum_abs_difference_m=float(np.max(abs(z-ref))))
def measure_baseline(candidate,s4,s2,s5d):
    # All inputs are depth displacements at the same displays and stations;
    # S4/S2 are paired pulse-control, S5D has no separate no-gust simulation
    # and is only the authored displacement relative to its own t=4 static.
    out={}
    for name,a in (("S5D",s5d),("RO1",candidate),("S2",s2),("S4",s4)):
        out[name]=dict(values_m=a.tolist(),rmse_vs_S4_m=float(np.sqrt(np.mean((a-s4)**2))),
                    per_station_rmse_vs_S4_m=np.sqrt(np.mean((a-s4)**2,axis=0)).tolist(),
                    per_station_peak_abs_m=np.max(abs(a),axis=0).tolist(),
                    per_station_last_m=a[-1].tolist(),
                    per_station_late_rmse_vs_S4_m=np.sqrt(np.mean((a[24:]-s4[24:])**2,axis=0)).tolist(),
                    late_rmse_vs_S4_m=float(np.sqrt(np.mean((a[24:]-s4[24:])**2))),
                    hem_t5_m=float(a[24,-1]),hem_last_m=float(a[-1,-1]))
    # One aggregate and each station report, late actual response and bounded
    # comparative amplitude. S2 is an alternative faster/slower boundary
    # solver response, not experimental ground truth.
    old=out["S5D"];new=out["RO1"]
    good_rmse=bool(new["rmse_vs_S4_m"]<old["rmse_vs_S4_m"])
    good_late=bool(new["late_rmse_vs_S4_m"]<old["late_rmse_vs_S4_m"])
    amp=np.maximum(np.max(abs(s2),axis=0),np.max(abs(s4),axis=0))
    late=np.maximum(abs(s2[-1]),abs(s4[-1]))
    bounded_peak=np.max(abs(candidate),axis=0)<=amp+TOL
    bounded_final=abs(candidate[-1])<=late+TOL
    out["gates"]=dict(improved_aggregate_rmse=good_rmse,improved_aggregate_late_rmse=good_late,
                     within_peak_S2_S4_envelope=bounded_peak.tolist(),within_final_S2_S4_envelope=bounded_final.tolist(),
                     passed=bool(good_rmse and good_late and bounded_peak.all() and bounded_final.all()))
    return out
def model(static,mat):
    mass=mat["mass"].reshape(31,21).sum(axis=1)
    check(np.isclose(mass.sum(),486.,rtol=0,atol=1e-8),"B0 mass")
    check(np.all(mass>0),"positive mass")
    # Unit row-depth incidence with top removed; one segment per row interval.
    D=np.eye(31,k=0)[1:,:]-np.eye(31,k=0)[:-1,:];B=D[:,1:]
    T=G*np.cumsum(mass[::-1])[::-1][1:]
    K=B.T @ ((T/DR)[:,None]*B)
    mf=mass[1:]; invsqrt=1./np.sqrt(mf)
    lam,Q=np.linalg.eigh(invsqrt[:,None]*K*invsqrt[None,:])
    check((lam>0).all(),"gravity stiffness SPD")
    Phi=invsqrt[:,None]*Q
    # Same fixed rest areas and static C1 face normals; integrate face
    # coefficient at material centroid, hat-lump to adjacent .6m rows.
    F=static["faces"];R=static["rest"];p=static["C1"]
    tri=p[F];cr=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);mag=norm(cr)
    check(np.all(mag>0),"nondegenerate static faces")
    nz=cr[:,2]/mag
    A=tear._areas(R,F);c=A*(CD*abs(nz)**3+CT*(1-nz*nz))
    s=static["material_xy"][F,1].mean(axis=1)/4.
    j=np.floor(s).astype(int);f=s-j
    check((j>=0).all() and (j<30).all(),"centroid row bin")
    cw=np.bincount(j,weights=c*(1-f),minlength=31)+np.bincount(j+1,weights=c*f,minlength=31)
    check(np.isclose(A.sum(),194.4,rtol=0,atol=1e-8) and np.isclose(cw.sum(),c.sum(),rtol=0,atol=1e-12),"area conservation")
    check(np.max(abs(Phi.T@(mf[:,None]*Phi)-np.eye(30)))<TOL,"mass orthonormal")
    return mass,T,K,lam,Phi,cw
def integrate(mass,lam,Phi,cw,r,hz):
    start=time.monotonic()
    phi=Phi[:,:r];omega2=lam[:r];m=mass[1:];drag=cw[1:]
    force=phi.T@m
    h=1/hz
    def f(q,v,a):
        vr=phi@v
        return v,force*a-omega2*q-DAMPING*v-phi.T@(drag*abs(vr)*vr)
    q=np.zeros(r);v=np.zeros(r);Z=[np.zeros(31)];V=[np.zeros(31)];modal=[q.copy()];modal_v=[v.copy()]
    for k in range(2*hz):
        # Equivalent B0 piecewise constant acceleration at physical start
        # samples; h/2 evaluates the same analytic prescribed curve on its
        # own finer start grid, not an extra physical gust.
        t=4+k/hz
        a=1.2*math.sin(math.pi*(t-4.))**2 if t<=5. else 0.
        a1,b1=f(q,v,a);a2,b2=f(q+.5*h*a1,v+.5*h*b1,a)
        a3,b3=f(q+.5*h*a2,v+.5*h*b2,a);a4,b4=f(q+h*a3,v+h*b3,a)
        q=q+h/6*(a1+2*a2+2*a3+a4);v=v+h/6*(b1+2*b2+2*b3+b4)
        Z.append(np.r_[0.,phi@q]);V.append(np.r_[0.,phi@v]);modal.append(q.copy());modal_v.append(v.copy())
    Z=np.array(Z);V=np.array(V)
    check(np.isfinite(Z).all() and np.isfinite(V).all(),"finite reduced state")
    return Z,V,np.array(modal),np.array(modal_v),time.monotonic()-start
def run(root,out):
    start=time.monotonic();cpu0=time.process_time()
    for k,v in SHA.items():check(sha(root/k)==v,"source digest mismatch: "+k)
    s=load(root/"s5c-fine-fold/actual-s5c/actual.npz");d=load(root/"s5d-transport/actual-s5d/actual.npz")
    mat=load(root/"b0-s2/actual-s2/material.npz");s4mat=load(root/"s4-heading/actual-s4/material.npz")
    check(np.array_equal(mat["mass"],s4mat["mass"]) and np.array_equal(mat["rest"],s4mat["rest"]),"B0/S4 mass identity")
    R=s["rest"];F=s["faces"];E=s["edges"];reg=s["regular"];aux=s["aux"];xy=s["material_xy"];uv=s["uv"];base=s["C1"];old=d["positions"]
    check(old.shape==(48,6141,3) and reg.shape==(61,81) and F.shape==(12000,3),"actual topology")
    check(np.array_equal(old[0],base) and np.array_equal(d["faces"],F) and np.array_equal(d["uv"],uv),"S5D source identity")
    check(np.array_equal(d["source_display_indices"],INDICES),"display clock")
    check(np.array_equal(old[:,reg[0]],np.broadcast_to(base[reg[0]],old[:,reg[0]].shape)),"top identity source")
    check(np.array_equal(mat["rest"].reshape(31,21,3)[:,0,1],-np.linspace(0,18,31)),"B0 row rest coordinate")
    masses,T,K,lam,Phi,cw=model(s,mat)
    z,v,q,w,smallt=integrate(masses,lam,Phi,cw,3,144)
    oracle,ov,oq,ow,bigt=integrate(masses,lam,Phi,cw,30,144)
    zr,vr,qr,wr,reft=integrate(masses,lam,Phi,cw,3,288)
    mz=measure_compare(z,oracle,masses);mh=measure_compare(z,zr[::2],masses)
    conv=lambda x:x["relative_weighted_rmse"]<=CONV and x["max_peak_time_error_s"]<=1/24+TOL
    numerical=bool(conv(mz) and conv(mh))
    slope_model=float(np.max(abs(np.diff(z,axis=1)))/DR)
    check(time.monotonic()-start<LIMIT,"numerical cap before geometry")
    # Actual original B0/S4 paired reference only. No false equivalence to
    # absolute static shape, unmeasured real air, or X/Y dynamics.
    ref={}
    for name,key in (("S4","s4-heading/actual-s4"),("S2","b0-s2/actual-s2")):
        p=load(root/key/"pulse-actual.npz")["positions"];c=load(root/key/"control-actual.npz")["positions"]
        check(p.shape==c.shape==(865,651,3),"actual B0/S4 clock")
        check(np.array_equal(p[:577],c[:577]),"pulse prefix")
        ref[name]=(p[INDICES*6]-c[INDICES*6]).reshape(48,31,21,3)[:,:, :,2].mean(axis=2)[:,STATIONS]
    sm=old[:,reg].mean(axis=2);center0=base[reg].mean(axis=1)
    # Fine geometry reconstructs ONLY center-depth output, retaining S5D
    # horizontal coordinates and centered local folds. Preserve static
    # center segment lengths with one geometric (not a dynamics) Y lift.
    L0=norm(np.diff(center0,axis=0));row_u=np.arange(61)*.5
    L=norm(R[E[:,1]]-R[E[:,0]]);A=tear._areas(R,F);guard=ExactGraphGuard(F)
    pos=[];records=[];reason=None;geometry_t=time.monotonic()
    for i,j in enumerate(DISPLAY_TICKS):
        if time.monotonic()-start>=LIMIT:reason="numeric wall cap";break
        disp=np.interp(row_u,np.arange(31),z[j])
        p=old[i].copy();r=p[reg].copy()
        r[:,:,2]+= (center0[:,2]+disp-sm[i,:,2])[:,None]
        center=r.mean(axis=1);diff=np.diff(center[:,[0,2]],axis=0)
        sq=L0*L0-(diff*diff).sum(axis=1)
        if not np.all(sq>0):
            reason=f"non-real centerline projection at {INDICES[i]}";break
        y=np.r_[center0[0,1],center0[0,1]-np.cumsum(np.sqrt(sq))]
        r[:,:,1]+= (y-center[:,1])[:,None]
        p[reg.ravel()]=r.reshape(-1,3)
        p[aux]=.5*(r[xy[aux,1]//2,xy[aux,0]]+r[xy[aux,1]//2+1,xy[aux,0]])
        if i==0:p=base.copy() # exact source zero-motion identity
        center=p[reg].mean(axis=1)
        oldcenter=sm[i]
        err_center=float(np.max(abs((p[reg][:,:,2]-center[:,None,2])-(old[i,reg][:,:,2]-oldcenter[:,None,2]))))
        yerr=float(np.max(abs(norm(np.diff(center,axis=0))-L0)))
        meanerr=float(np.max(abs(center[:,2]-center0[:,2]-disp)))
        slope=float(np.max(abs(np.diff(center[:,2]))/L0))
        rowarc=float(np.max(abs(norm(np.diff(p[reg],axis=1))/norm(np.diff(R[reg],axis=1))-1)))
        width=float(np.max(abs(np.ptp(p[reg][:,:,0],axis=1)-np.ptp(old[i,reg][:,:,0],axis=1))))
        exactx=bool(np.array_equal(p[:,0],old[i,:,0]));top=bool(np.array_equal(p[reg[0]],base[reg[0]]))
        finite=bool(np.isfinite(p).all())
        check(finite,"nonfinite output")
        prev=pos[-1] if i else p
        m=metric(prev,p,F,E,L,A);g=guard.verify(prev,p)
        passed=bool(m["material_gate"] and g["certified"] and exactx and top and max(yerr,err_center,meanerr,rowarc,width)<=TOL and slope<=SLOPE)
        records.append(dict(index=int(INDICES[i]),tick=int(INDICES[i]*6),time_s=float(INDICES[i]/24),metric=m,graph=g,passed=passed,
                            centerline_length_error_m=yerr,centered_depth_error_m=err_center,row_mean_error_m=meanerr,horizontal_arc_rel=rowarc,
                            row_width_error_m=width,centerline_depth_slope=slope,all_x_bytes_exact=exactx,top_bytes_exact=top))
        pos.append(p)
    geometry_t=time.monotonic()-geometry_t
    arr=np.array(pos);complete=bool(len(pos)==48 and reason is None)
    new=arr[:,reg].mean(axis=2)-center0
    oldchange=sm-center0
    comp=measure_baseline(new[:,STATIONS*2,2],ref["S4"],ref["S2"],oldchange[:,STATIONS*2,2]) if complete else None
    retention={}
    for k in (12,24,36,48,60):
        a=old[:,reg[k],2];b=arr[:,reg[k],2]
        aa=a-a[0];bb=b-b[0]
        aa-=aa.mean(1,keepdims=True);bb-=bb.mean(1,keepdims=True)
        retention[str(k)]=dict(centered_source_peak_RMS_m=float(np.max(np.sqrt(np.mean(aa*aa,axis=1)))),
            centered_candidate_peak_RMS_m=float(np.max(np.sqrt(np.mean(bb*bb,axis=1)))),
            max_delta_m=float(np.max(abs(bb-aa[:len(bb)]))),
            ratio=float(np.max(np.sqrt(np.mean(bb*bb,axis=1)))/np.max(np.sqrt(np.mean(aa*aa,axis=1)))))
    retained=bool(complete and all(r["max_delta_m"]<=TOL and r["ratio"]>=.5 for r in retention.values()))
    allgeom=bool(complete and all(r["passed"] for r in records) and retained)
    numpass=bool(numerical and slope_model<=SLOPE and allgeom and comp["gates"]["passed"])
    # Continued comparison held even if numerical-only gates pass:
    # thickness and art were not certified; row modes are not true cloth.
    out.mkdir(parents=True,exist_ok=False)
    np.savez(out/"actual.npz",positions=arr,source_display_indices=INDICES[:len(arr)],faces=F,uv=uv,rest=R,regular=reg,aux=aux,
             material_xy=xy,row_mass=masses,tension_N=T,K=K,drag_coeff=cw,mode_eigenvalues=lam,modes=Phi,
             row_depth_3=z,row_velocity_3=v,row_depth_30=oracle,row_velocity_30=ov,row_depth_3_h2=zr,row_velocity_3_h2=vr,
             modal_q_3=q,modal_v_3=w,modal_q_30=oq,modal_v_30=ow,modal_q_3_h2=qr,modal_v_3_h2=wr,times=TIME,
             pulse_S4=ref["S4"],pulse_S2=ref["S2"])
    report=dict(status="NUMERICAL ONLY; THICKNESS/PHYSICS/ART HOLD",numeric_pass=numpass,numerical_gate=numerical,geometry_gate=allgeom,
                no_render=True,no_reparameterization_or_retune=True,thickness_contact="HOLD (projected mid-surface linear-chord only)",
                source_hashes=SHA,source_script_sha256=sha(Path(__file__)),actual_npz_sha256=sha(out/"actual.npz"),
                prescribed_clock=dict(hz=144,initial_tick=576,final_tick=864,display_count=len(arr),source_indices=INDICES[:len(arr)].tolist()),
                fixed_parameters=dict(g=G,DR=DR,r=3,damping=DAMPING,drag=CD,tangent_drag=CT,small_slope=SLOPE,relative_RMS=CONV,
                                     peak_time_tolerance_s=1/24.,force="B0 prescribed body acceleration, start-sampled; still-air fixed-normal drag proxy only"),
                mass_kg=masses.tolist(),tension_N=T.tolist(),drag_coeff=cw.tolist(),frequencies_Hz=(np.sqrt(lam)/(2*np.pi)).tolist(),
                rank3_vs_full30=mz,h_vs_half_h=mh,coarse_model_slope_max=slope_model,geometry_records=records,
                geometry_failure=reason,all_48_geometry=complete,exact_static_bytes=bool(len(arr) and np.array_equal(arr[0],base)),
                material_bounds=dict(edge_min=min(r["metric"]["material_chord_edge_min_bound"] for r in records),
                                     edge_max=max(r["metric"]["material_chord_edge_max_bound"] for r in records),
                                     face_min=min(r["metric"]["material_chord_face_min_bound"] for r in records),
                                     face_max=max(r["metric"]["material_chord_face_max_bound"] for r in records),
                                     total_min=min(r["metric"]["total_area_ratio"] for r in records),
                                     total_max=max(r["metric"]["total_area_ratio"] for r in records)),
                local_centered_retention=retention,actual_comparison=comp,motion={"S5D":window(old,24),"RO1":window(arr,24)},
                timings_s=dict(rank3=smallt,full30=bigt,rank3_half_h=reft,geometry=geometry_t,
                               total_wall=time.monotonic()-start,process_cpu=time.process_time()-cpu0),maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("status","numeric_pass","numerical_gate","geometry_gate","rank3_vs_full30","h_vs_half_h","coarse_model_slope_max","material_bounds","motion","timings_s","actual_npz_sha256")},allow_nan=False))
    print("COMPARISON",json.dumps({k:{a:b for a,b in v.items() if a!="values_m"} for k,v in comp.items()},allow_nan=False) if comp else "incomplete")
    print("SOURCE",report["source_script_sha256"])
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--corrected",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();run(a.corrected,a.output)

