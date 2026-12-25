"""S7 finite-iteration / timestep convergence ablations, single coupon.

The prior metric-weighted hinge, exact moment anchor, rest, same initial
positions and fixed pins. A: 144Hz/32 sweeps. B: 288Hz/8 sweeps. Both
prescribed 1s, bounded CPU/wall and no extra damping/forces or tuning.
No full curtain. All finite energy diagnostics are ours.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from loomcloth import tear
from loomcloth.physics import ClothParams,compliance
from probe_b0_loomcloth import ExactGraphGuard,metric
from probe_s7_bending import (AngleCloth,theta_grad,hinge_topology,colour,old_energy,old_force,h_energy,h_force,
    constraint_lists,residual,crease_ids,norm,digest,ENERGY_UPPER,COLS,ROWS)
MIN_FINAL_ENERGY_RATIO=.8
CONFIG={"A":(144,32),"B":(288,8)}
BASELINE_MATERIAL_SHA256="7aac3365a8c378f4e6cfe689b407835518aaeb701dd25f3d99850d8f3aeea33b"
BASELINE_STATES_SHA256="18a0925f70a14cdd40707881171015116f68d907ebc9d9e6b9617b728efb0265"

def sha_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup(c,H,K,h):
    return [(ii,H[ii],c.inv_mass[H[ii]],1/(K[ii]*h*h)) for ii in colour(H)]
def advance(c,h,head,H,K,batches):
    # Same prior arithmetic and sweep order. Cache the constant arrays
    # only; no extra numerical iterations. Save actual cumulative lambdas.
    c.prev=c.pos.copy();x=c.pos+c.vel*h;x[c.pinned]=head[c.pinned]
    lam={key:[np.zeros(len(pair)) for pair,_ in c.constraints[key]] for key in ("struct","shear")}
    bending_lam=np.zeros(len(H))
    for _ in range(c.params.iterations):
        for name in ("struct","shear"):
            c._solve(name,x,compliance(getattr(c.params,"structural" if name=="struct" else "shear"))/(h*h),lam[name])
        for ii,hi,w,alpha in batches:
            theta,g=theta_grad(x[hi]);den=np.sum(w*np.sum(g*g,axis=2),axis=1)+alpha
            if np.any(den<=0) or not np.isfinite(den).all():raise ValueError("invalid hinge denominator")
            dl=(-theta-alpha*bending_lam[ii])/den;bending_lam[ii]+=dl;x[hi]+=w[:,:,None]*dl[:,None,None]*g
        c._collide(x)
    c.pos=x;c.vel=(x-c.prev)/h;c.time+=h
    return np.concatenate(lam["struct"]),np.concatenate(lam["shear"]),bending_lam
def energy(q,v,mass,H,K,Ps,Ls,sa):
    bend=h_energy(q,H,K);shear=old_energy(q,Ps,Ls,sa);kin=.5*float(np.sum(mass[:,None]*v*v))
    return dict(K=kin,bend=bend,shear=shear,U=bend+shear,E=kin+bend+shear)
def scalar(a):
    return dict(max_abs=float(np.max(abs(a))),rms=float(np.sqrt(np.mean(a*a))))
def hard_force_proxy(q,P,l,lam,h):
    # Endpoint gradient × actual accumulated solver lambda/h²; not
    # exact force integrated over the earlier intermediate projections.
    d=q[P[:,0]]-q[P[:,1]];n=norm(d)
    if np.any(n<=1e-12):raise ValueError("hard constraint degeneracy")
    f=(lam/(h*h*n))[:,None]*d
    r=np.zeros_like(q);np.add.at(r,P[:,0],f);np.add.at(r,P[:,1],-f)
    return r
def window_motion(p,hz):
    if len(p)<2:return dict(samples=len(p))
    dt=1/hz;d=np.diff(p,axis=0)
    v=d/dt;ac=np.diff(v,axis=0)/dt;j=np.diff(ac,axis=0)/dt
    vals=[("step_m",norm(d)),("speed_m_s",norm(v)),("accel_m_s2",norm(ac)),("jerk_m_s3",norm(j))]
    return dict(samples=len(p),**{k:dict(max=float(a.max()),p95=float(np.quantile(a,.95))) for k,a in vals if len(a)})
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--baseline",type=Path,required=True);ap.add_argument("--case",choices=tuple(CONFIG),required=True)
    ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    t0=time.monotonic();cpu0=time.process_time();out=args.output;out.mkdir(parents=True,exist_ok=False)
    base=args.baseline
    assert sha_file(base/"material.npz")==BASELINE_MATERIAL_SHA256
    assert sha_file(base/"dihedral_metric.npz")==BASELINE_STATES_SHA256
    be=json.loads((base/"evidence.json").read_text())
    assert be["results"]["dihedral_metric"]["status"]=="PASS coupon numerical only"
    with np.load(base/"material.npz",allow_pickle=False) as z:
        rest=z["rest"].copy();F=z["faces"].copy();E=z["edges"].copy();mass=z["mass"].copy();H=z["hinges"].copy()
        mw=z["metric_weights"].copy();q=z["initial"].copy();pin_ids=z["pin_ids"].copy()
    with np.load(base/"dihedral_metric.npz",allow_pickle=False) as z:
        bp=z["positions"].copy();bv=z["velocities"].copy()
    assert bp.shape==(145,21,3) and bv.shape==bp.shape and np.array_equal(bp[0],q)
    p=dict(be["params"]);p["wind"]=tuple(p["wind"]);prm=ClothParams(**p)
    K=mw*be["calibration"]["metric_scalar_k_N_m_rad"]
    pins=np.zeros(len(rest),bool);pins[pin_ids]=True
    # One exact readback preflight against already saved baseline tick1;
    # not a new baseline trajectory or fit. Constant-array caching must
    # preserve the existing update bitwise.
    a=AngleCloth(rest,COLS,ROWS,prm,pinned=pins);a.pos=q.copy();a.prev=q.copy()
    HH,ww=hinge_topology(F,rest)
    assert np.array_equal(H,HH) and np.array_equal(mw,ww) and np.array_equal(a.area*prm.mass,mass)
    h0=1/144
    advance(a,h0,rest,H,K,setup(a,H,K,h0))
    assert np.array_equal(a.pos,bp[1]) and np.array_equal(a.vel,bv[1])
    hz,iters=CONFIG[args.case];h=1/hz
    p["iterations"]=iters;prm=ClothParams(**p)
    c=AngleCloth(rest,COLS,ROWS,prm,pinned=pins);c.pos=q.copy();c.prev=q.copy()
    assert np.array_equal(c.rest,rest) and np.array_equal(c.tris,F) and np.array_equal(c.area*prm.mass,mass)
    Pt,Lt=constraint_lists(c,"struct");Ps,Ls=constraint_lists(c,"shear");sa=compliance(prm.shear)
    L=norm(rest[E[:,1]]-rest[E[:,0]]);A=tear._areas(rest,F);g=ExactGraphGuard(F)
    batches=setup(c,H,K,h)
    P=[q.copy()];V=[c.vel.copy()];records=[];failure=None
    LT=[np.zeros(len(Pt))];LS=[np.zeros(len(Ps))];LB=[np.zeros(len(H))]
    E0=energy(q,c.vel,mass,H,K,Ps,Ls,sa);old_e=E0
    physical_free=~pins
    accum=np.zeros(5)
    for k in range(hz+1):
        old=P[-2] if k else q;oldv=V[-2] if k else c.vel
        r=metric(old,c.pos,F,E,L,A);graph=g.verify(old,c.pos)
        now=energy(c.pos,c.vel,mass,H,K,Ps,Ls,sa);ratio=now["E"]/E0["E"]
        pe=float(norm(c.pos[pins]-rest[pins]).max())
        th=theta_grad(c.pos[H])[0];st=residual(c.pos,Pt,Lt);sh=residual(c.pos,Ps,Ls)
        lt,ls,lb=LT[-1],LS[-1],LB[-1]
        if k:
            fs=old_force(c.pos,Ps,Ls,sa)+h_force(c.pos,H,K)
            dx=c.pos-old;dv=c.vel-oldv;f=physical_free
            hard=hard_force_proxy(c.pos,Pt,Lt,lt,h)
            rforce=mass[:,None]*dv/h-fs
            # Discrete energy identity; nonzero residual includes hard
            # reactions, path-dependent gradients, and iteration error.
            dU=now["U"]-old_e["U"];dE=now["E"]-old_e["E"]
            pot=float(dU+np.sum(fs[f]*dx[f]));velterm=-.5*float(np.sum(mass[:,None]*dv*dv))
            reswork=float(np.sum(rforce[f]*dx[f]));hard_proxy=float(np.sum(hard[f]*dx[f]))
            other=reswork-hard_proxy;err=dE-pot-velterm-reswork
            if abs(err)>1e-8:raise RuntimeError("discrete energy identity mismatch")
            accum+=np.asarray([pot,velterm,reswork,hard_proxy,other])
        else:
            dE=pot=velterm=reswork=hard_proxy=other=err=0.
        r.update(tick=k,time_s=k/hz,graph=graph,pin_error_m=pe,energy_J=now,energy_ratio=ratio,
                 max_step_m=float(norm(c.pos-old).max()),max_speed_m_s=float(norm(c.vel).max()),
                 crease_mean_abs_angle_deg=float(np.mean(abs(th[crease_ids(H)]))*180/math.pi),
                 hard_rest_residual_m=scalar(st),shear_rest_residual_m=scalar(sh),
                 shear_xpbd_stationarity_m=scalar(sh+sa/(h*h)*ls),hinge_xpbd_stationarity_rad=scalar(th+lb/(K*h*h)),
                 lambda_struct=scalar(lt),lambda_shear=scalar(ls),lambda_bend=scalar(lb),
                 step_energy_budget_J=dict(delta_E=dE,potential_defect=pot,velocity_defect=velterm,residual_work=reswork,
                                           hard_final_direction_work_proxy=hard_proxy,residual_minus_hard_proxy=other,identity_error=err))
        records.append(r);old_e=now
        if not np.isfinite(c.pos).all() or not np.isfinite(c.vel).all():failure="nonfinite state"
        elif not r["material_gate"]:failure="material gate"
        elif not graph["certified"]:failure="exact graph uncertainty"
        elif pe>.0001:failure="pin gate"
        elif ratio>ENERGY_UPPER:failure="upper energy diagnostic 1.05"
        if failure or k==hz:break
        # Safe partial output before the external 30 s cap. Check only
        # between completed ticks to keep an exact executed clock prefix.
        if time.monotonic()-t0>=25.0:
            failure="25 s internal wall stop for 30 s external cap";break
        try:
            t,s,b=advance(c,h,rest,H,K,batches)
        except ValueError as ex:
            failure=f"solver fail-closed: {ex}";break
        LT.append(t);LS.append(s);LB.append(b);P.append(c.pos.copy());V.append(c.vel.copy())
        if (k+1)%48==0:print("PROGRESS",args.case,k+1,"wall",time.monotonic()-t0,flush=True)
    pp=np.asarray(P);vv=np.asarray(V);assert len(pp)==len(records)
    end_tick=records[-1]["tick"];complete=end_tick==hz and failure is None
    endpoint_ratio=records[-1]["energy_ratio"]
    numerical_upper=all(r["energy_ratio"]<=ENERGY_UPPER for r in records)
    lower_pass=complete and endpoint_ratio>=MIN_FINAL_ENERGY_RATIO
    # Exact common physical sample times (144 Hz), and separately 24fps
    # displayed finite differences; never compare distinct horizons.
    mult=hz//144;common=pp[::mult];count=len(common);bprefix=bp[:count]
    cr=records[:len(records):mult]
    brr=be["results"]["dihedral_metric"]["records"][:count]
    common_energy=np.array([r["energy_ratio"] for r in cr]);base_energy=np.array([r["energy_ratio_to_initial"] for r in brr])
    common_end=cr[-1]["time_s"]
    common_disp=norm(common-bprefix)
    displayed=pp[::hz//24];bp_display=bp[:(len(displayed)-1)*6+1:6]
    assert len(displayed)==len(bp_display)
    summary=dict(case=args.case,clock_hz=hz,iterations=iters,same_material_actual_first_step_byteexact=True,
        completed_requested_1s=complete,stop_reason=failure,numeric_upper_energy_diagnostic_pass=numerical_upper,
        endpoint_lower_energy_diagnostic_pass=bool(lower_pass),endpoint_energy_test_ratio=MIN_FINAL_ENERGY_RATIO,
        last_tick=end_tick,last_time_s=end_tick/hz,endpoint_energy_ratio=endpoint_ratio,
        max_energy_ratio=max(r["energy_ratio"] for r in records),min_energy_ratio=min(r["energy_ratio"] for r in records),
        max_edge_bound=max(r["material_chord_edge_max_bound"] for r in records),min_edge_bound=min(r["material_chord_edge_min_bound"] for r in records),
        max_face_bound=max(r["material_chord_face_max_bound"] for r in records),min_face_bound=min(r["material_chord_face_min_bound"] for r in records),
        max_total_area=max(r["total_area_ratio"] for r in records),min_total_area=min(r["total_area_ratio"] for r in records),
        material_hold_ticks=[r["tick"] for r in records if not r["material_gate"]],graph_hold_ticks=[r["tick"] for r in records if not r["graph"]["certified"]],
        max_pin_m=max(r["pin_error_m"] for r in records),max_hard_rest_residual_m=max(r["hard_rest_residual_m"]["max_abs"] for r in records),
        max_shear_rest_residual_m=max(r["shear_rest_residual_m"]["max_abs"] for r in records),
        max_shear_xpbd_stationarity_m=max(r["shear_xpbd_stationarity_m"]["max_abs"] for r in records[1:]) if end_tick else None,
        max_hinge_xpbd_stationarity_rad=max(r["hinge_xpbd_stationarity_rad"]["max_abs"] for r in records[1:]) if end_tick else None,
        cumulative_budget_J=dict(potential_defect=float(accum[0]),velocity_defect=float(accum[1]),residual_work=float(accum[2]),
                                 hard_final_direction_work_proxy=float(accum[3]),residual_minus_hard_proxy=float(accum[4]),
                                 total_delta_E=records[-1]["energy_J"]["E"]-E0["E"]),
        max_budget_identity_error_J=max(abs(r["step_energy_budget_J"]["identity_error"]) for r in records),
        common_sample_count=count,common_duration_s=common_end,common_baseline_energy_ratio=float(base_energy[-1]),
        common_candidate_energy_ratio=float(common_energy[-1]),common_shape_delta_max_m=float(common_disp.max()),
        common_shape_delta_rms_m=float(np.sqrt(np.mean(common_disp**2))),
        target_actual_motion=window_motion(pp,hz),common_baseline_144Hz_motion=window_motion(bprefix,144),
        common_candidate_144Hz_motion=window_motion(common,144),
        candidate_display_motion=window_motion(displayed,24),baseline_display_motion=window_motion(bp_display,24),
        actual_sim_and_audit_wall_s=time.monotonic()-t0,cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez(out/"actual.npz",positions=pp,velocities=vv,lambda_struct=np.asarray(LT),lambda_shear=np.asarray(LS),lambda_hinge=np.asarray(LB),
             struct_pairs=Pt,shear_pairs=Ps,struct_rest=Lt,shear_rest=Ls,hinges=H,K=K)
    report=dict(status="numerical diagnostic only; real cloth HOLD",summary=summary,records=records,
                baseline_material_sha256=BASELINE_MATERIAL_SHA256,baseline_states_sha256=BASELINE_STATES_SHA256,
                calibration=be["calibration"],rest_sha256=digest(rest),mass_sha256=digest(mass),params=vars(prm),
                stated_1s_lower_energy_ratio=MIN_FINAL_ENERGY_RATIO,stated_upper_energy_ratio=ENERGY_UPPER,
                actual_npz_sha256=sha_file(out/"actual.npz"))
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps(summary,allow_nan=False),flush=True)
if __name__=="__main__":run()
