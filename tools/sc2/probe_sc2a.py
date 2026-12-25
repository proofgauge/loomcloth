"""SC2A one bounded research comparison: simultaneous position contact only.

Same saved SC1 t11 state and same model, 8 material solves, driver, h,
clearance, broadphase, and final velocity handling. The M-metric QP is
our small positional adaptation of Otaduy et al. 2009, not that paper's
full implicit coupled timestep. No production/physical-cloth claim.
Read-only SC1 inputs; only new private local evidence.
"""
import sys, math, time, resource, json, hashlib
from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
CORRECTED=HERE.parent
SCRATCH=CORRECTED.parent.parent
sys.path[:0]=[str(CORRECTED/"sc1-selfcontact"),str(CORRECTED/"b0-s2"),str(SCRATCH/"loomcloth-tear-independent-qa"),str(SCRATCH/"loomcloth-light-root-qa/src")]
import loomcloth
loomcloth.__path__.insert(0,str(CORRECTED))
import probe_sc1 as s
from loomcloth.physics import compliance
REF=CORRECTED/"sc1-selfcontact/actual-sc1"
SOURCE_SHA="a84bf52e4698e95912f06309116dee3845e907e315d15fcb1ace44dc25825941"
REFERENCE_SHA={"ON":"0694070155d64212595680a5618c72e50a322a876704ce0d9c7cfc0a2385cf0a",
               "OFF":"cb1c471c468684f4b9c02f7f9edc36cf2b043c590e3eac7fbe2a8fa2fd97e3bf"}
REF_LOG_SHA="13c4179dc376b7d8663a2b7dc43841f53223768edfc3de7dc3d59af4aff2d4c3"
FIRST=12;LAST=17;PREFIX=9
# Fixed before the single real run. Paper's refinement cap is adopted as
# a fail-closed limit; no paper h-halving, no extra sweeps/retry.
CMR_MAX=5;QMAX=100;KKT_TOL=1e-8;QP_FTOL=1e-12
ROW_TOL_M=1e-10;CAP_S=57.
def check(ok,msg):
    if not ok:raise ValueError(msg)
def deadline(start):
    check(time.monotonic()-start<CAP_S,"internal time cap")
def nmax(x):
    return float(np.max(np.abs(x))) if x.size else 0.
def normalized_qp(A,b):
    """Projection of 0 onto A y>=b; A rows normalized. No regularization."""
    check(A.ndim==2 and b.shape==(len(A),) and np.isfinite(A).all() and np.isfinite(b).all(),"invalid QP data")
    if not len(A):return np.zeros(A.shape[1]),np.zeros(0),dict(iterations=0,primal=0.,dual=0.,stationarity=0.,complementarity=0.)
    res=minimize(lambda y:.5*float(y@y),np.zeros(A.shape[1]),jac=lambda y:y,
            constraints=[dict(type="ineq",fun=lambda y:A@y-b,jac=lambda y:A)],
            method="SLSQP",options=dict(maxiter=QMAX,ftol=QP_FTOL,disp=False))
    check(res.success,"SLSQP failed: "+str(res.message))
    y=np.asarray(res.x,float);mu=np.asarray(res.multipliers,float)
    check(mu.shape==b.shape and np.isfinite(mu).all() and np.isfinite(y).all(),"invalid solver multipliers/solution")
    slack=A@y-b
    stats=dict(iterations=int(res.nit),primal=max(0.,-float(slack.min())),dual=max(0.,-float(mu.min())),
               stationarity=nmax(y-A.T@mu),complementarity=nmax(mu*slack))
    check(max(stats[k] for k in ("primal","dual","stationarity","complementarity"))<=KKT_TOL,"normalized KKT gate")
    return y,mu,stats
def static_controls():
    A=np.array([[1.,0.],[.6,.8]])
    # analytic simultaneous result y=(1,.5), both rows bind. Mu=(.625,.625).
    y,mu,k=normalized_qp(A,np.ones(2))
    check(nmax(y-[1,.5])<=1e-10 and nmax(mu-[.625,.625])<=1e-9,"coupled QP analytic control")
    y2,mu2,k2=normalized_qp(np.r_[A,A[:1]],np.ones(3))
    check(nmax(y2-y)<=1e-10 and nmax(y2-np.r_[A,A[:1]].T@mu2)<=KKT_TOL,"redundant contact control")
    y3,mu3,k3=normalized_qp(A,np.array([-1.,-2.]))
    check(nmax(y3)==0. and nmax(mu3)==0.,"unilateral no suction")
    try:normalized_qp(np.array([[1.],[-1.]]),np.ones(2))
    except ValueError:infeasible=True
    else:raise ValueError("conflicting fixed-side constraints must fail")
    return dict(coupled=k,redundant=k2,separated=k3,infeasible_rejected=infeasible)
def fresh_row(old,x,kind,k,v):
    th=s.threat(old[v],x[v],kind,s.RESPONSE)
    if th is None:return None
    t,(dist,a,vec)=th
    check(dist>1e-12,"ambiguous threat side normal")
    normal=vec/dist
    od,_,ovec=s.near(old[v],kind)
    check(od>=s.D-1e-12 and float(normal@ovec)>0.,"uncertain previous safe side")
    return dict(kind=int(kind),feature_pair=int(k),vertex_ids=v.copy(),weights=a.copy(),normal=normal.copy(),toi_lower=float(t))
def inherited(kind,k,v,row):
    return dict(kind=int(kind),feature_pair=int(k),vertex_ids=v.copy(),weights=row["weights"].copy(),normal=row["normal"].copy(),toi_lower=None)
def row_gap(row,x):
    return float(row["normal"]@(row["weights"]@x[row["vertex_ids"]]))
def row_token(row):
    return (row["kind"],row["feature_pair"],row["weights"].tobytes(),row["normal"].tobytes())
def row_json(row):
    return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in row.items()}
def project_qp(trial,rows,inv):
    # Eliminate fixed DOFs exactly. x=trial+sqrt(inv_mass)*scale*y.
    # The scalar scale and row norms only improve conditioning; underlying
    # objective is 1/2 sum(m_i |x_i-trial_i|^2).
    free=np.flatnonzero(inv>0);mask=inv>0
    root=np.repeat(np.sqrt(inv[mask]),3)
    scale=s.RESPONSE*math.sqrt(float(np.mean(1./inv[mask])))
    amap=[];rhs=[];norms=[];used=[];allfixed=[]
    for r in rows:
        J=np.zeros((len(inv),3))
        J[r["vertex_ids"]]=(r["weights"][:,None]*r["normal"])
        a=J[mask].ravel()*root*scale
        den=float(np.linalg.norm(a));b=s.RESPONSE-row_gap(r,trial)
        if den==0.:
            check(b<=0.,"all-fixed incompatible contact")
            allfixed.append(r);continue
        check(math.isfinite(den),"nonfinite row norm")
        amap.append(a/den);rhs.append(b/den);norms.append(den);used.append(r)
    A=np.array(amap,float).reshape(len(used),len(root))
    b=np.array(rhs,float)
    y,mu,kkt=normalized_qp(A,b)
    x=trial.copy();x[mask]+=(root*scale*y).reshape(-1,3)
    check(np.array_equal(x[~mask],trial[~mask]),"pin changed by contact QP")
    lam=np.asarray(mu)*scale**2/np.asarray(norms) if used else np.zeros(0)
    slack=np.asarray([row_gap(r,x)-s.RESPONSE for r in used])
    Jt=np.zeros_like(x)
    for r,l in zip(used,lam,strict=True):
        Jt[r["vertex_ids"]]+=(r["weights"][:,None]*r["normal"])*l
    residual=(x[mask]-trial[mask])/inv[mask,None]-Jt[mask]
    check(nmax(residual)<=1e-10 and (not len(slack) or min(slack)>=-ROW_TOL_M),"physical units KKT/pin arithmetic")
    result=dict(kkt=kkt,scale=scale,row_norms=norms,objective_kg_m2=.5*float(np.sum((x[mask]-trial[mask])**2/inv[mask,None])),
             raw_stationarity_kg_m=nmax(residual),raw_primal_m=max(0.,-float(slack.min())) if len(slack) else 0.,
             raw_dual_kg_m=max(0.,-float(lam.min())) if len(lam) else 0.,
             raw_complementarity_kg_m2=nmax(lam*slack),rows=[dict(row_json(r),lambda_kg_m=float(l),normalized_mu=float(m),slack_m=float(g)) for r,l,m,g in zip(used,lam,mu,slack,strict=True)],
             allfixed_rows=[row_json(r) for r in allfixed],trial_free=trial[mask].tolist(),solution_free=x[mask].tolist(),
             max_correction_m=float(s.norm(x-trial).max()))
    return x,result,[(r,l) for r,l in zip(used,lam,strict=True) if l>0.]
def contact_qp(old,trial,active,c,F,E,pairs,pairidx,history,start):
    rows=[];tokens=set();broadtotal=0;cells=0
    def collect(x,initial):
        nonlocal broadtotal,cells
        cand,total,ncells=s.broad(old,x,F,E,pairidx)
        broadtotal+=total;cells=max(cells,ncells)
        keys=set(active) if initial else set()
        for kind,ids in enumerate(cand):keys.update((kind,int(k)) for k in ids)
        new=[]
        for kind,k in sorted(keys):
            v=pairs[kind][k];r=fresh_row(old,x,kind,k,v)
            if r is None and initial and (kind,k) in active:r=inherited(kind,k,v,active[(kind,k)])
            if r is None:continue
            g=row_gap(r,x)-s.RESPONSE
            # A new plane already satisfied at the unique minimizer cannot
            # change it. Add only if violated (first collect retains all).
            if initial or g<-ROW_TOL_M:
                key=row_token(r)
                if key not in tokens:
                    tokens.add(key);new.append(r)
                elif g<-ROW_TOL_M and not initial:
                    raise ValueError("existing CMR plane remains violated")
        return new,total,ncells
    rows,_,_=collect(trial,True)
    # Retain same trial throughout CMR: never project the next iteration
    # from an already corrected state or grow the material iteration count.
    for rix in range(CMR_MAX+1):
        deadline(start)
        x,trace,bound=project_qp(trial,rows,c.inv_mass)
        trace["refinement"]=rix;history.append(trace)
        new,_,_=collect(x,False)
        trace["new_violated_rows"]=[row_json(r) for r in new]
        if not new:
            # SC1 end velocity rule remains one positive row per feature.
            # Latest positive constraint in insertion order is deterministic.
            next_active={}
            for r,l in bound:next_active[(r["kind"],r["feature_pair"])]=r
            return x,next_active,broadtotal,cells
        check(rix<CMR_MAX,"CMR refinement cap, without h change")
        rows.extend(new)
    raise AssertionError("unreachable")
def advance(c,target,F,E,pairs,pairidx,start,history):
    prm=c.params;free=c.inv_mass>0;h=1/s.HZ
    n=c.vertex_normals();rel=-c.vel;vn=np.sum(rel*n,axis=1);speed=np.linalg.norm(rel,axis=1)+1e-9
    f=n*(prm.drag*vn*abs(vn)*c.area)[:,None];tang=rel-vn[:,None]*n
    f+=tang*(prm.tangent_drag*speed*c.area)[:,None]
    acc=f*c.inv_mass[:,None];acc[:,1]-=prm.gravity;acc+=np.asarray((0.,0.,0.),float)
    vel=(c.vel+acc*h)*np.exp(-prm.damping*h);old=c.pos.copy();c.prev=old.copy()
    x=c.pos+vel*h;x[~free]=target[~free]
    lam={key:[np.zeros(len(pair)) for pair,_ in batches] for key,batches in c.constraints.items()}
    fixed=dict(struct=prm.structural,shear=prm.shear,bend=prm.bending)
    active={};broadtotal=0;brcells=0
    for sweep in range(8):
        deadline(start)
        for key in ("struct","shear","bend"):c._solve(key,x,compliance(fixed[key])/(h*h),lam[key])
        c._collide(x)
        trace=[];history.append(dict(sweep=sweep,refinements=trace))
        x,active,ncand,ncells=contact_qp(old,x.copy(),active,c,F,E,pairs,pairidx,trace,start)
        broadtotal+=ncand;brcells=max(brcells,ncells)
    c.vel=(x-old)/h
    secant=c.vel.copy()
    # Legacy exact sequential end velocity handling deliberately unchanged,
    # no rollback/correction to impose secant consistency.
    normal_impulses=[]
    for (kind,k),r in sorted(active.items()):
        a,n=r["weights"],r["normal"]
        v=pairs[kind][k];den=float(c.inv_mass[v]@(a*a));vr=float(n@(a@c.vel[v]))
        if den>0 and vr<0:
            j=-vr/den;before=c.vel[v].copy()
            c.vel[v]+= (c.inv_mass[v]*a*j)[:,None]*n
            after=float(n@(a@c.vel[v]))
            mass=c.area[v]*c.params.mass
            dk=float(.5*np.sum(mass[:,None]*(c.vel[v]**2-before**2)))
            normal_impulses.append(dict(kind=kind,feature_pair=k,impulse_Ns=j,relative_before=vr,relative_after=after,kinetic_change_J=dk))
    c.pos=x;c.time+=h
    m=c.area*prm.mass
    return dict(normal_velocity_events=normal_impulses,broadphase_pairs_all_queries=broadtotal,max_hash_cells=brcells,active_count=len(active),
                 secant_velocity_max_difference_m_s=float(s.norm(c.vel-secant).max()),
                 secant_free_K_J=float(.5*np.sum(m[free,None]*secant[free]**2)),final_free_K_J=float(.5*np.sum(m[free,None]*c.vel[free]**2)))
def motion(p,pins):
    # At ticks k=12..17 the third backward difference uses saved t9..11.
    result={}
    for k,code in ((1,"step_m"),(2,"accel_m_s2"),(3,"jerk_m_s3")):
        a=np.diff(p,n=k,axis=0)
        # Use the identical end tick range 12..last, not earlier differences.
        a=a[3-k:]*(s.HZ**k if k>1 else 1.)
        if a.size:
            result[code]={mask:dict(max=float(s.norm(a[:,m]).max()),p95=float(np.quantile(s.norm(a[:,m]),.95))) for mask,m in (("all",np.ones(len(pins),bool)),("free",~pins))}
            if k==1:result["speed_m_s"]={mask:{k2:v2*s.HZ for k2,v2 in d.items()} for mask,d in result[code].items()}
    return result
def prefix_digest(P,V):
    return hashlib.sha256(P.tobytes()+V.tobytes()).hexdigest()
def run(out):
    start=time.monotonic();cpu=time.process_time();out.mkdir(parents=True,exist_ok=False)
    report=dict(status="SC2A simultaneous POSITION research only; no production/physical cloth",passed=False,
                declared=dict(first=FIRST,last=LAST,prefix=PREFIX,hz=s.HZ,material_sweeps=8,cmr_max=CMR_MAX,qp_maxiter=QMAX,qp_ftol=QP_FTOL,kkt_tol=KKT_TOL,row_numeric_tol_m=ROW_TOL_M,
                              thickness_m=s.D,response_m=s.RESPONSE,certificate_guard_m=s.GUARD_NUM/s.GUARD_DEN,old_step=s.MAXSTEP,old_display=s.MAXDISPLAY,pin=s.PIN,internal_cap_s=CAP_S,
                              legacy_velocity_kick=True,no_retune=True,no_render=True,primary="https://cgl.ethz.ch/Downloads/Publications/Papers/2009/Ota09/Ota09.pdf#page=4"),
                source_sha256=s.sha(__file__),reference_SHA=REFERENCE_SHA,records=[])
    P=[];V=[];refs={};R=initial=F=E=pins=mass=None
    def save():
        if len(P):
            file=out/"SC2A-actual.npz"
            np.savez(file,positions=np.asarray(P),velocities=np.asarray(V),rest=R,initial=initial,faces=F,edges=E,pins=np.flatnonzero(pins),mass=mass,ticks=np.arange(PREFIX,PREFIX+len(P)),source_prefix_tick=11)
            report["actual_sha256"]=s.sha(file)
            report["motion"]=motion(np.asarray(P),pins)
            for key,a in refs.items():
                report["reference_window_"+key]=motion(a["positions"][PREFIX:PREFIX+len(P)],pins)
            report["reference_full_jerk_ON"]=motion(refs["ON"]["positions"][PREFIX:LAST+1],pins).get("jerk_m_s3")
        report["wall_s"]=time.monotonic()-start;report["cpu_s"]=time.process_time()-cpu
        report["maxrss_KiB"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (out/"evidence.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    try:
        check(s.sha(s.__file__)==SOURCE_SHA and s.sha(REF/"evidence.json")==REF_LOG_SHA,"SC1 provenance")
        check(s.blob(s.finite.__file__)==s.FA and s.blob(s.scalar.__file__)==s.FS,"finite predicate provenance")
        for name,digest in REFERENCE_SHA.items():
            path=REF/(name+"-actual.npz");check(s.sha(path)==digest,"SC1 NPZ SHA")
            with np.load(path,allow_pickle=False) as q:refs[name]={k:q[k] for k in q.files}
        a=refs["ON"];b=refs["OFF"]
        for k in ("positions","velocities"):check(np.array_equal(a[k][:12],b[k][:12]),"same exact SC1 prefix")
        c,R,initial,pins,F,E,L,A,pairs,pairidx=s.make();mass=c.area*c.params.mass
        for k,x in (("rest",R),("initial",initial),("pins",np.flatnonzero(pins)),("faces",F),("edges",E),("mass",mass)):
            check(np.array_equal(a[k],x) and np.array_equal(b[k],x),"SC1 fixture exact "+k)
        check(np.array_equal(a["ticks"],np.arange(18)) and np.array_equal(b["ticks"],np.arange(18)),"saved reference ticks")
        c.pos=a["positions"][11].copy();c.prev=a["positions"][10].copy();c.vel=a["velocities"][11].copy();c.time=sum([1/s.HZ]*11)
        P=list(a["positions"][PREFIX:12].copy());V=list(a["velocities"][PREFIX:12].copy())
        report["saved_prefix_sha"]=prefix_digest(np.asarray(P),np.asarray(V))
        report["t11_pos_vel_exact"]=bool(np.array_equal(c.pos,a["positions"][11]) and np.array_equal(c.vel,a["velocities"][11]))
        report["preflight"]=dict(legacy_controls=s.controls(),qp_controls=static_controls())
        ref_log=json.loads((REF/"evidence.json").read_text())
        report["old_runtime"]=dict(combined_original_wall_s=ref_log["time_wall_s"],combined_original_cpu_s=ref_log["cpu_s"],
             six_tick_finite_wall_sum={name:sum(r["finite"]["broadphase_s"]+r["finite"]["narrowphase_s"] for r in ref_log["cases"][name]["records"][12:18]) for name in refs},
             six_tick_total_not_measured=True)
        save()
        for k in range(FIRST,LAST+1):
            deadline(start);t0=time.monotonic();cpu0=time.process_time();old=c.pos.copy();target=s.driver(initial,k)
            r=dict(tick=k,passed=False,sweeps=[]);report["records"].append(r)
            try:
                r["contact"]=advance(c,target,F,E,pairs,pairidx,start,r["sweeps"])
            except (ValueError,RuntimeError,FloatingPointError,AssertionError) as ex:
                r["solver_error"]=str(ex);r["tick_wall_s"]=time.monotonic()-t0;r["tick_cpu_s"]=time.process_time()-cpu0;save()
                raise
            r["solve_wall_s"]=time.monotonic()-t0;r["solve_cpu_s"]=time.process_time()-cpu0
            p=c.pos.copy();pin=float(np.max(s.norm(p[pins]-target[pins])));clock=abs(c.time-k/s.HZ)
            check(np.isfinite(p).all() and np.isfinite(c.vel).all(),"nonfinite state")
            mm=s.metric(old,p,F,E,L,A);step=float(s.norm(p-old).max())
            t1=time.monotonic();cpu1=time.process_time()
            chord=s.cert(old,p,F,E,pairs,pairidx)
            ff=s.finite_check(p,F)
            display_step=float(s.norm(p-a["positions"][k-6]).max()) if k%6==0 else None
            good=bool(mm["material_gate"] and pin<=s.PIN and clock<=1e-10 and step<=s.MAXSTEP and (display_step is None or display_step<=s.MAXDISPLAY) and chord["certified"] and ff["static_finite_pass"])
            r.update(clock_error_s=clock,pin_error=pin,metric=mm,step_m=step,display_step_m=display_step,chord=chord,finite=ff,passed=good,
                proof_wall_s=time.monotonic()-t1,proof_cpu_s=time.process_time()-cpu1,tick_wall_s=time.monotonic()-t0,tick_cpu_s=time.process_time()-cpu0)
            P.append(p);V.append(c.vel.copy());save()
            print("TICK",k,"pass",good,"chord",chord["minimum_certified_gap_m"],"material",mm["material_gate"],"wall",round(time.monotonic()-start,3),flush=True)
            check(good,"legacy independent material/contact/time/step gate at tick "+str(k))
        cur=motion(np.asarray(P),pins)["jerk_m_s3"]
        ref=motion(a["positions"][PREFIX:LAST+1],pins)["jerk_m_s3"]
        report["jerk_no_worse"]={name:cur[name]["max"]<=ref[name]["max"] for name in cur}
        report["clear_six_ticks"]=all(r["passed"] for r in report["records"]) and len(report["records"])==6
        report["passed"]=report["clear_six_ticks"] and all(report["jerk_no_worse"].values())
        report["stop_reason"]=None if report["passed"] else "six-tick clearance but jerk usefulness gate failed"
    except (ValueError,RuntimeError,FloatingPointError,AssertionError) as ex:
        report["stop_reason"]="HOLD: "+str(ex)
        report["clear_six_ticks"]=False
    finally:save()
    print(json.dumps({k:v for k,v in report.items() if k not in ("records","preflight")},allow_nan=False),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);run(ap.parse_args().output)
