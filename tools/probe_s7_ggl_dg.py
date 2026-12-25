"""GGL-DG two-step feasibility on the S7 weighted hinge coupon only.

Kinon/Betsch/Schneider 2023 Eq.84–89, constant M, exact squared length
g and bilinear secondary b. Element-local discrete gradients satisfy
directionality and midpoint rigid modes. No exact-energy postprocess.
No measured cloth calibration, phase/convergence or full curtain claim.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from scipy.optimize import root
from loomcloth import tear
from probe_b0_loomcloth import metric
from probe_s7_bending import theta_grad,old_energy,h_energy,norm,digest,crease_ids
from probe_s7_convergence import BASELINE_MATERIAL_SHA256,BASELINE_STATES_SHA256,sha_file
from probe_s7_midpoint import Model,Q_TOL,G_TOL,V_TOL,ROOT_MAXFEV,ENERGY_LOWER,ENERGY_UPPER
HZ=288;STEPS=2
DG_TOL_J=1e-9
RIGID_TOL=1e-8
TOTAL_ENERGY_TOL_J=1e-8
AXIAL_MOMENTUM_TOL=1e-8
SMALL_DIST=1e-10

def loc_project(Q0,Q1,K):
    qbar=.5*(Q0+Q1);dq=Q1-Q0
    t0,_=theta_grad(Q0);t1,_=theta_grad(Q1);tm,g=theta_grad(qbar)
    U0=.5*K*t0*t0;U1=.5*K*t1*t1
    raw=(K*tm)[:,None,None]*g
    # Six infinitesimal midpoint rigid modes per local hinge. Centering
    # positions makes translation and rotation blocks orthogonal.
    r=qbar-qbar.mean(1,keepdims=True)
    n=len(r);B=np.zeros((n,4,3,6))
    B[:,:,:,:3]=np.eye(3)
    B[:,:,:,3:]=np.moveaxis(np.cross(np.eye(3)[None,None,:,:],r[:,:,None,:]),2,3)
    Q,R=np.linalg.qr(B.reshape(n,12,6),mode="reduced")
    if np.min(abs(np.diagonal(R,axis1=1,axis2=2)))<=1e-12:raise ValueError("local midpoint rigid basis rank deficiency")
    def proj(x):
        x=x.reshape(n,12)
        return x-np.einsum("nij,nj->ni",Q,np.einsum("nij,ni->nj",Q,x))
    D=proj(dq);G=proj(raw);df=dq.reshape(n,12)
    defect=(U1-U0)-np.sum(G*df,axis=1)
    d2=np.sum(D*D,axis=1);active=d2>SMALL_DIST**2
    if np.any(abs(defect[~active])>DG_TOL_J):raise ValueError("singular projected displacement with energy defect")
    scale=np.divide(defect,d2,out=np.zeros_like(defect),where=active)
    corr=scale[:,None]*D
    grad=(G+corr).reshape(n,4,3)
    err=(U1-U0)-np.sum(grad*dq,axis=(1,2))
    force_net=norm(grad.sum(1));torque=norm(np.cross(qbar,grad).sum(1))
    if not np.isfinite(grad).all() or max(abs(err))>DG_TOL_J or max(force_net.max(),torque.max())>RIGID_TOL:
        raise ValueError("hinge discrete gradient direction or rigid-mode defect")
    return grad,dict(local_energy_defect_J=float(max(abs(err))),net_force_N=float(force_net.max()),
                      net_torque_N_m=float(torque.max()),max_correction_N=float(norm(corr.reshape(n,4,3)).max()),
                      min_projected_displacement_m=float(np.sqrt(d2).min()),near_rigid_count=int((~active).sum()))

def discrete_force(M,q0,q1):
    # Shear pair U(r)=.5(r-L)^2/alpha. Difference-of-squares identity
    # gives midpoint parallel gradient without division by r1-r0.
    P=M.ps;L=M.ls;alpha=M.sa;d0=q0[P[:,0]]-q0[P[:,1]];d1=q1[P[:,0]]-q1[P[:,1]]
    r0=norm(d0);r1=norm(d1)
    if np.any(r0<=1e-12) or np.any(r1<=1e-12) or not np.isfinite(q1).all():
        raise ValueError("degenerate discrete shear pair")
    fac=(r0+r1-2*L)/(2*alpha*(r0+r1))
    g=fac[:,None]*(d0+d1)
    u0=.5*(r0-L)**2/alpha;u1=.5*(r1-L)**2/alpha
    se=(u1-u0)-np.sum(g*(d1-d0),axis=1)
    shear_torque=float(norm(np.cross(.5*(d0+d1),g)).max())
    if np.max(abs(se))>DG_TOL_J or shear_torque>RIGID_TOL:raise ValueError("shear DG directionality/torque")
    G,hd=loc_project(q0[M.H],q1[M.H],M.K)
    f=np.zeros_like(q0);np.add.at(f,P[:,0],-g);np.add.at(f,P[:,1],g)
    np.add.at(f,M.H.ravel(),-G.reshape(-1,3))
    diff=M.U(q1)-M.U(q0);defect=float(diff+np.sum(f*(q1-q0)))
    net=float(norm(f.sum(0)));tor=float(norm(np.cross(.5*(q0+q1),f).sum(0)))
    if abs(defect)>DG_TOL_J or max(net,tor)>RIGID_TOL:raise ValueError("assembled DG directionality/rigid modes")
    return f,dict(total_energy_defect_J=defect,shear_local_energy_defect_J=float(np.max(abs(se))),
                   shear_pair_torque_N_m=shear_torque,assembled_net_force_N=net,assembled_net_torque_N_m=tor,hinge=hd)

def local_preflight(M):
    q0=M.q0;f0,d0=discrete_force(M,q0,q0)
    assert np.allclose(M.pack(f0),M.F_force(q0),rtol=1e-8,atol=1e-8)
    # Both nonrigid deformation and pure rigid rotation: neither relies
    # on a simulated or fitted trajectory.
    q1=q0.copy();q1[10]+=[.0007,-.0002,.001];q1[15]+=[-.0003,.0004,.0006]
    f1,d1=discrete_force(M,q0,q1)
    t=.083;R=np.array([[math.cos(t),0.,math.sin(t)],[0.,1.,0.],[-math.sin(t),0.,math.cos(t)]])
    q2=q0@R.T
    fr,dr=discrete_force(M,q0,q2)
    # Rotating endpoints together transforms the discrete gradient.
    rr=.21;S=np.array([[math.cos(rr),-math.sin(rr),0.],[math.sin(rr),math.cos(rr),0.],[0.,0.,1.]])
    ff,dt=discrete_force(M,q0@S.T+np.array([.2,-.1,.3]),q1@S.T+np.array([.2,-.1,.3]))
    transform_err=float(np.max(abs(ff-f1@S.T)))
    if transform_err>1e-6:raise ValueError("DG rigid frame covariance")
    Gmid=M.G(.5*(q0+q1));dq=M.pack(q1-q0)
    gde=float(np.max(abs((M.g(q1)-M.g(q0))-Gmid@dq)))
    v0=np.zeros_like(q0);v1=np.zeros_like(q1);v1[M.free]=np.linspace(-.04,.06,len(M.free)*3).reshape(-1,3)
    vbar=.5*(v0+v1)
    b0=M.G(q0)@M.pack(v0);b1=M.G(q1)@M.pack(v1)
    bd=float(np.max(abs(b1-b0-M.G(vbar)@dq-Gmid@M.pack(v1-v0))))
    assert max(gde,bd)<=1e-10
    return dict(zero_displacement=d0,nonrigid=d1,rigid_rotation=dr,transformed=dt,rigid_covariance_error_N=transform_err,
                squared_length_direction_error_m2=gde,secondary_b_direction_error_m2_s=bd)

def step(M,q0,v0,h,deadline):
    z0=M.pack(q0);v0f=M.pack(v0)
    G0=M.G(q0);r0=M.rank_report(G0)
    if r0["rank"]!=M.m:raise ValueError("initial G rank")
    # Force-based tangent predictor, no postprocess and no borrowed future
    # reference state. μ=h²λ/2, η=hγ; both scaled multipliers.
    d=h*v0f+.5*h*h*M.Mi*M.F_force(q0)
    mu=np.linalg.solve(M.gram(G0),G0@d)
    d=d-M.Mi*(G0.T@mu)
    def evaluate(z):
        delta=z[:M.n];mu=z[M.n:M.n+M.m];eta=z[M.n+M.m:]
        q1=M.unpack(z0+delta);da=M.pack(q1)-z0
        Gm=M.G(.5*(q0+q1))
        corr=M.Mi*(Gm.T@eta)
        vb=(da-corr)/h
        vbar=np.zeros_like(q0);vbar[M.free]=vb.reshape(-1,3)
        v1=np.zeros_like(q0);v1[M.free]=(2*vb-v0f).reshape(-1,3)
        D,meta=discrete_force(M,q0,q1);fd=M.pack(D)
        Gv=M.G(vbar);G1=M.G(q1)
        mm=.5*h*(M.pack(v1)-v0f)-.5*h*h*M.Mi*fd+M.Mi*(Gm.T@mu)+.5*h*M.Mi*(Gv.T@eta)
        gg=M.g(q1);bb=G1@M.pack(v1)
        return q1,v1,mu,eta,mm,gg,bb,corr,meta,fd,Gm,Gv
    def fun(z):
        if time.monotonic()>=deadline:raise TimeoutError("root budget")
        _,_,_,_,mm,gg,bb,_,_,_,_,_=evaluate(z)
        return np.r_[mm,gg/M.gscale,h*bb/M.gscale]
    sol=root(fun,np.r_[d,mu,np.zeros(M.m)],method="hybr",options={"xtol":1e-10,"maxfev":ROOT_MAXFEV,"eps":1e-12})
    q1,v1,mu,eta,mm,gg,bb,corr,meta,fd,Gm,Gv=evaluate(sol.x)
    da=M.pack(q1-q0);vb=.5*M.pack(v0+v1)
    rank=M.rank_report(M.G(q1))
    # Reconstruct the physical momenta and both equations, including
    # hidden constraint impulses and actual endpoint velocity.
    lam=2*mu/(h*h);gamma=eta/h
    dp=M.M*M.pack(v1-v0)
    rhs=h*(fd-Gm.T@lam-Gv.T@gamma)
    qeq=da-h*vb-h*M.Mi*(Gm.T@gamma)
    force_res=(dp-rhs)/h
    gerr=float(np.max(abs(M.g_all(q1))));berr=float(np.max(abs(bb)))
    b0=M.G(q0)@v0f;b1=M.G(q1)@M.pack(v1)
    vb3=np.zeros_like(q0);vb3[M.free]=vb.reshape(-1,3)
    bdef=float(np.max(abs(b1-b0-M.G(vb3)@da-Gm@M.pack(v1-v0))))
    gdef=float(np.max(abs(M.g(q1)-M.g(q0)-Gm@da)))
    diag=dict(success=bool(sol.success),status=int(sol.status),message=str(sol.message),nfev=int(sol.nfev),
              momentum_scaled_residual_m=float(np.max(abs(mm))),position_equation_residual_m=float(np.max(abs(qeq))),
              force_equation_residual_N=float(np.max(abs(force_res))),hard_g_max_m2=gerr,hidden_b_max_m2_s=berr,
              g_direction_defect_m2=gdef,b_direction_defect_m2_s=bdef,rank0=r0,rank1=rank,
              gamma_position_correction_max_m=float(norm(corr.reshape(-1,3)).max()),
              gamma_force_term_max_N=float(norm((Gv.T@gamma).reshape(-1,3)).max()),
              lambda_force_max_N=float(norm((Gm.T@lam).reshape(-1,3)).max()),
              endpoint_velocity_vs_secant_max_m_s=float(norm(v1[M.free]-da.reshape(-1,3)/h).max()),
              potential_DG=meta)
    passed=sol.success and np.isfinite(sol.x).all() and rank["rank"]==M.m and max(gerr,gdef)<=G_TOL and max(berr,bdef)<=V_TOL and max(abs(mm))<=Q_TOL and max(abs(qeq))<=Q_TOL
    if not passed:return None,diag
    return (q1,v1,lam,gamma),diag

def run():
    ap=argparse.ArgumentParser();ap.add_argument("--baseline",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    t0=time.monotonic();cpu0=time.process_time();deadline=t0+25
    M=Model(args.baseline);pre=M.preflight();dgpre=local_preflight(M)
    print("PREFLIGHT",json.dumps(dict(model=pre,DG=dgpre),allow_nan=False),flush=True)
    h=1/HZ;q=M.q0.copy();v=np.zeros_like(q);old=q.copy()
    P=[q.copy()];V=[v.copy()];LAM=[np.zeros(M.m)];GAM=[np.zeros(M.m)]
    E0=M.energy(q,v)["E"];J0=float(np.sum(np.cross(q,M.mass[:,None]*v),axis=0)[1])
    records=[];solves=[];fail=None;attempt=None
    for k in range(STEPS+1):
        em=M.energy(q,v);er=em["E"]/E0;g=float(np.max(abs(M.g_all(q))))
        b=float(np.max(abs(M.G(q)@M.pack(v))))
        mm=metric(old,q,M.F,M.E,M.Erest,M.Arest);graph=M.guard.verify(old,q)
        pin=float(norm(q[M.pin]-M.rest[M.pin]).max())
        axial=float(np.sum(np.cross(q,M.mass[:,None]*v),axis=0)[1])
        r=dict(tick=k,time_s=k/HZ,energy_J=em,energy_ratio=er,energy_error_J=em["E"]-E0,
               angular_momentum_pin_axis_y_kg_m2_s=axial,axial_error=axial-J0,
               hard_g_max_m2=g,secondary_b_max_m2_s=b,metric=mm,graph=graph,pin_error_m=pin,
               crease_angles_deg=np.degrees(theta_grad(q[M.H])[0][crease_ids(M.H)]).tolist(),
               max_true_speed_m_s=float(norm(v).max()),previous_solve=solves[-1] if k else None)
        records.append(r)
        if not mm["material_gate"] or not graph["certified"] or pin>.0001:fail="geometry/graph/pin gate"
        elif g>G_TOL or b>V_TOL:fail="hard/secondary gate"
        elif not ENERGY_LOWER<=er<=ENERGY_UPPER or abs(em["E"]-E0)>TOTAL_ENERGY_TOL_J:fail="energy directionality at endpoint"
        elif abs(axial-J0)>AXIAL_MOMENTUM_TOL:fail="axial angular momentum"
        if fail or k==STEPS:break
        if time.monotonic()>=deadline:fail="internal wall cap";break
        try:
            s,diag=step(M,q,v,h,deadline)
            if s is None:fail="root or exact g/b residual";attempt=diag;break
            q1,v1,lam,gamma=s
        except (ValueError,TimeoutError,np.linalg.LinAlgError) as ex:
            fail=f"fail-closed: {ex}";break
        old=q;q=q1;v=v1
        P.append(q.copy());V.append(v.copy());LAM.append(lam.copy());GAM.append(gamma.copy());solves.append(diag)
    summary=dict(status="two-step numerical feasibility PASS only" if not fail and len(records)==3 else "HOLD",
        requested_steps=STEPS,actual_steps=len(records)-1,actual_duration_s=records[-1]["time_s"],stop_reason=fail,
        initial_E_J=E0,end_energy_ratio=records[-1]["energy_ratio"],max_abs_energy_error_J=max(abs(r["energy_error_J"]) for r in records),
        max_abs_axial_error=max(abs(r["axial_error"]) for r in records),max_hard_g_m2=max(r["hard_g_max_m2"] for r in records),
        max_hidden_b_m2_s=max(r["secondary_b_max_m2_s"] for r in records),
        max_force_eq_residual_N=max((s["force_equation_residual_N"] for s in solves),default=None),
        max_gamma_correction_m=max((s["gamma_position_correction_max_m"] for s in solves),default=None),
        max_root_nfev=max((s["nfev"] for s in solves),default=None),
        max_total_DG_defect_J=max((abs(s["potential_DG"]["total_energy_defect_J"]) for s in solves),default=None),
        graph_hold_ticks=[r["tick"] for r in records if not r["graph"]["certified"]],
        material_hold_ticks=[r["tick"] for r in records if not r["metric"]["material_gate"]],
        time_wall_s=time.monotonic()-t0,cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez(out/"actual.npz",positions=np.asarray(P),endpoint_velocities=np.asarray(V),lambda_=np.asarray(LAM),gamma=np.asarray(GAM))
    report=dict(status="research feasibility only; no phase or material adoption",summary=summary,model_preflight=pre,DG_preflight=dgpre,
                records=records,failed_attempt=attempt,baseline_material_sha256=BASELINE_MATERIAL_SHA256,baseline_states_sha256=BASELINE_STATES_SHA256,
                rest_sha256=digest(M.rest),mass_sha256=digest(M.mass),calibration=M.be["calibration"],
                exact_energy_bound_J=TOTAL_ENERGY_TOL_J,axial_bound=AXIAL_MOMENTUM_TOL,DG_bound_J=DG_TOL_J,
                actual_npz_sha256=sha_file(out/"actual.npz"))
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps(summary,allow_nan=False),flush=True)
    if attempt:print("FAILED_ATTEMPT",json.dumps(attempt,allow_nan=False),flush=True)
if __name__=="__main__":run()
