"""Short constrained variational midpoint reference, S7 weighted coupon only.

Marsden-West 2001 Eq. (3.5.2), midpoint discrete Lagrangian.
Fixed pins removed; positive-compliance shear and signed-hinge energy
unchanged. Solve q endpoint and constraint impulse as coupled equations,
then use the specified endpoint momentum impulse for tangency. This is
NOT a production cloth solver or an exact-energy scheme.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from scipy.optimize import root
from loomcloth import tear
from loomcloth.physics import ClothParams,compliance
from probe_b0_loomcloth import ExactGraphGuard,metric
from probe_s7_bending import (AngleCloth,theta_grad,hinge_topology,old_energy,old_force,h_energy,h_force,
    constraint_lists,crease_ids,norm,digest,COLS,ROWS)
from probe_s7_convergence import BASELINE_MATERIAL_SHA256,BASELINE_STATES_SHA256,sha_file,window_motion
Q_TOL=1e-10 # metre position-equation residual
G_TOL=1e-10 # squared-length g, m²
V_TOL=1e-9  # derivative of squared-length g, m²/sec
ROOT_MAXFEV=600
ENERGY_LOWER=.8;ENERGY_UPPER=1.05
REF_ENERGY_DEVIATION=.01
COMMON_POSITION_TOL_M=.002
COMMON_CREASE_TOL_DEG=.5

class Model:
    def __init__(self,base):
        assert sha_file(base/"material.npz")==BASELINE_MATERIAL_SHA256
        assert sha_file(base/"dihedral_metric.npz")==BASELINE_STATES_SHA256
        self.be=json.loads((base/"evidence.json").read_text())
        p=dict(self.be["params"]);p["wind"]=tuple(p["wind"])
        self.prm=prm=ClothParams(**p)
        with np.load(base/"material.npz",allow_pickle=False) as z:
            self.rest=z["rest"].copy();self.F=z["faces"].copy();self.E=z["edges"].copy();self.mass=z["mass"].copy()
            self.H=z["hinges"].copy();self.weights=z["metric_weights"].copy();self.q0=z["initial"].copy();pin_ids=z["pin_ids"].copy()
        with np.load(base/"dihedral_metric.npz",allow_pickle=False) as z:
            self.base_P=z["positions"].copy();self.base_V=z["velocities"].copy()
        self.pin=np.zeros(len(self.rest),bool);self.pin[pin_ids]=True
        self.free=np.flatnonzero(~self.pin)
        self.K=self.weights*self.be["calibration"]["metric_scalar_k_N_m_rad"]
        self.c=AngleCloth(self.rest,COLS,ROWS,prm,pinned=self.pin)
        H,w=hinge_topology(self.F,self.rest);assert np.array_equal(H,self.H) and np.array_equal(w,self.weights)
        assert np.array_equal(self.c.area*prm.mass,self.mass) and np.array_equal(self.c.tris,self.F)
        assert np.array_equal(self.q0[self.pin],self.rest[self.pin]) and np.array_equal(self.base_P[0],self.q0)
        self.pt,self.lt=constraint_lists(self.c,"struct");self.ps,self.ls=constraint_lists(self.c,"shear")
        live=~self.pin[self.pt].all(1)
        self.all_hard=self.pt.copy();self.all_L=self.lt.copy()
        self.pt=self.pt[live];self.lt=self.lt[live]
        self.sa=compliance(prm.shear)
        self.M=np.repeat(self.mass[self.free],3);self.Mi=1/self.M
        self.n=len(self.M);self.m=len(self.pt);self.gscale=float(self.lt.mean())
        assert self.n==54 and self.m==30 and self.all_hard.shape==(32,2)
        self.Erest=norm(self.rest[self.E[:,1]]-self.rest[self.E[:,0]]);self.Arest=tear._areas(self.rest,self.F)
        self.guard=ExactGraphGuard(self.F)
    def unpack(self,z):
        q=self.rest.copy();q[self.free]=np.asarray(z).reshape(-1,3);return q
    def pack(self,q):return np.asarray(q)[self.free].ravel()
    def g(self,q):
        d=q[self.pt[:,0]]-q[self.pt[:,1]]
        return .5*(np.sum(d*d,axis=1)-self.lt*self.lt)
    def g_all(self,q):
        d=q[self.all_hard[:,0]]-q[self.all_hard[:,1]]
        return .5*(np.sum(d*d,axis=1)-self.all_L*self.all_L)
    def G(self,q):
        d=q[self.pt[:,0]]-q[self.pt[:,1]]
        G=np.zeros((self.m,len(q),3))
        i=np.arange(self.m)
        G[i,self.pt[:,0]]=d;G[i,self.pt[:,1]]=-d
        return G[:,self.free].reshape(self.m,self.n)
    def F_force(self,q):
        return self.pack(old_force(q,self.ps,self.ls,self.sa)+h_force(q,self.H,self.K))
    def U(self,q):return old_energy(q,self.ps,self.ls,self.sa)+h_energy(q,self.H,self.K)
    def energy(self,q,v):
        kinetic=.5*float(np.sum(self.mass[:,None]*v*v))
        shear=old_energy(q,self.ps,self.ls,self.sa);bend=h_energy(q,self.H,self.K)
        return dict(K=kinetic,U_shear=shear,U_bend=bend,E=kinetic+shear+bend)
    def gram(self,G):
        return (G*self.Mi[None,:])@G.T
    def rank_report(self,G):
        s=np.linalg.svd(G,compute_uv=False);A=self.gram(G)
        return dict(rank=int(np.linalg.matrix_rank(G)),sigma_min=float(s[-1]),sigma_max=float(s[0]),
                    gram_condition=float(np.linalg.cond(A)))
    def preflight(self):
        q=self.q0;G=self.G(q);r=self.rank_report(G)
        if r["rank"]!=self.m:raise ValueError("rank deficient hard constraints at initial state")
        z=self.pack(q);fd=np.empty_like(G)
        for j in range(self.n):
            d=np.zeros_like(z);d[j]=1e-6
            fd[:,j]=(self.g(self.unpack(z+d))-self.g(self.unpack(z-d)))/(2e-6)
        err=float(np.max(abs(fd-G)));assert np.allclose(fd,G,atol=1e-8,rtol=1e-7)
        assert np.max(abs(self.g_all(q)))<G_TOL
        assert self.guard.verify(q,q)["certified"]
        # Retain source energy and measure original force gradient at q0
        # with independent coordinate finite differences (same constitutive law).
        ff=self.F_force(q);fdF=np.empty_like(ff)
        for j in range(self.n):
            d=np.zeros_like(z);d[j]=1e-7
            fdF[j]=-(self.U(self.unpack(z+d))-self.U(self.unpack(z-d)))/(2e-7)
        fe=float(np.max(abs(fdF-ff)));assert np.allclose(fdF,ff,atol=1e-5,rtol=1e-5)
        return dict(free_DOF=self.n,active_hard_constraints=self.m,pinned_only_constraints=2,
                    initial_hard_g_max_m2=float(np.max(abs(self.g_all(q)))),rank=r,
                    hard_jacobian_FD_max_error_m=err,force_FD_max_error_N=fe,initial_energy_J=self.energy(q,np.zeros_like(q)))
    def step(self,q0,v0,h,deadline):
        z0=self.pack(q0);vv0=self.pack(v0);G0=self.G(q0)
        rank0=self.rank_report(G0)
        if rank0["rank"]!=self.m:raise ValueError("rank deficient G0")
        # Tangent predictor only, no extra solver or position projection.
        d=h*vv0+.5*h*h*self.Mi*self.F_force(q0)
        mu0=-np.linalg.solve(self.gram(G0),G0@d)
        d=d+self.Mi*(G0.T@mu0)
        def equations(u):
            if time.monotonic()>=deadline:raise TimeoutError("root evaluation wall budget")
            dq=u[:self.n];mu=u[self.n:];q1=self.unpack(z0+dq)
            qmid=.5*(q0+q1);fmid=self.F_force(qmid)
            r=dq-h*vv0-.5*h*h*self.Mi*fmid-self.Mi*(G0.T@mu)
            return np.r_[r,self.g(q1)/self.gscale]
        sol=root(equations,np.r_[d,mu0],method="hybr",options={"xtol":1e-10,"maxfev":ROOT_MAXFEV,"eps":1e-12})
        u=sol.x;dq=u[:self.n];mu=u[self.n:];q1=self.unpack(z0+dq);fmid=self.F_force(.5*(q0+q1))
        # Reconstruct the actual delta after binary rounding of q1, not
        # the root's separate delta variable.
        da=self.pack(q1)-z0;rq=da-h*vv0-.5*h*h*self.Mi*fmid-self.Mi*(G0.T@mu)
        gg=self.g_all(q1);G1=self.G(q1);rank1=self.rank_report(G1)
        diagnostic=dict(root_success=bool(sol.success),root_status=int(sol.status),root_nfev=int(sol.nfev),root_message=str(sol.message),
                    position_equation_residual_m=float(np.max(abs(rq))),full_hard_g_max_m2=float(np.max(abs(gg))),
                    force_residual_N=float(np.max(abs(self.M*rq/(h*h)))),
                    rank0=rank0,rank1=rank1,midpoint_force_max_N=float(norm(fmid.reshape(-1,3)).max()),
                    midpoint_hard_g_max_m2=float(np.max(abs(self.g_all(.5*(q0+q1))))))
        if not(sol.success and np.isfinite(u).all() and np.max(abs(rq))<=Q_TOL and np.max(abs(gg))<=G_TOL and rank1["rank"]==self.m):
            return None,diagnostic
        # Eq. 3.5.2b,d: p1= D2 Ld + G1^T nu; solve only the normal
        # endpoint impulse which is part of this variational map.
        pstar=self.M*da/h+.5*h*fmid
        nu=-np.linalg.solve(self.gram(G1),G1@(self.Mi*pstar))
        p1=pstar+G1.T@nu
        v1=np.zeros_like(q0);v1[self.free]=(self.Mi*p1).reshape(-1,3)
        tangent=float(np.max(abs(G1@self.pack(v1))))
        diagnostic.update(tangent_residual_m2_s=tangent,
                          endpoint_momentum_residual_kg_m_s=float(np.max(abs(self.M*self.pack(v1)-pstar-G1.T@nu))),
                          first_impulse_max_kg_m_s=float(np.max(abs(G0.T@mu/h))),
                          final_impulse_max_kg_m_s=float(np.max(abs(G1.T@nu))),
                          velocity_discrete_difference_max_m_s=float(norm(v1[self.free]-da.reshape(-1,3)/h).max()))
        if tangent>V_TOL or not np.isfinite(v1).all():return None,diagnostic
        return (q1,v1,mu,nu),diagnostic

def run():
    ap=argparse.ArgumentParser();ap.add_argument("--baseline",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--hz",type=int,choices=(144,288,576),required=True)
    args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    t0=time.monotonic();cpu0=time.process_time();deadline=t0+25
    M=Model(args.baseline);pre=M.preflight()
    print("PREFLIGHT",json.dumps(pre),flush=True)
    h=1/args.hz;N=args.hz//12
    q=M.q0.copy();v=np.zeros_like(q);old=q.copy();P=[q.copy()];V=[v.copy()]
    Mus=[np.zeros(M.m)];Nus=[np.zeros(M.m)];records=[];fail=None;attempt=None
    E0=M.energy(q,v)["E"];iters=[]
    for k in range(N+1):
        e=M.energy(q,v);m=metric(old,q,M.F,M.E,M.Erest,M.Arest);graph=M.guard.verify(old,q)
        theta,_=theta_grad(q[M.H]);ci=crease_ids(M.H)
        pin_error=float(norm(q[M.pin]-M.rest[M.pin]).max())
        gt=float(np.max(abs(M.G(q)@M.pack(v))));ge=float(np.max(abs(M.g_all(q))))
        r=dict(tick=k,time_s=k/args.hz,energy_J=e,energy_ratio=e["E"]/E0,metric=m,graph=graph,pin_error_m=pin_error,
               hard_g_max_m2=ge,tangent_max_m2_s=gt,crease_angles_deg=np.degrees(theta[ci]).tolist(),
               crease_max_abs_deg=float(np.degrees(np.max(abs(theta[ci])))),max_speed_m_s=float(norm(v).max()),
               max_step_m=float(norm(q-old).max()),previous_solve=iters[-1] if iters else None)
        records.append(r)
        if not (np.isfinite(q).all() and np.isfinite(v).all()):fail="nonfinite"
        elif not m["material_gate"]:fail="material gate"
        elif not graph["certified"]:fail="exact projected graph unresolved"
        elif pin_error>.0001:fail="fixed pin"
        elif ge>G_TOL or gt>V_TOL:fail="endpoint hard/tangent residual"
        elif not ENERGY_LOWER<=r["energy_ratio"]<=ENERGY_UPPER:fail="broad energy bound"
        if fail or k==N:break
        if time.monotonic()>=deadline:fail="internal 25s cap";break
        try:
            sol,diag=M.step(q,v,h,deadline)
            if sol is None:fail="root/tangency diagnostic";attempt=diag;break
            q1,v1,mu,nu=sol
        except (ValueError,TimeoutError,np.linalg.LinAlgError) as ex:
            fail=f"fail-closed solver: {ex}";break
        old=q;q=q1;v=v1;P.append(q.copy());V.append(v.copy());Mus.append(mu.copy());Nus.append(nu.copy());iters.append(diag)
    complete=fail is None and len(records)==N+1
    PP=np.asarray(P);VV=np.asarray(V)
    cr=records[::args.hz//144];common=PP[::args.hz//144]
    bp=M.base_P[:len(common)]
    be=M.be["results"]["dihedral_metric"]["records"][:len(common)]
    base_eq=float(be[-1]["energy_ratio_to_initial"])
    true_end=records[-1]["time_s"]
    ref_goal=complete and max(abs(r["energy_ratio"]-1) for r in records)<=REF_ENERGY_DEVIATION
    summary=dict(hz=args.hz,requested_steps=N,actual_steps=len(records)-1,actual_duration_s=true_end,completed=complete,stop_reason=fail,
        energy_within_broad_gate=all(ENERGY_LOWER<=r["energy_ratio"]<=ENERGY_UPPER for r in records),reference_energy_goal_pm1pct_pass=bool(ref_goal),
        initial_energy_J=E0,final_energy_ratio=records[-1]["energy_ratio"],min_energy_ratio=min(r["energy_ratio"] for r in records),
        max_energy_ratio=max(r["energy_ratio"] for r in records),max_hard_g_m2=max(r["hard_g_max_m2"] for r in records),
        max_tangent_m2_s=max(r["tangent_max_m2_s"] for r in records),
        max_position_equation_residual_m=max((x["position_equation_residual_m"] for x in iters),default=None),
        max_force_equation_residual_N=max((x["force_residual_N"] for x in iters),default=None),
        max_gram_condition=max((x["rank1"]["gram_condition"] for x in iters),default=pre["rank"]["gram_condition"]),
        root_nfev_total=sum(x["root_nfev"] for x in iters),root_nfev_max=max((x["root_nfev"] for x in iters),default=0),
        max_edge_bound=max(r["metric"]["material_chord_edge_max_bound"] for r in records),
        min_edge_bound=min(r["metric"]["material_chord_edge_min_bound"] for r in records),
        max_face_bound=max(r["metric"]["material_chord_face_max_bound"] for r in records),
        min_face_bound=min(r["metric"]["material_chord_face_min_bound"] for r in records),
        max_total_area=max(r["metric"]["total_area_ratio"] for r in records),min_total_area=min(r["metric"]["total_area_ratio"] for r in records),
        graph_hold_ticks=[r["tick"] for r in records if not r["graph"]["certified"]],material_hold_ticks=[r["tick"] for r in records if not r["metric"]["material_gate"]],
        max_pin_error_m=max(r["pin_error_m"] for r in records),max_speed_m_s=max(r["max_speed_m_s"] for r in records),
        max_step_m=max(r["max_step_m"] for r in records),
        common_XPBD_duration_s=cr[-1]["time_s"],same_time_XPBD_energy_ratio=base_eq,
        same_time_midpoint_energy_ratio=cr[-1]["energy_ratio"],
        common_XPBD_shape_max_diff_m=float(norm(common-bp).max()),
        motion_actual=window_motion(PP,args.hz),motion_common144=window_motion(common,144),
        integration_audit_wall_s=time.monotonic()-t0,cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez(out/"actual.npz",positions=PP,endpoint_velocities=VV,mu_initial_position_multiplier=np.asarray(Mus),nu_final_momentum_multiplier=np.asarray(Nus))
    report=dict(status="small numerical reference only; material fidelity HOLD",preflight=pre,summary=summary,records=records,failed_attempt=attempt,
        baseline_material_sha256=BASELINE_MATERIAL_SHA256,baseline_states_sha256=BASELINE_STATES_SHA256,
        calibration=M.be["calibration"],rest_sha256=digest(M.rest),mass_sha256=digest(M.mass),params=vars(M.prm),
        tolerances=dict(position_eq_m=Q_TOL,hard_g_m2=G_TOL,tangent_m2_s=V_TOL,broad_energy=[ENERGY_LOWER,ENERGY_UPPER],
                        reference_energy_pm=REF_ENERGY_DEVIATION,common_pos_m=COMMON_POSITION_TOL_M,common_crease_deg=COMMON_CREASE_TOL_DEG),
        actual_npz_sha256=sha_file(out/"actual.npz"))
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps(summary,allow_nan=False),flush=True)
    if attempt:print("FAILED_ATTEMPT",json.dumps(attempt,allow_nan=False),flush=True)
if __name__=="__main__":run()
