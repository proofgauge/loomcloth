"""SC4B: fixed SC3B replay, adding simultaneous finite-horizon material
edge bounds to positive contact velocity projections only. Source t11,
clock, material predictor, exact separation/face gates, and lambda-zero
certified progress remain unchanged. This is a split velocity strain
limiter, not measured constitutive physics or full continuum coupling.
No guarantee beyond this numerical coupon and represented path.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,LinearConstraint,nnls
import probe_sc1 as S
SOURCE={
"probe_sc1.py":"a84bf52e4698e95912f06309116dee3845e907e315d15fcb1ace44dc25825941",
"actual-sc1/OFF-actual.npz":"cb1c471c468684f4b9c02f7f9edc36cf2b043c590e3eac7fbe2a8fa2fd97e3bf",
"actual-sc1/ON-actual.npz":"0694070155d64212595680a5618c72e50a322a876704ce0d9c7cfc0a2385cf0a",
"actual-sc1/evidence.json":"13c4179dc376b7d8663a2b7dc43841f53223768edfc3de7dc3d59af4aff2d4c3"}
START=11;END=17;PREFIX=9;CAP=56.;MAX_EVENTS=4
MIN_PROGRESS=1./4096
REF2={"probe_sc2b.py":"52292a29606e7dd0dadb0a1542e7a8689a8ddeff2643e1f65714e96184d09522","actual-sc2b/actual.npz":"1b2c584244b5d5755c51a33f448c2bb34c735b4db14f01ab061b3386f64443c7","actual-sc2b/evidence.json":"0e9541203f3bf31781bbc45281030780390015c86082e382ca0078b2d7ce8f83"}
REF3={"probe_sc3b.py":"4e119943ec34b466de6315fe6b9025cb0078a01a5e29828dc5cd0e0d2a53ac41","actual-sc3b/actual.npz":"5df65b182cf16f0db9c14bceecfeca2b610526265cd4571a891ee4dd96a9ab49","actual-sc3b/evidence.json":"3a23ccfc04d28a0e1e1efb35374a3b180de8a1443df58df3b270ca036ec3d780"}
H=1/S.HZ;NORMAL_TOL=1e-8;ALMOST=1e-6;DEPTH=12
FTOL=1e-12;MAXITER=30;KKT_REL=1e-8
def chk(q,msg):
    if not q:raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def norm(a):return np.linalg.norm(a,axis=-1)
def checktime(t0):
    chk(time.monotonic()-t0<CAP,"internal wall cap; reserve evidence time")
def load(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def stats(p,v):
    d=np.diff(p,axis=0)*S.HZ;a=np.diff(d,axis=0)*S.HZ;j=np.diff(a,axis=0)*S.HZ
    aa=np.diff(v,axis=0)*S.HZ;jj=np.diff(aa,axis=0)*S.HZ
    def vv(x):
        if not x.size:return None
        m=norm(x);i,k=np.unravel_index(m.argmax(),m.shape)
        return dict(max=float(m[i,k]),p95=float(np.quantile(m,.95)),index=int(i),vertex=int(k))
    return dict(step_m=vv(np.diff(p,axis=0)),speed_secant_m_s=vv(d),accel_secant_m_s2=vv(a),
                jerk_secant_m_s3=vv(j),accel_stored_m_s2=vv(aa),jerk_stored_m_s3=vv(jj))
def simultaneous(v,m,pins,stencils):
    # Minimise kinetic metric distance to pre-impact velocity, subject to
    # all signed unilateral normal velocities including the prescribed
    # pin velocities; use the inequality, not an equality that sticks.
    free=~pins;ids=np.flatnonzero(free);mp=np.repeat(np.sqrt(m[free]),3)
    J=np.zeros((len(stencils),len(m),3))
    for j,r in enumerate(stencils):
        J[j,r["vertices"]]=r["weights"][:,None]*r["normal"]
    Jf=J[:,free].reshape(len(J),-1);Jp=J[:,pins].reshape(len(J),-1)
    B=Jf/mp[None,:];bpin=Jp@v[pins].ravel();rel=Jf@v[free].ravel()+bpin
    chk(np.isfinite(B).all() and np.isfinite(rel).all(),"finite QP normal")
    fixed=np.linalg.norm(B,axis=1)<=1e-14
    chk(not np.any(fixed & (rel < -NORMAL_TOL)),"all-fixed opposed impact constraints")
    # Rows identically zero cannot alter the free minimizer; keep and
    # audit feasibility, assign them zero multiplier.
    good=~fixed;BB=B[good];rr=rel[good]
    if not len(rr):
        return v.copy(),dict(success=True,positive_impulses=0,impulse_norm_Ns=0.,minimum_post_normal_m_s=float(np.min(rel)),
                            dKfree_J=0.,pin_work_J=0.,dissipation_J=0.,kkt_relative=0.,complementarity_J=0.,energy_residual_J=0.)
    sol=minimize(lambda z:.5*float(z@z),np.zeros(B.shape[1]),jac=lambda z:z,
                 method="SLSQP",constraints=[LinearConstraint(BB,-rr,np.inf)],
                 options=dict(maxiter=MAXITER,ftol=FTOL,disp=False))
    chk(bool(sol.success),"simultaneous QP unresolved: "+str(sol.message))
    u=np.asarray(sol.x,float);nrel=rel+B@u
    chk(np.isfinite(u).all() and np.min(nrel)>=-NORMAL_TOL,"post normal feasibility")
    active=(~fixed)&(nrel<=NORMAL_TOL)
    lam=np.zeros(len(J))
    if np.any(active):
        z,nn=nnls(B[active].T,u)
        lam[active]=z
    station=u-B.T@lam;relerr=float(norm(station)/max(1e-12,norm(u)))
    comp=float(np.max(abs(lam*nrel)))
    chk(relerr<=KKT_REL and comp<=1e-12 and np.min(lam)>=0.,"nonnegative KKT/comp certificate")
    w=v.copy();w[free]+= (u/mp).reshape(-1,3)
    chk(np.array_equal(w[pins],v[pins]),"pin velocity altered")
    actual_rel=Jf@w[free].ravel()+bpin
    chk(np.max(abs(actual_rel-nrel))<=NORMAL_TOL and np.min(actual_rel)>=-NORMAL_TOL,"actual normal feasibility")
    dk=.5*float(np.sum(m[free,None]*(w[free]**2-v[free]**2)))
    wp=-float(lam@bpin);dd=-.5*float(u@u);ee=dk-wp-dd
    etol=max(1e-12,1e-8*max(abs(dk),abs(wp),abs(dd)))
    chk(abs(ee)<=etol and dk-wp<=etol,"driver work/dissipation accounting")
    # Momentum change attributable to contact on free vertices; pinned
    # reaction shown separately.  No extra endpoint velocity correction.
    reaction=(Jp.T@lam).reshape(-1,3)
    freeimp=np.sum((m[free,None]*(w[free]-v[free])),axis=0)
    imp_err=float(norm(freeimp+reaction.sum(axis=0)))
    chk(imp_err<=max(1e-12,1e-8*norm(freeimp)),"weighted momentum/reaction")
    return w,dict(success=True,qp_iterations=int(sol.nit),qp_objective=float(sol.fun),
                  constraint_count=len(J),free_dof=B.shape[1],active_count=int(np.sum(active)),
                  positive_impulses=int(np.sum(lam>0)),impulses_Ns=lam.tolist(),impulse_norm_Ns=float(norm(lam)),
                  pre_normal_m_s=rel.tolist(),post_normal_m_s=actual_rel.tolist(),
                  minimum_post_normal_m_s=float(np.min(actual_rel)),kkt_relative=relerr,
                  complementarity_J=comp,dKfree_J=dk,pin_work_J=wp,dissipation_J=dd,energy_residual_J=ee,
                  momentum_reaction_error_Ns=imp_err,maximum_velocity_change_m_s=float(np.max(norm(w-v))))
EDGE_LOW=.92;EDGE_HIGH=1.08
def material_bounds(p,v,E,L,tau):
    e=p[E[:,1]]-p[E[:,0]];ell=norm(e);unit=e/ell[:,None]
    delta=v[E[:,1]]-v[E[:,0]];end=e+tau*delta;upper=EDGE_HIGH*L
    low=np.sum(unit*delta,axis=1)-(EDGE_LOW*L-ell)/tau
    high=(upper**2-norm(end)**2)/(2*tau*upper)
    return low,high,dict(edge_count=len(E),minimum_current_ratio=float(np.min(ell/L)),maximum_current_ratio=float(np.max(ell/L)),
        minimum_projected_endpoint_ratio=float(np.min(np.sum(unit*end,axis=1)/L)),minimum_endpoint_ratio=float(np.min(norm(end)/L)),
        maximum_endpoint_ratio=float(np.max(norm(end)/L)),minimum_lower_g_m_s=float(np.min(low)),minimum_upper_g_m_s=float(np.min(high)),
        violating_lower_edge_ids=np.flatnonzero(low<0).tolist(),violating_upper_edge_ids=np.flatnonzero(high<0).tolist())
def coupled_event(p,v,m,pins,stencils,E,L,tau,evidence):
    # Preserve pure-contact and zero-impulse branches exactly. For a positive
    # contact-only projection that is not in the material feasible set,
    # restart from ORIGINAL v and solve the intersection simultaneously.
    pure,old=simultaneous(v,m,pins,stencils)
    evidence["pure_contact_projection"]=old
    chk(tau>0 and np.isfinite(tau) and len(E)>0 and np.all(L>0),"positive finite horizon and edge lengths")
    ell=norm(p[E[:,1]]-p[E[:,0]])
    chk(np.isfinite(ell).all() and np.all(ell>=EDGE_LOW*L) and np.all(ell<=EDGE_HIGH*L),"current edge ratio outside unchanged bounds")
    lo,hi,oldbound=material_bounds(p,pure,E,L,tau)
    evidence["pure_contact_material_bounds"]=oldbound
    chk(np.isfinite(lo).all() and np.isfinite(hi).all(),"finite reference edge bounds")
    if old["positive_impulses"]==0 or (np.min(lo)>=0. and np.min(hi)>=0.):
        # No material-only response at lambda-zero alerts. Feasible pure
        # contact velocity is the unchanged optimizer on the smaller set.
        why="lambda_zero_SC3B_exact" if old["positive_impulses"]==0 else "inactive_material_fastpath"
        evidence["coupling_branch"]=why
        return pure,{**old,"material_positive_impulses":0,"material_impulse_norm_Ns":0.,
            "material_rhs_work_J":0.,"material_pin_work_J":0.,"all_impulses_count":old["positive_impulses"],"material_bounds":oldbound}
    evidence["coupling_branch"]="joint_restarted_from_preimpact_velocity"
    free=~pins;mp=np.repeat(np.sqrt(m[free]),3);ne=len(E);nc=len(stencils);ndof=mp.size
    Jc=np.zeros((nc,len(m),3),float)
    for k,r in enumerate(stencils):Jc[k,r["vertices"]]=r["weights"][:,None]*r["normal"]
    Jcf=Jc[:,free].reshape(nc,-1);Jcp=Jc[:,pins].reshape(nc,-1)
    # Edge relative velocity operator, signed j-i; full gradients include
    # prescribed pin velocities, only the free entries are optimization DOFs.
    D=np.zeros((ne,3,len(m),3),float);D[np.arange(ne),:,E[:,0],:]=-np.eye(3)
    D[np.arange(ne),:,E[:,1],:]=np.eye(3)
    edge0=p[E[:,1]]-p[E[:,0]];unit=edge0/ell[:,None];U=EDGE_HIGH*L
    lower_rhs=(EDGE_LOW*L-ell)/tau
    flatpins=v[pins].ravel()
    def full(z):
        w=v.copy();w[free]+=(z/mp).reshape(-1,3);return w
    def quantities(z,gradient=True):
        w=full(z);delta=w[E[:,1]]-w[E[:,0]];end=edge0+tau*delta
        gc=Jcf@w[free].ravel()+Jcp@flatpins
        gl=np.sum(unit*delta,axis=1)-lower_rhs
        gu=(U**2-np.einsum("ij,ij->i",end,end))/(2*tau*U)
        g=np.concatenate([gc,gl,gu])
        if not gradient:return g
        JL=np.einsum("ei,eijk->ejk",unit,D)
        JU=-np.einsum("ei,eijk->ejk",end/U[:,None],D)
        fullJ=np.concatenate([Jc,JL,JU],axis=0)
        Jf=fullJ[:,free].reshape(len(g),-1);Jp=fullJ[:,pins].reshape(len(g),-1)
        return g,Jf,Jp
    z0=np.zeros(ndof)
    g0,Jf0,Jp0=quantities(z0)
    # Only structural zero DOF rows may be excluded: an upper row with a
    # zero derivative by chance at this iterate is not necessarily fixed.
    fixedc=norm(Jcf)<=1e-14
    fixededge=pins[E[:,0]]&pins[E[:,1]]
    fixed=np.concatenate([fixedc,fixededge,fixededge]);good=~fixed
    evidence["initial_constraint_g_m_s"]=g0.tolist()
    evidence["fixed_constraint_indices"]=np.flatnonzero(fixed).tolist()
    chk(np.isfinite(g0).all() and np.isfinite(Jf0).all() and np.isfinite(Jp0).all(),"finite coupled constraint rows")
    # A fixed material violation cannot be resolved by free velocity. Do not
    # accept a tolerance-relaxed geometric inequality.
    chk(not np.any(fixed[:nc] & (g0[:nc]<-NORMAL_TOL)) and not np.any(fixed[nc:] & (g0[nc:]<0.)),
        "all-fixed opposed material/contact constraints")
    sol=minimize(lambda z:.5*float(z@z),z0,jac=lambda z:z,method="SLSQP",
        constraints=[dict(type="ineq",fun=lambda z:quantities(z,False)[good],
                          jac=lambda z:(quantities(z)[1]/mp[None,:])[good])],
        options=dict(maxiter=MAXITER,ftol=FTOL,disp=False))
    evidence["joint_optimizer"]=dict(success=bool(sol.success),message=str(sol.message),nit=int(sol.nit),
        objective=float(sol.fun) if np.isfinite(sol.fun) else None)
    chk(bool(sol.success),"joint convex velocity projection unresolved: "+str(sol.message))
    z=np.asarray(sol.x,float);g,Jf,Jp=quantities(z);B=Jf/mp[None,:];w=full(z)
    evidence["joint_trial_velocity"]=w.tolist();evidence["joint_trial_g_m_s"]=g.tolist()
    chk(np.isfinite(z).all() and np.isfinite(g).all() and np.isfinite(B).all() and np.min(g)>=-NORMAL_TOL,"joint velocity feasibility")
    active=good&(g<=NORMAL_TOL);lam=np.zeros(len(g))
    if np.any(active):
        x,_=nnls(B[active].T,z);lam[active]=x
    station=z-B.T@lam;relerr=float(norm(station)/max(1e-12,norm(z)))
    comp=float(np.max(abs(lam*g)))
    # Save raw trial KKT even if guard fails below.
    evidence["joint_trial_kkt"]=dict(relative=relerr,complementarity_J=comp,multiplier_Ns=lam.tolist(),
                                    active_indices=np.flatnonzero(active).tolist())
    chk(relerr<=KKT_REL and comp<=1e-12 and np.min(lam)>=0.,"coupled nonnegative KKT/complementarity certificate")
    chk(np.array_equal(w[pins],v[pins]),"joint pin velocity altered")
    lo,hi,bound=material_bounds(p,w,E,L,tau);evidence["joint_material_bounds"]=bound
    chk(np.isfinite(lo).all() and np.isfinite(hi).all() and np.max(abs(lo-g[nc:nc+ne]))<=NORMAL_TOL
        and np.max(abs(hi-g[nc+ne:]))<=NORMAL_TOL,"actual edge velocity feasibility audit")
    # Energy for BOTH families. Effective rhs for nonlinear upper constraint
    # is evaluated at this actual velocity, not assumed zero.
    dk=.5*float(np.sum(m[free,None]*(w[free]**2-v[free]**2)))
    bpin=Jp@flatpins;beff=Jf@w[free].ravel()+bpin-g
    wp=-float(lam@bpin);dd=-.5*float(z@z)
    mrhs=float(lam[nc:]@beff[nc:]);crhs=float(lam[:nc]@beff[:nc]);compwork=float(lam@g)
    rhswork=mrhs+crhs
    ee=dk-wp-dd-rhswork-compwork
    etol=max(1e-12,1e-8*max(abs(dk),abs(wp),abs(dd),abs(rhswork),abs(compwork)))
    evidence["joint_trial_energy"]=dict(dKfree_J=dk,pin_work_J=wp,material_rhs_work_J=mrhs,contact_rhs_work_J=crhs,
        projection_dissipation_J=dd,complementarity_work_J=compwork,energy_residual_J=ee,
        maximum_effective_material_rhs_m_s=float(np.max(beff[nc:])))
    chk(np.max(beff[nc:])<=NORMAL_TOL and abs(crhs)<=etol and abs(ee)<=etol and dk-wp<=etol and mrhs<=etol,
        "coupled driver/material work and energy accounting")
    reaction=(Jp.T@lam).reshape(-1,3)
    freeimp=np.sum(m[free,None]*(w[free]-v[free]),axis=0)
    imp_err=float(norm(freeimp+reaction.sum(axis=0)))
    chk(imp_err<=max(1e-12,1e-8*norm(freeimp)),"coupled weighted momentum/reaction")
    # Actual continuous material geometry remains an independent hard gate
    # on each subsequently proposed segment (no KKT tolerance substitution).
    lm=lam[nc:];lc=lam[:nc]
    return w,dict(success=True,qp_iterations=int(sol.nit),qp_objective=float(sol.fun),constraint_count=len(g),normal_constraint_count=nc,
        material_edge_count=ne,free_dof=ndof,active_count=int(np.sum(active)),positive_impulses=int(np.sum(lc>0)),
        material_positive_impulses=int(np.sum(lm>0)),all_impulses_count=int(np.sum(lam>0)),impulses_Ns=lc.tolist(),
        material_lower_impulses_Ns=lm[:ne].tolist(),material_upper_impulses_Ns=lm[ne:].tolist(),
        impulse_norm_Ns=float(norm(lc)),material_impulse_norm_Ns=float(norm(lm)),
        pre_normal_m_s=g0[:nc].tolist(),post_normal_m_s=g[:nc].tolist(),minimum_post_normal_m_s=float(np.min(g[:nc])),
        material_lower_g_m_s=g[nc:nc+ne].tolist(),material_upper_g_m_s=g[nc+ne:].tolist(),material_bounds=bound,
        kkt_relative=relerr,complementarity_J=comp,dKfree_J=dk,pin_work_J=wp,
        contact_pin_work_J=-float(lc@bpin[:nc]),material_pin_work_J=-float(lm@bpin[nc:]),
        material_rhs_work_J=mrhs,contact_rhs_work_J=crhs,complementarity_work_J=compwork,dissipation_J=dd,energy_residual_J=ee,
        momentum_reaction_error_Ns=imp_err,maximum_velocity_change_m_s=float(np.max(norm(w-v))))
def coupled_analytic_controls():
    p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    m=np.array([.001,.001,.001]);pins=np.array([False,False,True]);E=np.array([[0,1]]);L=np.array([1.]);tau=.1
    records={}
    for sign,label in ((1.,"compression"),(-1.,"extension")):
        v=np.array([[0.,0.,0.],[0.,0.,0.],[sign,0.,0.]])
        rows=[dict(vertices=np.array([0,2]),weights=np.array([1.,-1.]),normal=np.array([sign,0.,0.]))]
        e={};w,r=coupled_event(p,v,m,pins,rows,E,L,tau,e);records[label]=dict(qp=r,evidence=e)
        chk(e["coupling_branch"]=="joint_restarted_from_preimpact_velocity" and r["positive_impulses"]>0 and r["material_positive_impulses"]>0,
            "analytic overlapping material and normal response")
        target=np.array([sign,.2*sign,sign])
        chk(np.max(abs(w[:,0]-target))<NORMAL_TOL and np.array_equal(w[:,1:],v[:,1:]),"analytic compression/extension v and orthogonal components")
        end=norm((p+tau*w)[E[:,1]]-(p+tau*w)[E[:,0]])[0]
        chk(abs(end-(EDGE_LOW if sign>0 else EDGE_HIGH))<NORMAL_TOL,"analytic endpoint material bound")
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,0.,0.]])
    rows=[dict(vertices=np.array([0,2]),weights=np.array([1.,-1.]),normal=np.array([1.,0.,0.]))]
    pure,rr=simultaneous(v,m,pins,rows);e={}
    w,r=coupled_event(p,v,m,pins,rows,E,L,tau,e)
    chk(rr["positive_impulses"]>0 and np.array_equal(w,pure) and r["material_positive_impulses"]==0 and e["coupling_branch"]=="inactive_material_fastpath",
        "inactive pure contact byte exact")
    # Actual contact on free vertex0; independent pinned edge(1,2) already
    # travels too far during the fixed horizon, cannot be made feasible.
    p2=np.array([[0.,1.,0.],[0.,0.,0.],[1.,0.,0.]])
    v2=np.array([[0.,0.,0.],[0.,0.,0.],[1.,0.,0.]])
    try:coupled_event(p2,v2,m,np.array([False,True,True]),rows,np.array([[1,2]]),L,tau,{})
    except ValueError as ex:chk("all-fixed opposed material/contact" in str(ex),"unexpected analytic pinned failure: "+str(ex))
    else:raise ValueError("all-fixed conflicting edge accepted")
    return dict(compression_extension=records,inactive_positive_contact_byte_exact=True,all_fixed_material_conflict=True)
def analytic_controls():
    # Two overlapping normal stencils with redundant constraint; pin
    # moving in normal direction, same mass metric and no attractions.
    p=np.array([False,False,True]);m=np.array([.001,.001,.001]);v=np.array([[0.,-1.,.2],[0.,-2.,-.1],[0.,.25,0.]])
    rows=[dict(vertices=np.array([0,2]),weights=np.array([1.,-1.]),normal=np.array([0.,1.,0.])),
          dict(vertices=np.array([1,2]),weights=np.array([1.,-1.]),normal=np.array([0.,1.,0.])),
          dict(vertices=np.array([1,0]),weights=np.array([1.,-1.]),normal=np.array([0.,1.,0.])),
          dict(vertices=np.array([0,2]),weights=np.array([1.,-1.]),normal=np.array([0.,1.,0.]))]
    w,r=simultaneous(v,m,p,rows);chk(np.max(abs(w[:,1]-.25))<1e-8 and np.array_equal(w[:,[0,2]],v[:,[0,2]]),"overlap normal/orthogonal untouched")
    chk(r["positive_impulses"]>0 and r["dissipation_J"]<0,"simultaneous impact example")
    v2=np.array([[0.,1.,.2],[0.,2.,-.1],[0.,.25,0.]])
    w2,r2=simultaneous(v2,m,p,rows);chk(np.array_equal(v2,w2) and r2["positive_impulses"]==0,"strict no attraction on separating controls")
    try:simultaneous(v,m,np.ones(3,bool),rows)
    except ValueError:pass
    else:raise ValueError("all-fixed conflict accepted")
    return dict(redundant_overlapping_rows=True,no_attraction=True,all_fixed_conflict=True,record=r)
def normal_stencil(p,v,kind,k,P):
    ix=P[kind][k];dist,a,vec=S.near(p[ix],kind)
    chk(dist>1e-12,"undefined safe-side normal")
    n=vec/dist
    return dict(kind=kind,pair=int(k),vertices=ix,weights=a,normal=n,distance_m=dist,relative_before=float(n@(a@v[ix])))
def proposal(p,v,duration,target,pins):
    q=p+duration*v;q[pins]=target[pins];return q
def choose_threat(p,q,v,F,E,pairs,pidx):
    candidates,total,cells=S.broad(p,q,F,E,pidx)
    hits=[]
    for kind,ids in enumerate(candidates):
        for k in ids:
            ix=pairs[kind][k];A=p[ix];B=q[ix]
            dist,a,vec=S.near(A,kind);chk(dist>1e-12,"zero gap at accepted state")
            rv=float((vec/dist)@(a@v[ix]))
            # Response shell triggers approaching pairs before physical
            # collision. A close nonapproaching pair is not an invitation
            # to push it out to the shell; use strict physical guard for
            # further approach caused by changing finite features.
            threshold=(S.GUARD_NUM/S.GUARD_DEN if dist<=S.RESPONSE+ALMOST and rv>=-NORMAL_TOL else S.RESPONSE)
            hit=S.threat(A,B,kind,threshold)
            if hit is not None:hits.append((float(hit[0]),kind,int(k),threshold))
    hits.sort()
    return hits,total,cells
def accept_segment(p,q,F,E,L,A,pins,start_pos,end_pos,a,b,v,pairs,pidx,outer):
    # Independent old strain + finite topology + exact dyadic full chord
    # acceptance (same function and d guard as SC1). AABB comparison inside.
    mm=S.metric(p,q,F,E,L,A);cc=S.cert(p,q,F,E,pairs,pidx);ff=S.finite_check(q,F)
    truepins=start_pos[pins]+b*(end_pos[pins]-start_pos[pins])
    pin=float(np.max(norm(q[pins]-truepins)))
    integ=float(np.max(norm(q-p-(b-a)*H*v)))
    good=bool(mm["material_gate"] and cc["certified"] and ff["static_finite_pass"] and pin<=S.PIN and integ<=1e-12 and float(np.max(norm(q-p)))<=S.MAXSTEP)
    return dict(outer_tick=outer,fraction_begin=a,fraction_end=b,time_begin_s=(outer-1+a)/S.HZ,
                time_end_s=(outer-1+b)/S.HZ,metric=mm,chord=cc,finite=ff,pin_error_m=pin,integral_error_m=integ,
                step_m=float(np.max(norm(q-p))),passed=good)
def get_step(c,k,initial,F,E,L,A,pins,m,pairs,pidx,started,record,segrows):
    p0=c.pos.copy();v0=c.vel.copy();clock0=c.time
    target=S.driver(initial,k)
    # Same OFF predictor once; preserve source material and ordinary solver.
    S.advance(c,target,False,F,E,pairs,pidx)
    trial=c.pos.copy();predv=c.vel.copy()
    c.pos=p0.copy();c.prev=p0.copy();c.vel=v0.copy();c.time=clock0
    v=(trial-p0)/H
    chk(np.array_equal(v,predv),"OFF predictor velocity recurrence")
    pin_v=v[pins].copy()
    record["trial_positions"]=trial.tolist();record["trial_velocity"]=v.tolist()
    record["events"]=[];record["segments"]=[];record["predictor_internal_clock_s"]=clock0+H
    cur=p0.copy();frac=0.;event_count=0
    while frac<1.:
        checktime(started);remaining=1.-frac
        q=proposal(cur,v,remaining*H,target,pins)
        hits,ncandidate,cells=choose_threat(cur,q,v,F,E,pairs,pidx)
        if not hits:
            row=accept_segment(cur,q,F,E,L,A,pins,p0,target,frac,1.,v,pairs,pidx,k)
            row["hash_candidates_earliest"]=ncandidate;row["hash_cells_earliest"]=cells
            record["segments"].append(row)
            if not row["passed"]:
                record["last_rejected_segment_candidate"]=q.tolist()
                raise ValueError("last segment independent clearance/material/integral failed")
            segrows.append((k,frac,1.,cur.copy(),q.copy(),v.copy()));cur=q;frac=1.;break
        chk(event_count<MAX_EVENTS,"max 4 TOI events reached before outer clock completion")
        lower=hits[0][0]
        chk(0<=lower<=1,"TOI lower interval")
        newfrac=frac+(1.-frac)*lower
        if newfrac>frac:
            p=cur+((newfrac-frac)*H)*v
            p[pins]=p0[pins]+newfrac*(target[pins]-p0[pins])
            row=accept_segment(cur,p,F,E,L,A,pins,p0,target,frac,newfrac,v,pairs,pidx,k)
            row["hash_candidates_earliest"]=ncandidate;row["hash_cells_earliest"]=cells
            record["segments"].append(row)
            if not row["passed"]:
                record["last_rejected_segment_candidate"]=p.tolist()
                raise ValueError("earliest prefix not independently certified")
            segrows.append((k,frac,newfrac,cur.copy(),p.copy(),v.copy()));cur=p;frac=newfrac
        # Earliest interval ties and currently near finite features are
        # solved jointly at the actual safe prefix state.
        sel={(kind,i) for t,kind,i,th in hits if t<=lower+1./2**DEPTH}
        candidates,nt,nc=S.broad(cur,cur,F,E,pidx)
        for kind,ids in enumerate(candidates):
            for i in ids:
                dd,_,_=S.near(cur[pairs[kind][i]],kind)
                if dd<=S.RESPONSE+ALMOST:sel.add((kind,int(i)))
        st=[normal_stencil(cur,v,kind,i,pairs) for kind,i in sorted(sel)]
        oldv=v.copy()
        e=dict(event_index=event_count,outer_fraction=frac,remaining_fraction=1.-frac,earliest_lower_fraction_of_previous_segment=lower,
               normal_count=len(st),exact_prefix_certified=True,driver_velocity_fixed=True,
               active_features=[{**r,"vertices":r["vertices"].tolist(),"weights":r["weights"].tolist(),"normal":r["normal"].tolist()} for r in st])
        # Save attempted contact set even if QP fails.
        record["events"].append(e)
        e["positions_at_event"]=cur.tolist()
        e["velocity_before_event"]=oldv.tolist()
        v,qp=coupled_event(cur,v,m,pins,st,E,L,(1.-frac)*H,e);e["qp"]=qp
        chk(np.array_equal(v[pins],pin_v),"event altered driver")
        e["maximum_postimpulse_velocity_delta_m_s"]=float(np.max(norm(v-oldv)))
        event_count+=1
        e["positions_at_event"]=cur.tolist()
        e["velocity_before_event"]=oldv.tolist();e["velocity_after_event"]=v.tolist()
        if qp["all_impulses_count"]==0:
            # Preserved SC3B rule. A zero-impulse eligibility event is
            # NOT a license to accept the rest of the path. Every candidate
            # is a read-only proposal; choose the largest dyadic fraction
            # which certifies the entire accepted chord and all old gates.
            chk(np.array_equal(v,oldv) and qp["minimum_post_normal_m_s"]>=-NORMAL_TOL and all(r["relative_before"]>=-NORMAL_TOL for r in st),
                "lambda0 but nonclosing/velocity identity not proven")
            chk(qp["kkt_relative"]<=KKT_REL and abs(qp["energy_residual_J"])<=1e-12 and qp["pin_work_J"]==0. and qp["dKfree_J"]==0.,
                "lambda0 KKT/energy/work zero not proven")
            e["certified_progress_candidates"]=[];found=False
            remain=1.-frac
            for power in range(DEPTH+1):
                checktime(started)
                advance_fraction=remain/(2**power)
                if advance_fraction<MIN_PROGRESS and power!=0:break
                # Last short remainder may be consumed only as a whole.
                if advance_fraction<=0.:break
                newfrac=1. if power==0 else frac+advance_fraction
                if newfrac<=frac:break
                pp=cur+((newfrac-frac)*H)*v
                pp[pins]=p0[pins]+newfrac*(target[pins]-p0[pins])
                if newfrac==1.:pp[pins]=target[pins]
                row=accept_segment(cur,pp,F,E,L,A,pins,p0,target,frac,newfrac,v,pairs,pidx,k)
                row["progress_dyadic_power"]=power
                row["no_impulse_progress"]=True
                e["certified_progress_candidates"].append(row)
                if row["passed"]:
                    e["certified_progress_chosen"]=dict(fraction_begin=frac,fraction_end=newfrac,power=power,duration_s=(newfrac-frac)*H,
                        velocity_byte_exact=True,contact_work_J=0.)
                    record["segments"].append(row)
                    segrows.append((k,frac,newfrac,cur.copy(),pp.copy(),v.copy()))
                    cur=pp;frac=newfrac;found=True;break
            chk(found,"no eligible physically certified nonzero dyadic progress")
            continue
        chk(qp["all_impulses_count"]>0 and e["maximum_postimpulse_velocity_delta_m_s"]>1e-12,"nonzero coupled impulse without velocity progress")
        e["material_only_response"]=bool(qp["positive_impulses"]==0 and qp["material_positive_impulses"]>0)
        # Contact is instantaneous; no positional movement or extra
        # material solve. Remaining physical source time must be consumed.
    chk(frac==1. and np.array_equal(cur[pins],target[pins]),"outer clock/pin endpoint")
    outer=S.metric(p0,cur,F,E,L,A);cproof=S.cert(p0,cur,F,E,pairs,pidx);ff=S.finite_check(cur,F)
    step=float(np.max(norm(cur-p0)))
    record["outer_metric"]=outer;record["outer_chord"]=cproof;record["outer_finite"]=ff
    record["outer_step_m"]=step;record["outer_candidate"]=cur.tolist();record["outer_velocity"]=v.tolist()
    chk(outer["material_gate"] and cproof["certified"] and ff["static_finite_pass"] and step<=S.MAXSTEP,"outer chord/strain/step gate")
    # Sum accepted actual segment integrals matches source endpoint.
    delta=sum((b-a)*H*vv for tk,a,b,p,q,vv in segrows if tk==k)
    integ=float(np.max(norm(cur-p0-delta)))
    chk(integ<=1e-12,"outer piecewise velocity displacement integral")
    record["outer_integral_error_m"]=integ;record["outer_event_count"]=event_count
    record["outer_velocity_secant_difference_m_s"]=float(np.max(norm(v-(cur-p0)/H)))
    c.pos=cur;c.prev=p0;c.vel=v;c.time=clock0+H
    record["clock_error_s"]=abs(c.time-k/S.HZ)
    chk(record["clock_error_s"]<=1e-10,"outer source clock")
    record["passed"]=True
    return cur.copy(),v.copy()
def run(root,out):
    started=time.monotonic();cpu=time.process_time();out.mkdir(parents=True,exist_ok=False)
    status=None;unit=None;rec=[];seg=[];states=[];vels=[];extra={}
    passed=False
    try:
        for path,h in SOURCE.items():chk(sha(root/path)==h,"fixed SC1 source mismatch "+path)
        old=load(root/"actual-sc1/ON-actual.npz");off=load(root/"actual-sc1/OFF-actual.npz")
        evidence=json.loads((root/"actual-sc1/evidence.json").read_text())
        chk(np.array_equal(old["positions"][:START+1],off["positions"][:START+1]) and np.array_equal(old["velocities"][:START+1],off["velocities"][:START+1]),"saved prefix identity")
        chk(evidence["off_negative"]["tick"]==12 and evidence["cases"]["OFF"]["records"][13]["finite"]["strict_crossings"]==7,"fixed OFF negative")
        refpath=root.parent/"sc2b-toi-impulse"
        for p,h in REF2.items():chk(sha(refpath/p)==h,"SC2B fixed comparison mismatch "+p)
        ref2=load(refpath/"actual-sc2b/actual.npz")
        chk(np.array_equal(ref2["ticks"],np.arange(9,13)),"SC2B actual tick range")
        refpath3=root.parent/"sc3b-certified-progress"
        for p,h in REF3.items():chk(sha(refpath3/p)==h,"SC3B fixed comparison mismatch "+p)
        ref3=load(refpath3/"actual-sc3b/actual.npz")
        chk(np.array_equal(ref3["ticks"],np.arange(9,13)),"SC3B actual tick range")
        unit=dict(previous=analytic_controls(),coupled=coupled_analytic_controls())
        c,R,P0,pins,F,E,L,A,pairs,pidx=S.make()
        chk(len(E)==86,"frozen full triangle edge count")
        m=c.area*c.params.mass
        for key,arr in (("rest",R),("initial",P0),("faces",F),("edges",E),("pins",np.flatnonzero(pins)),("mass",m)):
            chk(np.array_equal(old[key],arr) and np.array_equal(off[key],arr),"same material/mesh/"+key)
        c.pos=old["positions"][START].copy();c.prev=old["positions"][START-1].copy()
        c.vel=old["velocities"][START].copy();c.time=START/S.HZ
        states=[p.copy() for p in old["positions"][PREFIX:START+1]]
        vels=[v.copy() for v in old["velocities"][PREFIX:START+1]]
        for k in range(START+1,END+1):
            checktime(started);record=dict(tick=k,passed=False)
            rec.append(record)
            try:
                p,v=get_step(c,k,P0,F,E,L,A,pins,m,pairs,pidx,started,record,seg)
                if k==12:
                    chk(np.array_equal(record["trial_positions"],off["positions"][12]) and np.array_equal(record["trial_velocity"],off["velocities"][12]),"initial OFF candidate byte parity")
                    chk(np.array_equal(p,ref2["positions"][3]) and np.array_equal(v,ref2["velocities"][3]),"SC2B tick12 actual pos/vel byte mismatch")
                    record["SC2B_tick12_exact"]=True
                    chk(np.array_equal(p,ref3["positions"][3]) and np.array_equal(v,ref3["velocities"][3]),"SC3B tick12 actual pos/vel byte mismatch")
                    chk(all(e.get("coupling_branch")=="inactive_material_fastpath" for e in record["events"]),"SC3B inactive tick12 prediction failed")
                    record["SC3B_tick12_exact"]=True
                # The k=12 display step from source tick6 remains unchanged
                # except the tested contact trajectory.
                if k%6==0:
                    prev=old["positions"][k-6] if k-6<=START else states[k-6-PREFIX]
                    record["display_step_m"]=float(np.max(norm(p-prev)))
                    chk(record["display_step_m"]<=S.MAXDISPLAY,"display step gate")
                states.append(p);vels.append(v)
                print("ACCEPTED",k,"event_count",record["outer_event_count"],"wall",time.monotonic()-started,flush=True)
            except (RuntimeError,ValueError,FloatingPointError,AssertionError) as ex:
                record["passed"]=False;record["failure"]=str(ex);status="tick "+str(k)+": "+str(ex);break
        pl=np.asarray(states);vl=np.asarray(vels);n=len(pl);last=PREFIX+n-1
        oldstat=stats(old["positions"][PREFIX:last+1],old["velocities"][PREFIX:last+1])
        offstat=stats(off["positions"][PREFIX:last+1],off["velocities"][PREFIX:last+1])
        newstat=stats(pl,vl)
        motion_pass=bool(last==END and all(newstat[key]["max"]<oldstat[key]["max"] for key in ("accel_secant_m_s2","jerk_secant_m_s3")))
        impulses=sum(e.get("qp",{}).get("positive_impulses",0) for r in rec for e in r.get("events",[]))
        material_impulses=sum(e.get("qp",{}).get("material_positive_impulses",0) for r in rec for e in r.get("events",[]))
        passed=bool(status is None and last==END and all(r["passed"] for r in rec) and motion_pass and impulses>0 and material_impulses>0)
        if status is None and not passed:status="full small-window motion improvement, contact response or acceptance absent"
        extra=dict(accepted_last_tick=last,completed_window=last==END,motion_improved=motion_pass,actual_nonzero_impulses=impulses,
                   actual_nonzero_material_impulses=material_impulses,
                   old_SC1_ON_same_prefix_window_motion=oldstat,old_SC1_OFF_same_prefix_window_motion=offstat,SC4B_same_window_motion=newstat,
                   exact_OFF_negative_saved_tick12=evidence["off_negative"])
    except (ValueError,RuntimeError,FloatingPointError,AssertionError) as ex:
        status="preflight HOLD: "+str(ex);passed=False
    data=out/"actual.npz"
    # Store accepted outer samples, and accepted event-prefix segments even
    # if the final outer step is held. Nothing is filled/truncated falsely.
    p=np.asarray(states);v=np.asarray(vels)
    kw=dict(positions=p,velocities=v,ticks=np.arange(PREFIX,PREFIX+len(p)),
            segment_outer_tick=np.asarray([a[0] for a in seg]),segment_fractions=np.asarray([[a[1],a[2]] for a in seg]),
            segment_start=np.asarray([a[3] for a in seg]),segment_end=np.asarray([a[4] for a in seg]),segment_velocity=np.asarray([a[5] for a in seg]))
    if "R" in locals():kw.update(rest=R,initial=P0,faces=F,edges=E,pins=np.flatnonzero(pins),mass=m)
    np.savez(data,**kw)
    report=dict(status="SC4B SMALL COUPLED VELOCITY SCREEN ONLY; FULL NATURAL CLOTH HOLD",numeric_pass=passed,stop_reason=status,unit=unit,
                fixed_source=SOURCE,fixed_sc2b_source=REF2,fixed_sc3b_source=REF3,source_script_sha256=sha(__file__),actual_sha256=sha(data),
                old_finite_fast_blob=S.FA,old_finite_scalar_blob=S.FS,
                declared=dict(start_tick=START,end_tick=END,motion_prefix=PREFIX,hz=S.HZ,one_predictor_per_outer=True,
                              material=vars(S.params()),max_events_per_outer=MAX_EVENTS,qp_maxiter=MAXITER,qp_ftol=FTOL,kkt_relative=KKT_REL,
                              normal_speed_tolerance_m_s=NORMAL_TOL,minimum_progress_outer_fraction=MIN_PROGRESS,maximum_no_impulse_dyadic_depth=DEPTH,
                              max_response_rounds_combined=MAX_EVENTS,only_change="positive contact velocity projection coupled to all86 triangle-edge finite-horizon lower linear and upper convex bounds; original lambda-zero progress unchanged",
                              edge_lower_ratio=EDGE_LOW,edge_upper_ratio=EDGE_HIGH,material_edge_count=86,
                              physical_continuum_claim=False,strict_independent_face_area_gate=True,thickness_m_ours=S.D,response_trigger_m=S.RESPONSE,
                              guard_m=S.GUARD_NUM/S.GUARD_DEN,friction=0.,restitution=0.,positional_contact_patch=False,endpoint_velocity_kick=False,
                              driver="linear chord of actual original tick endpoints, pin exact; full time consumed",
                              outer_and_subchord_gate=True,no_retune_or_retry=True,cpu_thread_count=1,wall_cap_s=60.),
                records=rec,accepted_prefix_segments=len(seg),summary=extra,wall_s=time.monotonic()-started,cpu_s=time.process_time()-cpu,
                maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="records"},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
