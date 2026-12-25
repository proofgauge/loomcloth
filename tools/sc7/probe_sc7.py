"""SC7 separate certificate-first tail event comparator using frozen SC6 solver.
Same predictor, contact impulses, material law, exact edges, contact guard,
clock, steps, motion and physical face/total thresholds. Start-normal
projected lower bound remains logged but is not independent true norm-area.
This separate research comparison does not change original SC5C or any
production check; old projected failure is never relabelled an old pass.
Additional exact full-chord true face area and thin shared-simplex incidence.
No render, no curtain, no integration or full-quality claim.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,LinearConstraint,nnls
import probe_sc1 as S
import probe_sc5c_units as U
import face_exact as FX
import shared_incidence as SI
COMPARE_SHA={
"sc5c-material-contact-actual/probe_sc5c_actual.py":"56d47160fb27bb2fa1963cd2152c5dcceaad5b2219b9b9a794ee0102de3697ae",
"sc5c-material-contact-actual/actual-sc5c/actual.npz":"d6c04bdb23e3caede940d01edd8672cb5b2d67a05c389a9fd918538b8da0696a",
"sc5c-material-contact-actual/actual-sc5c/evidence.json":"7956ffd3413a4d99b86a0a0377ca7a7dcc08a8a5118fa0afaea8a4240a67cef6",
"face-invariant-certificate/face_exact.py":"0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57",
"face-invariant-certificate/test_face_exact.py":"32b180361fa16a944ec51edd690f8df3c1194bfcb93a36b642ed2c8551cf2f4f",
"sc6-invariant-shared-incidence/shared_incidence.py":"751034a67386e303a905995d3798dc3ace7a718d7c6377df519e629e578bec94",
"sc6-invariant-shared-incidence/saved-audit.json":"3725d129346786e485d0438ee4a471c9c1a8b3ae471744f7831abff188421bfe"}
RUNTIME_SHA={
"loomcloth.physics":"0e16909251bc74da13374c8ad7d379676ee2c11d70fdff254556c48ab2a70f34",
"loomcloth.render":"322b1c549ed2b8d0bfa962a593473023283b1648cc187d1e440a7287a7720c15",
"loomcloth.tear":"b52af0cd4ae8dfeece26953d90cde86a9dfc832516933cd784185472826e2290",
"probe_b0_loomcloth":"4c572eb90614b05912a202a5dce24543ac0ae7d0aaec0c02af66fcbd56824cb7",
"diagnose_finite_triangle_fast":"b3b010dc41df0c64a4dde5ee300f9543a542fe3c5df7826330482533615a538d",
"diagnose_finite_triangle_contact":"4d18e844a43f712cf02bcd8c526964feadf31f701bad8fd9ca181d2dd6d27816",
"tear_quality_contract":"f53e964567faf93b4e2e0a425786a43fc31351efd81c07893a8733470014893e"}
SC6_SOURCE_SHA="665c100ac8c54432e60a1acf5731fbecf674b5d6047013c6d85a60702082be3d"
SC6_DATA_SHA="9caaa563487e90adc1a107958fd2f4d6ab91778afcccebc03232eda4c98b85b1"
SC6_EVIDENCE_SHA="dd077c03511ec94b84fea63fee1370b29796028fffb8111e34c2b00c80c40264"
SC6_TAIL_BYTES_SHA="666e7a5865af605472ee771f021e99865b4388a06d72e0642386dc37d131a865"
PRIOR_SC6=None
PRIOR_SC6_DATA=None
def allow_tail(hits,tail,outer):
    # This is a different event policy: only a fully certified no-contact
    # path can consume the remaining time, not an extra collision impulse.
    return bool(hits and all(x[3]==S.RESPONSE for x in hits) and
        tail["passed"] and tail["metric"]["material_gate"] and
        outer["passed"] and outer["metric"]["material_gate"])
def check_sc6_known_prefix(record,segrows,q):
    old=PRIOR_SC6["records"][-1]
    chk(record["tick"]==14 and len(record["events"])==4 and len(segrows)==9,"SC6 t14 frozen prefix counts")
    for k in ("trial_positions","trial_velocity"):
        chk(np.array_equal(np.asarray(record[k],float).view(np.uint64),np.asarray(old[k],float).view(np.uint64)),"SC6 prefix predictor bytes")
    for a,b in zip(record["events"],old["events"],strict=True):
        for key in ("event_index","outer_fraction","remaining_fraction","earliest_lower_fraction_of_previous_segment","active_features","coupling_branch","qp","certified_progress_chosen"):
            chk(a.get(key)==b.get(key),"SC6 event mismatch "+key)
        for key in ("positions_at_event","velocity_before_event","velocity_after_event"):
            chk(np.array_equal(np.asarray(a[key],float).view(np.uint64),np.asarray(b[key],float).view(np.uint64)),"SC6 event bytes "+key)
        if "joint" in b:chk(a["joint"]["trace_sha256"]==b["joint"]["trace_sha256"],"SC6 joint trace hash mismatch")
    for j,row in enumerate(segrows):
        k,a,b,p0,p1,v=row
        chk(k==PRIOR_SC6_DATA["segment_outer_tick"][j] and np.array_equal(np.array([a,b]).view(np.uint64),PRIOR_SC6_DATA["segment_fractions"][j].view(np.uint64)),"SC6 prefix fraction")
        for x,key in ((p0,"segment_start"),(p1,"segment_end"),(v,"segment_velocity")):
            chk(np.array_equal(x.view(np.uint64),PRIOR_SC6_DATA[key][j].view(np.uint64)),"SC6 held prefix bytes "+key)
    chk(hashlib.sha256(q.tobytes()).hexdigest()==SC6_TAIL_BYTES_SHA,"SC6 frozen unconsumed proposal bytes")
    record["SC6_original_prefix_exact"]=True
SHARED=None
PRIOR_SC5C=None
PRIOR_DATA=None
def validate_original_events_and_prefix(record,segrows,outer,rejected_candidate=None):
    # All old completed prefix pieces and event responses must be byte
    # identical before the first prospective disagreement. A different
    # predictor, TOI or dyadic choice is not this comparison.
    old=PRIOR_SC5C["records"][outer-12]
    for key in ("trial_positions","trial_velocity"):
        chk(np.array_equal(np.asarray(record[key],float).view(np.uint64),
                           np.asarray(old[key],float).view(np.uint64)),"SC5C predictor prefix byte mismatch")
    chk(len(record["events"])==len(old["events"]),"SC5C event count before first disagreement")
    for a,b in zip(record["events"],old["events"],strict=True):
        for key in ("event_index","outer_fraction","remaining_fraction","earliest_lower_fraction_of_previous_segment","active_features","coupling_branch","qp","certified_progress_chosen"):
            chk(a.get(key)==b.get(key),"SC5C event prefix mismatch: "+key)
        for key in ("positions_at_event","velocity_before_event","velocity_after_event"):
            chk(np.array_equal(np.asarray(a[key],float).view(np.uint64),
                               np.asarray(b[key],float).view(np.uint64)),"SC5C event array byte mismatch: "+key)
        if "joint" in b:chk(a["joint"]["trace_sha256"]==b["joint"]["trace_sha256"],"SC5C trace hash mismatch")
    expected=np.flatnonzero(PRIOR_DATA["segment_outer_tick"]<=outer)
    chk(len(segrows)==len(expected),"SC5C accepted prefix segment count")
    for row,j in zip(segrows,expected,strict=True):
        k,a,b,p,q,v=row
        chk(k==PRIOR_DATA["segment_outer_tick"][j] and np.array_equal(np.asarray([a,b]).view(np.uint64),PRIOR_DATA["segment_fractions"][j].view(np.uint64)),"SC5C accepted fraction parity")
        for src,key in ((p,"segment_start"),(q,"segment_end"),(v,"segment_velocity")):
            chk(np.array_equal(src.view(np.uint64),PRIOR_DATA[key][j].view(np.uint64)),"SC5C accepted prefix bytes "+key)
    if rejected_candidate is not None:
        chk(np.array_equal(rejected_candidate.view(np.uint64),np.asarray(old["last_rejected_segment_candidate"],float).view(np.uint64)),"SC5C rejected remainder byte mismatch")
    record["SC5C_original_prefix_exact"]=True
def comparison_area(R,p,q,F,old,started):
    checktime(started)
    face=[FX.certify_face(R[f],p[f],q[f]) for f in F]
    total,lo,hi=FX.certify_total_endpoint(R,q,F)
    # Keep all old non-lower-projection float checks, PLUS exact edge/total/
    # true area; no reinterpretation of the old projected flag.
    legacy_other=bool(old["material_chord_edge_min_bound"]>=.92 and
        old["material_chord_edge_max_bound"]<=1.08 and
        old["material_chord_face_max_bound"]<=1.08 and .98<=old["total_area_ratio"]<=1.02)
    try:
        adj=SI.audit(SHARED,"represented_chord",p,q,F,started+CAP)
    except (TimeoutError,ValueError,ArithmeticError) as exc:
        adj={"passed":False,"reason":str(exc)}
    checktime(started)
    def rational(x):return None if x is None else str(x)
    fmin=min((f.lower_sq for f in face if f.lower_sq is not None),default=None)
    fmax=max((f.upper_sq for f in face if f.upper_sq is not None),default=None)
    ok=legacy_other and len(face)==48 and all(f.status=="PASS" for f in face) and total=="PASS" and adj["passed"]
    return dict(passed=bool(ok),old_projected_material_gate=bool(old["material_gate"]),
        legacy_other_float_gates=legacy_other,face_count=len(face),
        exact_true_area_squared_lower_bound=rational(fmin),exact_true_area_squared_upper_bound=rational(fmax),
        true_area_ratio_lower_bound=None if fmin is None else math.sqrt(float(fmin)),
        true_area_ratio_upper_bound=None if fmax is None else math.sqrt(float(fmax)),
        faces=[dict(status=x.status,lower_sq=rational(x.lower_sq),upper_sq=rational(x.upper_sq),
                    leaves=x.leaves,reason=x.reason) for x in face],
        exact_total_endpoint_status=total,exact_total_low=rational(lo),exact_total_high=rational(hi),
        shared_thin_incidence=adj)

SOURCE={
"probe_sc1.py":"a84bf52e4698e95912f06309116dee3845e907e315d15fcb1ace44dc25825941",
"actual-sc1/OFF-actual.npz":"cb1c471c468684f4b9c02f7f9edc36cf2b043c590e3eac7fbe2a8fa2fd97e3bf",
"actual-sc1/ON-actual.npz":"0694070155d64212595680a5618c72e50a322a876704ce0d9c7cfc0a2385cf0a",
"actual-sc1/evidence.json":"13c4179dc376b7d8663a2b7dc43841f53223768edfc3de7dc3d59af4aff2d4c3"}
START=11;END=17;PREFIX=9;CAP=56.;MAX_EVENTS=4
MIN_PROGRESS=1./4096
REF2={"probe_sc2b.py":"52292a29606e7dd0dadb0a1542e7a8689a8ddeff2643e1f65714e96184d09522","actual-sc2b/actual.npz":"1b2c584244b5d5755c51a33f448c2bb34c735b4db14f01ab061b3386f64443c7","actual-sc2b/evidence.json":"0e9541203f3bf31781bbc45281030780390015c86082e382ca0078b2d7ce8f83"}
REF3={"probe_sc3b.py":"4e119943ec34b466de6315fe6b9025cb0078a01a5e29828dc5cd0e0d2a53ac41","actual-sc3b/actual.npz":"5df65b182cf16f0db9c14bceecfeca2b610526265cd4571a891ee4dd96a9ab49","actual-sc3b/evidence.json":"3a23ccfc04d28a0e1e1efb35374a3b180de8a1443df58df3b270ca036ec3d780"}
REFUNIT={"probe_sc5c_units.py":"ba11d070474a8e9b6cf838d347abbc255d38b9dd23942125748a4e8b19ad52a6","actual-units/evidence.json":"33b0d8c4f0295065135e20b21e78ced72a007280f94016cbcf2528d435ccec52"}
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
def exact_edge_chord(p,q,E,L):
    proofs=[U.exact_squared_edge(p,q,e,l) for e,l in zip(E,L)]
    return dict(passed=all(x["exact_binary_pass"] and x["exact_decimal_pass"] for x in proofs),
                edge_count=len(E),binary_pass=all(x["exact_binary_pass"] for x in proofs),
                decimal_pass=all(x["exact_decimal_pass"] for x in proofs),edges=proofs)
def material_screen(p,v,E,L,tau,target,pins):
    e0=p[E[:,1]]-p[E[:,0]];ell=norm(e0);n0=e0/ell[:,None]
    dvd=v[E[:,1]]-v[E[:,0]];end=e0+tau*dvd;upper=U.HIGH*L
    lo=np.sum(n0*dvd,axis=1)-(U.LOW*L-ell)/tau
    hi=(upper**2-np.einsum("ij,ij->i",end,end))/(2*tau*upper)
    q=proposal(p,v,tau,target,pins)
    proof=exact_edge_chord(p,q,E,L)
    chk(np.isfinite(lo).all() and np.isfinite(hi).all(),"finite pure projected material rows")
    return dict(passed=bool(np.min(lo)>=0. and np.min(hi)>=0. and proof["passed"]),
                lower_g_m_s=lo.tolist(),upper_g_m_s=hi.tolist(),minimum_lower_g_m_s=float(np.min(lo)),
                minimum_upper_g_m_s=float(np.min(hi)),exact_driver_endpoint_chord=proof)
def coupled_actual(cur,v,m,pins,st,E,L,tau,target,started,e,trace_path):
    # Keep source SC3B pure-contact solve verbatim ONLY to decide the
    # established inactive/zero impulse fast path and preserve its bytes.
    # A positive infeasible material reference is NOT accepted or applied;
    # the coupled Dykstra search starts from original v, never from pure.
    pure,old=simultaneous(v,m,pins,st)
    e["pure_contact_projection"]=old
    chk(len(E)==86 and tau>0 and np.isfinite(tau),"all source edges and positive actual horizon")
    if old["positive_impulses"]==0:
        e["coupling_branch"]="lambda_zero_SC3B_exact"
        return pure,{**old,"material_positive_impulses":0,"all_impulses_count":0,"material_impulse_norm_Ns":0.,
                      "material_rhs_work_J":0.,"material_pin_work_J":0.}
    screen=material_screen(cur,pure,E,L,tau,target,pins)
    e["pure_contact_material_screen"]=screen
    if screen["passed"]:
        e["coupling_branch"]="inactive_material_fastpath"
        return pure,{**old,"material_positive_impulses":0,"all_impulses_count":old["positive_impulses"],
                      "material_impulse_norm_Ns":0.,"material_rhs_work_J":0.,"material_pin_work_J":0.}
    e["coupling_branch"]="joint_dykstra_from_preimpact_velocity"
    d=U.case(cur,v,m,pins,E,L,st,tau=tau)
    joint=dict(trace_file=trace_path.name,cycles=0,passed=False,
               fixed_driver_target=target[pins].tolist(),horizon_s=tau,unit_verified_solver_sha256=sha(U.__file__))
    e["joint"]=joint
    result=None
    try:
        with trace_path.open("x") as trace:
            prepared=U.prep(d,joint);y=np.zeros(len(prepared[1]));sets=prepared[-1]
            baseline=U.audit(d,prepared,y);joint["original_initial_audit"]=baseline
            # Fixed pinned-only rows never change and retain their exact
            # original geometric limits on the actual driver chord.
            fixedproof=exact_edge_chord(cur,proposal(cur,v,tau,target,pins),E,L)
            for j,edge in enumerate(E):
                if np.all(pins[edge]):
                    a=fixedproof["edges"][j]
                    chk(a["exact_binary_pass"] and a["exact_decimal_pass"],"fixed old exact actual driver material contradiction")
            U.tighten(d,prepared,joint)
            for cycle_index in range(1,U.MAX_CYCLES+1):
                checktime(started)
                delta=U.cycle(y,sets);r=U.audit(d,prepared,y)
                r["cycle"]=cycle_index;r["correction_change_squared_J"]=delta
                # The represented driver endpoint overrides p+tau*v for
                # pins. Actual full-horizon edge proof is additional to
                # the unit solver's reconstructed velocity certificate.
                if r["passed"]:
                    actual_q=proposal(cur,r["velocity"],tau,target,pins)
                    r["actual_driver_endpoint_exact_edge"]=exact_edge_chord(cur,actual_q,E,L)
                    r["passed"]=bool(r["actual_driver_endpoint_exact_edge"]["passed"])
                trace.write(json.dumps(r,default=U.pack,allow_nan=False)+"\n");trace.flush()
                joint["last_attempt"]=r;joint["cycles"]=cycle_index
                if r["passed"]:result=r;break
            chk(result is not None,"512 cycles without full Dykstra primal/dual/KKT/material/energy actual endpoint certificate")
    finally:
        if trace_path.exists():joint["trace_sha256"]=sha(trace_path)
    r=result;w=np.asarray(r["velocity"],float);nc=len(st);ne=len(E)
    lm=np.asarray(r["lambda_Ns"][nc:],float);lc=np.asarray(r["lambda_Ns"][:nc],float)
    chk(np.array_equal(w[pins],v[pins]),"Dykstra pin velocity altered")
    joint["passed"]=True
    return w,dict(success=True,qp_iterations=r["cycle"],qp_objective=r["objective_J"],constraint_count=nc+2*ne,
        normal_constraint_count=nc,material_edge_count=ne,free_dof=len(prepared[1]),positive_impulses=int(np.sum(lc>0)),
        material_positive_impulses=int(np.sum(lm>0)),all_impulses_count=int(np.sum(np.asarray(r["lambda_Ns"])>0)),
        impulses_Ns=lc.tolist(),material_lower_impulses_Ns=lm[:ne].tolist(),material_upper_impulses_Ns=lm[ne:].tolist(),
        impulse_norm_Ns=float(norm(lc)),material_impulse_norm_Ns=float(norm(lm)),
        pre_normal_m_s=baseline["g_m_s"][:nc].tolist(),post_normal_m_s=r["g_m_s"][:nc].tolist(),
        minimum_post_normal_m_s=float(np.min(r["g_m_s"][:nc])),kkt_relative=r["kkt_relative"],
        primal_dual_gap_J=r["primal_dual_gap_J"],complementarity_J=r["complementarity_J"],dKfree_J=r["dKfree_J"],
        pin_work_J=r["pin_work_J"],contact_pin_work_J=r["contact_pin_work_J"],material_pin_work_J=r["material_pin_work_J"],
        contact_rhs_work_J=r["contact_rhs_work_J"],material_rhs_work_J=r["material_rhs_work_J"],
        complementarity_work_J=r["complementarity_work_J"],dissipation_J=r["dissipation_J"],energy_residual_J=r["energy_residual_J"],
        momentum_reaction_error_Ns=r["momentum_reaction_residual_Ns"],maximum_velocity_change_m_s=float(np.max(norm(w-v))))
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
def accept_segment(p,q,R,F,E,L,A,pins,start_pos,end_pos,a,b,v,pairs,pidx,outer,started):
    # Independent old strain + finite topology + exact dyadic full chord
    # acceptance (same function and d guard as SC1). AABB comparison inside.
    mm=S.metric(p,q,F,E,L,A);cc=S.cert(p,q,F,E,pairs,pidx);ff=S.finite_check(q,F)
    truepins=start_pos[pins]+b*(end_pos[pins]-start_pos[pins])
    pin=float(np.max(norm(q[pins]-truepins)))
    integ=float(np.max(norm(q-p-(b-a)*H*v)))
    exact_edges=exact_edge_chord(p,q,E,L)
    cmp=comparison_area(R,p,q,F,mm,started)
    good=bool(cmp["passed"] and exact_edges["passed"] and cc["certified"] and ff["static_finite_pass"] and pin<=S.PIN and integ<=1e-12 and float(np.max(norm(q-p)))<=S.MAXSTEP)
    return dict(outer_tick=outer,fraction_begin=a,fraction_end=b,time_begin_s=(outer-1+a)/S.HZ,
                time_end_s=(outer-1+b)/S.HZ,metric=mm,comparison_area=cmp,exact_edge_chord=exact_edges,chord=cc,finite=ff,pin_error_m=pin,integral_error_m=integ,
                step_m=float(np.max(norm(q-p))),passed=good)
def get_step(c,k,initial,R,F,E,L,A,pins,m,pairs,pidx,started,record,segrows,out):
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
            row=accept_segment(cur,q,R,F,E,L,A,pins,p0,target,frac,1.,v,pairs,pidx,k,started)
            row["hash_candidates_earliest"]=ncandidate;row["hash_cells_earliest"]=cells
            record["segments"].append(row)
            if k==13:
                validate_original_events_and_prefix(record,segrows,k,q)
                chk(row["metric"]["material_gate"] is False,"expected first legacy projected HOLD")
            if not row["passed"]:
                record["last_rejected_segment_candidate"]=q.tolist()
                raise ValueError("last segment independent clearance/material/integral failed")
            segrows.append((k,frac,1.,cur.copy(),q.copy(),v.copy()));cur=q;frac=1.;break
        if event_count>=MAX_EVENTS:
            # No extra solve and no extra impulse. The old cap is still a
            # cap. Only a fully certified safe remainder AND full outer
            # chord can consume the unprocessed source time.
            if k==14:check_sc6_known_prefix(record,segrows,q)
            tail=accept_segment(cur,q,R,F,E,L,A,pins,p0,target,frac,1.,v,pairs,pidx,k,started)
            om=S.metric(p0,q,F,E,L,A);oc=S.cert(p0,q,F,E,pairs,pidx);of=S.finite_check(q,F)
            oe=exact_edge_chord(p0,q,E,L);oa=comparison_area(R,p0,q,F,om,started)
            sumdelta=sum((b-a)*H*vv for tk,a,b,pp,qq,vv in segrows if tk==k)+(1.-frac)*H*v
            oi=float(np.max(norm(q-p0-sumdelta)));os=float(np.max(norm(q-p0)))
            outer=dict(metric=om,chord=oc,finite=of,exact_edge=oe,comparison_area=oa,
                       step_m=os,integral_error_m=oi,
                       passed=bool(oa["passed"] and oc["certified"] and of["static_finite_pass"] and oe["passed"]
                           and np.array_equal(q[pins],target[pins]) and oi<=1e-12 and os<=S.MAXSTEP))
            record["certificate_first_tail_attempt"]=dict(hits=hits,remaining_fraction=remaining,
                full_tail=tail,full_outer=outer,extra_impulses=0,extra_solver_calls=0,
                old_cap=MAX_EVENTS,candidate=q.tolist(),velocity=v.tolist(),
                rule="only response-shell hits and all old/new physical/legacy projected gates true")
            go=allow_tail(hits,tail,outer)
            record["certificate_first_tail_attempt"]["passed"]=go
            chk(go,"fixed TOI cap: no certified soft-only tail")
            tail["certificate_first_no_additional_impulse"]=True
            tail["hash_candidates_earliest"]=ncandidate;tail["hash_cells_earliest"]=cells
            record["segments"].append(tail)
            segrows.append((k,frac,1.,cur.copy(),q.copy(),v.copy()));cur=q;frac=1.;break
        lower=hits[0][0]
        chk(0<=lower<=1,"TOI lower interval")
        newfrac=frac+(1.-frac)*lower
        if newfrac>frac:
            p=cur+((newfrac-frac)*H)*v
            p[pins]=p0[pins]+newfrac*(target[pins]-p0[pins])
            row=accept_segment(cur,p,R,F,E,L,A,pins,p0,target,frac,newfrac,v,pairs,pidx,k,started)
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
        e["positions_at_event"]=cur.tolist();e["velocity_before_event"]=oldv.tolist()
        v,qp=coupled_actual(cur,v,m,pins,st,E,L,(1.-frac)*H,target,started,e,out/("tick-%02d-event-%02d-dykstra.jsonl"%(k,event_count)));e["qp"]=qp
        chk(np.array_equal(v[pins],pin_v),"event altered driver")
        e["maximum_postimpulse_velocity_delta_m_s"]=float(np.max(norm(v-oldv)))
        event_count+=1
        e["positions_at_event"]=cur.tolist()
        e["velocity_before_event"]=oldv.tolist();e["velocity_after_event"]=v.tolist()
        if qp["all_impulses_count"]==0:
            # Unchanged SC3B rule. A zero-impulse eligibility event is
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
                row=accept_segment(cur,pp,R,F,E,L,A,pins,p0,target,frac,newfrac,v,pairs,pidx,k,started)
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
        chk(qp["all_impulses_count"]>0 and e["maximum_postimpulse_velocity_delta_m_s"]>1e-12,"nonzero joint impulse without velocity progress")
        e["material_only_response"]=bool(qp["positive_impulses"]==0 and qp["material_positive_impulses"]>0)
        # Contact is instantaneous; no positional movement or extra
        # material solve. Remaining physical source time must be consumed.
    chk(frac==1. and np.array_equal(cur[pins],target[pins]),"outer clock/pin endpoint")
    outer=S.metric(p0,cur,F,E,L,A);cproof=S.cert(p0,cur,F,E,pairs,pidx);ff=S.finite_check(cur,F)
    step=float(np.max(norm(cur-p0)))
    exact_outer=exact_edge_chord(p0,cur,E,L)
    record["outer_metric"]=outer;record["outer_chord"]=cproof;record["outer_finite"]=ff;record["outer_exact_edge_chord"]=exact_outer
    record["outer_step_m"]=step;record["outer_candidate"]=cur.tolist();record["outer_velocity"]=v.tolist()
    cmp_outer=comparison_area(R,p0,cur,F,outer,started);record["comparison_outer_area"]=cmp_outer
    chk(cmp_outer["passed"] and exact_outer["passed"] and cproof["certified"] and ff["static_finite_pass"] and step<=S.MAXSTEP,"outer chord/strain/step gate")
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
    global SHARED,PRIOR_SC5C,PRIOR_DATA,PRIOR_SC6,PRIOR_SC6_DATA
    started=time.monotonic();cpu=time.process_time();out.mkdir(parents=True,exist_ok=False)
    status=None;unit=None;rec=[];seg=[];states=[];vels=[];extra={}
    passed=False
    try:
        sc6=root.parent/"sc6-invariant-shared-incidence"
        chk(sha(sc6/"probe_sc6_comparator.py")==SC6_SOURCE_SHA and sha(sc6/"actual-sc6/actual.npz")==SC6_DATA_SHA and sha(sc6/"actual-sc6/evidence.json")==SC6_EVIDENCE_SHA,"frozen SC6 source/evidence")
        PRIOR_SC6=json.loads((sc6/"actual-sc6/evidence.json").read_text());PRIOR_SC6_DATA=load(sc6/"actual-sc6/actual.npz")
        chk(PRIOR_SC6["comparison_pass"] is False and PRIOR_SC6["numeric_pass"] is False and PRIOR_SC6["accepted_prefix_segments"]==9,"SC6 stays HOLD")
        for name,h in RUNTIME_SHA.items():chk(name in sys.modules and sha(sys.modules[name].__file__)==h,"fixed runtime source mismatch "+name)
        for path,h in COMPARE_SHA.items():chk(sha(root.parent/path)==h,"fixed comparator source mismatch "+path)
        chk(sha(FX.__file__)==COMPARE_SHA["face-invariant-certificate/face_exact.py"] and sha(SI.__file__)==COMPARE_SHA["sc6-invariant-shared-incidence/shared_incidence.py"],"exact comparator imports")
        prior=json.loads((root.parent/"sc5c-material-contact-actual/actual-sc5c/evidence.json").read_text())
        chk(prior["numeric_pass"] is False and prior["accepted_prefix_segments"]==5,"old trial stays HOLD")
        PRIOR_SC5C=prior
        PRIOR_DATA=load(root.parent/"sc5c-material-contact-actual/actual-sc5c/actual.npz")
        prior_shared=json.loads((root.parent/"sc6-invariant-shared-incidence/saved-audit.json").read_text())
        chk(prior_shared["passed"] and len(prior_shared["controls"])==10 and sum(r["checked"] for r in prior_shared["results"])==1696,"frozen shared incidence audit")
        SHARED=SI.old_module()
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
        unitpath=root.parent/"sc5c-dykstra-interior-units"
        for p,h in REFUNIT.items():chk(sha(unitpath/p)==h,"SC5C fixed unit evidence mismatch "+p)
        chk(sha(U.__file__)==REFUNIT["probe_sc5c_units.py"],"SC5C imported exact unit solver mismatch")
        unitev=json.loads((unitpath/"actual-units/evidence.json").read_text())
        chk(unitev["numeric_pass"] and len(unitev["cases"])==6 and all(c["passed"] for c in unitev["cases"]),"fixed six unit GO")
        chk(U.MAX_CYCLES==512 and U.EPS==2*NORMAL_TOL and U.LOW==.92 and U.HIGH==1.08 and U.KKT==KKT_REL,"same unit solver limits")
        unit=dict(previous_pure_contact_control=analytic_controls(),fixed_sc5c_all_six_pass=True,
                  preexisting_verified_unit_source=REFUNIT)
        c,R,P0,pins,F,E,L,A,pairs,pidx=S.make()
        chk(len(E)==86,"all source triangle edges")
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
                p,v=get_step(c,k,P0,R,F,E,L,A,pins,m,pairs,pidx,started,record,seg,out)
                if k==12:
                    validate_original_events_and_prefix(record,seg,k)
                    chk(np.array_equal(record["trial_positions"],off["positions"][12]) and np.array_equal(record["trial_velocity"],off["velocities"][12]),"initial OFF candidate byte parity")
                    chk(np.array_equal(p,ref2["positions"][3]) and np.array_equal(v,ref2["velocities"][3]),"SC2B tick12 actual pos/vel byte mismatch")
                    record["SC2B_tick12_exact"]=True
                    chk(np.array_equal(p,ref3["positions"][3]) and np.array_equal(v,ref3["velocities"][3]),"SC3B tick12 actual pos/vel byte mismatch")
                    chk(all(e["coupling_branch"]=="inactive_material_fastpath" for e in record["events"]),"tick12 inactive material fastpath prediction")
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
                   old_SC1_ON_same_prefix_window_motion=oldstat,old_SC1_OFF_same_prefix_window_motion=offstat,SC7_same_window_motion=newstat,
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
    # Never mark the old projected-rule trial or production accepted from this comparator.
    legacy_pass=bool(passed and all(r.get("outer_metric",{}).get("material_gate",False) and
           all(a["metric"]["material_gate"] for a in r.get("segments",[])) for r in rec))
    report=dict(status="SC7 SEPARATE CERTIFICATE-FIRST EVENT COMPARATOR; FULL NATURAL CLOTH HOLD",
                numeric_pass=False,comparison_pass=passed,legacy_projected_diagnostic_pass=legacy_pass,original_SC5C_HOLD=True,original_SC6_HOLD=True,
                fixed_comparator_inputs=COMPARE_SHA,fixed_SC6_source=SC6_SOURCE_SHA,fixed_SC6_data=SC6_DATA_SHA,fixed_SC6_evidence=SC6_EVIDENCE_SHA,fixed_runtime_source=RUNTIME_SHA,stop_reason=status,unit=unit,
                fixed_source=SOURCE,fixed_sc2b_source=REF2,fixed_sc3b_source=REF3,fixed_unit_solver=REFUNIT,source_script_sha256=sha(__file__),actual_sha256=sha(data),
                old_finite_fast_blob=S.FA,old_finite_scalar_blob=S.FS,
                declared=dict(start_tick=START,end_tick=END,motion_prefix=PREFIX,hz=S.HZ,one_predictor_per_outer=True,
                              material=vars(S.params()),max_events_per_outer=MAX_EVENTS,qp_maxiter=MAXITER,qp_ftol=FTOL,kkt_relative=KKT_REL,
                              normal_speed_tolerance_m_s=NORMAL_TOL,minimum_progress_outer_fraction=MIN_PROGRESS,maximum_no_impulse_dyadic_depth=DEPTH,
                              max_response_rounds_combined=MAX_EVENTS,only_change="SC6 solver and caps unchanged; at cap only fully verified physical remainder and whole outer chord with only soft response shell hits may consume remaining time unmodified. No extra contact impulses. Original SC6 remains HOLD.",
                              dykstra_max_cycles=U.MAX_CYCLES,search_material_margin_m_s=U.EPS,margin_basis="2 * preexisting GTOL",
                              edge_lower_ratio=U.LOW,edge_upper_ratio=U.HIGH,strict_old_binary_and_decimal_edge_chords=True,
                              contact_fixed_not_tightened=True,strict_independent_face_area_gate=True,old_projected_gate_recorded_unmodified=True,thin_shared_simplex_exact=True,normal_contact_slsqp_reference_only=True,thickness_m_ours=S.D,response_trigger_m=S.RESPONSE,
                              guard_m=S.GUARD_NUM/S.GUARD_DEN,friction=0.,restitution=0.,positional_contact_patch=False,endpoint_velocity_kick=False,
                              driver="linear chord of actual original tick endpoints, pin exact; full time consumed",
                              outer_and_subchord_gate=True,no_retune_or_retry=True,cpu_thread_count=1,wall_cap_s=60.),
                records=rec,accepted_prefix_segments=len(seg),summary=extra,wall_s=time.monotonic()-started,cpu_s=time.process_time()-cpu,
                maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,default=U.pack,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="records"},default=U.pack,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
