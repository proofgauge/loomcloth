"""SC5C fixed unit-only stricter-search convex velocity projection screen.
Same SC5B unit input and Dykstra projections. Only movable material search
sets get an inward margin from pre-existing GTOL, with directed rounding.
Physical limits unchanged, exact decimal and binary old edge checks.
No actual cloth, no SciPy/SLSQP, no render or production changes.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from pathlib import Path
from fractions import Fraction
import numpy as np
CAP=9.;MAX_CYCLES=512;LOW=.92;HIGH=1.08;GTOL=1e-8;KKT=1e-8;COMP=1e-12
EPS=2*GTOL
REFERENCE={
    "sc5b-dykstra-units/probe_sc5b_units.py":"218ea405abf80cf3ff30a74b5be99d2b589299761dd0f63ec0fe94a8cb280a17",
    "sc5b-dykstra-units/actual-units/evidence.json":"463efcd522b99968556a40ce9fbb8f05106ba25fc9e59a48dc470f45dc8d0330",
    "sc5b-dykstra-units/actual-units/compression.jsonl":"6bf57f7f41b6fe02b409bfbd8b07079dabeaa672fccf02fba2e713e4375f5266",
    "sc5b-dykstra-units/actual-units/extension.jsonl":"c6ea13bf50ad7700f06271acff2500a4ecd9ffee885db8f44b21d1c55260d701",
    "sc5b-dykstra-units/actual-units/unequal_oblique_upper.jsonl":"6ef35b956d67ee4f8c5a8411f85035229705fed976b8c74715527d9b85d0b27a",
    "sc4b-material-contact/probe_sc4b.py":"537052296ee3924c0b42de2760285fe1057754a43738ba7159af4ebb7c9ccccc",
    "sc4b-material-contact/actual-sc4b/evidence.json":"c7aeefb5ad66d53626319445b8068106d73bcad54bdea849ab391ac6c466d670",
    "sc3b-certified-progress/probe_sc3b.py":"4e119943ec34b466de6315fe6b9025cb0078a01a5e29828dc5cd0e0d2a53ac41",
    "sc3b-certified-progress/actual-sc3b/evidence.json":"3a23ccfc04d28a0e1e1efb35374a3b180de8a1443df58df3b270ca036ec3d780"}
PRIMARY=[
    "https://www.tuhh.de/ti3/paper/rump/RuZiBoMe09.pdf",
    "https://grouper.ieee.org/groups/1788/email/pdfUQ6axaQZDw.pdf",
    "https://docs.python.org/3/library/math.html#math.nextafter",
    "https://docs.python.org/3/library/fractions.html#fractions.Fraction.from_float",
    "https://proceedings.neurips.cc/paper_files/paper/2017/file/5ef698cd9fe650923ea331c15af3b160-Paper.pdf",
    "https://www.ime.usp.br/~egbirgin/publications/1405-1414.pdf",
    "https://studios.disneyresearch.com/wp-content/uploads/2019/03/Robust-Treatment-of-Simultaneous-Collisions-Paper.pdf",
    "https://www-graphics.stanford.edu/papers/cloth2003/cloth.pdf"]
def chk(q,message):
    if not q:raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def F(x):return Fraction.from_float(float(x))
def directed_floor(target,square=False):
    """Largest binary64 whose value, or squared positive value, is <= exact target.
    At most four adjacent-float moves, verified by exact rational comparisons.
    No observed residual or geometry is used to choose the margin.
    """
    if square:chk(target>0,"nonpositive contracted radius radicand")
    r=math.sqrt(float(target)) if square else float(target)
    def val(a):return F(a)**2 if square else F(a)
    for _ in range(5):
        chk(math.isfinite(r) and (not square or r>0),"finite directed boundary")
        successor=math.nextafter(r,math.inf)
        chk(math.isfinite(successor),"finite adjacent boundary")
        if val(r)<=target<val(successor):return r
        if _==4:break
        r=math.nextafter(r,-math.inf) if val(r)>target else successor
    raise ValueError("directed boundary not proved within 4 neighboring floats")
def contracted_radius(U,tau):
    target=F(U)**2-2*F(tau)*F(U)*F(EPS)
    R=directed_floor(target,square=True)
    return R,target
def exact_squared_edge(p,q,edge,L):
    """Exact min/max of actual stored binary64 chord between edge vectors."""
    i,j=map(int,edge)
    e0=[F(p[j,k])-F(p[i,k]) for k in range(3)]
    e1=[F(q[j,k])-F(q[i,k]) for k in range(3)]
    de=[b-a for a,b in zip(e0,e1)]
    aa=sum(t*t for t in de);bb=sum(a*b for a,b in zip(e0,de))
    t=max(Fraction(0),min(Fraction(1),-bb/aa)) if aa else Fraction(0)
    lo=sum((a+t*b)**2 for a,b in zip(e0,de));hi=max(sum(a*a for a in e0),sum(a*a for a in e1))
    rlo=lo/(F(L)**2);rhi=hi/(F(L)**2)
    binary=F(LOW)**2<=rlo and rhi<=F(HIGH)**2
    decimal=Fraction(23,25)**2<=rlo and rhi<=Fraction(27,25)**2
    return dict(edge=list(map(int,edge)),minimum_squared_ratio=str(rlo),maximum_squared_ratio=str(rhi),
        min_fraction=str(t),exact_binary_pass=bool(binary),exact_decimal_pass=bool(decimal),
        binary_low_margin_squared=str(rlo-F(LOW)**2),binary_high_margin_squared=str(F(HIGH)**2-rhi),
        decimal_low_margin_squared=str(rlo-Fraction(23,25)**2),decimal_high_margin_squared=str(Fraction(27,25)**2-rhi))
def norm(v):return float(np.linalg.norm(v))
def rows_norm(v):return np.linalg.norm(v,axis=-1)
def maxabs(v):return float(np.max(abs(v))) if np.size(v) else 0.
def pack(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)
def write_json(path,d):
    path.write_text(json.dumps(d,default=pack,allow_nan=False,indent=2)+"\n")
def samebytes(a,b):return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def clock(start):chk(time.monotonic()-start<CAP,"9s internal wall cap; preserve evidence")
def contact(i,j,n):
    return dict(vertices=np.array([i,j],dtype=np.int64),weights=np.array([1.,-1.]),normal=np.array(n,float))
def case(p,v,m,pins,E,L,rows,tau=.1):
    return dict(p=np.asarray(p,float),v=np.asarray(v,float),m=np.asarray(m,float),
        pins=np.asarray(pins,bool),E=np.asarray(E,dtype=np.int64).reshape(-1,2),
        L=np.asarray(L,float),rows=rows,tau=float(tau))
def prep(d,report):
    p,v,m,pins,E,L,rows,tau=[d[k] for k in ("p","v","m","pins","E","L","rows","tau")]
    chk(len(p)==len(v)==len(m)==len(pins) and p.ndim==2 and p.shape[1]==3 and v.shape==p.shape,
        "input dimensions")
    chk(np.isfinite(p).all() and np.isfinite(v).all() and np.isfinite(m).all() and np.isfinite(L).all()
        and np.isfinite(tau) and tau>0 and np.all(m>0) and len(E)==len(L) and np.all(L>0),"finite positive mass/rest/horizon")
    chk(np.all((E>=0)&(E<len(p))) and np.all(E[:,0]!=E[:,1]),"edge IDs")
    free=~pins;mp=np.repeat(np.sqrt(m[free]),3);nd=len(mp)
    Jc=np.zeros((len(rows),len(p),3))
    for i,r in enumerate(rows):
        Jc[i,r["vertices"]]=r["weights"][:,None]*r["normal"]
        chk(abs(norm(r["normal"])-1)<1e-12 and abs(float(np.sum(r["weights"])))<1e-12,"valid contact stencil")
    e0=p[E[:,1]]-p[E[:,0]];ell=rows_norm(e0)
    chk(np.all(ell>=LOW*L) and np.all(ell<=HIGH*L),"unchanged starting edges")
    unit=e0/ell[:,None]
    D=np.zeros((len(E),3,len(p),3))
    D[np.arange(len(E)),:,E[:,0],:]=-np.eye(3)
    D[np.arange(len(E)),:,E[:,1],:]=np.eye(3)
    DL=np.einsum("ei,eijk->ejk",unit,D)
    bL=(LOW*L-ell)/tau
    # Closed convex constraints in mass coordinates; a and A carry only
    # free rows with nonzero stencil weights. Pins remain in b and c.
    sets=[]
    def half(J,b,kind,k):
        a=(J[free].ravel()/mp) if nd else np.zeros(0)
        nz=np.flatnonzero(a)
        return dict(kind=kind,index=k,ids=nz,a=a[nz],b=float(b),old_b=float(b),shift=0.,lam=0.,J=J.copy())
    for k,J in enumerate(Jc):
        sets.append(half(J,float(np.sum(J*v)),"contact",k))
    for k,J in enumerate(DL):
        sets.append(half(J,float(np.sum(J*v)-bL[k]),"lower",k))
    for k in range(len(E)):
        # Preserve axis order of D through indexing the three-dimensional slice.
        A=tau*D[k][:,free,:].reshape(3,-1)/mp[None,:] if nd else np.zeros((3,0))
        nz=np.flatnonzero(np.any(A!=0,axis=0));A=A[:,nz]
        s=tau*tau*sum(1/m[i] for i in E[k] if free[i])
        c=e0[k]+tau*(v[E[k,1]]-v[E[k,0]])
        chk(np.allclose(A@A.T,s*np.eye(3),rtol=1e-12,atol=1e-15),"isotropic mass metric AA^T")
        sets.append(dict(kind="upper",index=k,ids=nz,A=A,s=float(s),c=c,U=float(HIGH*L[k]),radius=float(HIGH*L[k]),eta=np.zeros(3)))
    report["constraints"]=[{k:v for k,v in row.items() if k not in ("lam","eta","J")} for row in sets]
    report["free_dof"]=nd
    for row in sets:
        if not len(row["ids"]):
            fixed_g=row["b"] if row["kind"]!="upper" else (row["U"]**2-float(row["c"]@row["c"]))/(2*tau*row["U"])
            if fixed_g<0.:
                report["fixed_conflict"]=dict(kind=row["kind"],index=row["index"],g_m_s=fixed_g)
                raise ValueError("fixed constraint contradiction")
    return free,mp,Jc,e0,ell,unit,D,DL,bL,sets
def tighten(d,prepared,report):
    p,v,m,pins,E,L,rows,tau=[d[k] for k in ("p","v","m","pins","E","L","rows","tau")]
    _,_,_,_,ell,_,_,_,bL,sets=prepared
    evidence=[];report["directed_tightening"]=evidence
    for row in sets:
        kind=row["kind"]
        if kind=="contact" or not len(row["ids"]):
            evidence.append(dict(kind=kind,index=row["index"],changed=False,reason="original affine contact or fixed material"))
            continue
        j=row["index"]
        # Verify true current edge within both contracted limits before
        # searching, so the effective material RHS cannot supply energy.
        # Any failure here is a conservative search HOLD, not infeasibility.
        start=exact_squared_edge(p,p,E[j],L[j])
        current_sq=Fraction(start["minimum_squared_ratio"])*F(L[j])**2
        if kind=="lower":
            target=F(row["old_b"])-F(EPS)
            bnew=directed_floor(target)
            shift_exact=F(row["old_b"])-F(bnew)
            required=F(LOW*L[j])+F(tau)*shift_exact
            row["b"]=bnew;row["shift"]=float(shift_exact)
            evidence.append(dict(kind=kind,index=j,changed=True,old_b=row["old_b"],new_b=bnew,
                target=str(target),achieved_shift_m_s=str(shift_exact),required_current_length=str(required),
                current_squared_length=str(current_sq),effective_rhs_bound=str(F(bL[j])+shift_exact)))
            chk(shift_exact>=F(EPS) and current_sq>=required**2 and F(bL[j])+shift_exact<=0,
                "current edge lacks contracted lower interior; conservative HOLD")
        else:
            R,target=contracted_radius(row["U"],tau)
            row["radius"]=R
            evidence.append(dict(kind=kind,index=j,changed=True,U=row["U"],radius=R,radicand=str(target),
                radius_squared=str(F(R)**2),next_radius_squared=str(F(math.nextafter(R,math.inf))**2),
                current_squared_length=str(current_sq),gu_shift_exact_m_s=str((F(row["U"])**2-F(R)**2)/(2*F(tau)*F(row["U"])))))
            chk(current_sq<=F(R)**2,"current edge lacks contracted upper interior; conservative HOLD")
    report["constraints"]=[{k:v for k,v in row.items() if k not in ("lam","eta","J")} for row in sets]
def row_correction(row):
    return row["A"].T@row["eta"] if row["kind"]=="upper" else -row["lam"]*row["a"]
def cycle(y,sets):
    corrections_delta=0.
    for row in sets:
        ii=row["ids"]
        if not len(ii):continue
        oldq=row_correction(row);z=y[ii]+oldq
        if row["kind"]=="upper":
            r=row["A"]@z+row["c"];rr=norm(r)
            row["eta"]=(1-row["radius"]/rr)*r/row["s"] if rr>row["radius"] else np.zeros(3)
        else:
            gg=float(row["a"]@z+row["b"])
            row["lam"]=-gg/float(row["a"]@row["a"]) if gg<0 else 0.
        q=row_correction(row);y[ii]=z-q
        corrections_delta+=float((q-oldq)@(q-oldq))
    return corrections_delta
def material_actual(d,w):
    p=d["p"];E=d["E"];L=d["L"];tau=d["tau"]
    q=p+tau*w
    if not len(E):return dict(passed=True,edge_count=0,minimum_ratio=None,maximum_ratio=None,exact_binary_pass=True,exact_decimal_pass=True,exact_edges=[])
    e0=p[E[:,1]]-p[E[:,0]];e1=q[E[:,1]]-q[E[:,0]]
    de=e1-e0;den=np.einsum("ij,ij->i",de,de);num=-np.einsum("ij,ij->i",e0,de)
    tt=np.zeros(len(E));np.divide(num,den,out=tt,where=den>0);tt=np.clip(tt,0,1)
    low_ratio=rows_norm(e0+tt[:,None]*de)/L
    high_ratio=np.maximum(rows_norm(e0),rows_norm(e1))/L
    float_pass=bool(np.all(low_ratio>=LOW)&np.all(high_ratio<=HIGH))
    proofs=[exact_squared_edge(p,q,e,ell) for e,ell in zip(E,L)]
    binary=all(x["exact_binary_pass"] for x in proofs);decimal=all(x["exact_decimal_pass"] for x in proofs)
    return dict(passed=bool(float_pass and binary and decimal),float_gate=float_pass,exact_binary_pass=binary,exact_decimal_pass=decimal,exact_edges=proofs,
        edge_count=len(E),minimum_ratio=float(np.min(low_ratio)),maximum_ratio=float(np.max(high_ratio)),
        minimum_ratios=low_ratio.tolist(),maximum_ratios=high_ratio.tolist(),endpoint_ratios=(rows_norm(e1)/L).tolist(),
        minimizer_fraction=tt.tolist(),endpoints=q.tolist())
def audit(d,prepared,y):
    p,v,m,pins,E,L,rows,tau=[d[k] for k in ("p","v","m","pins","E","L","rows","tau")]
    free,mp,Jc,e0,ell,unit,D,DL,bL,sets=prepared
    w=v.copy()
    if np.any(y):w[free]+=(y/mp).reshape(-1,3)
    # Rebuild actual gradients and constraint values independently of the
    # per-set stored projection increments.
    dv=w[E[:,1]]-w[E[:,0]];r=e0+tau*dv;U=HIGH*L
    Jup=-np.einsum("ei,eijk->ejk",r/U[:,None],D)
    J=np.concatenate([Jc,DL,Jup],axis=0)
    gc=np.einsum("eij,ij->e",Jc,w)
    nc=len(Jc);ne=len(E)
    old_gl=np.sum(unit*dv,axis=1)-bL
    old_gu=(U**2-np.einsum("ij,ij->i",r,r))/(2*tau*U)
    shifts=np.asarray([row["shift"] for row in sets[nc:nc+ne]])
    radii=np.asarray([row["radius"] for row in sets[nc+ne:]])
    gl=old_gl-shifts
    gu=(radii**2-np.einsum("ij,ij->i",r,r))/(2*tau*U)
    g=np.concatenate([gc,gl,gu])
    gset=[]
    for row in sets:
        if row["kind"]=="upper":
            z=row["A"]@y[row["ids"]]+row["c"]
            gset.append((row["radius"]**2-float(z@z))/(2*tau*row["U"]))
        else:gset.append(float(row["a"]@y[row["ids"]]+row["b"]))
    set_error=maxabs(np.asarray(gset)-g)
    B=J[:,free].reshape(len(J),len(mp))/mp[None,:]
    Jf=J[:,free].reshape(len(J),len(mp));Jp=J[:,pins].reshape(len(J),int(np.sum(pins))*3)
    qs=np.zeros((len(sets),len(y)));supports=[];lams=[];correction_values=[]
    for k,row in enumerate(sets):
        q=row_correction(row);qs[k,row["ids"]]=q
        if row["kind"]=="upper":
            j=row["index"];eta=row["eta"]
            # Convert from ball support dual to unchanged g_U velocity row;
            # if inactive eta=0, lambda=0 even for an interior zero radius vector.
            den=float(r[j]@r[j])
            lam=tau*row["U"]*float(eta@r[j])/den if den>0 else (0. if not np.any(eta) else -1.)
            supports.append(row["radius"]*norm(eta)-float(eta@row["c"]))
            correction_values.append(dict(kind="upper",index=j,eta=eta.copy(),lambda_Ns=lam))
        else:
            lam=row["lam"];supports.append(lam*row["b"])
            correction_values.append(dict(kind=row["kind"],index=row["index"],lambda_Ns=lam))
        lams.append(float(lam))
    lam=np.asarray(lams,float);sumq=qs.sum(axis=0)
    scale=max(1e-12,norm(y))
    invariant=norm(y+sumq)/scale
    station=norm(y-B.T@lam)/scale
    # Check each dual direction, not only aggregate cancellation.
    row_err=rows_norm(qs+lam[:,None]*B)
    row_scale=np.maximum(1e-12,rows_norm(qs))
    direction=float(np.max(row_err/row_scale)) if len(row_err) else 0.
    comp=maxabs(lam*g)
    P=.5*float(y@y);dual=-.5*float(sumq@sumq)-float(sum(supports));gap=P-dual
    gap_tol=max(1e-12,1e-8*max(abs(P),abs(dual)))
    bpin=Jp@w[pins].ravel()
    beff=Jf@w[free].ravel()+bpin-g
    dK=.5*float(np.sum(m[free,None]*(w[free]**2-v[free]**2)))
    wp=-float(lam@bpin);material_rhs=float(lam[nc:]@beff[nc:]);contact_rhs=float(lam[:nc]@beff[:nc]);compwork=float(lam@g)
    diss=-P
    energy_res=dK-wp-diss-material_rhs-contact_rhs-compwork
    energy_tol=max(1e-12,1e-8*max(abs(dK),abs(wp),abs(diss),abs(material_rhs+contact_rhs),abs(compwork)))
    pin_reaction=(Jp.T@lam).reshape(-1,3).sum(axis=0)
    free_imp=np.sum(m[free,None]*(w[free]-v[free]),axis=0)
    momentum=norm(free_imp+pin_reaction)
    material=material_actual(d,w)
    good=bool(np.isfinite(w).all() and np.isfinite(g).all() and np.isfinite(lam).all()
        and np.all(g>=-GTOL) and np.all(old_gl>=0.) and np.all(old_gu>=0.) and set_error<=GTOL
        and np.all(lam>=0) and invariant<=KKT and station<=KKT and direction<=KKT
        and comp<=COMP and abs(gap)<=gap_tol and np.all(beff[nc:]<=GTOL)
        and abs(contact_rhs)<=energy_tol and abs(energy_res)<=energy_tol and dK-wp<=energy_tol and material_rhs<=energy_tol
        and momentum<=max(1e-12,1e-8*norm(free_imp)) and samebytes(w[pins],v[pins]) and material["passed"])
    return dict(passed=good,velocity=w,y=y.copy(),g_m_s=g,old_material_g_m_s=np.concatenate([old_gl,old_gu]),
        projected_set_g_m_s=gset,set_reconstruction_error_m_s=set_error,lambda_Ns=lam,correction_dual=correction_values,
        correction_vectors=qs,invariant_relative=invariant,kkt_relative=station,dual_direction_relative=direction,complementarity_J=comp,
        objective_J=P,dual_lower_J=dual,primal_dual_gap_J=gap,dual_tolerance_J=gap_tol,
        dKfree_J=dK,pin_work_J=wp,contact_pin_work_J=-float(lam[:nc]@bpin[:nc]),material_pin_work_J=-float(lam[nc:]@bpin[nc:]),
        contact_rhs_work_J=contact_rhs,material_rhs_work_J=material_rhs,complementarity_work_J=compwork,
        dissipation_J=diss,energy_residual_J=energy_res,energy_tolerance_J=energy_tol,
        free_momentum_change_Ns=free_imp,pin_reaction_Ns=pin_reaction,momentum_reaction_residual_Ns=momentum,
        material_actual=material,minimum_g_m_s=float(np.min(g)) if len(g) else None,
        minimum_lambda_Ns=float(np.min(lam)) if len(lam) else None,
        pin_velocity_exact=samebytes(w[pins],v[pins]),contact_constraint_count=nc,edge_constraint_count=ne,
        material_effective_rhs_m_s=beff[nc:],contact_effective_rhs_m_s=beff[:nc])
def solve(d,report,trace,start):
    prepared=prep(d,report)
    y=np.zeros(len(prepared[1]));sets=prepared[-1]
    baseline=audit(d,prepared,y)
    report["original_initial_audit"]=baseline
    # Fixed material rows must satisfy old physical geometry independently.
    # They never acquire an inward search margin.
    for j,e in enumerate(d["E"]):
        if np.all(d["pins"][e]):
            a=baseline["material_actual"]["exact_edges"][j]
            chk(a["exact_binary_pass"] and a["exact_decimal_pass"],"fixed old exact material chord contradiction")
    if baseline["passed"] and np.all(baseline["g_m_s"]>=0.):
        # A geometrically valid original zero correction cannot be changed
        # solely because stricter search sets would be smaller.
        report["search_mode"]="original_feasible_exact_identity"
        baseline["cycle"]=0;baseline["correction_change_squared_J"]=0.
        trace.write(json.dumps(baseline,default=pack,allow_nan=False)+"\n");trace.flush()
        report["last_attempt"]=baseline
        return baseline
    report["search_mode"]="locked_contracted_movable_material_sets"
    tighten(d,prepared,report)
    for k in range(1,MAX_CYCLES+1):
        clock(start);delta=cycle(y,sets);r=audit(d,prepared,y)
        r["cycle"]=k;r["correction_change_squared_J"]=delta
        # Persist every actual cycle including failed last certificate.
        trace.write(json.dumps(r,default=pack,allow_nan=False)+"\n");trace.flush()
        report["last_attempt"]=r;report["cycles"]=k
        if r["passed"]:return r
    raise ValueError("512 cycles without full primal/dual/KKT/material/energy certificate")
def expected_check(r,velocity=None,lam=None,objective=None,pin_work=None,rhs_work=None,diss=None):
    if velocity is not None:chk(maxabs(r["velocity"]-velocity)<=GTOL,"analytic velocity")
    if lam is not None:chk(maxabs(r["lambda_Ns"]-lam)<=GTOL,"analytic multipliers")
    for name,want in (("objective_J",objective),("pin_work_J",pin_work),("material_rhs_work_J",rhs_work),("dissipation_J",diss)):
        if want is not None:
            chk(abs(r[name]-want)<=max(COMP,KKT*abs(want)),"analytic "+name)
def cases():
    p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    m=np.array([.001,.001,.001]);pins=np.array([False,False,True])
    E=np.array([[0,1]]);L=np.array([1.])
    for sign,name in ((1.,"compression"),(-1.,"extension")):
        v=np.array([[0.,0.,0.],[0.,0.,0.],[sign,0.,0.]])
        # Independent analytic tightened optimum, derived directly from
        # fixed unit inputs and predeclared directed boundaries, not iterates.
        tau=.1;U=HIGH
        if sign>0:
            beta=-directed_floor(F(-(LOW-1)/tau)-F(EPS))
            q=1+beta;lm=.001*q;rhs=lm*beta
            wanted_lam=np.array([.001*(1+q),lm,0.])
        else:
            R,_=contracted_radius(U,tau);dd=(R-1)/tau;q=1-dd
            lm=.001*q*U/R;rhs=-.001*q*dd
            wanted_lam=np.array([.001*(1+q),0.,lm])
        want=np.zeros((3,3));want[:,0]=[sign,q*sign,sign]
        P=.5*.001*(1+q*q)
        yield name,case(p,v,m,pins,E,L,[contact(0,2,[sign,0.,0.])]),dict(
            velocity=want,lam=wanted_lam,objective=P,pin_work=.001*(1+q),rhs_work=rhs,diss=-P)
    p2=np.array([[0.,0.,0.],[1.,0.,0.]])
    v2=np.array([[0.,0.,0.],[0.,4.5,0.]])
    m2=np.array([.001,.004]);tau=.1;r0=np.array([1.,.45,0.])
    R,_=contracted_radius(HIGH,tau)
    dr=(R/norm(r0)-1)*r0;delta=dr/tau
    want=v2.copy();want[0]-=m2[1]/m2.sum()*delta;want[1]+=m2[0]/m2.sum()*delta
    # Independent closed-form projected endpoint and weighted momentum.
    eta=(1-R/norm(r0))*r0/(tau*tau*(1/m2[0]+1/m2[1]))
    yield "unequal_oblique_upper",case(p2,v2,m2,[False,False],E,L,[]),dict(
        velocity=want,lam=np.array([0.,tau*HIGH*norm(eta)/R]),objective=.5*float(np.sum(m2[:,None]*(want-v2)**2)),pin_work=0.,
        rhs_work=-(tau*HIGH*norm(eta)/R)*float((R/norm(r0)*r0)@(want[1]-want[0]))/HIGH,
        diss=-.5*float(np.sum(m2[:,None]*(want-v2)**2)))
    v3=np.array([[1.,0.,0.],[1.,0.,0.],[.25,0.,0.]])
    yield "nonactive_byte_exact",case(p,v3,m,pins,E,L,[contact(0,2,[1.,0.,0.])]),dict(
        velocity=v3.copy(),lam=np.zeros(3),objective=0.,pin_work=0.,rhs_work=0.,diss=0.)
    v4=np.array([[0.,-1.,.2],[0.,-2.,-.1],[0.,.25,0.]])
    n=[0.,1.,0.];rs=[contact(0,2,n),contact(1,2,n),contact(1,0,n),contact(0,2,n)]
    want=v4.copy();want[:,1]=.25
    yield "duplicate_normal",case(p,v4,m,pins,[],[],rs),dict(
        velocity=want,objective=.0033125,pin_work=.000875,rhs_work=0.,diss=-.0033125)
    p5=np.array([[0.,1.,0.],[0.,0.,0.],[1.,0.,0.]])
    v5=np.array([[0.,0.,0.],[0.,0.,0.],[1.,0.,0.]])
    yield "all_fixed_negative",case(p5,v5,m,[False,True,True],[[1,2]],[1.],[contact(0,2,[1.,0.,0.])]),None
def run(out,reference):
    started=time.monotonic();cpu=time.process_time();out.mkdir(parents=True,exist_ok=False)
    report=dict(status="SC5C STRICTER-SEARCH UNIT ONLY; NO ACTUAL CLOTH TRIAL",numeric_pass=False,reference=REFERENCE,
        sources=PRIMARY,read_date="2026-12-25",source_script_sha256=sha(__file__),declared=dict(max_cycles=MAX_CYCLES,wall_cap_s=10.,internal_cap_s=CAP,
        cpu_threads=1,edge_lower=LOW,edge_upper=HIGH,old_physical_thickness=.002,old_response=.00225,old_clearance_guard=.002001,
        old_normal_tolerance=GTOL,old_kkt_relative=KKT,old_complementarity_J=COMP,no_retry=True,
        no_actual_cloth_or_scipy=True,order="contact input order; material lower edge ID; upper edge ID; corrections reset for each case",
        strict_actual_edge_bounds=True,exact_binary_and_decimal_old_bounds=True,
        stricter_search_velocity_margin_m_s=EPS,margin_derived_from="2 * pre-existing GTOL",
        contact_and_fixed_not_tightened=True,unit_only=True),cases=[])
    status=None
    try:
        for path,h in REFERENCE.items():chk(sha(reference/path)==h,"fixed record mismatch "+path)
        for name,d,want in cases():
            clock(started);record=dict(name=name,input=d,analytic_expected=want,passed=False,cycles=0)
            report["cases"].append(record);record["trace_file"]=name+".jsonl"
            path=out/record["trace_file"]
            try:
                with path.open("x") as trace:
                    if want is None:
                        try:solve(d,record,trace,started)
                        except ValueError as ex:
                            chk(str(ex)=="fixed constraint contradiction" and record.get("fixed_conflict",{}).get("kind")=="upper" and record["cycles"]==0,
                                "wrong all-fixed negative rejection: "+str(ex))
                            record["expected_negative"]=str(ex);record["passed"]=True
                        else:raise ValueError("fixed material contradiction accepted")
                    else:
                        r=solve(d,record,trace,started)
                        expected_check(r,**want)
                        if name=="nonactive_byte_exact":
                            chk(samebytes(r["velocity"],d["v"]) and not np.any(r["lambda_Ns"]),"nonactive exact bytes/zero dual")
                        if name=="unequal_oblique_upper":
                            chk(r["lambda_Ns"][0]==0 and r["lambda_Ns"][1]>0 and norm(r["free_momentum_change_Ns"])<=1e-12,
                                "oblique active upper/inactive lower/free momentum")
                        record["passed"]=True
            except (ValueError,RuntimeError,AssertionError,FloatingPointError) as ex:
                status=name+": "+str(ex);record["failure"]=str(ex)
            finally:
                record["trace_sha256"]=sha(path)
                write_json(out/(name+".json"),record)
            print(name,"PASS" if record["passed"] else "HOLD","cycles",record["cycles"],"wall",time.monotonic()-started,flush=True)
            if not record["passed"]:break
        report["numeric_pass"]=bool(status is None and len(report["cases"])==6 and all(r["passed"] for r in report["cases"]))
    except (ValueError,RuntimeError,AssertionError,FloatingPointError) as ex:
        status="preflight HOLD: "+str(ex)
    report["stop_reason"]=status;report["wall_s"]=time.monotonic()-started;report["cpu_s"]=time.process_time()-cpu
    report["maxrss_KiB"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(out/"evidence.json",report)
    print(json.dumps(dict(numeric_pass=report["numeric_pass"],stop_reason=status,wall_s=report["wall_s"],cpu_s=report["cpu_s"],
        cases=[dict(name=r["name"],passed=r["passed"],cycles=r["cycles"],trace_sha256=r["trace_sha256"]) for r in report["cases"]]),allow_nan=False),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--output",type=Path,required=True);a.add_argument("--reference",type=Path,required=True)
    args=a.parse_args();run(args.output,args.reference)
