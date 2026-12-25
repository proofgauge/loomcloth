"""S7 controlled bend coupon only: old ring-2 vs signed dihedral.

21 vertices, 24 faces, flat material and same structural/shear/area
lump as B0, no external force in the short release. All coefficients
are OURS mathematical reference, NOT measured fabric. Moment matches
one +30 degree crease only; energy held out. Exact represented thin
graph gate, no general self-collision, no curtain experiment.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from loomcloth import tear
from loomcloth.physics import ClothParams,compliance
from probe_b0_loomcloth import B0Cloth,ExactGraphGuard,metric
COLS=7;ROWS=3;HX=.54;HY=.60;HZ=144;N=144;ITERS=8
ENERGY_UPPER=1.05  # declared numerical diagnostic, not a measured material tolerance
FD_H=1e-6
def norm(v):return np.linalg.norm(v,axis=-1)
def wrapped(a):return np.arctan2(np.sin(a),np.cos(a))
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def geometry():
    x,y=np.meshgrid(np.arange(COLS)*HX,-np.arange(ROWS)*HY)
    return np.column_stack([x.ravel(),y.ravel(),np.zeros(x.size)])
def arc(rest,angles,side="x"):
    q=rest.copy()
    if side=="x":
        xz=np.vstack([np.zeros(2),np.cumsum(HX*np.column_stack([np.cos(angles),np.sin(angles)]),axis=0)])
        q[:,0]=np.tile(xz[:,0],ROWS);q[:,2]=np.tile(xz[:,1],ROWS)
    else:
        yz=np.vstack([np.zeros(2),np.cumsum(HY*np.column_stack([-np.cos(angles),np.sin(angles)]),axis=0)])
        q[:,1]=np.repeat(yz[:,0],COLS);q[:,2]=np.repeat(yz[:,1],COLS)
    return q
def center_fold(rest,t,side="x"):
    if side=="x":return arc(rest,np.array([0.,0.,0.,t,t,t]))
    return arc(rest,np.array([0.,t]),side)
def s_fold(rest,t):return arc(rest,np.array([0.,t,t,-t,-t,0.]))
def hinge_topology(F,rest):
    seen={};hinges=[]
    for i,j,k in F:
        for a,b,c in ((i,j,k),(j,k,i),(k,i,j)):
            key=tuple(sorted((int(a),int(b))))
            if key not in seen:seen[key]=(int(a),int(b),int(c))
            else:
                old=seen[key]
                if old is None or old[:2]!=(int(b),int(a)):raise ValueError("inconsistent edge incidence")
                hinges.append((*old,int(c)));seen[key]=None
    H=np.asarray(hinges,dtype=np.int64)
    a,b,c,d=np.moveaxis(rest[H],1,0)
    e=b-a;l=norm(e)
    A=.5*(norm(np.cross(e,c-a))+norm(np.cross(-e,d-b)))
    if np.any(A<=1e-12):raise ValueError("degenerate rest diamond")
    w=3*l*l/A
    return H,w
def theta_grad(Q):
    """Oriented diamonds (a,b,c) and (b,a,d). For consistent flat normals
    theta=atan2(ehat·(n1×n2),n1·n2)=0. Analytic signed derivatives
    of flap vertices are -normal/height in this convention; the shared
    edge derivatives follow projections on the edge. Degenerate and
    branch-cut cases fail closed; no clamping a singular geometry.
    """
    a,b,c,d=np.moveaxis(np.asarray(Q,float),1,0)
    e=b-a;l=norm(e);u=np.cross(e,c-a);v=np.cross(-e,d-b)
    A=norm(u);B=norm(v)
    if not np.isfinite(Q).all() or np.any(l<=1e-12) or np.any(A<=1e-12) or np.any(B<=1e-12):
        raise ValueError("nonfinite or degenerate hinge")
    eh=e/l[:,None];n=u/A[:,None];m=v/B[:,None]
    angle=np.arctan2(np.sum(eh*np.cross(n,m),axis=1),np.sum(n*m,axis=1))
    if np.any(math.pi-abs(angle)<=1e-8):raise ValueError("signed angle branch-cut ambiguity")
    gc=-n*(l/A)[:,None];gd=-m*(l/B)[:,None]
    tc=np.sum((c-a)*e,axis=1)/(l*l);td=np.sum((d-a)*e,axis=1)/(l*l)
    ga=-(1-tc)[:,None]*gc-(1-td)[:,None]*gd;gb=-tc[:,None]*gc-td[:,None]*gd
    G=np.stack([ga,gb,gc,gd],axis=1)
    if not np.isfinite(G).all():raise ValueError("nonfinite hinge gradient")
    return angle,G
def angle_only(Q):
    return theta_grad(Q)[0]
def positions_held_checks(q,rest,F,E,L,A,guard):
    m=metric(q,q,F,E,L,A);g=guard.verify(q,q)
    # This isometric construction must actually conserve all edge/face
    # ratios tightly, not merely pass the broader dynamic 8% bounds.
    m["isometric"]=(max(abs(m[k]-1) for k in (
        "material_chord_edge_min_bound","material_chord_edge_max_bound","material_chord_face_min_bound","material_chord_face_max_bound"))<1e-12)
    m["graph"]=g
    if not (m["isometric"] and g["certified"] and m["material_gate"]):raise ValueError("held fixture not isometric and injective")
    return m
def constraint_lists(c,name):
    P=np.concatenate([p for p,_ in c.constraints[name]],axis=0)
    L=np.concatenate([l for _,l in c.constraints[name]],axis=0)
    return P,L
def residual(q,p,l):return norm(q[p[:,1]]-q[p[:,0]])-l
def old_energy(q,p,l,alpha):return float(np.sum(residual(q,p,l)**2)/(2*alpha))
def old_force(q,p,l,alpha):
    delta=q[p[:,0]]-q[p[:,1]];d=norm(delta)
    if np.any(d<=1e-12):raise ValueError("ring point coincident")
    f=-(d-l)[:,None]*delta/(alpha*d[:,None])
    result=np.zeros_like(q);np.add.at(result,p[:,0],f);np.add.at(result,p[:,1],-f)
    return result
def h_energy(q,H,K):
    theta,_=theta_grad(q[H]);return .5*float(np.sum(K*theta**2))
def h_force(q,H,K):
    theta,g=theta_grad(q[H]);f=-(K*theta)[:,None,None]*g
    r=np.zeros_like(q);np.add.at(r,H.ravel(),f.reshape(-1,3));return r
def derivative_checks(local,k):
    t,g=theta_grad(local);fd=np.empty_like(g);efd=np.empty_like(g)
    for i in range(4):
        for j in range(3):
            a=local.copy();b=local.copy();a[:,i,j]+=FD_H;b[:,i,j]-=FD_H
            ta=angle_only(a);tb=angle_only(b);fd[:,i,j]=wrapped(ta-tb)/(2*FD_H)
            efd[:,i,j]=.5*k*(ta*ta-tb*tb)/(2*FD_H)
    want=k[:,None,None]*t[:,None,None]*g
    err=float(np.max(abs(fd-g)));err_e=float(np.max(abs(efd-want)))
    if not np.allclose(fd,g,rtol=1e-5,atol=1e-6) or not np.allclose(efd,want,rtol=1e-5,atol=1e-6):
        raise ValueError(f"finite-difference gradient mismatch {err} {err_e}")
    tr=float(norm(g.sum(1)).max());tor=float(norm(np.cross(local,g).sum(1)).max())
    if max(tr,tor)>1e-9:raise ValueError("angular gradient violates rigid invariance")
    # A fixed proper rotation with translation, independently checked.
    R=np.array([[.36,-.8,.48],[.8,0.,-.6],[.48,.6,.64]])
    assert np.allclose(R.T@R,np.eye(3),atol=1e-12) and np.linalg.det(R)>0
    rt,rg=theta_grad(local@R.T+np.array([2.,-1.5,.35]))
    if np.max(abs(wrapped(rt-t)))>1e-12 or not np.allclose(rg,g@R.T,atol=1e-9,rtol=1e-9):
        raise ValueError("rotated hinge gradient mismatch")
    return dict(max_angle_gradient_error=err,max_energy_gradient_error=err_e,max_net_gradient=tr,max_gradient_torque=tor)
def static_curve(rest,H,Ks,pb,lb,oldalpha,F,E,L,A,guard):
    cases=[]
    for name,shape,degrees in [
        ("single_x",center_fold,[0,-60,-30,-15,-5,5,15,30,60]),
        ("single_y",lambda r,t:center_fold(r,t,"y"),[-60,-30,-15,-5,5,15,30,60]),
        ("deep_s",s_fold,[-60,60])]:
        for deg in degrees:
            t=math.radians(deg);q=shape(rest,t)
            held=positions_held_checks(q,rest,F,E,L,A,guard)
            # Independent differentiation along the kinematic fold angle;
            # force virtual work computed from analytical coordinate gradients.
            a=shape(rest,t-1e-5);b=shape(rest,t+1e-5);dq=(b-a)/2e-5
            values={}
            for key,ef,ff in [
                ("ring2",lambda z:old_energy(z,pb,lb,oldalpha),lambda z:old_force(z,pb,lb,oldalpha)),
                *[(key,lambda z,K=K:h_energy(z,H,K),lambda z,K=K:h_force(z,H,K)) for key,K in Ks.items()]]:
                E0=ef(q);M=(ef(b)-ef(a))/2e-5
                Mforce=-float(np.sum(ff(q)*dq))
                if not math.isclose(M,Mforce,rel_tol=1e-5,abs_tol=1e-6):raise ValueError("moment vs virtual work mismatch")
                f=ff(q);r=float(norm(f.sum(0)));tor=float(norm(np.cross(q,f).sum(0)))
                if max(r,tor)>1e-7:raise ValueError("force resultant/torque mismatch")
                values[key]=dict(energy_J=E0,moment_N_m=M,virtual_work_moment_N_m=Mforce,
                    energy_secant_N_m_rad=2*E0/t**2 if t else None,moment_secant_N_m_rad=M/t if t else None,
                    force_net_N=r,force_torque_N_m=tor)
            if not deg:
                assert max(z["energy_J"] for z in values.values())<1e-12 and max(abs(z["moment_N_m"]) for z in values.values())<1e-6
                assert float(np.max(abs(angle_only(q[H]))))<1e-12
            deriv={key:derivative_checks(q[H],K) for key,K in Ks.items()}
            cases.append(dict(fixture=name,angle_deg=deg,maximum_abs_hinge_angle_deg=float(np.max(abs(angle_only(q[H])))*180/math.pi),
                              held=held,model=values,derivatives=deriv))
    # Independent isolated diamond checks near the branch; not asserted
    # injective projection of a full folded coupon. Exact ±pi ambiguous.
    qa=[]
    for deg in (0,-170,170):
        t=math.radians(deg)
        Q=np.array([[[0.,0.,0.],[HY,0.,0.],[.1,HX,0.],[.2,-HX*math.cos(t),HX*math.sin(t)]]])
        a,g=theta_grad(Q)
        if abs(abs(a[0])-abs(t))>1e-12:raise ValueError("near-pi sign magnitude error")
        z=derivative_checks(Q,np.array([1.]))
        qa.append(dict(fixture="isolated_diamond",angle_deg=deg,actual_signed_angle_deg=float(a[0]*180/math.pi),**z))
    neg=[]
    for name,Q in (
      ("coincident_edge",np.array([[[0.,0.,0.],[0.,0.,0.],[.1,HX,0.],[.2,-HX,0.]]])),
      ("zero_area",np.array([[[0.,0.,0.],[HY,0.,0.],[.1,0.,0.],[.2,-HX,0.]]])),
      ("nonfinite",np.array([[[0.,0.,0.],[HY,0.,0.],[.1,float("nan"),0.],[.2,-HX,0.]]])),
      ("branch_cut",np.array([[[0.,0.,0.],[HY,0.,0.],[.1,HX,0.],[.2,HX,0.]]]))):
        try:theta_grad(Q)
        except ValueError as e:neg.append(dict(fixture=name,rejected=True,reason=str(e)))
        else:raise ValueError(f"negative case accepted: {name}")
    return cases,qa,neg
def colour(H):
    used=[];ids=[]
    for i,h in enumerate(H):
        s=set(h.tolist())
        for k,u in enumerate(used):
            if not s&u:u.update(s);ids[k].append(i);break
        else:used.append(s);ids.append([i])
    return [np.array(x,dtype=np.int64) for x in ids]
class AngleCloth(B0Cloth):
    def advance_angle(self,h,head,H,K,colours):
        # Identical prediction and structural/shear XPBD in the zero
        # force coupon, substituting only the bend constraint.
        self.prev=self.pos.copy();x=self.pos+self.vel*h
        x[self.pinned]=head[self.pinned]
        lam={key:[np.zeros(len(pair)) for pair,_ in self.constraints[key]] for key in ("struct","shear")}
        bending_lam=np.zeros(len(H))
        for _ in range(self.params.iterations):
            for name in ("struct","shear"):
                self._solve(name,x,compliance(getattr(self.params,"structural" if name=="struct" else "shear"))/(h*h),lam[name])
            for ii in colours:
                hi=H[ii];theta,g=theta_grad(x[hi]);w=self.inv_mass[hi]
                alpha=1/(K[ii]*h*h);den=np.sum(w* np.sum(g*g,axis=2),axis=1)+alpha
                if np.any(den<=0) or not np.isfinite(den).all():raise ValueError("invalid hinge denominator")
                dl=(-theta-alpha*bending_lam[ii])/den
                bending_lam[ii]+=dl;x[hi]+=w[:,:,None]*dl[:,None,None]*g
            self._collide(x)
        self.pos=x;self.vel=(x-self.prev)/h;self.time+=h
def dynamic(c,rest,q,H,K,pb,lb,oldalpha,ps,ls,sa,pt,lt,F,E,L,A,guard,tag):
    t0=time.monotonic();h=1/HZ;mass=c.area*c.params.mass
    colours=colour(H)
    c.pos=q.copy();c.prev=q.copy();c.vel[:]=0.
    PP=[q.copy()];VV=[c.vel.copy()];rs=[];failure=None
    old=q.copy()
    for k in range(N+1):
        r=metric(old,c.pos,F,E,L,A);g=guard.verify(old,c.pos)
        e=(old_energy(c.pos,pb,lb,oldalpha) if K is None else h_energy(c.pos,H,K))
        sh=old_energy(c.pos,ps,ls,sa);kin=float(.5*np.sum(mass[:,None]*c.vel*c.vel))
        pin=float(norm(c.pos[c.pinned]-rest[c.pinned]).max())
        an=angle_only(c.pos[H])
        r.update(tick=k,time_s=k/HZ,graph=g,pin_error_m=pin,kinetic_J=kin,bend_energy_J=e,shear_energy_J=sh,
                 accounted_energy_J=e+sh+kin,structural_hard_residual_max_m=float(np.max(abs(residual(c.pos,pt,lt)))),
                 max_abs_angle_deg=float(np.max(abs(an))*180/math.pi),
                 mean_crease_angle_magnitude_deg=float(np.mean(abs(an[crease_ids(H)]))*180/math.pi),
                 max_step_m=float(norm(c.pos-old).max()),max_speed_m_s=float(norm(c.vel).max()))
        if k==0:E0=r["accounted_energy_J"]
        r["energy_ratio_to_initial"]=r["accounted_energy_J"]/E0
        r["energy_diagnostic_pass"]=r["energy_ratio_to_initial"]<=ENERGY_UPPER
        rs.append(r)
        if not np.isfinite(c.pos).all() or not np.isfinite(c.vel).all():failure="nonfinite"
        elif not r["material_gate"]:failure="material"
        elif not g["certified"]:failure="exact graph unresolved"
        elif pin>.0001:failure="pin"
        elif not r["energy_diagnostic_pass"]:failure="accounted energy > 1.05× initial"
        if failure or k==N:break
        old=c.pos.copy()
        try:
            if K is None:c.advance(h,rest,(0.,0.,0.))
            else:c.advance_angle(h,rest,H,K,colours)
        except ValueError as ex:
            failure=f"solver uncertainty after tick {k}: {ex}";break
        PP.append(c.pos.copy());VV.append(c.vel.copy())
    result=dict(status="PASS coupon numerical only" if failure is None and len(rs)==N+1 else "HOLD",
                failure=failure,records=rs,wall_s=time.monotonic()-t0,initial_energy_J=E0,
                final_energy_J=rs[-1]["accounted_energy_J"],maximum_energy_ratio=max(r["energy_ratio_to_initial"] for r in rs),
                minimum_energy_ratio=min(r["energy_ratio_to_initial"] for r in rs),
                max_step_m=max(r["max_step_m"] for r in rs),max_speed_m_s=max(r["max_speed_m_s"] for r in rs),
                maximum_edge_bound=max(r["material_chord_edge_max_bound"] for r in rs),
                minimum_edge_bound=min(r["material_chord_edge_min_bound"] for r in rs),
                maximum_face_bound=max(r["material_chord_face_max_bound"] for r in rs),
                minimum_face_bound=min(r["material_chord_face_min_bound"] for r in rs),
                maximum_total_area=max(r["total_area_ratio"] for r in rs),minimum_total_area=min(r["total_area_ratio"] for r in rs),
                material_fail_ticks=[r["tick"] for r in rs if not r["material_gate"]],
                graph_hold_ticks=[r["tick"] for r in rs if not r["graph"]["certified"]],
                energy_hold_ticks=[r["tick"] for r in rs if not r["energy_diagnostic_pass"]],
                pin_error_m=max(r["pin_error_m"] for r in rs))
    return result,np.asarray(PP),np.asarray(VV)
def crease_ids(H):
    return np.flatnonzero((H[:,0]%COLS==3)&(H[:,1]%COLS==3))
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False);t0=time.monotonic()
    rest=geometry();pins=np.arange(len(rest))%COLS==0
    prm=ClothParams(gravity=0.,damping=0.,wind=(0.,0.,0.),turbulence=0.,drag=0.,tangent_drag=0.,
                    structural=1.,shear=.97,bending=.018,mass=2.5,substeps=1,iterations=ITERS)
    c=B0Cloth(rest,COLS,ROWS,prm,pinned=pins);F=c.tris.copy();E=tear._edges(F)
    H,w=hinge_topology(F,rest);assert len(rest)==21 and len(F)==24 and len(H)==28
    oa=compliance(prm.bending);sa=compliance(prm.shear)
    P,Lb=constraint_lists(c,"bend");Ps,Ls=constraint_lists(c,"shear");Pt,Lt=constraint_lists(c,"struct")
    L=norm(rest[E[:,1]]-rest[E[:,0]]);A=tear._areas(rest,F);mass=c.area*prm.mass
    guard=ExactGraphGuard(F)
    ids=crease_ids(H);assert len(ids)==2
    th=math.pi/6
    # Generalized moment (one angle, 3 crossed ring-2 horizontal spans).
    C=2*HX*(math.cos(th/2)-1);M=3*C*(-HX*math.sin(th/2))/oa
    q30=center_fold(rest,th);assert np.count_nonzero(abs(residual(q30,P,Lb))>1e-10)==3
    assert np.array_equal(np.flatnonzero(abs(angle_only(q30[H]))>1e-10),ids)
    anch_numeric=(old_energy(center_fold(rest,th+1e-5),P,Lb,oa)-old_energy(center_fold(rest,th-1e-5),P,Lb,oa))/2e-5
    assert math.isclose(M,anch_numeric,rel_tol=1e-8,abs_tol=1e-8)
    Ku=M/(len(ids)*th);Kw=M/(sum(w[ids])*th)
    Ks={"dihedral_unit":np.ones(len(H))*Ku,"dihedral_metric":w*Kw}
    cases,near,neg=static_curve(rest,H,Ks,P,Lb,oa,F,E,L,A,guard)
    for a in cases:
        if a["fixture"]=="single_x" and abs(a["angle_deg"])==30:
            for key in Ks:assert math.isclose(a["model"][key]["moment_N_m"],math.copysign(M,a["angle_deg"]),rel_tol=1e-8,abs_tol=1e-8)
    # Single positive 15-degree center crease, original flat material,
    # release without an applied force; fixes left column only.
    q=center_fold(rest,math.pi/12);positions_held_checks(q,rest,F,E,L,A,guard)
    assert np.array_equal(q[pins],rest[pins])
    calib=dict(anchor_angle_deg=30,old_moment_N_m=M,old_numeric_moment_N_m=anch_numeric,reference_crease_hinges=ids.tolist(),
               old_alpha_m_N=oa,unweighted_k_N_m_rad=Ku,metric_scalar_k_N_m_rad=Kw,
               weights=w.tolist(),old_bend_pairs=len(P))
    print("STATIC",json.dumps(dict(calibration=calib,tests=len(cases),isolated=near,negative=neg)),flush=True)
    (out/"static.json").write_text(json.dumps(dict(calibration=calib,cases=cases,isolated=near,negative=neg),indent=2,allow_nan=False)+"\n")
    results={}
    for tag,K in [("ring2",None),*Ks.items()]:
        a=B0Cloth(rest,COLS,ROWS,prm,pinned=pins) if K is None else AngleCloth(rest,COLS,ROWS,prm,pinned=pins)
        for key in ("struct","shear"):
            aa,bb=constraint_lists(a,key);cc,dd=constraint_lists(c,key)
            assert np.array_equal(aa,cc) and np.array_equal(bb,dd)
        assert np.array_equal(a.area*prm.mass,mass) and np.array_equal(a.rest,rest)
        r,pp,vv=dynamic(a,rest,q,H,K,P,Lb,oa,Ps,Ls,sa,Pt,Lt,F,E,L,A,guard,tag)
        results[tag]=r;np.savez(out/f"{tag}.npz",positions=pp,velocities=vv)
        print("DYNAMIC",tag,json.dumps({k:v for k,v in r.items() if k!="records"},allow_nan=False),flush=True)
    np.savez(out/"material.npz",rest=rest,faces=F,edges=E,mass=mass,pin_ids=np.flatnonzero(pins),hinges=H,metric_weights=w,initial=q)
    report=dict(status="S7 coupon research only, not a material model selection",params=vars(prm),clock_hz=HZ,duration_s=1,
                initial_fold_deg=15,material_area_m2=float(A.sum()),mass_kg=float(mass.sum()),rest_sha256=digest(rest),
                hinge_count=len(H),edge_count=len(E),static_case_count=len(cases),calibration=calib,static=cases,near=near,negative=neg,
                energy_upper_ours=ENERGY_UPPER,no_general_selfcontact_or_thickness=True,results=results,
                wall_s=time.monotonic()-t0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps(dict(wall_s=report["wall_s"],status={k:v["status"] for k,v in results.items()}),allow_nan=False),flush=True)
if __name__=="__main__":run()
