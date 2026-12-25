# Independent saved-array readback only: no imports of experiment/runner, no solver.
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import hashlib,json,math,time
import numpy as np
base=Path("loomcloth-tear-curtain-local/corrected/f4-c1-strip-equilibrium")
t0=time.perf_counter()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={"PLAN.md":"fb59d8e9aa7894f6d09605d5a59a98fb5b922e6ceaccb5dcf01c4cb9a7da9247","strip.py":"cd5b1b227b4200a761d8a5133fe778392953165586dd75f7c00150c3a4ebab72","actual/arrays.npz":"2eab5523af9d0d7559c3f0889ca867e4cf65e2843769d158f2cedea01d28797b","actual/evidence.json":"7b5f084b436e53e941f31f8e0bd90953ee4fb12092d2dd7109455eebcc685d3b"}
assert all(sha(base/k)==v for k,v in pins.items())
e=json.loads((base/"actual/evidence.json").read_text())
assert all(sha(base.parent/k)==v for k,v in e["frozen"].items())
assert sha(Path("research-common-preflight-private-20261225/research_preflight.py"))=="524c7676c0f4e6811745a4b73d26036e043979214b35b3beec2b7797ef87d44b"
assert e["status"]=="HOLD" and len(e["loads"])==1 and e["optimizer_counters"]=={"eval":13,"accepted":12}
ld=e["loads"][0]; assert ld["lambda_g"]==.025 and ld["passed"] is False
A=np.load(base/"actual/arrays.npz",allow_pickle=False);pfx="load0.025_";get=lambda k:A[pfx+k]
assert all(np.isfinite(A[k]).all() for k in A.files)
r,f3,f6,s=A["r"],A["f3"],A["f6"],A["s"]; h=np.diff(s);P=get("last_P");q=get("last_q");d=get("last_d")
assert r.shape==(165,2) and f3.shape==(64,3) and f6.shape==(64,6)
close=lambda a,b,atol=1e-12,rtol=1e-9:np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
# Frozen grid and positively oriented complete rectangular triangulation, exact corner coordinates.
assert np.array_equal(r[:,0],np.repeat(r[::5,0],5)) and np.array_equal(r[:,1],np.tile(r[:5,1],33))
assert np.array_equal(s,r[::10,0]) and (h>0).all() and (np.diff(r[:5,1])>0).all()
SF=list(map(F,s)); HF=[b-a for a,b in zip(SF,SF[1:])]
R=[tuple(map(F,z)) for z in r]
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def mul(a,b):return tuple(x*b for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
areas=[]; keys=set();edgecount=Counter();group=Counter()
for i,(a,b,c) in enumerate(f3):
    tr=(R[a],R[b],R[c]); ar=cross(sub(tr[1],tr[0]),sub(tr[2],tr[0]))/2; assert ar>0;areas.append(ar)
    assert len({a,b,c})==3 and set(f6[i,:3])=={a,b,c}
    key=tuple(sorted((int(a),int(b),int(c))));assert key not in keys;keys.add(key)
    ii=min(int(a)//10,int(b)//10,int(c)//10); jj=min(int(a)%5,int(b)%5,int(c)%5)//2
    av=10*ii+2*jj; expect={tuple(sorted((av,av+10,av+12))),tuple(sorted((av,av+12,av+2)))}
    assert key in expect;group[(ii,jj)]+=1
    for x,y in [(a,b),(b,c),(c,a)]:edgecount[tuple(sorted((int(x),int(y))))]+=1
assert len(group)==32 and set(group.values())=={2} and set(edgecount.values())=={1,2}
assert len(edgecount)==114 and sum(v==1 for v in edgecount.values())==36
area0=(SF[-1]-SF[0])*(R[4][1]-R[0][1]);assert sum(areas)==area0
# Consistent P2 mass based on exact triangle area: corner integral0, midside area/3.
mass=np.zeros(len(r))
for fi,ar in enumerate(areas):
    for idx in f6[fi,3:]:mass[idx]+=float(ar)*.1618/3
close(mass,A["mass"],1e-20)
lam=.025;G=9.81;w=mass.sum()*lam*G
# Integrate linear material derivative basis with rational midpoint parameter (actual prescribed chart).
T=[]
for j in range(33):
    i=min(j//2,15);u=F(j-2*i,2);v=[F(0)]*17
    for k in range(i):v[k]+=HF[k]/2;v[k+1]+=HF[k]/2
    v[i]+=HF[i]*(u-u*u/2);v[i+1]+=HF[i]*u*u/2;T.append(v)
TF=np.array(T,float); assert np.array_equal(TF,A["T"])
th=np.r_[0.,q[17:]]
close(d,q[:17,None]*np.array([np.cos(th),np.sin(th)]).T,3e-16)
J=np.zeros((165,3,33))
for i in range(17):
    J[:,0,i]=np.repeat(TF[:,i],5)*np.cos(th[i]);J[:,2,i]=np.repeat(TF[:,i],5)*np.sin(th[i])
    if i:
        J[:,0,16+i]=-np.repeat(TF[:,i],5)*d[i,1];J[:,2,16+i]=np.repeat(TF[:,i],5)*d[i,0]
close(J,get("last_J"),2e-17)
assert np.linalg.matrix_rank(J.reshape(-1,33))==33
# Reconstruct clamp derivative rows independently via barycentric Lagrange formula.
rows=[];target=[]
for v in np.flatnonzero(r[:,0]==s[0]):
    for dim in range(3):
        z=np.zeros_like(P);z[v,dim]=1;rows.append(z.ravel());target.append(0 if dim==2 else r[v,dim])
for t,ids in enumerate(f3):
    cl=np.flatnonzero(r[ids,0]==s[0])
    if len(cl)!=2:continue
    xy=r[ids]; mat=np.column_stack([np.ones(3),xy]); L=np.linalg.inv(mat); slopes=L[1]
    for k in cl:
        b=np.eye(3)[k]
        ds=np.r_[(4*b-1)*slopes, [4*(b[i]*slopes[j]+b[j]*slopes[i]) for i,j in [(0,1),(1,2),(2,0)]]]
        z=np.zeros_like(P);z[f6[t],2]=ds;rows.append(z.ravel());target.append(0)
C=np.array(rows);norm=np.linalg.norm(C,axis=1);C/=norm[:,None];target=np.array(target)/norm
close(C,A["clamp"],1e-15);close(target,A["clamp_target"],1e-15)
JJ=J.reshape(-1,33);gg=get("full_force").ravel();U,sv,V=np.linalg.svd(C,full_matrices=False);rank=np.sum(sv>sv[0]*1e-10);Qc=V[:rank].T
U,sv,V=np.linalg.svd(JJ,full_matrices=False);assert sv[-1]>sv[0]*1e-10
assert np.max(abs(C@JJ))<1e-12 and np.max(abs(C@P.ravel()-target))<1e-12
red=U@(U.T@gg);supp=Qc@(Qc.T@gg);free=gg-supp
close(red,get("reduced_residual"),1e-15);close(supp,get("support"),1e-15);close(free,get("clamp_free_residual"),1e-15)
redl=np.linalg.norm(red)/w;redinf=np.max(abs(red))/w;freel=np.linalg.norm(free)/w;freeinf=np.max(abs(free))/w
rr=ld["residual"]
close([redl,redinf,freel,freeinf],[rr[k] for k in ("reduced_l2_rel","reduced_inf_rel","full_l2_rel","full_inf_rel")],2e-10)
pull=np.max(abs(JJ.T@gg-get("last_grad")));close(pull,rr["chart_full_gradient_work_error"],1e-15)
gravity=np.zeros_like(P);gravity[:,2]=mass*lam*G
sg=supp.reshape(-1,3);gF=gravity.sum(0);sF=sg.sum(0);gM=np.cross(P,gravity).sum(0);sM=np.cross(P,sg).sum(0)
fr=np.linalg.norm(gF+sF);mr=np.linalg.norm(gM+sM)
close(sF,rr["support_force_N"],1e-15);close(sM,rr["support_moment_Nm"],1e-15)
close(gF,rr["gravity_force_N"],1e-15);close(gM,rr["gravity_moment_Nm"],1e-15)
close(fr,rr["force_imbalance_N"],1e-15);close(mr,rr["moment_imbalance_Nm"],1e-15)
# Combined shape residual discrepancy cannot be hidden by reduced nullspace.
orth=free-red;close(U.T@orth,0,2e-17);close(Qc.T@orth,0,2e-17)
assert redl<=1e-4 and redinf<=1e-5 and freel>1e-4 and freeinf>1e-5 and fr>1e-4*w and mr>1e-4*w*.06
print("residual",json.dumps({"rank_C":int(rank),"rank_J":33,"free_dof":495-int(rank),"extra_dof":495-int(rank)-33,"C_J_max":float(np.max(abs(C@JJ))),"reduced_rel_l2_inf":[redl,redinf],"full_rel_l2_inf":[freel,freeinf],"orthogonal_full_l2":float(np.linalg.norm(orth)),"force_resultant":sF.tolist(),"moment_resultant":sM.tolist(),"force_imbalance_N":fr,"moment_imbalance_Nm":mr,"force_ratio_to_gate":fr/(1e-4*w),"moment_ratio_to_gate":mr/(1e-4*w*.06),"pullback_error":pull}))
# Direct numerical reference readback from saved BVP and shooting sample. Not native BVP rerun.
gl,gw=np.polynomial.legendre.leggauss(24);u=(gl+1)/2;gw=gw/2
D=(1-u[None,:,None])*d[:-1,None]+u[None,:,None]*d[1:,None]
arc=np.sum(h[:,None]*gw[None,:]*np.linalg.norm(D,axis=2))
rr0=TF@d;ss=np.linspace(0,.06,257);ix=np.clip(np.searchsorted(s,ss,side="right")-1,0,15);uu=(ss-s[ix])/h[ix]
xx=rr0[2*ix]+h[ix,None]*(uu[:,None]*d[ix]+.5*uu[:,None]**2*(d[ix+1]-d[ix]))
close(xx,get("curve"),1e-16);close(arc,ld["reference_comparison"]["actual_area_arc_m"],2e-16)
BVP=get("BVP");shoot=get("shoot")
beta=lam*.1618*G*.06**3/7.6e-6
close(beta,ld["reference"]["beta"],1e-15)
assert np.max(abs(BVP[0]-shoot[0]))<=1e-7 and np.max(abs(BVP[2:]-shoot[2:]))<=1e-8
# Cubic Hermite theta using saved physical t-grid derivative; quadrature of cos theta & sin theta.
t=np.linspace(0,1,257);dt=1/256;mom=[];err=[]
for c in (BVP,shoot):
    a,b=c[0,:-1,None],c[0,1:,None]; da,db=c[1,:-1,None]*dt,c[1,1:,None]*dt
    thq=(2*u**3-3*u**2+1)*a+(-2*u**3+3*u**2)*b+(u**3-2*u**2+u)*da+(u**3-u**2)*db
    pos=np.r_[[[0.,0.]],np.cumsum(np.column_stack([np.cos(thq)@gw,np.sin(thq)@gw])*dt*.06,axis=0)]
    err.append(float(np.max(abs(pos-c[2:].T))))
    # distributed vertical load clamp moment via x-position integral; equivalent theta'_0.
    zt=t[:-1,None]+dt*u[None,:]
    M=w*.06*float(np.sum((1-zt)*np.cos(thq)*dt*gw))
    mom.append(M)
    assert abs(c[0,0])<1e-7 and abs(c[1,-1])<1e-7
    close(M,(7.6e-6*.005/.06)*c[1,0],1e-15)
curve_err=np.max(np.linalg.norm(xx-BVP[2:].T,axis=1));tiperr=abs(xx[-1,1]-BVP[3,-1]);rm=ld["reference"]["metrics"]["clamp_moment_Nm"];momenterr=abs(np.linalg.norm(sM)-abs(rm))/abs(rm)
close(curve_err,ld["reference_comparison"]["max_curve_error_m"],1e-15);close(momenterr,ld["reference_comparison"]["clamp_moment_error_rel"],1e-9)
assert curve_err<=.005*.06 and tiperr<=max(.0001,.02*abs(BVP[3,-1])) and momenterr>.02
# Same stored reduced coefficient/Hessian; no fresh perturbation or solve.
root=ld["root"]; eb=.5*get("last_b")@get("last_coeff");eg=-lam*G*mass@P[:,2]
close(eb,root["Eb"],1e-20); close(eg,root["Eg"],1e-20)
close(root["Em"]+eb+eg,root["E"],1e-20)
H1,H2=get("H1"),get("H2");sym=max(np.linalg.norm(H-H.T,2)/np.linalg.norm(H,2) for H in (H1,H2));de=np.linalg.norm(H1-H2,2);ev=np.linalg.eigvalsh((H2+H2.T)/2);lim=4*de+64*np.finfo(float).eps*np.linalg.norm(H2,2)
assert sym<=1e-5 and ev[0]>lim
close([sym,de,ev[0],ev[-1],lim],[ld["stability"][k] for k in ("symmetry_rel","two_scale_difference","lambda_min","lambda_max","required_margin")],1e-12)
print("reference",json.dumps({"arc_m":arc,"tip":xx[-1].tolist(),"tip_ref":BVP[2:,-1].tolist(),"curve_error_m":curve_err,"tip_sag_error_m":tiperr,"hermite_sample_error_m":err,"clamp_moment_ref":mom,"clamp_moment_rel_error":momenterr,"gravity_J":eg,"HHJ_J":eb,"Hmin":ev[0],"Hmax":ev[-1],"positive_screen_margin":lim}))
# Exact dyadic rest pair gap, integer-scaled geometry for all nonincident pairs.
# Rectangular triangulation was independently proved above, so nonincident triangle intersections excluded topologically.
scale=max(z.denominator for p in R for z in p);RI=[tuple(int(z*scale) for z in p) for p in R]
def dist2_seg_point(p,a,b):
    e=sub(b,a);v=sub(p,a);den=dot(e,e);x=dot(v,e)
    if x<=0:return F(dot(v,v))
    if x>=den:return F(dot(sub(p,b),sub(p,b)))
    return F(dot(v,v)*den-x*x,den)
counts=Counter();restmin=None
for i,fi in enumerate(f3):
    a=[RI[j] for j in fi]
    for j in range(i):
        fj=f3[j];inc=len(set(fi)&set(fj));counts[inc]+=1
        if inc:continue
        b=[RI[k] for k in fj]
        box=sum(max(0,min(p[k] for p in a)-max(p[k] for p in b),min(p[k] for p in b)-max(p[k] for p in a))**2 for k in range(2))
        if restmin is not None and box>=restmin:continue
        vv=min([dist2_seg_point(p,t[k],t[(k+1)%3]) for pset,t in [(a,b),(b,a)] for p in pset for k in range(3)])
        if restmin is None or vv<restmin:restmin=vv
restmin/=scale**2;assert restmin>0
assert restmin==F(e["preflight"]["setup"]["reference_distance"]["min_squared"])
assert dict(counts)=={0:1771,1:167,2:78}
# Guard all 12 saved accepted linear slope chords and final static state.
# The norm squared min over positive-x convex hull can only occur on boundary: all six
# pair segments include all hull edges. Interior segments cannot create spurious lower min.
fs=lambda a,b: dist2_seg_point((0,0),a,b) if isinstance(a[0],int) else normseg(a,b)
def normseg(a,b):
    v=sub(b,a);den=dot(v,v)
    if not den:return dot(a,a)
    x=max(F(0),min(F(1),-dot(a,v)/den));p=add(a,mul(v,x));return dot(p,p)
def bounds(p):
    return min(normseg(a,b) for i,a in enumerate(p) for b in p[i:]),max(dot(a,a) for a in p)
def sqrtbr(a):
    n=math.isqrt(a.numerator*(1<<160)**2//a.denominator)
    return F(n,1<<160),F(n+1,1<<160)
LOW=max(F(.92),F(23,25));HIGH=min(F(1.08),F(27,25));TL=max(F(.98),F(49,50));TH=min(F(1.02),F(51,50));gap0=sqrtbr(restmin)[0];thick=F(439,2000000);guard=max(F(.000440),F(44,100000));HH=sum(HF)
def state_error(D,P):
    mx=F(0)
    for j,row in enumerate(T):
        z=tuple(sum(c*p[k] for c,p in zip(row,D)) for k in (0,1))
        for k in range(5):
            pp=P[5*j+k];assert F(pp[1])==R[5*j+k][1]
            mx=max(mx,abs(z[0]-F(pp[0]))+abs(z[1]-F(pp[2])))
    return 6*mx
def rguard(d0,d1,p0,p1,rec):
    ds=[list(map(lambda z:tuple(map(F,z)),D)) for D in (d0,d1)]
    m=min(x[0] for D in ds for x in D);mz=max(abs(x[1]) for D in ds for x in D);assert m>mz>=0
    c=(m*m-mz*mz)/(m*m+mz*mz)
    u=max(sum(abs(x) for x in sub(D[i+1],D[i]))/(HF[i]*m) for D in ds for i in range(16))
    tube=m*c-thick*u;assert tube>0
    g=gap0*min(F(1),m*c)
    pE=max(state_error(D,p) for D,p in zip(ds,[p0,p1]));assert g>=guard and g-2*thick>0 and g-2*pE>=guard
    mn=F(10);mx=F(0);lo=hi=F(0);plo=phi=F(0);pmin=F(10);pmax=F(0);pg=F(10)
    pp=[]
    for p in (p0,p1):
        assert np.array_equal(p[:,1],r[:,1])
        assert np.array_equal(p[:,0],np.repeat(p[::5,0],5)) and np.array_equal(p[:,2],np.repeat(p[::5,2],5))
        pp.append([tuple(map(F,z)) for z in p[::10][:,[0,2]]])
    for i,h in enumerate(HF):
        a,b=bounds([D[j] for D in ds for j in (i,i+1)])
        assert a>=LOW**2 and b<=HIGH**2
        mn=min(mn,a);mx=max(mx,b);lo+=h*sqrtbr(a)[0];hi+=h*sqrtbr(b)[1]
        vv=[mul(sub(z[i+1],z[i]),1/h) for z in pp];a,b=bounds(vv)
        assert a>=LOW**2 and b<=HIGH**2
        pmin=min(pmin,a);pmax=max(pmax,b);plo+=h*sqrtbr(a)[0];phi+=h*sqrtbr(b)[1];pg=min(pg,*[v[0] for v in vv])
    assert lo>=TL*HH and hi<=TH*HH and plo>=TL*HH and phi<=TH*HH
    pg=min(F(1),pg)*gap0;assert pg>=guard
    step2=max(sum((F(x)-F(y))**2 for x,y in zip(a,b)) for a,b in zip(p0,p1));assert step2<=min(F(.0125),F(1,80))**2
    out={"tube_margin":float(tube),"curve_min_length":float(sqrtbr(mn)[0]),"curve_max_length":float(sqrtbr(mx)[1]),"curve_total":[float(lo/HH),float(hi/HH)],"nonincident_lower":float(g),"rounded_proxy_error":float(pE),"rounded_proxy_gap_lower":float(g-2*pE),"p1_gap_lower":float(pg),"p1_total":[float(plo/HH),float(phi/HH)],"p1_edge_face":[float(sqrtbr(pmin)[0]),float(sqrtbr(pmax)[1])],"step_m":float(sqrtbr(step2)[1])}
    for k,v in out.items():close(v,rec[k],1e-15)
    return out
d0=np.column_stack([np.ones(17),np.zeros(17)]);p0=np.column_stack([np.repeat((TF@d0)[:,0],5),r[:,1],np.zeros(len(r))]);records=[]
previous=0
trials=ld["trials"];assert len(trials)==13 and trials[0]["kind"]=="load_start"
for i,tr in enumerate(trials[1:],1):
    assert tr["accepted"] and tr["old_exact"]["face_status"]=="PASS" and tr["old_exact"]["count"]==64 and tr["old_exact"]["min_rest_angle_deg"]>=20
    d1=get(f"accepted{i}_d");p1=get(f"accepted{i}_P");assert tr["E"]<previous;previous=tr["E"]
    records.append(rguard(d0,d1,p0,p1,tr["guard"]));d0,p0=d1,p1
assert np.array_equal(d0,d) and np.array_equal(p0,P)
rguard(d,d,P,P,ld["guard_final"])
print("geometry",json.dumps({"state_chords":len(records),"nonincident_count":counts[0],"rest_gap_m":math.sqrt(float(restmin)),"min_tube_margin":min(z["tube_margin"] for z in records),"min_curve_length":min(z["curve_min_length"] for z in records),"max_curve_length":max(z["curve_max_length"] for z in records),"min_curved_gap_m":min(z["nonincident_lower"] for z in records),"min_rounded_p1_gap":min(z["p1_gap_lower"] for z in records),"max_step_m":max(z["step_m"] for z in records),"wall_s":time.perf_counter()-t0}))
print("HOLD retained. Reduced numerical stationarity, full clamp-only failed. No solver, no general dynamics.")
