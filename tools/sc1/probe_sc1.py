"""SC1 one controlled, uncut cloth self-contact numerical experiment.
No render, tear, export, calibration, historical or natural drape claim.
Existing material law; one explicit kinematic driver within the same sheet.
Only the ON arm adds unilateral normal contact. Thickness is ours.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from fractions import Fraction
from pathlib import Path
import numpy as np
from loomcloth import tear
from loomcloth.physics import ClothParams,compliance
from probe_b0_loomcloth import B0Cloth,metric
import diagnose_finite_triangle_fast as finite
import diagnose_finite_triangle_contact as scalar
from tear_quality_contract import finite_self_gate
HZ=144;END=72;COLS=3;ROWS=13;DX=.025
D=.002;RESPONSE=.00225;GUARD_NUM=2001;GUARD_DEN=1000000;MAXDEPTH=12
CAP=56.;MAXSTEP=.0125;MAXDISPLAY=.05;PIN=.0001
FA="c4c232cb261db57632e657435d3738f050c9ab6e"
FS="472ebf799e23ee16650483d12b50cc8cc5303e50"
TINY=1e-14
def norm(x):return np.linalg.norm(x,axis=-1)
def chk(q,msg):
    if not q:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def blob(p):
    b=Path(p).read_bytes();return hashlib.sha1(("blob "+str(len(b))+"\0").encode()+b).hexdigest()
def params():return ClothParams(gravity=9.81,damping=1.3,wind=(0.,0.,0.),turbulence=0.,mass=2.5,structural=1.,shear=.97,bending=.018,drag=1.1,tangent_drag=.04,seed=tear.SEED,iterations=8,substeps=1)
def pointseg(p,a,b):
    e=b-a;den=float(e@e)
    chk(den>1e-24,"degenerate segment")
    t=float(np.clip((p-a)@e/den,0.,1.))
    return t,a+t*e
def vf(P):
    p,a,b,c=P;u=b-a;v=c-a;w=p-a
    uu=float(u@u);vv=float(v@v);uv=float(u@v);det=uu*vv-uv*uv
    chk(det>1e-24,"degenerate face")
    s=float((vv*(w@u)-uv*(w@v))/det);t=float((uu*(w@v)-uv*(w@u))/det)
    cand=[]
    if min(s,t,1-s-t)>=0.:
        a1=np.array([1-s-t,s,t]);r=p-a1@P[1:];cand.append((float(r@r),a1,r))
    for i,j in ((0,1),(1,2),(2,0)):
        t,q=pointseg(p,P[i+1],P[j+1]);r=p-q;w=np.zeros(3);w[i]=1-t;w[j]=t
        cand.append((float(r@r),w,r))
    dd,w,r=min(cand,key=lambda x:x[0])
    return math.sqrt(max(dd,0.)),np.r_[1.,-w],r
def ee(P):
    a,b,c,d=P;u=b-a;v=d-c;w=a-c
    uu=float(u@u);vv=float(v@v);uv=float(u@v);det=uu*vv-uv*uv
    chk(min(uu,vv)>1e-24,"degenerate edge")
    cand=[]
    if det>1e-20*uu*vv:
        s=float((uv*(w@v)-vv*(w@u))/det);t=float((uu*(w@v)-uv*(w@u))/det)
        if 0<=s<=1 and 0<=t<=1:
            r=(a+s*u)-(c+t*v);cand.append((float(r@r),s,t,r))
    for s,p in ((0.,a),(1.,b)):
        t,q=pointseg(p,c,d);r=p-q;cand.append((float(r@r),s,t,r))
    for t,p in ((0.,c),(1.,d)):
        s,q=pointseg(p,a,b);r=q-p;cand.append((float(r@r),s,t,r))
    dd,s,t,r=min(cand,key=lambda x:x[0])
    return math.sqrt(max(dd,0.)),np.array([1-s,s,-(1-t),-t]),r
def near(P,kind):return vf(P) if kind==0 else ee(P)
def threat(A,B,kind,threshold):
    # Floating conservative-search proposal only. Exact dyadic acceptance is
    # separate and does not trust this search or closest routine.
    d=B-A; cut=1 if kind==0 else 2
    L=float(np.max(norm(d[:cut,None]-d[None,cut:])))
    def q(t):return near(A+t*d,kind)
    def rec(l,r,depth):
        lo=q(l)
        if lo[0]<=threshold:return (l,lo)
        m=.5*(l+r);mid=q(m)
        if mid[0]-L*(r-l)*.5>threshold+1e-12:return None
        if depth>=MAXDEPTH:return (l,lo)
        x=rec(l,m,depth+1)
        return x if x is not None else rec(m,r,depth+1)
    return rec(0.,1.,0)
def impulse_project(P,inv,a,n,lam,target=RESPONSE):
    # Hard unilateral contact α=0; λ release only undoes an accumulated
    # positive correction. Never a negative total contact multiplier.
    C=float(n@(a@P))-target;den=float(inv@(a*a))
    if den<=0:
        if C<0:raise ValueError("all-fixed incompatible contact")
        return 0.,0.,C
    nl=max(0.,lam-C/den);dl=nl-lam
    P+= (inv*a*dl)[:,None]*n
    return nl,dl,C
def feature_pairs(F,E,N):
    VF=np.array([[p,*f] for p in range(N) for f in F if p not in f],np.int64)
    EE=np.array([[*E[i],*E[j]] for i in range(len(E)) for j in range(i+1,len(E)) if not set(E[i])&set(E[j])],np.int64)
    # Pair identifiers for reconstructing views in hash.
    VFi=np.array([(p,j) for p in range(N) for j,f in enumerate(F) if p not in f],np.int64)
    EEi=np.array([(i,j) for i in range(len(E)) for j in range(i+1,len(E)) if not set(E[i])&set(E[j])],np.int64)
    return (VF,EE),(VFi,EEi)
def boxes(p,q,I,margin):
    a=p[I];b=q[I]
    mn=np.nextafter(np.minimum(a.min(axis=1),b.min(axis=1))-margin,-np.inf)
    mx=np.nextafter(np.maximum(a.max(axis=1),b.max(axis=1))+margin,np.inf)
    return mn,mx
def cells(lo,hi):
    a=np.floor(lo/DX).astype(np.int64);b=np.floor(hi/DX).astype(np.int64)
    chk(np.prod(b-a+1)<=4096,"swept grid overrun")
    return ((i,j,k) for i in range(int(a[0]),int(b[0])+1) for j in range(int(a[1]),int(b[1])+1) for k in range(int(a[2]),int(b[2])+1))
def broad(p,q,F,E,pairidx):
    N=len(p);I=(np.arange(N)[:,None],F,E)
    box=[boxes(p,q,i,RESPONSE) for i in I]
    g={}
    for k,(a,b) in enumerate(box):
        for j,(lo,hi) in enumerate(zip(a,b,strict=True)):
            for cell in cells(lo,hi):
                g.setdefault(cell,[[],[],[]])[k].append(j)
    raw=[set(),set()]
    for P,T,Q in g.values():
        raw[0].update((i,j) for i in P for j in T)
        for i in range(len(Q)):
            for j in range(i+1,len(Q)):
                if Q[i]!=Q[j]:raw[1].add(tuple(sorted((Q[i],Q[j]))))
    ids=[];total=0;miss=0
    for kind,(ak,bk) in enumerate(((0,1),(2,2))):
        A,B=box[ak],box[bk];pair=pairidx[kind];i,j=pair.T
        ov=np.all((A[0][i]<=B[1][j])&(B[0][j]<=A[1][i]),axis=1)
        brute=np.flatnonzero(ov)
        missing=[k for k in brute if tuple(pair[k]) not in raw[kind]]
        miss+=len(missing);total+=len(brute);ids.append(brute)
    chk(miss==0,"hash missed swept brute pair")
    return ids,total,len(g)
def integer_points(p,q):
    raw=[float(v).as_integer_ratio() for v in np.r_[p.ravel(),q.ravel()]]
    n=max(d.bit_length()-1 for _,d in raw);S=1<<n
    ar=np.asarray([a*(S//d) for a,d in raw],object).reshape(2,*p.shape)
    return ar[0],ar[1],S
def i_vector(n):
    ar=[float(x).as_integer_ratio() for x in n]
    s=max(d for _,d in ar)
    return [a*(s//d) for a,d in ar]
def exact_pair_certificate(P,Q,Pi,Qi,S,kind,threshold=(GUARD_NUM,GUARD_DEN)):
    # At any time in an interval every relative point of the two convex
    # primitives is in the convex hull of the endpoint vertex differences.
    # A fixed axis proves a distance lower bound; all dot products and
    # comparisons on those represented dyadic coordinates are exact.
    cut=1 if kind==0 else 2
    a=(Pi[:cut,None]-Pi[None,cut:]).reshape(-1,3).tolist()
    b=(Qi[:cut,None]-Qi[None,cut:]).reshape(-1,3).tolist()
    dv=Q-P;num,den=threshold
    def test(l,r,H):
        m=(l+r)/(2*H);dist,_,axis=near(P+m*dv,kind)
        if dist<=0.:return False,None
        n=i_vector(axis);nn=sum(t*t for t in n)
        if nn<=0:return False,None
        w=min(sum(n[k]*(x[k]*(H-u)+y[k]*u) for k in range(3)) for u in (l,r) for x,y in zip(a,b,strict=True))
        if w>0 and w*w*den*den >= num*num*nn*(S*H)**2:
            return True, float(w/(math.sqrt(nn)*(S*H)))
        return False,None
    def recurse(l,r,H,depth):
        ok,val=test(l,r,H)
        if ok:return True,val,1,None
        if depth>=MAXDEPTH:return False,None,0,[l/H,r/H]
        m=l+r
        a1,v1,n1,f1=recurse(2*l,m,2*H,depth+1)
        if not a1:return a1,v1,n1,f1
        a2,v2,n2,f2=recurse(m,2*r,2*H,depth+1)
        return a2,min(v1,v2) if a2 else None,n1+n2,f2
    return recurse(0,1,1,0)
def exact_upper_witness(P,kind,w):
    # Actual endpoint witness from convex weights; normalize rationals
    # exactly, so even rounding of closest-point weights cannot fake gap.
    cut=1 if kind==0 else 2
    W=[Fraction(float(abs(x))) for x in w]
    s=sum(W[:cut]);t=sum(W[cut:])
    chk(s>0 and t>0 and min(W)>=0,"convex witness")
    X=[[Fraction(float(a)) for a in r] for r in P]
    d=[sum(W[i]/s*X[i][k] for i in range(cut))-sum(W[i]/t*X[i][k] for i in range(cut,4)) for k in range(3)]
    d2=sum(x*x for x in d)
    return d2 < Fraction(1,500)**2,float(math.sqrt(float(d2)))
def cert(p,q,F,E,pairs,pairidx,negative=False):
    cand,total,ncells=broad(p,q,F,E,pairidx);Pi,Qi,S=integer_points(p,q)
    low=float("inf");leaves=0;fail=[];witness=None
    for kind,ids in enumerate(cand):
        for k in ids:
            v=pairs[kind][k];A=p[v];B=q[v]
            if negative:
                dd,w,_=near(B,kind)
                if dd<D-1e-6:
                    ok,gap=exact_upper_witness(B,kind,w)
                    if ok and (witness is None or gap<witness["upper_gap_m"]):witness=dict(kind=kind,feature_pair=int(k),vertices=v.tolist(),upper_gap_m=gap)
                continue
            # A cheap, independently outward-rounded AABB component gap
            # may prove the entire chord. Remaining pairs use exact axes.
            a=B;u=Pi[v];w=Qi[v]
            ok,lb,cnt,when=exact_pair_certificate(A,B,u,w,S,kind)
            if not ok:
                fail.append(dict(kind=kind,feature_pair=int(k),vertices=v.tolist(),unresolved_chord_interval=when));break
            low=min(low,lb);leaves+=cnt
        if fail:break
    return dict(certified=not fail if not negative else None,minimum_certified_gap_m=None if math.isinf(low) else low,
                chord_candidate_pairs=total,hash_cells=ncells,hash_missing=0,certified_leaves=leaves,failure=fail,endpoint_thickness_witness=witness)
def finite_check(p,F):
    return finite_self_gate(p,F,finite.audit)
def make():
    x=np.tile((np.arange(COLS)-1)*DX,ROWS);s=np.repeat(np.arange(ROWS)*DX,COLS)
    R=np.column_stack([x,-s,np.zeros_like(x)])
    yz=np.zeros((ROWS,2));yz[:5,1]=.1-np.arange(5)*DX
    for k in range(4):
        th=(2*k+1)*math.pi/8
        yz[k+5]=yz[k+4]+DX*np.array([math.sin(th),-math.cos(th)])
    for k in range(9,ROWS):yz[k]=yz[k-1]+np.array([0.,DX])
    P=np.column_stack([x,np.repeat(yz[:,0],COLS),np.repeat(yz[:,1],COLS)])
    pins=np.repeat(np.arange(ROWS)<=8,COLS)
    c=B0Cloth(R,COLS,ROWS,params(),pinned=pins)
    c.pos=P.copy();c.prev=P.copy();c.vel[:]=0.;c.time=0.
    F=c.tris;E=tear._edges(F);L=norm(R[E[:,1]]-R[E[:,0]]);A=tear._areas(R,F)
    chk(len(P)==39 and len(F)==48 and abs(A.sum()-.015)<1e-12,"coupon material")
    prep=metric(P,P,F,E,L,A);chk(prep["material_gate"] and all(abs(prep[k]-1.)<1e-12 for k in ("material_chord_edge_min_bound","material_chord_edge_max_bound","material_chord_face_min_bound","material_chord_face_max_bound","total_area_ratio")),"initial isometry")
    pairs,pairidx=feature_pairs(F,E,len(P))
    return c,R,P,pins,F,E,L,A,pairs,pairidx
def driver(initial,k):
    u=min(1.,k/36);theta=math.pi/3*(u*u*(3.-2*u))
    p=initial.copy();n=4*COLS;z=initial[:n,2]
    p[:n,1]=z*math.sin(theta);p[:n,2]=z*math.cos(theta)
    return p
def advance(c,target,on,F,E,pairs,pairidx):
    prm=c.params;free=c.inv_mass>0;h=1/HZ
    n=c.vertex_normals();rel=-c.vel;vn=np.sum(rel*n,axis=1);speed=np.linalg.norm(rel,axis=1)+1e-9
    f=n*(prm.drag*vn*abs(vn)*c.area)[:,None];tang=rel-vn[:,None]*n
    f+=tang*(prm.tangent_drag*speed*c.area)[:,None]
    acc=f*c.inv_mass[:,None];acc[:,1]-=prm.gravity;acc+=np.asarray((0.,0.,0.),float)
    vel=(c.vel+acc*h)*np.exp(-prm.damping*h);old=c.pos.copy();c.prev=old.copy()
    x=c.pos+vel*h;x[~free]=target[~free]
    lam={key:[np.zeros(len(pair)) for pair,_ in batches] for key,batches in c.constraints.items()}
    fixed=dict(struct=prm.structural,shear=prm.shear,bend=prm.bending)
    active={};events=[];broadtotal=0;brcells=0
    for sweep in range(8):
        for key in ("struct","shear","bend"):c._solve(key,x,compliance(fixed[key])/(h*h),lam[key])
        c._collide(x)
        if not on:continue
        cand,total,ncells=broad(old,x,F,E,pairidx);broadtotal+=total;brcells=max(brcells,ncells)
        keys=set(active)
        for kind,ids in enumerate(cand):keys.update((kind,int(k)) for k in ids)
        for kind,k in sorted(keys):
            v=pairs[kind][k];P=old[v];Q=x[v].copy();past=active.get((kind,k))
            th=threat(P,Q,kind,RESPONSE)
            if th is None and past is None:continue
            if th is not None:
                timehit,(dist,a,vec)=th
                chk(dist>1e-12,"ambiguous threat side normal")
                normal=vec/dist
                # Safe-side bracket must agree with previous accepted side.
                od,oa,ovec=near(P,kind)
                chk(od>=D-1e-12 and float(normal@ovec)>0.,"uncertain previous safe side")
                prevlam=0. if past is None else past[2]
            else:
                a,normal,prevlam=past;timehit=None
            newlam,dl,C=impulse_project(Q,c.inv_mass[v],a,normal,prevlam)
            if dl:
                x[v]=Q
                # Equal/opposite weighted impulse includes fixed reaction.
                ev=dict(sweep=sweep,kind=kind,feature_pair=k,vertex_ids=v.tolist(),lambda_old=prevlam,lambda_new=newlam,lambda_delta=dl,
                        C_m=C,toi_lower=timehit,weights=a.tolist(),normal=normal.tolist(),
                        correction_m=float(np.max(norm((c.inv_mass[v]*a*dl)[:,None]*normal))),
                        fixed_reaction_impulse_Ns=(-np.sum((a[~free[v]]*dl/h)[:,None]*normal,axis=0)).tolist())
                events.append(ev)
            if newlam>0.:active[(kind,k)]=(a,normal,newlam)
            elif (kind,k) in active:del active[(kind,k)]
    c.vel=(x-old)/h
    normal_impulses=[]
    for (kind,k),(a,n,l) in sorted(active.items()):
        v=pairs[kind][k];den=float(c.inv_mass[v]@(a*a));vr=float(n@(a@c.vel[v]))
        if den>0 and vr<0:
            j=-vr/den;before=c.vel[v].copy()
            c.vel[v]+= (c.inv_mass[v]*a*j)[:,None]*n
            after=float(n@(a@c.vel[v]))
            mass=c.area[v]*c.params.mass
            dk=float(.5*np.sum(mass[:,None]*(c.vel[v]**2-before**2)))
            normal_impulses.append(dict(kind=kind,feature_pair=k,impulse_Ns=j,relative_before=vr,relative_after=after,kinetic_change_J=dk))
    c.pos=x;c.time+=h
    return dict(projection_events=events,normal_velocity_events=normal_impulses,broadphase_pairs_across_sweeps=broadtotal,max_hash_cells=brcells,active_count=len(active))
def controls():
    V=np.array([[0.,0.,.01],[-.02,-.02,0.],[.02,-.02,0.],[0.,.02,0.]])
    W=np.array([[-.02,0.,0.],[.02,0.,0.],[0.,-.02,-.01],[0.,.02,-.01]])
    # VF plus EE endpoints clear, crossing interior. EE first edge above
    # second, so move second through first from negative to positive.
    cases=[]
    for kind,P,Q in ((0,V,V+np.array([[0,0,-.02],[0,0,0],[0,0,0],[0,0,0.]])),
                     (1,W,W+np.array([[0,0,0],[0,0,0],[0,0,.02],[0,0,.02]]))):
        for a,b in ((P,Q),(Q,P)):
            d0,w0,z0=near(a,kind);d1,w1,z1=near(b,kind)
            chk(abs(d0-.01)<1e-12 and abs(d1-.01)<1e-12 and near(.5*(a+b),kind)[0]<1e-12,"analytic tunneling")
            i,j,S=integer_points(a,b)
            c=exact_pair_certificate(a,b,i,j,S,kind);chk(not c[0],"CCD tunneling missed")
            hit=threat(a,b,kind,RESPONSE);chk(hit is not None and .38<hit[0]<.40,"swept threat bracket")
            _,(dist,w,vec)=hit;n=vec/dist
            X=b.copy();inv=np.ones(4);old=X.copy();lam,dl,C=impulse_project(X,inv,w,n,0.)
            chk(lam>0 and abs(n@(w@X)-RESPONSE)<1e-12 and norm((X-old).sum(axis=0))<1e-12,"analytic normal projection/COM")
            Y=a.copy();Z=Y.copy();l,dl,C=impulse_project(Y,inv,w,n,0.)
            chk(l==0 and np.array_equal(Y,Z),"separated no suction")
            try:impulse_project(b.copy(),np.zeros(4),w,n,0.)
            except ValueError:pass
            else:raise ValueError("all-fixed intersection not held")
            Q0=a.copy();Qa=a.copy();Qa[0,2]+=.001
            ii,jj,SS=integer_points(Q0,Qa)
            chk(exact_pair_certificate(Q0,Qa,ii,jj,SS,kind)[0],"separated CCD control")
            cases.append(dict(kind=kind,reverse=bool(a is Q),first_shell_t=.4,cross_t=.5,response_lower_t=hit[0],positive_lam=lam))
    # Winding and finite-feature/parallel controls, not infinite-plane hits.
    chk(abs(vf(V[[0,1,3,2]])[0]-.01)<1e-12,"winding parity")
    Vout=V.copy();Vout[0]=[.1,.1,0.]
    chk(vf(Vout)[0]>.05,"outside triangle")
    Epar=np.array([[0.,0.,0.],[.04,0.,0.],[.01,.002,0.],[.03,.002,0.]])
    chk(abs(ee(Epar)[0]-D)<1e-12,"parallel exact-touch")
    ii,jj,S=integer_points(Epar,Epar+np.array([0,0,.01]))
    chk(not exact_pair_certificate(Epar,Epar+np.array([0,0,.01]),ii,jj,S,1)[0],"margin exact touch unresolved")
    Eout=Epar.copy();Eout[2:,0]+=.06
    chk(ee(Eout)[0]>.02,"finite outside edge")
    # Moving apart from exact shell touch, target buffer may engage but
    # this is not a physical penetration or exact strict guard pass.
    Esep=Epar.copy();Esep[2:,1]+=.01
    chk(threat(Epar,Esep,1,RESPONSE) is not None and ee(Esep)[0]>RESPONSE,"touch separating")
    # Swept hash completeness on a disjoint primitive pair, with
    # negative indices, shared cell borders, multi-cell path and duplicates.
    H=np.array([[-.05,-.025,0.],[0.,-.025,0.],[-.025,0.,0.],
                [-.05,-.025,.05],[0.,-.025,.05],[-.025,0.,.05]])
    H1=H.copy();H1[3:,2]=-.05
    FF=np.array([[0,1,2],[3,4,5]],np.int64);EE=tear._edges(FF)
    PP,II=feature_pairs(FF,EE,len(H));ids,total,g=broad(H,H1,FF,EE,II)
    chk(total>0 and len(ids[0])>0 and len(ids[1])>0 and g>1,"swept broadphase primitive controls")
    chk((-1,-1,-1) in list(cells(np.full(3,-DX),np.zeros(3))),"negative grid boundary")
    return dict(crossing_controls=cases,winding_finite_outside_parallel_grazing_allfixed=True,
                swept_hash_adversarial_pairs=total,swept_hash_adversarial_cells=g,hash_missing=0)
def run(out):
    started=time.monotonic();cpu=time.process_time();out.mkdir(parents=True,exist_ok=False)
    status=None;reports={};unit=None;P0=None;ds={}
    try:
        chk(blob(finite.__file__)==FA and blob(scalar.__file__)==FS,"prior finite predicate provenance")
        unit=controls()
        for name in ("OFF","ON"):
            c,R,P,pins,F,E,L,A,pairs,pairidx=make();P0=P
            ds[name]=dict(c=c,R=R,P0=P,pins=pins,F=F,E=E,L=L,A=A,pairs=pairs,pairidx=pairidx,positions=[P.copy()],velocities=[c.vel.copy()],records=[],stop=None)
        a=ds["ON"];start_cert=cert(P0,P0,F,E,pairs,pairidx);start_finite=finite_check(P0,F)
        chk(start_cert["certified"] and start_finite["static_finite_pass"],"initial positive clearance or finite gate unavailable")
        for d in ds.values():
            d["records"].append(dict(tick=0,metric=metric(P0,P0,F,E,L,A),finite=start_finite,chord=start_cert,pin_error=0.,passed=True))
        first_active=None;off_negative=None;same_prefix=True
        for k in range(1,END+1):
            if time.monotonic()-started>CAP:status="internal time cap, reserve evidence";break
            for name in ("OFF","ON"):
                d=ds[name]
                if d["stop"] is not None:continue
                c=d["c"];old=c.pos.copy();target=driver(P0,k)
                try:ev=advance(c,target,name=="ON",F,E,pairs,pairidx)
                except ValueError as ex:d["stop"]="fail-closed during candidate solve: "+str(ex);continue
                p=c.pos;pin=float(np.max(norm(p[pins]-target[pins])));clock=abs(c.time-k/HZ)
                chk(np.isfinite(p).all() and np.isfinite(c.vel).all(),"nonfinite state")
                mm=metric(old,p,F,E,L,A);step=float(np.max(norm(p-old)))
                chord=cert(old,p,F,E,pairs,pairidx,negative=name=="OFF")
                ff=finite_check(p,F)
                display_step=float(np.max(norm(p-d["positions"][k-6]))) if k%6==0 else None
                good=bool(mm["material_gate"] and pin<=PIN and clock<=1e-10 and step<=MAXSTEP and (display_step is None or display_step<=MAXDISPLAY))
                witness=chord.get("endpoint_thickness_witness")
                if name=="OFF" and witness is not None and good:
                    if off_negative is None:off_negative=dict(tick=k,witness=witness,finite=ff)
                if name=="ON" and first_active is None and any(e["lambda_delta"]!=0. for e in ev["projection_events"]):first_active=k
                if name=="ON":good=bool(good and chord["certified"] and ff["static_finite_pass"])
                d["positions"].append(p.copy());d["velocities"].append(c.vel.copy())
                d["records"].append(dict(tick=k,clock_error_s=clock,pin_error=pin,metric=mm,step_m=step,display_step_m=display_step,
                                         finite=ff,chord=chord,contact=ev,passed=good))
                if not good:d["stop"]="old numerical gate or independent contact failure at tick "+str(k)
            if first_active is None:
                on,off=ds["ON"],ds["OFF"]
                if len(on["positions"])==len(off["positions"]):
                    same_prefix &= np.array_equal(on["positions"][-1],off["positions"][-1]) and np.array_equal(on["velocities"][-1],off["velocities"][-1])
                if not same_prefix:status="precontact parity fail";break
            if ds["ON"]["stop"] is not None:
                status=ds["ON"]["stop"]
                if off_negative is not None or ds["OFF"]["stop"] is not None:break
            if k%12==0:print("TICK",k,"ON",len(ds["ON"]["positions"]),"OFF",len(ds["OFF"]["positions"]),"wall",time.monotonic()-started,flush=True)
        passed=bool(status is None and first_active is not None and off_negative is not None and same_prefix and len(ds["ON"]["positions"])==END+1 and all(r["passed"] for r in ds["ON"]["records"]))
        if status is None and not passed:status="incomplete ON or required OFF negative/contact evidence absent"
    except (RuntimeError,ValueError,FloatingPointError,AssertionError) as ex:
        status="preflight or run HOLD: "+str(ex);passed=False
        first_active=locals().get("first_active");off_negative=locals().get("off_negative");same_prefix=locals().get("same_prefix")
    for name,d in ds.items():
        p=np.asarray(d["positions"]);v=np.asarray(d["velocities"]);n=len(p)
        file=out/(name+"-actual.npz")
        np.savez(file,positions=p,velocities=v,rest=d["R"],initial=d["P0"],faces=d["F"],edges=d["E"],pins=np.flatnonzero(d["pins"]),
                 mass=d["c"].area*d["c"].params.mass,ticks=np.arange(n),display_ticks=np.arange(0,n,6))
        rec=d["records"];events=[e for r in rec for e in r.get("contact",{}).get("projection_events",[])]
        mm=[r["metric"] for r in rec];motion={}
        for typ,samples,hz in (("internal",p,HZ),("display",p[::6],24)):
            vals={};q=samples
            for order,label in enumerate(("step_m","speed_m_s","accel_m_s2","jerk_m_s3")):
                q=np.diff(q,axis=0) if order==0 else (q*hz if order==1 else np.diff(q,axis=0)*hz)
                if q.size:vals[label]=dict(max=float(norm(q).max()),p95=float(np.quantile(norm(q),.95)))
            motion[typ]=vals
        reports[name]=dict(ticks_saved=n,stop=d["stop"],actual_sha256=sha(file),records=rec,actual_contact_corrections=len(events),
                            max_projection_m=max((e["correction_m"] for e in events),default=0.),motion=motion,
                            material_bounds={k:[min(z[k] for z in mm),max(z[k] for z in mm)] for k in ("material_chord_edge_min_bound","material_chord_edge_max_bound","material_chord_face_min_bound","material_chord_face_max_bound","total_area_ratio")} if mm else {})
    report=dict(status="SMALL CONTROLLED SELF-CONTACT RESPONSE ONLY; PHYSICAL FULL DRAPE/HISTORICAL/ART HOLD",numeric_pass=passed,stop_reason=status,
                first_active_tick=first_active,off_negative=off_negative,precontact_pos_vel_exact=same_prefix,unit=unit,cases=reports,
                source_script_sha256=sha(__file__),finite_fast_blob=FA,finite_scalar_blob=FS,source_wrapper_sha256=sha(__import__("tear_quality_contract").__file__),
                declared=dict(hz=HZ,end_tick=END,vertices=39,faces=48,spacing_m=DX,thickness_m_ours=D,response_m=RESPONSE,certificate_guard_m=GUARD_NUM/GUARD_DEN,
                              max_depth=MAXDEPTH,margin_per_primitive_m=RESPONSE,cell_m=DX,material=vars(params()),normal_compliance=0.,contact_friction=0.,
                              normal_target_restitution=0.,frame_max_tick_step_m=MAXSTEP,display_step_limit_m=MAXDISPLAY,clock_and_geometry_old=True,
                              solver_trial_states_not_accepted=True,no_render_no_seam_no_rerun=True),
                time_wall_s=time.monotonic()-started,cpu_s=time.process_time()-cpu,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="cases"},allow_nan=False),flush=True)
    print(json.dumps({k:{a:b for a,b in v.items() if a!="records"} for k,v in reports.items()},allow_nan=False),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);run(ap.parse_args().output)
