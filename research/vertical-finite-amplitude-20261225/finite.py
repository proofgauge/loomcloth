"""Scoped nonlinear 1D F4 vertical coupon, implicit midpoint. No contact/render."""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as Fr
import sys,os,time,math,json,argparse,resource,importlib.util
sys.dont_write_bytecode=True
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
V1=ROOT/'loomcloth-vertical-gravity-mode-private-20261225'
SRC=ROOT/'loomcloth-raw-extensible-strip-private-20261225/reference.py'
PLAN='6ef63283091e647cf3ef65578373cd358a0d0fca035adbb4ecfea39159363ff5'
PINS={HERE/'PLAN.md':PLAN,V1/'PLAN.md':'9ade66a3dfff82a044510b587b2631652e70689c054f3e1d8f36422052703d12',V1/'vertical.py':'88a71a09df6631cb4b8efec046238b83212674e3787e307fa4a77d70c4b2252f',V1/'actual/V1-modes-raw.npz':'83707de6ee7564d424d0fd48ed888ae72cfe5e60442871a0c5a39ae5e32c8b86',V1/'actual/V0-raw.npz':'c934ee8dc1bf867796293d9dc71420db62040e7ed351699fea7c22b2de7252dd',V1/'actual/time-384-pos.npz':'52cfabd4953b7772333848971778d2a3f04ea9975316879a5aa3e2817b8f57e5',V1/'actual/evidence.json':'922b29829e630c511aa017c538684da1b7edfd9ec665a6408549653f43a027cf',SRC:'fa60a5bc296560357009cd732d65efaae649752b9da59603efd51a7a6a418ede'}
L=.6;W=.05;SIG=.1618;G=9.81;Y=98.07/.014;B=7.6e-6
Q=SIG*G;TOT=Q*L*W;MASS=SIG*L*W;D=.0002195;EPS=1e-4
def ck(v,m):
    if not bool(v):raise ValueError(m)
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def finite(x):return np.isfinite(x).all()
def mx(x):return float(np.max(np.abs(x)))
def norm(x):return float(np.linalg.norm(x))
def budget():ck(time.monotonic()-START<54.5,'internal wall cap 54.5s')
def jsave(p,d):
    ck(not p.exists(),'immutable '+p.name);s=json.dumps(d,allow_nan=False,sort_keys=True,indent=2)
    ck(json.loads(s)==d,'JSON schema')
    tmp=p.with_suffix('.tmp')
    with tmp.open('x') as f:f.write(s+'\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def rawsave(out,name,data):
    p=out/(name+'.npz');ck(not p.exists(),'immutable raw')
    ck(all(type(v) is np.ndarray and finite(v) for v in data.values()),'finite raw arrays')
    tmp=out/(name+'.tmp')
    with tmp.open('xb') as f:np.savez(f,**data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
    jsave(out/(name+'-receipt.json'),dict(state='RAW_BEFORE_SUMMARY',source_sha256=sha(__file__),plan_sha256=PLAN,sha256=sha(p),arrays={k:dict(shape=list(v.shape),dtype=v.dtype.str,sha256=sha256(v.tobytes()).hexdigest()) for k,v in data.items()}))
def source():
    for p,h in PINS.items():ck(sha(p)==h,'source pin '+str(p))
    # Source manifest verifies the original full 37-file run exactly; nothing is re-executed.
    for line in (V1/'MANIFEST.sha256').read_text().splitlines():
        hh,path=line.split('  ',1);ck(sha(V1/path)==hh,'old manifest '+path)
    s=importlib.util.spec_from_file_location('f4raw',SRC);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    ck(m.YS==Y and m.BS==B and m.SIG==SIG,'material identity')
    return m
def herm(x,h):
    return R.hermite(x,h)
def dot(a,b):return np.einsum('...i,...i->...',a,b)
def outer(a,b):return a[..., :,None]*b[...,None,:]
class Strip:
    def __init__(self,n,o=16):
        self.n=n;self.o=o;self.h=L/n;self.nd=4*(n+1)
        self.ids=np.arange(self.nd).reshape(-1,2)[2*np.arange(n)[:,None]+np.arange(4)].reshape(n,8)
        self.row=2*np.arange(n)[:,None]+np.arange(4)
        self.free=np.ones(self.nd,dtype=bool);self.free[[0,1,2]]=False
        u,w=leggauss(o);self.u=(u+1)/2;self.s=(np.arange(n)[:,None]+self.u)*self.h
        self.w=w*self.h*W/2;self.B=herm(self.u,self.h);self.V=self.B[:,0,:];self.A=self.B[:,1,:];self.C=self.B[:,2,:]
        self.Bm=self.V.T@(self.w[:,None]*self.V)*SIG
        self.M=np.zeros((self.nd,self.nd))
        mm=np.einsum('ij,ab->iajb',self.Bm,np.eye(2)).reshape(8,8)
        np.add.at(self.M,(self.ids[:,:,None],self.ids[:,None,:]),np.broadcast_to(mm,(n,8,8)))
        self.m=self.M[np.ix_(self.free,self.free)]
        self.base=np.zeros((2*(n+1),2))
        s=np.linspace(0,L,n+1)
        self.base[::2,1]=s+Q/Y*(L*s-s*s/2)
        self.base[1::2,1]=self.h*(1+Q*(L-s)/Y)
        self.base=self.base.ravel()
        self.grav=np.zeros((2*(n+1),2));np.add.at(self.grav[:,1],self.row,np.broadcast_to(-Q*(self.w@self.V),(n,4)))
        self.grav=self.grav.ravel()
        self.trans=np.zeros((self.nd,2))
        self.trans.reshape(-1,2,2)[::2]=np.eye(2)
        self.g0=self.grad(self.base,True)[0]
        self.k0=self.grad(self.base,True)[1]
    def terms(self,x):
        local=x.reshape(-1,2)[self.row]
        a=self.A@local;b=self.C@local
        l=np.sqrt(dot(a,a));ck(finite(l) and np.min(l)>0.9,'positive finite ell domain')
        t=a/l[...,None];nn=np.stack((-t[...,1],t[...,0]),axis=-1)
        k=dot(nn,b);tb=dot(t,b)
        return local,a,b,l,t,nn,k,tb
    def grad(self,x,hess=False):
        local,a,b,l,t,nn,k,tb=self.terms(x)
        ka=-(tb/l)[...,None]*nn; kb=nn
        ga=Y*(l-1)[...,None]*t+B*k[...,None]*ka
        gb=B*k[...,None]*kb
        gg=np.einsum('qi,nqa,q->nia',self.A,ga,self.w)+np.einsum('qi,nqa,q->nia',self.C,gb,self.w)
        g=self.grav.copy();np.add.at(g,self.ids,gg.reshape(self.n,8))
        if not hess:return g
        d2ell=(np.eye(2)-outer(t,t))/l[...,None,None]
        nn2=outer(nn,nn); tn=outer(t,nn)
        kaa=(-k[...,None,None]*nn2+tb[...,None,None]*(tn+np.swapaxes(tn,-1,-2)))/l[...,None,None]**2
        kab=-outer(nn,t)/l[...,None,None]
        aa=Y*(outer(t,t)+(l-1)[...,None,None]*d2ell)+B*(outer(ka,ka)+k[...,None,None]*kaa)
        ab=B*(outer(ka,kb)+k[...,None,None]*kab);ba=np.swapaxes(ab,-1,-2);bb=B*outer(kb,kb)
        blocks=np.einsum('qi,nqab,qj,q->niajb',self.A,aa,self.A,self.w)
        blocks+=np.einsum('qi,nqab,qj,q->niajb',self.A,ab,self.C,self.w)
        blocks+=np.einsum('qi,nqab,qj,q->niajb',self.C,ba,self.A,self.w)
        blocks+=np.einsum('qi,nqab,qj,q->niajb',self.C,bb,self.C,self.w)
        H=np.zeros((self.nd,self.nd));np.add.at(H,(self.ids[:,:,None],self.ids[:,None,:]),blocks.reshape(self.n,8,8))
        ck(finite(H) and mx(H-H.T)<=max(1e-9,1e-10*mx(H)),'raw tangent symmetry')
        return g,H
    def energy(self,x):
        p,a,b,l,t,nn,k,tb=self.terms(x)
        z=self.V@p
        return np.array([Y*.5*np.sum((l-1)**2*self.w),B*.5*np.sum(k*k*self.w),-Q*np.sum(z[...,1]*self.w)])
    def deltaU(self,x0,x1):
        p0,a0,b0,l0,t0,n0,k0,tb0=self.terms(x0);p1,a1,b1,l1,t1,n1,k1,tb1=self.terms(x1)
        pd=(x1-x0).reshape(-1,2)[self.row]
        da=self.A@pd;dz=self.V@pd
        dl=dot(da,a1+a0)/(l1+l0)
        return np.array([.5*Y*np.sum(dl*(l1+l0-2)*self.w),.5*B*np.sum((k1-k0)*(k1+k0)*self.w),-Q*np.sum(dz[...,1]*self.w)])
    def qprobe(self,x,ss,der=0):
        i=np.minimum((np.asarray(ss)/L*self.n).astype(int),self.n-1)
        xi=np.asarray(ss)*self.n/L-i
        b=herm(xi,self.h)[:,der,:]
        z=np.asarray(x).reshape(-1,2)[2*i[:,None]+np.arange(4)]
        return np.einsum('qi,qia->qa',b,z)
    def probe_matrix(self,ss):
        i=np.minimum((np.asarray(ss)/L*self.n).astype(int),self.n-1)
        b=herm(np.asarray(ss)*self.n/L-i,self.h)[:,0,:]
        es=np.zeros((len(ss),2*(self.n+1)))
        es[np.arange(len(ss))[:,None],2*i[:,None]+np.arange(4)]=b
        return es
# Outward arithmetic. Each operation is nearest IEEE binary64 then expand by nextafter.
def ldown(a):return np.nextafter(a,-np.inf)
def lup(a):return np.nextafter(a,np.inf)
def exact(a):a=np.asarray(a,dtype=float);return a,a
def add(a,b):return ldown(a[0]+b[0]),lup(a[1]+b[1])
def sub(a,b):return ldown(a[0]-b[1]),lup(a[1]-b[0])
def scale(a,k):
    if k>=0:return ldown(a[0]*k),lup(a[1]*k)
    return ldown(a[1]*k),lup(a[0]*k)
def divpos(a,k):
    ck(k>0,'interval positive divisor')
    return ldown(a[0]/k),lup(a[1]/k)
def mul(a,b):
    t=np.stack([a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]],axis=0)
    return ldown(np.min(t,axis=0)),lup(np.max(t,axis=0))
def idot(a,b):
    lo,hi=mul(a,b);return ldown(lo[...,0]+lo[...,1]),lup(hi[...,0]+hi[...,1])
def stack(a,axis=-2):return np.stack([x[0] for x in a],axis=axis),np.stack([x[1] for x in a],axis=axis)
def axisget(a,i):return a[0][...,i,:],a[1][...,i,:]
def maxabs(a):return np.maximum(np.abs(a[0]),np.abs(a[1]))
def absbound(a):
    z=maxabs(a);return float(np.max(lup(z[...,0]+z[...,1])))
def controls(x,n):
    # x may batch multiple frames. n is power of two => h=L/n exact binary.
    q=np.asarray(x).reshape(*np.asarray(x).shape[:-1],2*(n+1),2)
    pp=exact(q[...,0:-2:2,:]);m0=exact(q[...,1:-1:2,:]);p1=exact(q[...,2::2,:]);m1=exact(q[...,3::2,:])
    h=L/n
    a0=divpos(m0,h);a2=divpos(m1,h)
    a1=divpos(sub(sub(scale(sub(p1,pp),3),m0),m1),h)
    avec=stack([a0,a1,a2])
    bb=stack([divpos(scale(sub(a1,a0),2),h),divpos(scale(sub(a2,a1),2),h)])
    pos=stack([pp,add(pp,divpos(m0,3)),sub(p1,divpos(m1,3)),p1])
    return avec,bb,pos
def quick_chord(n,*x):
    # Convex derivative-control hull over all supplied endpoints. Cheap rigorous admissibility
    # during Newton. Use true strain bound via component boxes; actual final finer product below.
    a,b,p=controls(np.stack(x),n)
    al=np.min(a[0],axis=(0,2));au=np.max(a[1],axis=(0,2))
    # derivative control arrays shape states,n,3,2; aggregate over state/control, keep cells.
    minx=np.where((al[:,0]<=0)&(au[:,0]>=0),0,np.minimum(abs(al[:,0]),abs(au[:,0])))
    minz=np.where((al[:,1]<=0)&(au[:,1]>=0),0,np.minimum(abs(al[:,1]),abs(au[:,1])))
    maxx=np.maximum(abs(al[:,0]),abs(au[:,0]));maxz=np.maximum(abs(al[:,1]),abs(au[:,1]))
    ml=float(np.min(ldown(ldown(minx*minx)+ldown(minz*minz))));mh=float(np.max(lup(lup(maxx*maxx)+lup(maxz*maxz))))
    if not (ml>=lup(np.float64(.986)**2) and mh<=ldown(np.float64(1.014)**2)):return False
    de=sub(a,exact(np.array([0.,1.])))
    dd=absbound(de);bb=absbound(b)
    if dd>=1:return False
    J=lup(lup(dd+lup(2*dd/ldown(1-dd)))+lup(lup(D*bb)/ldown(1-dd)))
    return bool(J<1)
def crossprod_deg2(a,b):
    # s-degree4 product controls; exact binomial factors 1,1/2,1/6,2/3.
    C=[1,2,1];C4=[1,4,6,4,1]; out=[]
    for k in range(5):
        vals=[]
        for i in range(3):
            j=k-i
            if 0<=j<3:
                # directed operations on exact integer numerator/denominator.
                z=idot(axisget(a,i),axisget(b,j)); z=divpos(scale(z,C[i]*C[j]),C4[k]);vals.append(z)
        v=vals[0]
        for z in vals[1:]:v=add(v,z)
        out.append(v)
    return np.stack([v[0] for v in out],axis=-1),np.stack([v[1] for v in out],axis=-1)
def split_bern(a,axis):
    # interval de Casteljau half subdivision, works on coefficient axis
    l=np.moveaxis(a[0],axis,-1);u=np.moveaxis(a[1],axis,-1)
    L=[(l[...,0],u[...,0])];R=[(l[...,-1],u[...,-1])]
    for _ in range(l.shape[-1]-1):
        l=ldown(ldown(l[...,:-1]+l[...,1:])*.5)
        u=lup(lup(u[...,:-1]+u[...,1:])*.5)
        L.append((l[...,0],u[...,0]));R.append((l[...,-1],u[...,-1]))
    def re(x):return tuple(np.moveaxis(np.stack([v[a] for v in x],axis=-1),-1,axis) for a in (0,1))
    return re(L),re(R[::-1])
def metric_chords(a,indices=None):
    if indices is not None:a=(a[0][indices],a[1][indices])
    p0=(a[0][:-1],a[1][:-1]);p1=(a[0][1:],a[1][1:])
    c0=crossprod_deg2(p0,p0);c1=crossprod_deg2(p0,p1);c2=crossprod_deg2(p1,p1)
    c=stack([c0,c1,c2],axis=-2) # step,cell,degree-time3,degree-s5
    # Fixed global split four material ×four time; same rule all segments regardless result.
    boxes=[c]
    for ax in (-1,-1,-2,-2):boxes=[y for x in boxes for y in split_bern(x,ax)]
    low=min(float(np.min(x[0])) for x in boxes);hi=max(float(np.max(x[1])) for x in boxes)
    return low,hi
def full_geometry(n,X,hz):
    a,b,p=controls(X,n)
    dd=absbound(sub(a,exact(np.array([0.,1.]))));bb=absbound(b)
    ck(dd<1,'global stretch orientation')
    J=float(lup(lup(dd+lup(2*dd/ldown(1-dd)))+lup(lup(D*bb)/ldown(1-dd))))
    ck(J<1,'global thick bilipschitz')
    common=np.arange(13)*hz//24;lo=[];hi=[]
    for sel in (None,common):
        v,w=metric_chords(a,sel);lo.append(v);hi.append(w)
    l=float(ldown(math.sqrt(min(lo))));h=float(lup(math.sqrt(max(hi))))
    ck(l>=.986 and h<=1.014,'finite strain F4 endpoint range')
    ck(l>=.98 and h<=1.02,'entire area/edge metric bounds')
    # PL nonincident lower using exact material reference disk; no actual thick PL export.
    # Smooth mid-surface tube independent of sampling. P1 triangles are optional: none exported.
    refgap=min(L/32,W/2)/2
    gap=float(ldown(ldown(1-J)*refgap))
    ck(gap>=.000440 and gap>2*D,'nonincident smooth reference gap')
    pp0=sub((p[0][1:],p[1][1:]),(p[0][:-1],p[1][:-1]));step=absbound(pp0)
    pp1=sub((p[0][common[1:]],p[1][common[1:]]),(p[0][common[:-1]],p[1][common[:-1]]));frame=absbound(pp1)
    ck(max(step,frame)<=.0125,'accepted and direct frame chord steps')
    return dict(ell_min=l,ell_max=h,substep_metric_sq=list(map(float,(lo[0],hi[0]))),frame_metric_sq=list(map(float,(lo[1],hi[1]))),
       J_minus_reference_upper=J,reference_gap_lower_m=gap,step_bound_m=step,frame_step_bound_m=frame,static_domain='full smooth C1 width uniform and affine time; no actual PL thick export')
def actual_phi():
    raw=np.load(V1/'actual/time-384-pos.npz',allow_pickle=False); z=np.load(V1/'actual/V0-raw.npz',allow_pickle=False)
    f=z['n16_q32_free'];x=np.zeros(len(f));x[f]=raw['X'][0]
    b=x.reshape(34,3,3)[:,0,0]
    ck(abs(b[-2]-60e-6)<=1e-14,'source mode actual tip')
    return b/b[-2]
def interp_phi(s,der=0):
    ii=np.minimum((np.asarray(s)*16/L).astype(int),15);u=np.asarray(s)*16/L-ii
    return np.einsum('qi,qi->q',herm(u,L/16)[:,der,:],PHI[2*ii[:,None]+np.arange(4)])
def init(S,A):
    x=S.base.copy();s=np.linspace(0,L,S.n+1)
    x.reshape(-1,2)[::2,0]=A*interp_phi(s)
    x.reshape(-1,2)[1::2,0]=A*interp_phi(s,1)*S.h
    # top values and top normal-slope are analytic zero, no post-adjustment.
    ck(np.array_equal(x[~S.free],S.base[~S.free]),'initial pin exact')
    ss=np.linspace(0,L,257); ck(mx(S.qprobe(x,ss)[:,0]-A*interp_phi(ss))<=max(1e-15,.005*abs(A)),'source interpolation mismatch')
    return x
def step(S,x,v,h):
    d=h*v[S.free].copy();ff=S.free;M=S.m;invh=2/h**2
    x1=x.copy();x1[ff]+=d
    ck(quick_chord(S.n,x,x1),'predictor invalid geometry')
    scale1=np.sqrt(1/(np.diag(M)*invh+.5*np.diag(S.k0)[ff]))
    count=0
    for i in range(9):
        mid=x.copy();mid[ff]+=.5*d
        gg,H=S.grad(mid,True);ri=invh*(M@(d-h*v[ff]));r=ri+gg[ff];res=norm(r)
        mt=max(TOT,norm(ri),norm(gg[ff]));count=i
        if res<=1e-8*mt:break
        ck(i<8,'Newton iteration cap')
        K=invh*M+.5*H[np.ix_(ff,ff)]
        dx=scale1*solve(K*scale1[:,None]*scale1[None,:],-r*scale1,assume_a='sym',check_finite=True)
        old=x1.copy()
        for j in range(8):
            c=2.**(-j);dt=d+c*dx;y=x.copy();y[ff]+=dt
            if not quick_chord(S.n,x,y,old):continue
            gm=x.copy();gm[ff]+=.5*dt
            Gm=S.grad(gm)
            rr=invh*(M@(dt-h*v[ff]))+Gm[ff]
            if norm(rr)<=(1-1e-4*c)*res:d=dt;x1=y;break
        else:raise ValueError('Newton line search')
    else:raise ValueError('Newton cap')
    # Compute output from represented endpoint, so ledgers use binary physical state.
    x1=x.copy();x1[ff]+=d;delta=x1-x
    v1=np.zeros_like(v);v1[ff]=2*delta[ff]/h-v[ff]
    mid=(x+x1)*.5;gg=S.grad(mid)
    Rfull=S.M@(v1-v)/h+gg
    ck(norm(Rfull[ff])<=1e-8*max(TOT,norm(gg[ff]),norm((S.M@(v1-v)/h)[ff])),'represented force residual')
    ck(np.array_equal(x1[~ff],S.base[~ff]) and not np.any(v1[~ff]),'prescribed DOF exact')
    ck(mx(delta-h*(v+v1)/2)<=1e-14,'midpoint kinematic')
    return x1,v1,gg,Rfull,count
def crossmom(a,b):
    x=a.reshape(-1,2);y=b.reshape(-1,2)
    return float(np.sum(x[:,0]*y[:,1]-x[:,1]*y[:,0]))
def summary_shape(raw,n,hz,steps):
    req={'X':(steps+1,4*(n+1)),'V':(steps+1,4*(n+1)),'Erel':(steps+1,4),'deltaU':(steps,3),
        'midG':(steps,4*(n+1)),'reaction':(steps,4*(n+1)),'ledger':(steps,8),'newton':(steps,),
        'checkpoints_q32':(steps//96+3 if steps%96==0 else steps//96+4,)} # actual checkpoint count separately validated
    ck(set(raw)>=set(req),'required typed raw report')
    for k,sz in req.items():
        ck(type(raw[k]) is np.ndarray and raw[k].dtype.kind in 'fi' and finite(raw[k]),'finite report '+k)
        if k!='checkpoints_q32':ck(raw[k].shape==sz,'report shape '+k)
    ck(np.all((raw['newton']>=0)&(raw['newton']<=8)),'iteration cap report')
def attempt(out,name,n,hz,A):
    S=Strip(n,16);S32=Strip(n,32);N=hz//2;h=1/hz;ff=S.free
    x=init(S,A);v=np.zeros(S.nd)
    X=np.empty((N+1,S.nd));V=X.copy();E=np.empty((N+1,4));DG=np.empty((N,3))
    midG=np.empty((N,S.nd));reaction=midG.copy();ledger=np.empty((N,8));it=np.empty(N,dtype=np.int64)
    checks=[];j=0
    X[0]=x;V[0]=v;E[0,:3]=S.deltaU(S.base,x);E[0,3]=0.;exc=float(E[0].sum())
    ck(exc>0 if A else abs(exc)<=1e-15,'excitation energy signal')
    def pack(j):
        return dict(X=X[:j+1],V=V[:j+1],Erel=E[:j+1],deltaU=DG[:j],midG=midG[:j],reaction=reaction[:j],ledger=ledger[:j],newton=it[:j],checkpoints_q32=np.array(checks),
               n=np.array([n]),hz=np.array([hz]),amp=np.array([A]),M=S.M,base=S.base,free=S.free.astype(np.int8),absolute_base_U=S.energy(S.base))
    try:
        for k in range(N):
            if k%12==0:budget()
            xx,vv,g,rr,cnt=step(S,x,v,h)
            d=xx-x;dm=S.deltaU(x,xx);dT=.5*(vv-v)@(S.M@(vv+v));df=float(dm.sum()-g@d);wrk=float(rr@d)
            bal=float(dT+dm.sum()-df-wrk)
            r=rr.copy();r[ff]=0
            mom=S.trans.T@(S.M@(vv-v)/h+S.grav-r)
            tor=crossmom((x+xx)/2,S.M@(vv-v)/h+S.grav-r)
            ck(mx(mom)<=1e-7*TOT and abs(tor)<=1e-7*TOT*L,'support impulse/torque balance')
            tol=max(1e-15,1e-8*exc)
            ck(abs(bal)<=tol,'per-step energy work balance')
            if k in (0,N//2,N-1) or k%96==0:
                qq=S32.deltaU(x,xx); qerr=mx(dm-qq)
                ck(qerr<=max(1e-14,1e-7*exc),'Gauss readback work')
                checks.append(k)
            E[k+1,:3]=S.deltaU(S.base,xx);E[k+1,3]=.5*vv@S.M@vv
            X[k+1]=xx;V[k+1]=vv;DG[k]=dm;midG[k]=g;reaction[k]=rr
            ledger[k]=[dT,df,wrk,bal,mx(mom),tor,norm(rr[ff]),.5*(vv-v)@(S.M@(vv+v))+dm.sum()]
            it[k]=cnt;j=k+1;x=xx;v=vv
        raw=pack(N);rawsave(out,name,raw)
        summary_shape(raw,n,hz,N)
        ck(checks==sorted(set([0,N//2,N-1]+list(range(0,N,96)))),'exact fixed checkpoints')
        geom=full_geometry(n,X,hz)
        e=np.sum(E,axis=1)
        drift=float(mx(e-exc));work=float(np.sum(abs(ledger[:,1])));rwork=float(np.sum(abs(ledger[:,2])))
        if A:
            ck(drift<=1e-3*exc and work<=.02*exc and rwork<=1e-4*exc,'nonlinear accumulated energy/work')
        else:
            absdrift=absbound(controls(X-S.base,n)[2]);ck(absdrift<.01*60e-6 and drift<=1e-14,'actual zero release')
        ss=np.unique(np.r_[np.linspace(0,L,65),np.linspace(0,L,n+1)])
        # common independent physical grid for cross-run compare (all n<=32 nodes are in 65).
        ck(len(ss)<=97,'physical probe domain')
        p=S.probe_matrix(np.linspace(0,L,65));dd=(X.reshape(N+1,-1,2)-S.base.reshape(-1,2)[None,:,:])
        probe=np.einsum('pi,tia->tpa',p,dd);vel=np.einsum('pi,tia->tpa',p,V.reshape(N+1,-1,2))
        mid_axis=(X-S.base)[...,1::2]
        stat=dict(A=A,n=n,hz=hz,steps=N,excitation_J=exc,max_energy_drift_J=drift,abs_defect_J=work,abs_residual_work_J=rwork,
                  ratio_E=drift/exc if A else 0.,ratio_defect=work/exc if A else 0.,max_axial_coeff_m=mx(mid_axis),
                  force_residual_N=mx(ledger[:,6]),support_force_error_N=mx(ledger[:,4]),support_torque_error_Nm=mx(ledger[:,5]),max_Newton=int(max(it)),
                  geom=geom,velocity_max_mps=mx(vel),acceleration_secant_max_mps2=mx(np.diff(vel,axis=0))/h,quad_checkpoints=checks)
        jsave(out/(name+'.json'),stat)
        return stat,probe,vel
    except Exception as e:
        if not (out/(name+'.npz')).exists():
            rawsave(out,name+'-partial',pack(j))
        jsave(out/(name+'-failure.json'),dict(status='HOLD',error=str(e),completed_steps=j,planned_steps=N,source_sha256=sha(__file__),plan_sha256=PLAN))
        raise
def linear_check(S,probe,vel,hz):
    Z=np.load(V1/'actual/V1-modes-raw.npz',allow_pickle=False);P=np.load(V1/'actual/V0-raw.npz',allow_pickle=False);old=np.load(V1/'actual/time-384-pos.npz',allow_pickle=False)
    f=P['n16_q32_free'];Phi=Z['full16_phi'];lam=Z['full16_lam'];M=Z['full16_M'];g=P['n16_q32_g'][f]
    q0=old['X'][0];c=Phi.T@M@q0;sh=-(Phi.T@g)/lam
    t=np.arange(193)/384;co=np.cos(t[:,None]*np.sqrt(lam));x=(sh+co*(c-sh))@Phi.T
    pp=np.zeros((len(t),len(f)));pp[:,f]=x
    vv=pp.reshape(len(t),34,3,3)[:,:,0,:][:,:,[0,2]]
    E=S.probe_matrix(np.linspace(0,L,65));ref=np.einsum('pi,tia->tpa',E,vv)
    ds=probe[::hz//384]-ref
    eo=old['X'][:193];pp[:,f]=eo
    oldref=np.einsum('pi,tia->tpa',E,pp.reshape(len(t),34,3,3)[:,:,0,:][:,:,[0,2]])
    ck(mx(ds[:,:,0])<=.005*60e-6 and mx(ds[:,:,1])<=.01*60e-6,'small amplitude exact linear limit')
    return dict(x_error_m=mx(ds[:,:,0]),z_error_m=mx(ds[:,:,1]),old_frame_error_m=mx(probe[::hz//384]-oldref))
def compare(a,b,A,check=True):
    # a,b already common times; axes x,z and velocity; scale all.
    om=2*math.pi*.7771067741482;omax=math.pi/(2*L)*math.sqrt(Y/SIG);Z=max(A*A/L,1e-10)
    x=a[0]-b[0];v=a[1]-b[1]
    d=np.array([mx(x[:,:,0])/A,mx(x[:,:,1])/Z,mx(v[:,:,0])/(A*om),mx(v[:,:,1])/(Z*omax)])
    if check:ck(np.all(d<=[.005,.05,.01,.05]),'time/space normalized x,z,v gate '+str(d.tolist()))
    return d
def execute(out):
    res={};data={};stage='initial'
    specs=[(16,384,0.)]+[(16,h,A) for A in (60e-6,.6e-3,6e-3) for h in (384,768,1536)]+[(16,1536,-6e-3),(8,1536,6e-3),(32,1536,6e-3)]
    try:
        for n,h,A in specs:
            budget();tag=f'n{n}_hz{h}_A{round(A*1e6)}um';stage=tag
            z,p,v=attempt(out,tag,n,h,A)
            res[tag]=z;data[n,h,A]=(p[::h//384],v[::h//384])
            print(tag,'PASS arm',flush=True)
            if (n,h,A)==(16,1536,60e-6):
                jsave(out/'linear-check.json',linear_check(Strip(16),p,v,h))
            if n==16 and h==1536 and A>0:
                x=compare(data[n,384,A],data[n,768,A],A,False);y=compare(data[n,768,A],data[n,1536,A],A)
                ratios=[]
                for a,b in zip(x,y):
                    if a<=1e-7 and b<=1e-7:ratios.append('both below floor')
                    else:
                        ck(b>0 and 2.5<=a/b<=5.5,'temporal ratio '+str((float(a),float(b))))
                        ratios.append(float(a/b))
                jsave(out/f'time-A{round(A*1e6)}um.json',dict(coarse_mid=x.tolist(),mid_fine=y.tolist(),ratios=ratios))
            if A<0:
                pos=data[n,h,-A];neg=data[n,h,A]
                mirror=(neg[0]*[-1,1],neg[1]*[-1,1])
                er=compare(pos,mirror,abs(A),False)
                ck(mx(er)<=1e-7,'reflection symmetry')
                jsave(out/'mirror.json',dict(normalized_errors=er.tolist()))
        stage='spatial comparison';a=compare(data[8,1536,6e-3],data[16,1536,6e-3],6e-3,False);b=compare(data[16,1536,6e-3],data[32,1536,6e-3],6e-3)
        ck(np.all(a+1e-7>=b),'space refinement')
        jsave(out/'evidence.json',dict(status='PASS_SCOPED_NONLINEAR_1D_HALFSECOND',arms=res,space_coarse_mid=a.tolist(),space_mid_fine=b.tolist(),source_sha256=sha(__file__),plan_sha256=PLAN,
                                   wall_s=time.monotonic()-START,cpu_s=time.process_time()-CPU,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,oldHOLD_unchanged=True,full_width='NOT_TESTED',curtain='NOT_PROVEN'))
    except Exception as e:
        jsave(out/'failure.json',dict(status='HOLD',stage=stage,error=str(e),completed_arms=list(res),source_sha256=sha(__file__),plan_sha256=PLAN,
                                     wall_s=time.monotonic()-START,cpu_s=time.process_time()-CPU,oldHOLD_unchanged=True))
        raise
def preflight():
    S=Strip(16);F=S.free
    g,H=S.grad(S.base,True);xm=np.load(V1/'actual/V0-raw.npz',allow_pickle=False)
    idx=np.arange(len(xm['n16_q32_g'])).reshape(34,3,3)[:,0,:][:,[0,2]].ravel()
    ko=xm['n16_q32_H'][np.ix_(idx,idx)];mo=xm['n16_q32_M'][np.ix_(idx,idx)]
    ck(mx(H-ko)<=max(1e-8,1e-9*mx(ko)) and mx(S.M-mo)<=1e-12,'static frozen full block')
    e=S.energy(S.base);expected=np.array([W*Q*Q*L**3/(6*Y),0.,-W*Q*(L**2/2+Q*L**3/(3*Y))])
    ck(mx(e-expected)<=1e-12 and norm(g[F])/TOT<=1e-4 and mx(S.trans.T@g-[0.,-TOT])<=1e-9,'static exact energy and force')
    ck(mx(np.diag(S.trans.T@S.M@S.trans)-MASS)<=1e-12,'consistent mass')
    # Synthetic nonlinear curved state, not actual V2 release. Compare raw original Cartesian local
    # derivatives via finite differences and direct quadrature energy.
    s=np.linspace(0,L,17)
    x=S.base.copy();c=x.reshape(-1,2)
    c[::2,0]=.002*(s/L)**2;c[1::2,0]=.004*(s/L)*S.h/L
    c[::2,1]+=1e-4*(s/L)**3;c[1::2,1]+=3e-4*(s/L)**2*S.h/L
    g,H=S.grad(x,True)
    direction=np.cos(np.arange(len(x))*1.239)*1e-2;direction[~F]=0.
    errs=[]
    for h in (1e-5,5e-6):
        gp=S.grad(x+h*direction);gm=S.grad(x-h*direction)
        rd=(gp-gm)/(2*h);err=mx(rd-H@direction)
        ck(err<=max(1e-5,1e-6*mx(H@direction)),'nonlinear Hessian FD')
        fd=float(S.deltaU(x-h*direction,x+h*direction).sum()/(2*h));ck(abs(fd-g@direction)<=max(1e-7,1e-5*abs(fd)),'nonlinear potential FD')
        errs.append(float(err))
    ll=S.terms(x);p,a,b,l,t,nn,k,tb=ll;val=0.;gr=np.zeros(S.nd)
    for i in range(16):
        # Original full raw independent potential and derivatives at physical points.
        gg=[]
        for j in range(16):
            z=np.array([[a[i,j,0],0,a[i,j,1]],[0,1,0],[b[i,j,0],0,b[i,j,1]],[0,0,0],[0,0,0]])
            E,Gx=R.raw_local(z.ravel());val+=float(E*S.w[j]);gg.append(Gx.reshape(5,3)[[0,2]][:,[0,2]])
        gg=np.array(gg)
        local=S.A.T@(S.w[:,None]*gg[:,0,:])+S.C.T@(S.w[:,None]*gg[:,1,:])
        gr[S.ids[i]]+=local.ravel()
    gr+=S.grav
    ck(abs(val-S.energy(x)[:2].sum())<=1e-11 and mx(gr-g)<=max(1e-10,1e-8*mx(g)),'independent raw finite gradient')
    # Geometry outward containment using exact Fraction endpoint/control derivatives.
    for n in (8,16,32):
        T=Strip(n);xx=T.base.copy();xx[2:]+=np.sin(np.arange(len(xx)-2))*.000005;xx[~T.free]=T.base[~T.free]
        a,b,p=controls(xx,n);Q0=xx.reshape(-1,2)
        for i in range(n):
            for k in (0,1):
                p0,m0,p1,m1=[Fr(float(q)) for q in Q0[2*i:2*i+4,k]]
                h=Fr(float(T.h)); aa=[m0/h,(3*(p1-p0)-m0-m1)/h,m1/h]
                bb=[2*(aa[1]-aa[0])/h,2*(aa[2]-aa[1])/h]
                for j,v in enumerate(aa):ck(Fr(float(a[0][i,j,k]))<=v<=Fr(float(a[1][i,j,k])),'outward exact derivative')
                for j,v in enumerate(bb):ck(Fr(float(b[0][i,j,k]))<=v<=Fr(float(b[1][i,j,k])),'outward exact second')
        # product endpoint control bound exact rational validation
        low,high=metric_chords(controls(np.stack([T.base,T.base]),n)[0]);ck(low<=1<=high,'metric bounds flat toe')
    bad=S.base.copy();bad[3]=0
    ck(not quick_chord(16,S.base,bad),'invalid geometry rejection')
    # nonlinear scalar midpoint with real nonzero work defect and time reversibility.
    def scalar(x,v,h):
        d=h*v
        for _ in range(8):
            m=x+d/2;r=2*(d-h*v)/h**2+m+m**3
            if abs(r)<1e-12:break
            d-=r/(2/h**2+.5*(1+3*m*m))
        x1=x+d;v1=2*d/h-v
        U=lambda x:.5*x*x+.25*x**4
        defect=U(x1)-U(x)-(m+m**3)*d
        ck(abs(.5*(v1*v1-v*v)+U(x1)-U(x)-defect)<1e-11,'nonlinear scalar work')
        return x1,v1,defect
    aa,bb,df=scalar(.7,.2,1/48);cc,dd,_=scalar(aa,bb,-1/48)
    ck(abs(cc-.7)<1e-11 and abs(dd-.2)<1e-11 and abs(df)>1e-10,'nonlinear scalar reversible nonzero defect')
    dummy=dict(X=np.zeros((2,S.nd)),V=np.zeros((2,S.nd)),Erel=np.zeros((2,4)),deltaU=np.zeros((1,3)),midG=np.zeros((1,S.nd)),reaction=np.zeros((1,S.nd)),ledger=np.zeros((1,8)),newton=np.zeros(1),checkpoints_q32=np.zeros(1))
    summary_shape(dummy,16,384,1)
    for bad in ({k:v for k,v in dummy.items() if k!='X'},{**dummy,'X':np.full((2,S.nd),np.nan)},{**dummy,'V':np.zeros((3,S.nd))}):
        try:summary_shape(bad,16,384,1)
        except ValueError:pass
        else:raise ValueError('malformed raw accepted')
    return dict(static_U=e.tolist(),static_U_expected=expected.tolist(),static_force_l2_over_W=norm(S.g0[F])/TOT,
                raw_gradient_error_N=mx(gr-g),nonlinear_FD_Hessian_errors=errs,scalar_midpoint_defect=df,source_static_K_error=mx(H-ko) if False else mx(S.k0-ko),
                negative_schema_controls=3,geometry_rational_controls=True)
if __name__=='__main__':
    START=time.monotonic();CPU=time.process_time()
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['preflight','actual']);arg=ap.parse_args()
    ck(os.environ.get('OPENBLAS_NUM_THREADS')=='1','CPU1')
    R=source();PHI=actual_phi()
    if arg.mode=='preflight':
        out=HERE/'preflight';out.mkdir(exist_ok=False)
        d=preflight();jsave(out/'evidence.json',dict(status='SYNTHETIC_PASS',source_sha256=sha(__file__),plan_sha256=PLAN,result=d));print('SYNTHETIC_PASS')
    else:
        old=json.loads((HERE/'preflight/evidence.json').read_text());ck(old['status']=='SYNTHETIC_PASS' and old['source_sha256']==sha(__file__) and old['plan_sha256']==PLAN,'source frozen preflight')
        out=HERE/'actual';out.mkdir(exist_ok=False);execute(out)
