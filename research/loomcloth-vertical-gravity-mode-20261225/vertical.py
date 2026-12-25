"""One scoped vertical prestressed F4 coupon. No general dynamic or render claim."""
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
import sys, os, math, time, json, argparse, resource, importlib.util
sys.dont_write_bytecode=True
import numpy as np
from numpy.polynomial.legendre import leggauss,Legendre
from scipy.linalg import eigh, eigvalsh, cho_factor, cho_solve

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCED=ROOT/'loomcloth-raw-extensible-strip-private-20261225'
COR=ROOT/'loomcloth-tear-curtain-local/corrected/material-f4-surrogate'
PLAN='9ade66a3dfff82a044510b587b2631652e70689c054f3e1d8f36422052703d12'
PINS={
HERE/'PLAN.md':PLAN,
SOURCED/'PLAN.md':'2ec0a8ad4ed374572648e5442f1fb522ed3d2e2504e8b355a2adb29e0c0d6c79',
SOURCED/'reference.py':'fa60a5bc296560357009cd732d65efaae649752b9da59603efd51a7a6a418ede',
COR/'f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
COR/'f4_gradient.py':'1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f'}
L=.6; W=.05; SIG=.1618; G=9.81; Q=SIG*G; YS=98.07/.014; YT=98.07/.049
BS=7.6e-6; BT=3.9e-6; GS=33.; MIX=.5*math.sqrt(BS*BT)
WT=Q*L*W; MASS=SIG*L*W; THICK=.0002195; A=60e-6
SP=((8,2),(16,2)); QORD=(8,16,32)
def ck(b,label):
    if not bool(b): raise ValueError(label)
def digest(p): return sha256(Path(p).read_bytes()).hexdigest()
def finite(x): return np.isfinite(x).all()
def mx(x): return float(np.max(np.abs(x)))
def norm(x): return float(np.linalg.norm(x))
def budget(): ck(time.monotonic()-START<55.,'internal 55s cap')
def fm(x): return F(float(x))
def rawload():
    for p,h in PINS.items(): ck(digest(p)==h,'source pin '+str(p.name))
    spec=importlib.util.spec_from_file_location('f4_original',SOURCED/'reference.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    for a in ['SIG','YS','YT','BS','BT','GS','MIX']:
        ck(getattr(mod,a)==globals()[a],'material exact '+a)
    return mod
def jsave(path,d):
    ck(not path.exists(),'immutable '+path.name)
    tmp=path.with_suffix(path.suffix+'.tmp')
    s=json.dumps(d,sort_keys=True,indent=2,allow_nan=False)
    ck(json.loads(s)==d,'JSON serialization')
    with tmp.open('x') as f:
        f.write(s+'\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
def save_raw(out,name,data):
    path=out/(name+'.npz')
    ck(not path.exists(),'immutable raw')
    ck(all(type(v) is np.ndarray and finite(v) for v in data.values()),'raw finite')
    with (out/(name+'.tmp')).open('xb') as f:
        np.savez(f,**data); f.flush(); os.fsync(f.fileno())
    os.replace(out/(name+'.tmp'),path)
    jsave(out/(name+'-receipt.json'),{'state':'RAW_BEFORE_SUMMARY','plan_sha256':PLAN,'source_sha256':digest(__file__),'sha256':digest(path),'arrays':{k:{'shape':list(v.shape),'dtype':v.dtype.str,'data_sha256':sha256(v.tobytes()).hexdigest()} for k,v in data.items()}})
def mask(n,p):
    f=np.ones((2*(n+1),p+1,3),dtype=bool)
    f[0,:,:]=False; f[1,:,0]=False
    return f.ravel()
def width(p,o):
    t,w=leggauss(o)
    B=np.array([[Legendre.basis(i).deriv(d)(t)*(2/W)**d for i in range(p+1)] for d in range(3)])
    return np.einsum('apq,brq,q->abpr',B,B,w)*W/2,np.einsum('apq,q->ap',B,w)*W/2
def hermite(x,h):
    return R.hermite(np.asarray(x),h)
def ell(s,q=Q): return 1+q*(L-s)/YS
def zz(s,q=Q): return s+q*(L*s-s*s/2)/YS
def fields(s,q=Q):
    n=len(s)
    t=np.tile([0.,0.,1.],(n,1)); e=ell(s,q)
    return dict(ell=e,tau=t,n=np.tile([-1.,0.,0.],(n,1)),fs=t*e[:,None],ft=np.tile([0.,1.,0.],(n,1)),hss=t*(-q/YS),K=np.zeros(n))
def fe_full(n,p,o):
    # Independent full Cartesian derivatives from the frozen raw material implementation.
    nd=2*(n+1)*(p+1)*3; H=np.zeros((nd,nd)); M=H.copy(); grad=np.zeros(nd); red=grad.copy()
    xx,ww=leggauss(o); x=(xx+1)/2; w=ww*L/(2*n)
    B=hermite(x,L/n); gram,integ=width(p,o)
    for i in range(n):
        budget(); s=(i+x)*L/n
        local=fields(s)
        gg,HH=R.material_tensor(local)
        # External gravity derivative -q dH_z, full direct numerical material work.
        g=np.zeros((4,p+1,3)); rr=np.zeros_like(g)
        mat=np.zeros((4,p+1,3,4,p+1,3))
        mm=B[:,0,:].T@(w[:,None]*B[:,0,:])
        for a in range(15):
            sa,ta,ax=R.SORDER[a],R.TORDER[a],R.AX[a]
            g[:,:,ax]+=np.einsum('q,q,qh->h',w,gg[:,a],B[:,sa,:])[:,None]*integ[ta]
            for b in range(15):
                sb,tb,bx=R.SORDER[b],R.TORDER[b],R.AX[b]
                small=B[:,sa,:].T@((w*HH[:,a,b])[:,None]*B[:,sb,:])
                mat[:,:,ax,:,:,bx]+=np.einsum('ij,kl->ikjl',small,gram[ta,tb])
        g[:,:,2]-=Q*np.einsum('q,qh->h',w,B[:,0,:])[:,None]*integ[0][None,:]
        # Exact natural boundary after IBP of the raw direct gradient.
        if i==0: rr[0,:,2]=-Q*L*integ[0]
        idx=np.arange(nd).reshape(2*(n+1),p+1,3)[2*i:2*i+4].ravel()
        grad[idx]+=g.ravel(); red[idx]+=rr.ravel()
        H[np.ix_(idx,idx)]+=mat.reshape(len(idx),len(idx))
        M[np.ix_(idx,idx)]+=SIG*np.einsum('ij,kl,ab->ikajlb',mm,gram[0,0],np.eye(3)).reshape(len(idx),len(idx))
    f=mask(n,p)
    # Rigid translation and rotation virtual work before eliminating constraints.
    ss=np.linspace(0,L,n+1); h=L/n
    b=np.zeros((2*(n+1),p+1,3))
    b[::2,0,2]=zz(ss); b[1::2,0,2]=h*ell(ss)
    b[::2,1,1]=W/2
    rigid=[]; moments=[]
    for a in range(3):
        V=np.zeros_like(b); V[::2,0,a]=1; v=V.ravel()
        rigid.append([float(v@M@v),float(v@grad)])
        V=np.cross(np.eye(3)[a],b)
        moments.append(float(V.ravel()@grad))
    return dict(H=H,M=M,g=grad,red=red,free=f,rigid=np.array(rigid),moments=np.array(moments),base=b,raw_finite=np.array([1.]))
def fe_1(n,o,q=Q,Bs=BS):
    # Independent restricted continuum formula, not a submatrix copied from fe_full.
    m=2*(n+1); H=np.zeros((m,m)); M=H.copy()
    xx,ww=leggauss(o); x=(xx+1)/2; wt=ww*L/(2*n)*W
    B=hermite(x,L/n)
    for i in range(n):
        budget(); s=(i+x)*L/n; l=ell(s,q); N=q*(L-s)
        d=B[:,1,:]; bend=B[:,2,:]+(q/YS/l)[:,None]*d
        idx=np.arange(2*i,2*i+4)
        H[np.ix_(idx,idx)]+=d.T@((wt*N/l)[:,None]*d)+bend.T@((wt*Bs)[:,None]*bend)
        M[np.ix_(idx,idx)]+=SIG*B[:,0,:].T@(wt[:,None]*B[:,0,:])
    return H[2:,2:],M[2:,2:]
def ritz_basis(m,s):
    x=2*np.asarray(s)/L-1
    fn=[]; dd=[]; d=[]
    for j in range(m):
        p=Legendre.basis(j); p1=p.integ(lbnd=-1); p2=p1.integ(lbnd=-1)
        fn.append(p2(x));d.append(p1(x)*2/L);dd.append(p(x)*(2/L)**2)
    return np.array(fn).T,np.array(d).T,np.array(dd).T
def ritz(m,o,q=Q):
    u,w=leggauss(o); s=(u+1)*L/2; wt=w*L/2*W
    V,d,dd=ritz_basis(m,s); l=ell(s,q); N=q*(L-s)
    bend=dd+(q/YS/l)[:,None]*d
    return d.T@((wt*N/l)[:,None]*d)+bend.T@((wt*BS)[:,None]*bend),SIG*V.T@(wt[:,None]*V)
def eig(H,M):
    ck(finite(H) and finite(M) and len(H)==len(M) and mx(M-M.T)<=1e-12*mx(M) and mx(H-H.T)<=1e-10*mx(H),'generalized symmetric finite')
    d=1/np.sqrt(np.diag(M))
    M0=M*d[:,None]*d[None,:]; H0=H*d[:,None]*d[None,:]
    lam,V=eigh((H0+H0.T)*.5,(M0+M0.T)*.5,check_finite=True)
    V=d[:,None]*V
    ck(lam[0]>0 and finite(lam) and mx(V.T@M@V-np.eye(len(M)))<=1e-9,'strict SPD or modal normalization')
    res=np.linalg.norm(H@V-(M@V)*lam[None,:],axis=0)/(norm(H)*np.linalg.norm(V,axis=0)+lam*norm(M)*np.linalg.norm(V,axis=0))
    ck(mx(res)<=1e-7,'actual generalized eigensystem residual')
    return lam,V,res
def eval_1(n,b,s):
    if len(b)==2*n: b=np.r_[0.,0.,b]
    i=np.minimum((np.asarray(s)/L*n).astype(int),n-1)
    xi=np.asarray(s)*n/L-i
    return np.einsum('qh,qh->q',hermite(xi,L/n)[:,0,:],b[2*i[:,None]+np.arange(4)])
def mac(a,b,w):
    return float((np.dot(a*w,b)**2)/(np.dot(a*w,a)*np.dot(b*w,b)))
def v0_summary(raw):
    get=lambda n,o:raw[f'n{n}_q{o}']
    rows={}
    for n,p in SP:
        allq=[get(n,o) for o in QORD]; r=allq[-1]; f=r['free']
        ck(np.array_equal(f,mask(n,p)),'BC mask')
        g=r['g']; H=r['H']; M=r['M']
        ck(len(f)==len(g) and np.count_nonzero(~f)==(p+1)*4,'top constraints')
        scalar=[]
        for v in allq:
            gl2=norm(v['g'][f])/WT; gi=mx(v['g'][f])/WT; ib=mx(v['g']-v['red'])
            ck(gl2<=1e-4 and gi<=1e-5 and ib<=max(1e-11,1e-6*mx(v['g'])),'static full weak')
            ck(mx(v['rigid'][:,0]-MASS)<=MASS*1e-10,'consistent full rigid mass')
            ck(mx(v['rigid'][:,1]-[0,0,-WT])<=WT*1e-6,'reaction exact')
            ck(mx(v['moments'])<=WT*L*1e-4,'static load moment')
            scalar.append(dict(l2_W=gl2,inf_W=gi,IBP_N=ib,rigid=v['rigid'].tolist(),moment_Nm=v['moments'].tolist()))
        diag=1/np.sqrt(np.diag(H)[f]); mats=[v['H'][np.ix_(f,f)]*diag[:,None]*diag[None,:] for v in allq]
        delta=max(mx(eigvalsh(mats[1]-mats[0])),mx(eigvalsh(mats[2]-mats[1])))
        mineig=float(eigvalsh(mats[2])[0])
        ck(mineig>max(1e-8,8*delta),'full scaled finite stiffness')
        ck(mx(H-H.T)<=1e-10*mx(H) and mx(M-M.T)<=1e-10*mx(M),'sym')
        ss=np.linspace(0,L,257); b=r['base'][:,0,2]
        er=mx(eval_1(n,b,ss)-zz(ss)); ck(er<=1e-10,'shape analytic')
        i=np.minimum((ss/L*n).astype(int),n-1); xi=ss*n/L-i
        e=np.einsum('qh,qh->q',hermite(xi,L/n)[:,1,:],b[2*i[:,None]+np.arange(4)])
        ee=mx(e-ell(ss)); ck(ee<=1e-10,'strain analytic')
        rows[f'n{n}']={'quad':scalar,'scaled_min_eig':mineig,'scaled_qdelta':delta,'axis_shape_error_m':er,'strain_error':ee}
    return rows
# Global derivative bounds from exact rational coefficient maxima and polynomial basis maxima.
# Cubic Hermite value maxima ≤1 incl scaled slopes; |d_u|≤3/2 (value) or 1 (scaled slope),
# |d_uu|≤6 (value) or 4 (scaled slope). P0..P2 derivative maxima from exact formulas.
def geometry_bound(n,p,records):
    ck(p in (0,1,2) and records.ndim==2 and records.shape[1]==2*(n+1)*(p+1)*3,'geometry records shape')
    f=mask(n,p); ck(mx(records[:,~f])==0,'exact constrained coords')
    # max across all endpoints; affine time interpolation lies in convex coefficient interval.
    C=np.max(np.abs(records),axis=0).reshape(2*(n+1),p+1,3)
    h=fm(L)/n; w=fm(W)
    hs=[[F(1)]*4,[F(3,2)/h,1/h,F(3,2)/h,1/h],[6/(h*h),4/(h*h),6/(h*h),4/(h*h)]]
    wt=[[F(1),F(1),F(1)],[F(0),2/w,6/w],[F(0),F(0),12/(w*w)]]
    es=[F(0)]*6
    orders=((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))
    for i in range(n):
        d=C[2*i:2*i+4]
        for k,(a,b) in enumerate(orders):
            es[k]=max(es[k],sum(fm(d[j,u,kx])*hs[a][j]*wt[b][u] for j in range(4) for u in range(p+1) for kx in range(3)))
    # Include deliberately outward 1e-12 m/derivative arithmetic allowance for displayed float;
    # mathematical FE chart is defined by exact binary coefficients and exact material domain.
    p0,ds,dt,dss,dst,dtt=[x+F(1,10**12) for x in es]
    q=fm(SIG)*fm(G); ys=fm(YS)
    e0=q*fm(L)/ys; e1=q/ys
    E=ds+e0; T=dt; Cerr=E+T+E*T
    ck(Cerr<1,'normal positive area')
    # cross-relative and normal derivative bounds, l1/euclidean triangle inequality
    Cs=(e1+dss)*(1+T)+(1+E)*dst
    Ct=dst*(1+T)+(1+E)*dtt
    J=E+T+2*Cerr/(1-Cerr)+fm(THICK)*(Cs+Ct)/(1-Cerr)
    # Projection P1: axis-edge secant derivatives bounded by same E,T; each right cell/tri chooses two.
    edge=E+T; lo=1-edge; hi=1+edge
    # nonincident rest triangles on dx=L/32 by dt=W/2 grid with fixed diagonal
    # distance lower bound min(dx,dt)/2 (dx*dt/sqrt(dx²+dt²)>=min/√2>min/2).
    flat_gap=min(fm(L)/32,fm(W)/2)/2; p1gap=lo*flat_gap
    angle=math.degrees(math.atan(min((L/32)/(W/2),(W/2)/(L/32))))
    ck(J<1,'thick injective continuous chart')
    ck(lo>=F(92,100) and hi<=F(108,100) and lo**2>=F(98,100) and hi**2<=F(102,100),'all-edge face/total area bounds')
    ck(p1gap>=F(440,1000000) and p1gap>2*fm(THICK) and angle>=20 and 2*p0<=F(125,10000),'proxy gap reference angle/step')
    return {'chart_J_minus_R_upper':float(J),'chart_bilipschitz_lower':float(1-J),'derivative_l1_bounds':[float(x) for x in es],
            'P1_proxy_edge_ratio_bound':[float(lo),float(hi)],'P1_proxy_area_ratio_bound':[float(lo**2),float(hi**2)],
            'P1_proxy_nonincident_gap_lower_m':float(p1gap),'rest_angle_deg':angle,'all_frame_chord_step_upper_m':float(2*p0),'thickness_m':2*THICK,
            'scope':'exact binary C1 coefficient chart, affine time path including frame chords; P1 mid-surface only, no exported thick mesh claim'}
def preflight():
    # Original pure raw synthetic tests, no original solve/runner.
    old=R.synthetic_material()
    # analytic transverse derivative mixed term tested against raw exact material gradient
    # in local physically dimensioned perturbations, center FD and half.
    errs=[]
    for s in (.07,.27,.57):
        z=fields(np.array([s])); g,H=R.material_tensor(z)
        base=np.stack([z['fs'][0],z['ft'][0],z['hss'][0],np.zeros(3),np.zeros(3)]).ravel()
        v=np.zeros(15); v[0]=.17; v[6]=1.3
        val=Q*(L-s)/ell(s)*v[0]**2+BS*(v[6]+Q/YS/ell(s)*v[0])**2
        ck(abs(v@H[0]@v-val)<=1e-11,'transverse curvature stretch exact')
        e=[]
        for h in (1e-5,5e-6):
            _,gp=R.raw_local(base+h*v); _,gm=R.raw_local(base-h*v)
            fd=float(v@(gp-gm)/(2*h))
            ee=abs(fd-val); ck(ee<=max(1e-8,1e-5*abs(val)),'raw FD tangent')
            e.append(ee)
        errs.append(e)
    k,m=fe_1(8,16,q=0.0); la,Ve,res=eig(k,m)
    exact=(1.875104068711961/L)**2*math.sqrt(BS/SIG)
    ck(abs(math.sqrt(la[0])/exact-1)<=2e-4,'zero-gravity beam oracle')
    g0=geometry_bound(8,2,np.zeros((1,2*9*3*3)))
    # reject hidden constrained coordinate and nonfinite, bad geometry
    for bad in (np.ones((1,2*9*3*3)),np.full((1,2*9*3*3),np.inf)):
        try:geometry_bound(8,2,bad)
        except (ValueError,OverflowError):pass
        else:raise ValueError('negative geometry control')
    # scalar Newmark independent exact discrete phase (no real coupon)
    H=np.array([[9.]]); M=np.array([[1.]]); f=np.zeros(1); u=np.ones(1); dt=1/96
    X,V,N,_,_=integrate(H,M,f,u,96)
    tt=np.arange(len(X))*dt
    ref=np.cos(2*np.arctan(3*dt/2)/dt*tt)
    ck(mx(X[:,0]-ref)<=1e-10,'Newmark exact scalar phase')
    # forced residual cannot disappear at rest
    X,V,N,_,_=integrate(H,M,np.array([.3]),np.zeros(1),96)
    ref=.3/9*(np.cos(2*np.arctan(3*dt/2)/dt*tt)-1)
    ck(mx(X[:,0]-ref)<=1e-10 and mx(X)>1e-5,'forced residual not reset')
    return {'old_raw_synthetic':old,'raw_transverse_FD_abs':errs,'zero_gravity_oracle_rel_error':float(abs(math.sqrt(la[0])/exact-1)),'zero_geometry_control':g0,'negative_controls':'2 geometry, old source negatives; scalar phase and residual force'}
def integrate(H,M,r,x0,hz):
    dt=1/hz; steps=6*hz
    # Average acceleration formula, solve acceleration at n+1 using predicted displacement.
    fac=cho_factor(M+dt*dt/4*H)
    mf=cho_factor(M)
    x=x0.copy(); v=np.zeros_like(x); a=cho_solve(mf,-r-H@x)
    X=np.empty((steps+1,len(x))); V=X.copy(); AA=X.copy()
    X[0]=x;V[0]=v;AA[0]=a
    for k in range(steps):
        if k%96==0:budget()
        xp=x+dt*v+dt*dt/4*a
        ap=cho_solve(fac,-r-H@xp)
        x=xp+dt*dt/4*ap;v=v+dt/2*(a+ap);a=ap
        X[k+1]=x; V[k+1]=v; AA[k+1]=a
    ck(finite(X) and finite(V),'finite integration')
    E=.5*np.einsum('ki,ki->k',X@H,X)+.5*np.einsum('ki,ki->k',V@M,V)+X@r
    err=mx((AA@M+X@H+r[None,:]))
    return X,V,AA,E,err
def run(out):
    stage='static'; raw={}
    try:
        for n,p in SP:
            for o in QORD:raw[f'n{n}_q{o}']=fe_full(n,p,o)
        flat={f'{k}_{z}':v for k,b in raw.items() for z,v in b.items()}
        save_raw(out,'V0-raw',flat)
        v0=v0_summary(raw)
        g0=geometry_bound(16,2,np.zeros((1,2*17*3*3)))
        jsave(out/'V0.json',{'stage':'STATIC_PASS','raw':v0,'geometry':g0,
                               'mass_kg':MASS,'reaction_N':WT,'tip_extension_m':Q*L**2/(2*YS),'top_strain':Q*L/YS,
                               'no_other_mode_claim':'raw F4 model only'})
        stage='modal'; modes={}; comp={}
        for n in (8,16,32):
            K,M=fe_1(n,16); la,V,res=eig(K,M); modes[f'fe{n}']=(K,M,la,V,res)
        for m,o in ((16,48),(24,64)):
            K,M=ritz(m,o);la,V,res=eig(K,M);modes[f'ritz{m}']=(K,M,la,V,res)
        for n,p in SP:
            v=raw[f'n{n}_q32']; f=v['free']; H=v['H'][np.ix_(f,f)]; M=v['M'][np.ix_(f,f)];la,V,res=eig(H,M)
            modes[f'full{n}']=(H,M,la,V,res)
        save_raw(out,'V1-modes-raw',{f'{k}_{z}':a for k,m in modes.items() for z,a in zip(('K','M','lam','phi','residual'),m)})
        xg,wg=leggauss(128); s=(xg+1)*L/2; wg*=L/2
        freq=lambda k:math.sqrt(modes[k][2][0])/(2*math.pi)
        psi=lambda n:eval_1(n,modes[f'fe{n}'][3][:,0],s)
        fine=psi(32); f32=freq('fe32')
        for n in (8,16,32):
            c=mac(psi(n),fine,wg); fr=freq(f'fe{n}')
            comp[f'fe{n}']={'first_Hz':fr,'MAC_vs_fe32':c,'relative_error':abs(fr/f32-1)}
            if n==16:ck(c>=.995 and abs(fr/f32-1)<=.01,'spatial FE convergence')
        for m in (16,24):
            c=mac(ritz_basis(m,s)[0]@modes[f'ritz{m}'][3][:,0],fine,wg);fr=freq(f'ritz{m}')
            comp[f'ritz{m}']={'first_Hz':fr,'MAC_vs_fe32':c,'relative_error':abs(fr/f32-1)}
            if m==24:ck(c>=.995 and abs(fr/f32-1)<=.01,'independent Ritz convergence')
        selected={}
        for n,p in SP:
            H,M,la,V,res=modes[f'full{n}']; ff=mask(n,p)
            slab=np.zeros_like(ff.reshape(2*(n+1),p+1,3));slab[:,0,0]=True
            ww=slab.ravel()[ff]; base=np.zeros(ff.sum());base[ww]=modes[f'fe{n}'][3][:,0]
            ck(abs(base@M@base-1)<=1e-9,'same full mass and independent transverse')
            overlaps=base@M@V; j=int(np.argmax(np.abs(overlaps)))
            # Degenerate space: projection, no silent preferred vector selection.
            cl=np.flatnonzero(abs(la-la[j])<=1e-5*la[j])
            overlap2=float(np.sum(overlaps[cl]**2))
            ck(overlap2>=.995,'full modal subspace MAC')
            mode=V[:,cl]@overlaps[cl]; mode/=math.sqrt(mode@M@mode)
            other=mode.copy(); other[ww]=0; frac=float(other@M@other)
            ck(0<=frac<=1e-4,'width-uniform transverse subspace')
            fr=math.sqrt(float(mode@H@mode))/(2*math.pi)
            rel=abs(fr/f32-1); ck(rel<=.01,'full vs independent reference')
            expanded=np.zeros(len(ff));expanded[ff]=mode
            full_curve=eval_1(n,expanded.reshape(2*(n+1),p+1,3)[:,0,0],s)
            overlap=mac(full_curve,fine,wg);ck(overlap>=.995,'full material-space MAC')
            comp[f'full{n}']={'target_Hz':fr,'target_index':j,'cluster':cl.tolist(),'MAC_to_fe32':overlap,'mass_fraction_outside':frac,
                               'projected_overlap2':overlap2,'all_eig_min':float(la[0]),'relative_freq':rel}
            selected[n]=(mode,ff,ww)
        jsave(out/'V1-modes.json',comp)
        stage='time'; n=16; p=2; H,M,la,V,res=modes['full16']; mode,f,ww=selected[n]
        # Explicit target index; never use last global free component for tip.
        tip_idx=np.arange(len(f)).reshape(2*(n+1),p+1,3)[-2,0,0]
        tip_pos=np.flatnonzero(np.flatnonzero(f)==tip_idx)
        ck(len(tip_pos)==1,'tip DOF identity'); tip_pos=int(tip_pos[0])
        ck(abs(mode[tip_pos])>1e-8,'nonzero tip amplitude')
        mode=mode/mode[tip_pos]
        # all-points reference incl residual and full free DOFs.
        rr=raw['n16_q32']['g'][f]; omega=np.sqrt(la); shift=-(V.T@rr)/la
        # Evaluate shape in actual s,t dense probes. Mass-weighted full state also checked.
        us=np.linspace(0,L,65); ts=np.linspace(-W/2,W/2,5)
        ev=np.zeros((len(us)*len(ts)*3,len(f)))
        ii=np.minimum((us*n/L).astype(int),n-1); xi=us*n/L-ii
        BH=hermite(xi,L/n)[:,0,:]; ids=np.arange(len(f)).reshape(2*(n+1),p+1,3)
        for a,i in enumerate(ii):
            for b,t in enumerate(ts):
                for u in range(4):
                    for k in range(p+1):
                        ev[(a*len(ts)+b)*3:(a*len(ts)+b+1)*3,ids[2*i+u,k,:]]+=np.eye(3)*BH[a,u]*Legendre.basis(k)(2*t/W)
        ev=ev[:,f]
        tt=np.arange(145)/24
        runs={}; snapshots={}; geo={}; err_by_amp={}
        for hz in (96,192,384):
            common=np.arange(145)*(hz//24)
            for tag,amp in [('zero',0.),('pos',A),('neg',-A),('half',A/2)]:
                budget(); x0=mode*amp
                X,U,Acc,E,resid=integrate(H,M,rr,x0,hz)
                # Save accepted path state before summary and metrics.
                save_raw(out,f'time-{hz}-{tag}',dict(hz=np.array([hz]),amp=np.array([amp]),X=X,V=U,Acc=Acc,E=E,common_index=common))
                c=V.T@M@x0; ref=(shift[None,:]+np.cos(tt[:,None]*omega[None,:])*(c-shift)[None,:])@V.T
                XX=X[common]; dif=(XX-ref)@ev.T
                er=mx(dif)
                expanded=np.zeros((len(X),len(f)));expanded[:,f]=X
                gb=geometry_bound(n,p,expanded)
                maxdisp=gb['derivative_l1_bounds'][0]
                # preserve exact coefficient proof separately from convergence acceptance
                v=XX@ev.T
                rel=mx(E-E[0])/max(abs(float(E[0])),1e-300) if amp else 0.
                if amp:
                    ck(rel<=1e-8,'full energy drift')
                    fineamp=abs(amp)
                    if hz==384:ck(er<=.005*fineamp,'fine temporal accuracy')
                    err_by_amp.setdefault(tag,[]).append(er)
                    tip=XX[:,tip_pos]; tipref=ref[:,tip_pos]
                    ck(abs(mx(tip)/mx(tipref)-1)<=.005,'sampled peak amplitude')
                    # full cosine crossing count and periods; linearly interpolate same sampled times.
                    def crossings(z):
                        idx=np.flatnonzero(z[:-1]*z[1:]<0)
                        return tt[idx]+(-z[idx])/(z[idx+1]-z[idx])/24
                    c1,c2=crossings(tip),crossings(tipref)
                    ck(len(c1)==len(c2) and len(c2)>=3,'oscillation crossings')
                    if hz==384:ck(mx(np.diff(c1)/np.diff(c2)-1)<=.005,'period fine')
                else:
                    ck(maxdisp<.01*A,'zero release actual static drift')
                    tip=XX[:,tip_pos]
                ck(resid<=1e-5*WT,'actual dynamic equation residual')
                runs[f'{hz}_{tag}']={'time_steps':6*hz,'frames':144,'final_t6_saved':True,'full_probe_error_m':er,'max_displacement_conservative_upper_m':maxdisp,
                    'relative_E_drift':rel,'absolute_E_drift_J':mx(E-E[0]),'force_residual_N':resid,'geom':gb}
                snapshots[hz,tag]=v
            z=snapshots[hz,'zero'];p0=snapshots[hz,'pos'];m0=snapshots[hz,'neg'];half=snapshots[hz,'half']
            ck(mx(p0+m0-2*z)<=1e-7*A and mx(p0-z-2*(half-z))<=1e-7*A,'linear signed half-amplitude symmetry')
        ratios={}
        for tag,errors in err_by_amp.items():
            floor=1e-9*(A/2 if tag=='half' else A); rr0=[]
            for a,b in zip(errors[:-1],errors[1:]):
                if a<=floor and b<=floor:rr0.append('both below floor')
                else:
                    ck(b>0 and 3<=a/b<=5,'time second-order ratio '+tag)
                    rr0.append(a/b)
            ratios[tag]=rr0
        jsave(out/'evidence.json',{'status':'PASS_SCOPED_LINEAR_VERTICAL_COUPON','V0':v0,'static_geometry':g0,'mode_comparison':comp,'runs':runs,'time_ratios':ratios,'source_sha256':digest(__file__),'plan_sha256':PLAN,
             'wall_s':time.monotonic()-START,'cpu_s':time.process_time()-CPU0,'RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             'old_hold_unchanged':True,'full_curtain':'NOT_PROVEN','self_collision_response':'NOT_TESTED','historical_heavy_textile':'NOT_MEASURED'})
        print('PASS_SCOPED_LINEAR_VERTICAL_COUPON')
    except Exception as e:
        jsave(out/'failure.json',{'status':'HOLD','stage':stage,'error':str(e),'source_sha256':digest(__file__),'plan_sha256':PLAN,
                                 'wall_s':time.monotonic()-START,'cpu_s':time.process_time()-CPU0,'old_hold_unchanged':True})
        raise
if __name__=='__main__':
    START=time.monotonic();CPU0=time.process_time()
    cli=argparse.ArgumentParser(); cli.add_argument('mode',choices=['preflight','actual']); arg=cli.parse_args()
    R=rawload(); ck(os.environ.get('OPENBLAS_NUM_THREADS')=='1','one CPU BLAS thread')
    if arg.mode=='preflight':
        out=HERE/'preflight';out.mkdir(exist_ok=False)
        data=preflight(); jsave(out/'evidence.json',{'status':'SYNTHETIC_PASS','plan_sha256':PLAN,'source_sha256':digest(__file__),'tests':data})
        print('SYNTHETIC_PASS')
    else:
        pre=json.loads((HERE/'preflight/evidence.json').read_text()); ck(pre['status']=='SYNTHETIC_PASS' and pre['source_sha256']==digest(__file__) and pre['plan_sha256']==PLAN,'frozen preflight')
        out=HERE/'actual';out.mkdir(exist_ok=False)
        run(out)
