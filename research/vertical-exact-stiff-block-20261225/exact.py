"""Experimental exact block/implicit raw midpoint residual; narrow 1D X1 only."""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
import numpy as np,math,sys,os,time,json,argparse,resource,importlib.util
sys.dont_write_bytecode=True
from scipy.linalg import eigh,solve,expm
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import leggauss
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OLD=ROOT/'loomcloth-vertical-finite-amplitude-private-20261225'
PLAN='53e2fdd7f35f2656b56171f0bbc9db0b5af1e243589f755ce1bd0b85cdf45478'
PINS={HERE/'PLAN.md':PLAN,OLD/'PLAN.md':'6ef63283091e647cf3ef65578373cd358a0d0fca035adbb4ecfea39159363ff5',
 OLD/'MANIFEST.sha256':'d6afeb6d3d9d127e0c4cc703043260f7b72359ea88783f204773a39953be161d',
 OLD/'finite.py':'3e28434e28a3a0bca74e5778f7e64627d1483a1de046caf392430734096f2915',
 OLD/'AXIAL-READBACK.json':'c07b5dc6031cbfb50513021630a45c832ee9754212bf03591f28ca73d512548b'}
def ck(x,m):
 if not bool(x):raise ValueError(m)
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def norm(x):return float(np.linalg.norm(x))
def mx(x):return float(np.max(np.abs(x)))
def budget():ck(time.monotonic()-START<54.5,'internal wall cap')
def lp(x):return np.nextafter(x,np.inf)
def lm(x):return np.nextafter(x,-np.inf)
def upsum(x,axis=None):
 # positive outward sum with conservative IEEE nearest-roundoff accumulation bound.
 x=np.asarray(x,dtype=float);ck(np.all(x>=0) and np.isfinite(x).all(),'positive sum domain')
 n=x.size if axis is None else x.shape[axis]
 s=np.sum(x,axis=axis);den=lm(1-2*n*np.finfo(float).eps);ck(den>0,'sum interval')
 return lp(s/den)
def source():
 for p,h in PINS.items():ck(sha(p)==h,'source pin '+str(p))
 for line in (OLD/'MANIFEST.sha256').read_text().splitlines():
  hh,path=line.split('  ',1);ck(sha(OLD/path)==hh,'prior V2 manifest '+path)
 spec=importlib.util.spec_from_file_location('finitepure',OLD/'finite.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 m.START=START;m.CPU=CPU;m.R=m.source();m.PHI=m.actual_phi()
 return m
def jsave(path,obj):
 m=path.with_suffix('.tmp');ck(not path.exists(),'immutable '+path.name)
 s=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False);ck(json.loads(s)==obj,'JSON roundtrip')
 with m.open('x') as f:f.write(s+'\n');f.flush();os.fsync(f.fileno())
 os.replace(m,path)
def rawsave(out,name,d):
 p=out/(name+'.npz');ck(not p.exists(),'immutable raw')
 ck(all(isinstance(x,np.ndarray) and x.dtype.kind in 'fibu' and np.isfinite(x).all() for x in d.values()),'raw arrays finite')
 tmp=out/(name+'.tmp')
 with tmp.open('xb') as f:np.savez(f,**d);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
 jsave(out/(name+'-receipt.json'),dict(state='RAW_BEFORE_SUMMARY',source_sha256=sha(__file__),plan_sha256=PLAN,sha256=sha(p),
    arrays={k:dict(shape=list(x.shape),dtype=x.dtype.str,sha256=sha256(x.tobytes()).hexdigest()) for k,x in d.items()}))
def csinc(x):
 # (1-cos x)/x, stable around zero, exact zero limit.
 x=np.asarray(x);r=np.zeros_like(x,dtype=float);np.divide(2*np.sin(.5*x)**2,x,out=r,where=x!=0)
 return r
def prop(w,h):
 x=w*h;return np.cos(x),np.sin(x)/w,2*(np.sin(x/2)/w)**2,-w*np.sin(x)
def flow(w,y,v,F,h):
 C,S,P,D=prop(w,h);return C*y+S*v-P*F,D*y+C*v-S*F
def cross(a,b):
 x=np.asarray(a).reshape(*np.asarray(a).shape[:-1],-1,2);y=np.asarray(b).reshape(*np.asarray(b).shape[:-1],-1,2)
 return np.sum(x[...,0]*y[...,1]-x[...,1]*y[...,0],axis=-1)
class Wave:
 def __init__(self,S,hz):
  self.S=S;self.hz=hz;self.h=1/hz;self.f=S.free
  self.K0=S.k0.copy();self.M=S.M.copy()
  k=self.K0[np.ix_(self.f,self.f)];ma=self.M[np.ix_(self.f,self.f)]
  lam,phi=eigh(k,ma,check_finite=True)
  ck(np.all(lam>0) and mx(phi.T@ma@phi-np.eye(len(lam)))<=1e-9,'strict full mass modes')
  resid=np.linalg.norm(k@phi-(ma@phi)*lam,axis=0)/(norm(k)*np.linalg.norm(phi,axis=0)+lam*norm(ma)*np.linalg.norm(phi,axis=0))
  ck(mx(resid)<=1e-7,'full generalized eigen residual')
  self.lam=lam;self.w=np.sqrt(lam);self.Phi=phi;self.resid=resid
  T=np.zeros((S.nd,len(lam)));T[self.f,:]=phi;self.T=T
  self.MT=self.M@T;self.KT=self.K0@T;self.AL=self.KT-self.MT*(self.w**2)[None,:]
  self.C,self.Si,self.P,self.D=prop(self.w,self.h)
  self.Ch,self.Sh,self.Ph,self.Dh=prop(self.w,self.h/2)
  # Exact integral of products of sin/cos (including equal-mode limit).
  t=self.w*self.h;self.mc=np.sinc(t/np.pi);self.ms=csinc(t)
  di=t[:,None]-t[None,:];su=t[:,None]+t[None,:]
  self.cc=.5*(np.sinc(di/np.pi)+np.sinc(su/np.pi))
  self.ss=.5*(np.sinc(di/np.pi)-np.sinc(su/np.pi))
  self.cs=.5*(csinc(su)-csinc(di))
  J=np.kron(np.eye(S.nd//2),np.array([[0.,1.],[-1.,0.]]))
  self.J=J
  self.tJ=T.T@J;self.bJ=S.base@J
  # angular linear coefficient blocks q×g_alg and q×support
  self.AR=self.AL.copy();self.AR[self.f]=0
  self.gA=self.tJ@self.KT;self.rA=self.tJ@self.AR
  self.gb=self.bJ@self.KT;self.rb=self.bJ@self.AR
  # Outward spatial bounds of every actual exact-binary basis column through Bernstein controls.
  a,b,p=O.controls(T.T,S.n);a0,b0,p0=O.controls(S.base,S.n)
  def per(a):
   z=O.maxabs(a);return np.max(lp(z[...,0]+z[...,1]),axis=tuple(range(1,z.ndim-1)))
  self.da=per(a);self.db=per(b);self.dp=per(p)
  self.base_da=O.absbound(O.sub(a0,O.exact(np.array([0.,1.]))));self.base_db=O.absbound(b0)
 def coeff(self,x):
  return self.T.T@self.M@x
 def state(self,y):return self.S.base+self.T@y
 def force(self,y,wantH=False):
  x=self.state(y)
  if wantH:
   g,H=self.S.grad(x,True);f=self.T.T@(g-self.KT@y);J=self.T.T@(H-self.K0)@self.T
   return f,g,J
  g=self.S.grad(x);return self.T.T@(g-self.KT@y),g
 def eq_radius(self,y,u,F):
  # ω stored binary positive, directed enclosure of eq=−F/ω² and modal radius.
  den0=lm(self.w*self.w);den1=lp(self.w*self.w);ck(np.min(den0)>0,'positive omega enclosure')
  a=-np.asarray(F);a0=lm(np.minimum(a/den0,a/den1));a1=lp(np.maximum(a/den0,a/den1))
  pc=O.sub(O.exact(y),(a0,a1))
  qc=(lm(u/self.w),lp(u/self.w))
  r=lp(np.sqrt(lp(lp(O.maxabs(pc)**2)+lp(O.maxabs(qc)**2))))
  e=np.maximum(abs(a0),abs(a1));return e,r
 def geometry(self,y,u,F):
  e,r=self.eq_radius(y,u,F);a=lp(e+r)
  # Valid independently for all material derivative controls and all real t.
  da=float(lp(self.base_da+upsum(lp(a*self.da))))
  db=float(lp(self.base_db+upsum(lp(a*self.db))))
  if not(da<1):return False,(da,db,math.inf,math.inf,0.)
  jac=float(lp(lp(da+lp(2*da/lm(1-da)))+lp(lp(O.D*db)/lm(1-da))))
  move=float(lp(2*upsum(lp(r*self.dp))))
  gap=float(lm(lm(1-jac)*(min(O.L/32,O.W/2)/2)))
  ok=da<=.014 and jac<1 and move<=.0125 and gap>=.000440 and gap>2*O.D
  return bool(ok),(da,db,jac,move,gap)
 def step(self,y,u):
  a=self.Ch*y+self.Sh*u
  F,_=self.force(y)
  count=0
  for i in range(9):
   ym=a-self.Ph*F;fv,g,J=self.force(ym,True)
   r=F-fv;phys=self.MT@r
   # same physical Newton criterion, not normalized modal-only shortcut.
   res=norm(phys[self.f]);scale=max(O.TOT,norm(g[self.f]),norm((self.MT@(self.w**2*ym+F))[self.f]))
   count=i
   if res<=1e-8*scale:break
   ck(i<8,'force Newton cap')
   dx=solve(np.eye(len(F))+J*self.Ph[None,:],-r,assume_a='gen',check_finite=True)
   for j in range(8):
    t=2.**(-j);cand=F+t*dx;ok,_=self.geometry(y,u,cand)
    if not ok:continue
    f2,_=self.force(a-self.Ph*cand)
    if norm((self.MT@(cand-f2))[self.f])<=(1-1e-4*t)*res:F=cand;break
   else:raise ValueError('force Newton line search')
  else:raise ValueError('force Newton cap')
  ym=a-self.Ph*F;fm,g=self.force(ym)
  y1=self.C*y+self.Si*u-self.P*F;u1=self.D*y+self.C*u-self.Si*F
  ck(np.isfinite(y1).all() and np.isfinite(u1).all(),'finite analytic step')
  ok,geo=self.geometry(y,u,F);ck(ok,'actual analytic fullpath geometry')
  return y1,u1,F,ym,g,geo,count
 def moments(self,y,u,F):
  eq=-F/(self.w**2);a=y-eq;b=u/self.w
  c=a*self.mc+b*self.ms;mean=eq+c
  yy=np.outer(eq,eq)+np.outer(eq,c)+np.outer(c,eq)+np.outer(a,a)*self.cc+np.outer(b,b)*self.ss
  cs=np.outer(a,b)*self.cs
  yy+=cs+cs.T
  return mean,yy
 def ledgers(self,y,u,y1,u1,F,ym,g):
  x=self.state(y);x1=self.state(y1);delta=x1-x;v=self.T@u;v1=self.T@u1;mid=self.state(ym)
  ck(np.array_equal(x[~self.f],self.S.base[~self.f]) and np.array_equal(x1[~self.f],self.S.base[~self.f]) and not np.any(v[~self.f]) and not np.any(v1[~self.f]),'exact fixed top')
  dm=self.S.deltaU(x,x1);dK=.5*((u1-u)@(u1+u))
  # Algebraic split exact physical force work; no correction of raw potential.
  dY=y1-y;dUlin=.5*((self.w**2)*(y+y1))@dY
  ftrue=(self.T.T@(g-self.KT@ym))
  defect=float(dm.sum()-dUlin-ftrue@dY);reswork=float((ftrue-F)@dY)
  closure=float(dK+dm.sum()-defect-reswork)
  mn,yy=self.moments(y,u,F)
  gc=g-self.KT@ym;rc=gc-self.MT@F;rs=rc.copy();rs[self.f]=0
  gbar=self.KT@mn+gc;rr=self.AL@mn+rc;sup=rr.copy();sup[self.f]=0
  # Analytic averaged q×force across the full step, retaining constrained slope DOFs.
  gt=float(self.S.base@self.J@gc+self.gb@mn+(self.tJ@gc)@mn+np.sum(self.gA*yy))
  rt=float(self.S.base@self.J@rs+self.rb@mn+(self.tJ@rs)@mn+np.sum(self.rA*yy))
  gravt=float(self.S.base@self.J@self.S.grav+(self.tJ@self.S.grav)@mn)
  L0=float(cross(x,self.M@v));L1=float(cross(x1,self.M@v1))
  torque_error=(L1-L0)/self.h+gt-rt
  linbal=self.MT@(u1-u)/self.h+gbar-sup
  momerr=mx(self.S.trans.T@linbal);fr=norm(linbal[self.f])
  ck(momerr<=1e-7*O.TOT and abs(torque_error)<=1e-7*O.TOT*O.L,'analytic support impulse torque')
  ck(fr<=1e-8*max(O.TOT,norm(gbar[self.f]),norm((self.MT@(u1-u)/self.h)[self.f])),'analytic free residual force')
  # Algorithmic internal torque vs physical raw elastic objectivity (not assumed zero).
  return dm,np.array([dK,defect,reswork,closure,momerr,torque_error,fr,gt-gravt]),sup,gt,rt
 def batch_raw(self,q,o=16):
  S=self.S if o==16 else self.S32
  loc=q.reshape(len(q),-1,2)[:,S.row]
  a=np.einsum('qi,bnia->bnqa',S.A,loc);b=np.einsum('qi,bnia->bnqa',S.C,loc)
  l=np.linalg.norm(a,axis=-1);ck(np.min(l)>.9,'independent time force metric')
  tau=a/l[...,None];nn=np.stack([-tau[...,1],tau[...,0]],axis=-1)
  k=np.sum(nn*b,axis=-1);tb=np.sum(tau*b,axis=-1)
  ga=O.Y*(l-1)[...,None]*tau+O.B*(-k*tb/l)[...,None]*nn
  gb=O.B*k[...,None]*nn
  g=np.einsum('qi,bnqa,q->bnia',S.A,ga,S.w)+np.einsum('qi,bnqa,q->bnia',S.C,gb,S.w)
  ret=np.broadcast_to(S.grav,(len(q),S.nd)).copy()
  # local contributions, batched, no Python loop over time samples.
  for i in range(S.n):ret[:,S.ids[i]]+=g[:,i].reshape(len(q),8)
  return ret
 def time_quad(self,y,u,F,o):
  # Fixed subpieces based on full maximum eigenfrequency, independent of result.
  ns=max(1,math.ceil(2*max(self.w)/(2*math.pi)*self.h));x,wt=leggauss(o)
  t=((np.arange(ns)[:,None]+(x+1)[None,:]/2)*self.h/ns).ravel()
  wt=np.tile(wt/(2*ns),ns)
  th=t[:,None]*self.w[None,:]
  Y=np.cos(th)*y[None,:]+np.sin(th)/self.w*u[None,:]-2*(np.sin(th/2)/self.w)**2*F[None,:]
  q=self.S.base[None,:]+Y@self.T.T
  acc=[];tor=[]
  for i in range(0,len(q),128):
   g=self.batch_raw(q[i:i+128],32)
   acc.append(wt[i:i+128]@g)
   tor.append(float(wt[i:i+128]@cross(q[i:i+128],g)))
  return np.sum(acc,axis=0),float(sum(tor)),ns
 def independent_time(self,y,u,y1,u1,F,sup,rt):
  self.S32=O.Strip(self.S.n,32) if not hasattr(self,'S32') else self.S32
  out=[self.time_quad(y,u,F,o) for o in (8,16,32)]
  ga,ta,ns=out[-1];sx=max(O.TOT,norm(ga));st=max(O.TOT*O.L,abs(ta))
  err=max(norm(out[0][0]-out[1][0]),norm(out[1][0]-ga))*self.h
  terr=max(abs(out[0][1]-out[1][1]),abs(out[1][1]-ta))*self.h
  ck(err<=max(1e-14,1e-7*sx*self.h) and terr<=max(1e-14,1e-7*st*self.h),'independent time quadrature')
  L0=float(cross(self.state(y),self.MT@u));L1=float(cross(self.state(y1),self.MT@u1))
  imp=self.MT@(u1-u)/self.h+ga-sup;force_err=mx(self.S.trans.T@imp)
  torque_err=abs((L1-L0)/self.h+ta-rt)
  ck(force_err<=1e-7*O.TOT and torque_err<=1e-7*O.TOT*O.L,'independent true physical force torque balance')
  return np.array([ns,err,terr,force_err,torque_err,norm(imp[self.f])])
def testshape(d,n,steps):
 k={'X':(steps+1,4*(n+1)),'V':(steps+1,4*(n+1)),'Y':None,'U':None,'F':None,'Ymid':None,'Gmid':(steps,4*(n+1)),
    'support_avg':(steps,4*(n+1)),'E':(steps+1,4),'deltaU':(steps,3),'ledger':(steps,8),'geometry':(steps,5),'newton':(steps,),
    'checkpoint_steps':None,'checkpoint_true_force':None,'Phi':None,'omega':None,'M':None,'K0':None,'base':None,'free':None,'mode_da':None,'mode_db':None,'mode_dp':None}
 ck(set(d)>=set(k),'complete raw fields')
 for a,s in k.items():
  x=d[a];ck(isinstance(x,np.ndarray) and x.dtype.kind in 'fibu' and np.isfinite(x).all(),'raw type finite '+a)
  if s:ck(x.shape==s,'raw shape '+a)
 ck(d['Y'].shape==d['U'].shape and len(d['Y'])==steps+1 and d['F'].shape==d['Ymid'].shape and len(d['F'])==steps,'modal raw shape')
 ck(len(d['checkpoint_steps'])==len(d['checkpoint_true_force']) and d['checkpoint_true_force'].shape[1:]==(6,), 'checkpoint shape')
 ck(np.array_equal(d['checkpoint_steps'],np.unique(d['checkpoint_steps'])),'checkpoint unique')
def synthetic_integrate(w,alpha,h,steps,y,u):
 def fun(q):return np.array([alpha*q[0]*q[1]**2,alpha*q[1]*q[0]**2])
 def jac(q):return alpha*np.array([[q[1]**2,2*q[0]*q[1]],[2*q[0]*q[1],q[0]**2]])
 for i in range(steps):
  C,S,P,D=prop(w,h/2);a=C*y+S*u;F=fun(y)
  for j in range(8):
   mid=a-P*F;r=F-fun(mid)
   if norm(r)<1e-14:break
   F-=solve(np.eye(len(y))+jac(mid)*P[None,:],r)
  ck(norm(F-fun(a-P*F))<1e-12,'synthetic nonlinear root')
  y,u=flow(w,y,u,F,h)
 return y,u
def preflight():
 S=O.Strip(16);W=Wave(S,384)
 # Original V2 pure static/FD geometry preflight, no original real solve.
 old=O.preflight()
 errs=[]
 for j,w in enumerate(W.w):
  for h in (1/384,2*math.pi/w,1e-6/w):
   y=.00012;u=.00023;f=.005
   q,v=flow(np.array([w]),np.array([y]),np.array([u]),np.array([f]),h)
   # independent augmented oscillator expm. Normalize angular scaled velocity.
   Z=np.array([[0,w,0],[-w,0,-f/w],[0,0,0.]])
   ref=expm(Z*h)@np.array([y,u/w,1.])
   er=max(abs(q[0]-ref[0]),abs(v[0]/w-ref[1]));ck(er<=1e-11,'all modal exact forced expm')
   back=flow(np.array([w]),q,v,np.array([f]),-h)
   ck(max(abs(back[0][0]-y),abs(back[1][0]/w-u/w))<=1e-11,'constant force inverse')
   errs.append(er)
 # Nonlinear oscillatory coupled manufactured system independent DOP853 narrow test.
 w=np.array([2*math.pi*86.6969,2*math.pi*260.0907]);alpha=500.;y=np.array([.011,.005]);u=np.array([.01,-.02]);T=1/48
 def fun(t,z):a=z[:2];return np.r_[z[2:],-(w*w)*a-alpha*np.array([a[0]*a[1]**2,a[1]*a[0]**2])]
 ref=solve_ivp(fun,[0,T],np.r_[y,u],method='DOP853',rtol=1e-12,atol=1e-14,max_step=1/(100*260.0907))
 ck(ref.success,'synthetic reference')
 exact=ref.y[:,-1];non=[]
 for hz in (384,768,1536):
  n=hz//48;yy,uu=synthetic_integrate(w,alpha,1/hz,n,y.copy(),u.copy())
  rr=max(mx(yy-exact[:2]),mx((uu-exact[2:])/w));ck(rr<=1e-7,'synthetic nonlinear reference')
  non.append(rr)
  bb,cc=synthetic_integrate(w,alpha,-1/hz,n,yy,uu);ck(mx(bb-y)<1e-10 and mx((cc-u)/w)<1e-10,'symmetric time inverse')
 # Check analytic temporal first and mixed product moments independently with high-resolution quadrature.
 rng=np.random.default_rng(137);yf=rng.normal(size=len(W.w))*1e-10;uf= rng.normal(size=len(W.w))*1e-8;F=rng.normal(size=len(W.w))*1e-9
 m,mm=W.moments(yf,uf,F);x,wt=leggauss(256);ts=(x+1)*W.h/2;wt=wt/2
 row=np.array([flow(W.w,yf,uf,F,t)[0] for t in ts])
 ck(mx(m-wt@row)<=1e-13 and mx(mm-row.T@(wt[:,None]*row))<=1e-16,'analytic same/cross frequency products')
 # Exact outward per-mode derivative and radius guarantees for a manufactured perturbation.
 ok,gb=W.geometry(yf,uf,F);ck(ok,'analytic path envelope')
 bad=yf*1e7;ck(not W.geometry(bad,uf,F)[0],'unsafe analytic path negative')
 er,rr=W.eq_radius(yf,uf,F)
 for i in range(len(W.w)):
  w=Fraction(float(W.w[i]));e=-Fraction(float(F[i]))/w**2
  r2=(Fraction(float(yf[i]))-e)**2+(Fraction(float(uf[i]))/w)**2
  ck(Fraction(float(er[i]))>=abs(e) and Fraction(float(rr[i]))**2>=r2,'exact rational radius bound')
 d={'X':np.zeros((3,S.nd)),'V':np.zeros((3,S.nd)),'Y':np.zeros((3,len(W.w))),'U':np.zeros((3,len(W.w))),
    'F':np.zeros((2,len(W.w))),'Ymid':np.zeros((2,len(W.w))),'Gmid':np.zeros((2,S.nd)),'support_avg':np.zeros((2,S.nd)),
    'E':np.zeros((3,4)),'deltaU':np.zeros((2,3)),'ledger':np.zeros((2,8)),'geometry':np.zeros((2,5)),'newton':np.zeros(2,dtype=int),
    'checkpoint_steps':np.array([0,1]),'checkpoint_true_force':np.zeros((2,6)),'Phi':W.T,'omega':W.w,'M':W.M,'K0':W.K0,'base':S.base,'free':S.free,
    'mode_da':W.da,'mode_db':W.db,'mode_dp':W.dp}
 testshape(d,16,2)
 for bad in ({k:v for k,v in d.items() if k!='F'},{**d,'checkpoint_steps':np.array([0,0])},{**d,'X':np.full((3,S.nd),np.nan)}):
  try:testshape(bad,16,2)
  except ValueError:pass
  else:raise ValueError('negative result schema not rejected')

 # Identity for static force reconstruction (no g0 deletion).
 g=S.grad(S.base);ff= W.force(np.zeros(len(W.w)))[0];ck(mx(ff-W.T.T@g)<=1e-14,'static residual retained')
 return dict(old_pure_controls=old,all_frequency_expm_max=max(errs),nonlinear_reference=non,
       analytic_mean_error=mx(m-wt@row),analytic_product_error=mx(mm-row.T@(wt[:,None]*row)),geometry_synthetic=list(gb),
       generalized_residual=mx(W.resid),modes=len(W.w),min_Hz=float(W.w.min()/(2*np.pi)),max_Hz=float(W.w.max()/(2*np.pi)))
def arm(out,hz,A):
 S=O.Strip(16);W=Wave(S,hz);n=16;steps=hz//2;nm=len(W.w)
 X=np.empty((steps+1,S.nd));V=X.copy();Y=np.empty((steps+1,nm));U=Y.copy();F=np.empty((steps,nm));YM=F.copy()
 G=np.empty((steps,S.nd));SUP=G.copy();E=np.empty((steps+1,4));DU=np.empty((steps,3));LED=np.empty((steps,8));GE=np.empty((steps,5));IT=np.empty(steps,dtype=int)
 cst=[];csv=[];j=0
 x=O.init(S,A);v=np.zeros(S.nd);y=W.coeff(x-S.base);u=W.coeff(v)
 ck(mx(W.state(y)-x)<=1e-12,'all-mode physical initial reconstruction')
 X[0]=W.state(y);V[0]=W.T@u;Y[0]=y;U[0]=u;E[0,:3]=S.deltaU(S.base,X[0]);E[0,3]=.5*u@u;exc=float(E[0].sum())
 ck(exc>0 if A else abs(exc)<1e-15,'initial excitation')
 checkpoints=sorted(set([0,steps//2,steps-1]+list(range(0,steps,96))))
 def pack(j):
  return dict(X=X[:j+1],V=V[:j+1],Y=Y[:j+1],U=U[:j+1],F=F[:j],Ymid=YM[:j],Gmid=G[:j],support_avg=SUP[:j],E=E[:j+1],deltaU=DU[:j],
    ledger=LED[:j],geometry=GE[:j],newton=IT[:j],checkpoint_steps=np.array(cst,dtype=int),checkpoint_true_force=np.asarray(csv).reshape(-1,6),
    Phi=W.T,omega=W.w,M=W.M,K0=W.K0,base=S.base,free=S.free,mode_da=W.da,mode_db=W.db,mode_dp=W.dp,amp=np.array([A]),hz=np.array([hz]))
 tag=f'hz{hz}_A{round(A*1e6)}um'
 try:
  for k in range(steps):
   if k%8==0:budget()
   y1,u1,f,ym,g,geo,cnt=W.step(y,u)
   dm,led,sup,gt,rt=W.ledgers(y,u,y1,u1,f,ym,g)
   XX=W.state(y1);VV=W.T@u1
   dR=S.deltaU(S.base,XX);Ek=.5*u1@u1
   ck(abs(led[3])<=max(1e-15,1e-8*exc),'true physical energy balance')
   # Record actual accepted step before independent checkpoints, for honest prefix on failure.
   X[k+1]=XX;V[k+1]=VV;Y[k+1]=y1;U[k+1]=u1;F[k]=f;YM[k]=ym;G[k]=g;SUP[k]=sup;E[k+1]=np.r_[dR,Ek];DU[k]=dm;LED[k]=led;GE[k]=geo;IT[k]=cnt;j=k+1
   if k in checkpoints:
    s32=O.Strip(16,32) if not hasattr(W,'S32') else W.S32
    dq=s32.deltaU(W.state(y),XX)
    ck(mx(dq-dm)<=max(1e-14,1e-7*exc),'material quadrature independent')
    z=W.independent_time(y,u,y1,u1,f,sup,rt);cst.append(k);csv.append(z)
   y,u=y1,u1
  d=pack(steps);rawsave(out,tag,d);testshape(d,n,steps);ck(cst==checkpoints,'all independent checkpoints')
  # Original proof covers literal PL interstep/24fps chord route (separate from analytic curve).
  chord=O.full_geometry(n,X,hz)
  drift=mx(E.sum(axis=1)-exc);absdf=float(np.sum(abs(LED[:,1])));absrw=float(np.sum(abs(LED[:,2])))
  if A:
   ck(drift<=1e-3*exc and absdf<=.02*exc and absrw<=1e-4*exc,'actual accumulated raw energy work')
  else:
   pg=O.controls(X-S.base,n)[2];ck(O.absbound(pg)<.01*60e-6 and drift<=1e-14,'zero raw initial release drift')
  p=S.probe_matrix(np.linspace(0,O.L,65));P=np.einsum('pi,tia->tpa',p,(X-S.base).reshape(steps+1,-1,2));vel=np.einsum('pi,tia->tpa',p,V.reshape(steps+1,-1,2))
  x=dict(hz=hz,amp=A,steps=steps,energy_exc=exc,max_drift_J=drift,abs_defect_J=absdf,abs_residual_work_J=absrw,
   relative_drift=drift/exc if A else 0.,max_newton=int(max(IT)),analytic_geom_max=[float(max(GE[:,a])) for a in range(4)]+[float(min(GE[:,4]))],
   direct_chord=chord,physical_checkpoint_max=np.max(csv,axis=0).tolist(),algorithmic_support_errors=np.max(abs(LED[:,4:7]),axis=0).tolist(),
   algorithmic_internal_torque_defect_max=mx(LED[:,7]),checkpoints=cst)
  jsave(out/(tag+'.json'),x)
  return x,P,vel
 except Exception as e:
  if not (out/(tag+'.npz')).exists():rawsave(out,tag+'-partial',pack(j))
  jsave(out/(tag+'-failure.json'),dict(status='HOLD',reason=str(e),accepted_steps_before_checkpoint=j,planned=steps,source_sha256=sha(__file__),plan_sha256=PLAN))
  raise
def run(out):
 results={};data={};full_data={};stage='start'
 try:
  for h,a in [(384,0.),(384,60e-6),(768,60e-6),(1536,60e-6)]:
   budget();stage=f'hz{h}_A{round(a*1e6)}um';r,p,v=arm(out,h,a);results[stage]=r
   data[h,a]=(p[::h//384],v[::h//384]);full_data[h,a]=(p,v);print(stage,'PASS individual',flush=True)
   if h==1536:jsave(out/'linear_check.json',O.linear_check(O.Strip(16),p,v,h))
  stage='same V2 temporal gate';A=60e-6
  x=O.compare(data[384,A],data[768,A],A,False);y=O.compare(data[768,A],data[1536,A],A,False)
  ratios=[float(a/b) if b>0 else 'zero denominator' for a,b in zip(x,y)]
  fine768=O.compare(full_data[768,A],(full_data[1536,A][0][::2],full_data[1536,A][1][::2]),A,False)
  jsave(out/'temporal.json',dict(coarse_mid=x.tolist(),mid_fine=y.tolist(),fine_pair_all_768Hz_shared=fine768.tolist(),ratios=ratios,limit=[.005,.05,.01,.05]))
  ck(np.all(y<=[.005,.05,.01,.05]),'same old temporal normalized gate')
  ck(np.all(fine768<=[.005,.05,.01,.05]),'additional shared 768Hz temporal normalized gate')
  for a,b in zip(x,y):
   if max(a,b)<=1e-7:continue
   ck(b>0 and 2.5<=a/b<=5.5,'same order ratio gate')
  jsave(out/'evidence.json',dict(status='PASS_SCOPED_X1_60UM_ONLY',results=results,wall_s=time.monotonic()-START,cpu_s=time.process_time()-CPU,
      RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_sha256=sha(__file__),plan_sha256=PLAN,old_V2_HOLD=True,width_3d='NOT_TESTED',heavy_curtain='NOT_PROVEN'))
 except Exception as e:
  jsave(out/'failure.json',dict(status='HOLD',stage=stage,error=str(e),complete_arms=list(results),wall_s=time.monotonic()-START,cpu_s=time.process_time()-CPU,
                               source_sha256=sha(__file__),plan_sha256=PLAN,old_V2_HOLD=True));raise
if __name__=='__main__':
 START=time.monotonic();CPU=time.process_time();p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','actual']);args=p.parse_args()
 ck(os.environ.get('OPENBLAS_NUM_THREADS')=='1','CPU1');O=source()
 if args.mode=='preflight':
  out=HERE/'preflight';out.mkdir(exist_ok=False)
  v=preflight();jsave(out/'evidence.json',dict(status='SYNTHETIC_PASS',source_sha256=sha(__file__),plan_sha256=PLAN,result=v));print('SYNTHETIC_PASS')
 else:
  pre=json.loads((HERE/'preflight/evidence.json').read_text());ck(pre['source_sha256']==sha(__file__) and pre['status']=='SYNTHETIC_PASS' and pre['plan_sha256']==PLAN,'source/plan frozen')
  out=HERE/'actual';out.mkdir(exist_ok=False);run(out)
