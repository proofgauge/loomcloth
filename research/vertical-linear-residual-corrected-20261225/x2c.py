"""X2: exact stiff block, true endpoint-linear nonlinear residual. Scoped coupon."""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
import sys,os,time,math,json,argparse,resource,importlib.util
sys.dont_write_bytecode=True
import numpy as np
from scipy.linalg import solve,expm
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import leggauss
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
X1=ROOT/'loomcloth-vertical-exact-stiff-block-private-20261225'
RB=ROOT/'loomcloth-vertical-exact-stiff-block-readback-private-20261225'
PLAN='f2636bb1cb9ca92b890eb08df33936602a69251bc1335d9a09fb15732d0e370e'
OLDX2=ROOT/'loomcloth-vertical-linear-residual-private-20261225'
DIAG=ROOT/'loomcloth-vertical-linear-residual-FD-diagnosis-private-20261225'
PINS={HERE/'PLAN.md':PLAN,
 OLDX2/'PLAN.md':'6d4a11e7ee6218caa6388487e586ea91374c8702a835e15551c996a5b663e99f',OLDX2/'x2.py':'fcacc85e1c0a3ff1857cd2507b3c6a079581039e8f5cc1202b276fd6c07abbaf',
 OLDX2/'preflight.log':'f66f5d4c3e7b7d4665892094f2dafec82f32cc769da6f90dbfc8883e51ac81ca',
 OLDX2/'MANIFEST.sha256':'2239353b06782da73845922559795fe472e91b36c43e7a5c94555d47b779be07',
 DIAG/'MANIFEST.sha256':'40afe142f4dec9b9b7563d95723707db182a10aec9bdecbc1c2b69bff32fb930',
 DIAG/'DIAGNOSIS.json':'7ebdbd0d872e7efe37be7b04c124bbd5e46c7d9a78e7ce5a50016b0894a6f2d2',X1/'MANIFEST.sha256':'8e3aed8b56ec52d32354804ab219ff5387b8dcef05e57f482d3d7e049eba082b',
 X1/'exact.py':'72774a7744b73731953a821b24bd87e63c6f56b1c52815edde3e7fe5461567a4',
 RB/'MANIFEST.sha256':'c7e4f12139f17d15efa4985ba5f3c1b424db067541e36d72a956990a6a4f4f53',
 RB/'READBACK.json':'da60ff84394526b9a0a1c0e482e72c1beb4b0689a8ddc4110ded4bd6d398a26f'}
def ck(x,m):
 if not bool(x):raise ValueError(m)
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def mx(x):return float(np.max(np.abs(x)))
def norm(x):return float(np.linalg.norm(x))
def lp(x):return np.nextafter(x,np.inf)
def lm(x):return np.nextafter(x,-np.inf)
def budget():ck(time.monotonic()-START<54.5,'internal 54.5s cap')
def source():
 for p,h in PINS.items():ck(sha(p)==h,'pin '+str(p))
 for root in (X1,RB,OLDX2,DIAG):
  for line in (root/'MANIFEST.sha256').read_text().splitlines():
   hh,p=line.split('  ',1);ck(sha(root/p)==hh,'immutable '+p)
 spec=importlib.util.spec_from_file_location('x1pure',X1/'exact.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 m.START=START;m.CPU=CPU;m.O=m.source();return m
def jsave(path,d):
 ck(not path.exists(),'immutable '+path.name);s=json.dumps(d,allow_nan=False,sort_keys=True,indent=2);ck(json.loads(s)==d,'JSON roundtrip')
 tmp=path.with_suffix('.tmp')
 with tmp.open('x') as f:f.write(s+'\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
def rawsave(out,name,data):
 p=out/(name+'.npz');ck(not p.exists(),'immutable raw')
 ck(all(type(v) is np.ndarray and v.dtype.kind in 'fibu' and np.isfinite(v).all() for v in data.values()),'raw finite typed')
 tmp=out/(name+'.tmp')
 with tmp.open('xb') as f:np.savez(f,**data);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
 jsave(out/(name+'-receipt.json'),dict(state='RAW_BEFORE_SUMMARY',sha256=sha(p),source_sha256=sha(__file__),plan_sha256=PLAN,arrays={k:dict(shape=list(v.shape),dtype=v.dtype.str,sha256=sha256(v.tobytes()).hexdigest()) for k,v in data.items()}))
def qkernel(w,t,h):
 t=np.asarray(t);x=w*t;z=x*x
 # Fixed small argument expansion, next-term error < binary rounding scale for |theta|<=.1.
 ser=1/6+z*(-1/120+z*(1/5040+z*(-1/362880+z*(1/39916800+z*(-1/6227020800+z/1307674368000)))))
 small=t*t*t/h*ser
 large=t/h*(1-np.sinc(x/np.pi))/(w*w)
 return np.where(np.abs(x)<=.1,small,large)
def prop(w,t,h):
 x=w*t;return np.cos(x),t*np.sinc(x/np.pi),.5*t*t*np.sinc(x/(2*np.pi))**2,-w*np.sin(x),qkernel(w,t,h)
def flow(w,y,u,f0,f1,t,h):
 C,S,P,D,Q=prop(w,t,h);df=f1-f0
 return C*y+S*u-P*f0-Q*df,D*y+C*u-S*f0-P/h*df
def tcos(x):
 z=x*x
 series=sum(((-1)**k)*z**k/(math.factorial(2*k)*(2*k+2)) for k in range(7))
 safe=np.where(x==0,1.,x)
 return np.where(abs(x)<=.1,series,np.sinc(x/np.pi)-2*(np.sin(x/2)/safe)**2)
def tsin(x):
 z=x*x;series=x*sum(((-1)**k)*z**k/(math.factorial(2*k+1)*(2*k+3)) for k in range(7))
 return np.where(abs(x)<=.1,series,(np.sinc(x/np.pi)-np.cos(x))/np.where(x==0,1.,x))
def qmean(w,h):
 x=w*h;z=x*x
 # (1/2 - (1-cos theta)/theta²)/ω²
 ser=sum(((-1)**k)*z**k/math.factorial(2*k+4) for k in range(7))*h*h
 return np.where(abs(x)<=.1,ser,(.5-.5*np.sinc(x/(2*np.pi))**2)/(w*w))
def udiv(a,lo,hi):
 ck(np.all(lo>0) and np.all(hi>=lo),'positive interval division')
 return lm(np.minimum(np.minimum(a[0]/lo,a[0]/hi),np.minimum(a[1]/lo,a[1]/hi))),lp(np.maximum(np.maximum(a[0]/lo,a[0]/hi),np.maximum(a[1]/lo,a[1]/hi)))
class Wave:
 # Delegate frozen pure X1 geometry basis/orthonormal assembly; no old solver replay.
 def __init__(self,S,hz):
  X1.Wave.__init__(self,S,hz)
  self.C,self.Si,self.P,self.D,self.Q=prop(self.w,self.h,self.h)
  self.tc=tcos(self.w*self.h);self.ts=tsin(self.w*self.h);self.Qmean=qmean(self.w,self.h)
  self.Tl=self.T.astype(np.longdouble);self.KTl=self.K0.astype(np.longdouble)@self.Tl
  self.Ab=S.A.astype(np.longdouble);self.Cb=S.C.astype(np.longdouble);self.wt=S.w.astype(np.longdouble)
  loc=S.base.reshape(-1,2)[S.row].astype(np.longdouble)
  self.a0=self.Ab@loc;self.b0=self.Cb@loc
  self.base_long=S.grav.astype(np.longdouble)
 # Use X1 pure independent quadrature batch, orthonormal modal axes and cross operator.
 def coeff(self,x):return X1.Wave.coeff(self,x)
 def state(self,y):return X1.Wave.state(self,y)
 def batch_raw(self,q,o=16):return X1.Wave.batch_raw(self,q,o)
 def true_force(self,y,hess=False):
  # Evaluate actual material derivatives around same immutable binary base.
  dl=self.Tl@y.astype(np.longdouble);local=dl.reshape(-1,2)[self.S.row]
  a=self.a0+self.Ab@local;b=self.b0+self.Cb@local
  e=np.sqrt(np.sum(a*a,axis=-1));ck(np.min(e)>.9,'positive raw metric')
  tau=a/e[...,None];nn=np.stack([-tau[...,1],tau[...,0]],axis=-1)
  k=np.sum(nn*b,axis=-1);tb=np.sum(tau*b,axis=-1)
  ga=np.longdouble(O.Y)*(e-1)[...,None]*tau+np.longdouble(O.B)*(-k*tb/e)[...,None]*nn
  gb=np.longdouble(O.B)*k[...,None]*nn
  G=np.einsum('qi,nqa,q->nia',self.Ab,ga,self.wt)+np.einsum('qi,nqa,q->nia',self.Cb,gb,self.wt)
  gg=self.base_long.copy();np.add.at(gg,self.S.ids,G.reshape(self.S.n,8))
  f=self.Tl.T@(gg-self.KTl@y.astype(np.longdouble))
  g=np.asarray(gg,float);f=np.asarray(f,float)
  if not hess:return f,g
  _,H=self.S.grad(self.state(y),True)
  J=self.T.T@(H-self.K0)@self.T
  return f,g,J
 def envelope(self,y,u,f0,f1):
  # Both independent valid complete analytic envelopes; fixed min before any actual.
  df=O.sub(O.exact(f1),O.exact(f0));w=self.w;hab=abs(self.h)
  w2lo=lm(w*w);w2hi=lp(w*w);w3lo=lm(w2lo*w);w3hi=lp(w2hi*w)
  c=udiv(O.exact(-f0),w2lo,w2hi);d=udiv(O.scale(df,-1),w2lo,w2hi)
  a=O.sub(O.exact(y),c)
  bs=O.add((lm(u/w),lp(u/w)),udiv(df,lm(hab*w3lo),lp(hab*w3hi)))
  r=lp(np.sqrt(lp(lp(O.maxabs(a)**2)+lp(O.maxabs(bs)**2))))
  trend=np.maximum(O.maxabs(c),O.maxabs(O.add(c,d)));zA=lp(trend+r);exA=lp(lp(2*r)+O.maxabs(d))
  # Independent integral-kernel bounds, avoid small-frequency cancellation.
  pmax=np.minimum(lp(.5*lp(hab*hab)),lp(2/w2lo));qmax=np.minimum(lp(lp(hab*hab)/6),lp(2/w2lo))
  fc=lp(lp(pmax*abs(f0))+lp(qmax*O.maxabs(df)))
  harm=lp(np.sqrt(lp(lp(y*y)+lp(lp(abs(u)/w)**2))))
  zB=lp(harm+fc)
  dcos=np.minimum(2.,lp(.5*lp(lp(w*hab)**2)));dsin=np.minimum(hab,lp(1/w))
  exB=lp(2*lp(lp(dcos*abs(y))+lp(lp(dsin*abs(u))+fc)))
  z=np.minimum(zA,zB);ex=np.minimum(exA,exB)
  return z,ex
 def geometry(self,y,u,f0,f1):
  z,ex=self.envelope(y,u,f0,f1)
  da=float(lp(self.base_da+X1.upsum(lp(z*self.da))))
  db=float(lp(self.base_db+X1.upsum(lp(z*self.db))))
  if da>=1:return False,(da,db,math.inf,math.inf,0.)
  jac=float(lp(lp(da+lp(2*da/lm(1-da)))+lp(lp(O.D*db)/lm(1-da))))
  excursion=float(X1.upsum(lp(ex*self.dp)))
  gap=float(lm(lm(1-jac)*(min(O.L/32,O.W/2)/2)))
  return bool(da<=.014 and jac<1 and excursion<=.0125 and gap>=.000440 and gap>2*O.D),(da,db,jac,excursion,gap)
 def step(self,y,u,f0,g0):
  F=f0.copy();n=len(F)
  C,S,P,D,Q=self.C,self.Si,self.P,self.D,self.Q
  pred=C*y+S*u-P*f0
  cnt=0
  for i in range(9):
   y1=pred-Q*(F-f0);ft,g,J=self.true_force(y1,True)
   R=F-ft;pr=(self.MT@R)[self.f]
   scale=max(O.TOT,norm(g[self.f]),norm((self.MT@(self.w**2*y1+F))[self.f]));res=norm(pr);cnt=i
   if res<=1e-10*scale:break
   ck(i<8,'tight endpoint root convergence')
   dx=solve(np.eye(n)+J*Q[None,:],-R,assume_a='gen',check_finite=True)
   for j in range(8):
    fac=2.**(-j);ff=F+fac*dx;ok,_=self.geometry(y,u,f0,ff)
    if not ok:continue
    f2,g2=self.true_force(pred-Q*(ff-f0))
    if norm((self.MT@(ff-f2))[self.f])<=(1-1e-4*fac)*res:F=ff;break
   else:raise ValueError('endpoint root line search')
  else:raise ValueError('endpoint root cap')
  y1=pred-Q*(F-f0);u1=D*y+C*u-S*f0-P/self.h*(F-f0)
  ftrue,gtrue=self.true_force(y1)
  phys=norm((self.MT@(F-ftrue))[self.f]);ck(phys<=1e-10*scale,'represented endpoint root tolerance')
  ok,geom=self.geometry(y,u,f0,F);ck(ok,'analytic full path geometry')
  ck(np.isfinite(y1).all() and np.isfinite(u1).all(),'finite endpoint')
  return y1,u1,F,ftrue,gtrue,geom,cnt,phys
 def moments2(self,y,u,f0,f1):
  c=-f0/(self.w**2);d=-(f1-f0)/(self.w**2);a=y-c;s=u/self.w+(f1-f0)/(self.h*self.w**3)
  o=a*self.mc+s*self.ms;to=a*self.tc+s*self.ts
  mn=c+d/2+o;tau=c/2+d/3+to
  yy=np.outer(c,c)+.5*(np.outer(c,d)+np.outer(d,c))+np.outer(d,d)/3
  co=np.outer(c,o);dto=np.outer(d,to);cs=np.outer(a,s)*self.cs
  yy+=co+co.T+dto+dto.T+np.outer(a,a)*self.cc+np.outer(s,s)*self.ss+cs+cs.T
  # direct stable mean check, avoiding harmonic-trend cancellation.
  direct=self.mc*y+self.P/self.h*u-self.Q*f0-self.Qmean*(f1-f0)
  ck(mx(mn-direct)<=1e-12,'closed form moment mean')
  return mn,yy,tau
 def ledgers2(self,y,u,y1,u1,f0,f1,ftrue,g0,g1):
  x=self.state(y);xx=self.state(y1);v=self.T@u;vv=self.T@u1
  ck(np.array_equal(x[~self.f],self.S.base[~self.f]) and np.array_equal(xx[~self.f],self.S.base[~self.f]) and not np.any(v[~self.f]) and not np.any(vv[~self.f]),'fixed top exact')
  dm=self.S.deltaU(x,xx);dy=y1-y;dT=.5*(u1-u)@(u1+u);dUL=.5*((self.w**2)*(y+y1))@dy
  mn,yy,tm=self.moments2(y,u,f0,f1)
  defect=float(dm.sum()-dUL-f0@dy-(ftrue-f0)@(y1-mn));rootwork=float((ftrue-f1)@(y1-mn))
  clo=float(dT+dm.sum()-defect-rootwork)
  c0=g0-self.KT@y;d0=g1-self.KT@y1-c0
  cR=c0-self.MT@f0;dR=d0-self.MT@(f1-f0);rc=cR.copy();rd=dR.copy();rc[self.f]=0;rd[self.f]=0
  gbar=self.KT@mn+c0+.5*d0;rr=self.AL@mn+cR+.5*dR;sup=rr.copy();sup[self.f]=0
  gt=float(self.bJ@(c0+.5*d0)+self.gb@mn+(self.tJ@c0)@mn+(self.tJ@d0)@tm+np.sum(self.gA*yy))
  rt=float(self.bJ@(rc+.5*rd)+self.rb@mn+(self.tJ@rc)@mn+(self.tJ@rd)@tm+np.sum(self.rA*yy))
  gravt=float(self.bJ@self.S.grav+(self.tJ@self.S.grav)@mn)
  L0=float(X1.cross(x,self.M@v));L1=float(X1.cross(xx,self.M@vv));tor=(L1-L0)/self.h+gt-rt
  ar=self.MT@(u1-u)/self.h+gbar-sup;mom=mx(self.S.trans.T@ar);res=norm(ar[self.f])
  ck(mom<=1e-7*O.TOT and abs(tor)<=1e-7*O.TOT*O.L,'analytic momentum/torque')
  ck(res<=1e-8*max(O.TOT,norm(gbar[self.f]),norm((self.MT@(u1-u)/self.h)[self.f])),'analytic free force residual')
  return dm,np.array([dT,defect,rootwork,clo,mom,tor,res,gt-gravt]),sup,rt,mn,tm
 def time_quad2(self,y,u,f0,f1,o):
  ns=max(1,math.ceil(2*max(self.w)/(2*math.pi)*self.h));x,wt=leggauss(o)
  t=((np.arange(ns)[:,None]+(x+1)[None,:]/2)*self.h/ns).ravel();wts=np.tile(wt/(2*ns),ns)
  yy,_=flow(self.w,y,u,f0,f1,t[:,None],self.h)
  qq=self.S.base[None,:]+yy@self.T.T
  acc=[];tor=[]
  for i in range(0,len(qq),128):
   g=self.batch_raw(qq[i:i+128],32)
   acc.append(wts[i:i+128]@g);tor.append(float(wts[i:i+128]@X1.cross(qq[i:i+128],g)))
  return np.sum(acc,axis=0),float(sum(tor)),ns
 def independent_time2(self,y,u,y1,u1,f0,f1,g0,g1,sup,rt):
  self.S32=O.Strip(self.S.n,32) if not hasattr(self,'S32') else self.S32
  chk=np.stack([self.state(y),self.state(y1)])
  independent=self.batch_raw(chk,32)
  delta=mx(independent-np.stack([g0,g1]))
  ck(delta<=max(1e-10,1e-8*mx(independent)),'actual stable raw endpoint-force agreement')
  zz=[self.time_quad2(y,u,f0,f1,i) for i in (8,16,32)]
  ga,ta,ns=zz[-1]
  sx=max(O.TOT,norm(ga));st=max(O.TOT*O.L,abs(ta))
  err=max(norm(zz[0][0]-zz[1][0]),norm(zz[1][0]-ga))*self.h
  terr=max(abs(zz[0][1]-zz[1][1]),abs(zz[1][1]-ta))*self.h
  ck(err<=max(1e-14,1e-7*sx*self.h) and terr<=max(1e-14,1e-7*st*self.h),'true nonlinear independent time quadrature')
  L0=float(X1.cross(self.state(y),self.MT@u));L1=float(X1.cross(self.state(y1),self.MT@u1))
  imp=self.MT@(u1-u)/self.h+ga-sup;force=mx(self.S.trans.T@imp);tor=abs((L1-L0)/self.h+ta-rt)
  ck(force<=1e-7*O.TOT and tor<=1e-7*O.TOT*O.L,'actual true physical force/torque')
  return np.array([ns,err,terr,force,tor,norm(imp[self.f]),delta])
def preflight():
 # Prior source pure preflight, original real runs never called.
 old=X1.preflight()
 S=O.Strip(16);W=Wave(S,384);errs=[]
 for w in W.w:
  for h in (1/384,2*math.pi/w,(2*math.pi-1e-6)/w,(2*math.pi+1e-6)/w,1e-6/w):
   y=.00012;u=.00023;f0=.005;f1=-.007;df=f1-f0
   q,v=flow(np.array([w]),np.array([y]),np.array([u]),np.array([f0]),np.array([f1]),h,h)
   # Independent augmented linear matrix exponential; normalized v and force states.
   A=np.array([[0,w,0,0],[-w,0,-w,0],[0,0,0,1],[0,0,0,0.]])
   r=expm(A*h)@np.array([y,u/w,f0/w**2,df/(h*w*w)])
   er=max(abs(q[0]-r[0]),abs(v[0]/w-r[1]));ck(er<=1e-11,'all omega linear-ramp expm')
   yb,ub=flow(np.array([w]),q,v,np.array([f1]),np.array([f0]),-h,-h)
   ck(max(abs(yb[0]-y),abs(ub[0]/w-u/w))<=1e-11,'linear-ramp inverse')
   errs.append(er)
 # Exact nonconstant force at a full period: midpoint constant hold fails the position.
 q,v=flow(np.array([2*np.pi]),np.array([.4]),np.array([-.7]),np.array([-2.]),np.array([-5.]),1.,1.)
 ck(abs(q[0]-.4759908877317534)<1e-13 and abs(v[0]+.7)<1e-13,'forced full-period comparator')
 qc,vc=flow(np.array([2*np.pi]),np.array([.4]),np.array([-.7]),np.array([-3.5]),np.array([-3.5]),1.,1.)
 ck(abs(qc[0]-q[0])>.07,'wrong constant hold negative')
 # Strong coupled nonlinear synthetic as predeclared.
 w=np.array([2*math.pi*86.6969,2*math.pi*260.0907]);kap=5e6;y0=np.array([.01,.02]);u0=np.array([.01,-.02]);T=1/48
 def force(q):return kap*np.array([q[0]*q[1]**2,q[1]*q[0]**2])
 def jac(q):return kap*np.array([[q[1]**2,2*q[0]*q[1]],[2*q[0]*q[1],q[0]**2]])
 def integrate(y,u,h,n):
  y=y.copy();u=u.copy();trace=[np.r_[y,u/w]];G=force(y)
  for i in range(n):
   C,S,P,D,Q=prop(w,h,h);a=C*y+S*u-P*G;F=G.copy()
   for j in range(8):
    q=a-Q*(F-G);r=F-force(q)
    if norm(r)<1e-11:break
    F-=solve(np.eye(2)+jac(q)*Q[None,:],r)
   ck(norm(F-force(a-Q*(F-G)))<=1e-9,'strong synthetic endpoint root')
   yy,uu=flow(w,y,u,G,F,h,h)
   Gtrue=force(yy)
   y,u=yy,uu;G=Gtrue
   trace.append(np.r_[y,u/w])
  return y,u,np.array(trace)
 def fun(t,z):a=z[:2];return np.r_[z[2:],-w*w*a-force(a)]
 ref=solve_ivp(fun,[0,T],np.r_[y0,u0],method='DOP853',rtol=1e-12,atol=1e-14,max_step=1/(100*260.0907),dense_output=True)
 ck(ref.success,'independent coupled oscillator reference')
 d=[];path=[]
 for hz in (384,768,1536):
  n=hz//48;y,u,trace=integrate(y0,u0,1/hz,n);tv=np.arange(n+1)/hz;r=ref.sol(tv).T;r[:,2:]/=w
  err=mx(trace-r);d.append(err);path.append(trace[::hz//384])
  yy,uu,tr=integrate(y,u,-1/hz,n)
  ck(max(mx(yy-y0),mx((uu-u0)/w))<=1e-9,'strong synthetic time reversibility')
 ck(d[-1]<=2e-5,'strong synthetic fine reference')
 c=mx(path[0]-path[1]);f=mx(path[1]-path[2]);ck(f>0 and c/f>=2,'strong synthetic convergence pair')
 strong_errors=d.copy();strongratio=c/f
 # FD correct versus deliberately left/wrong-sign Jacobian at finite unequal Q.
 h=1/384;C,Si,P,D,Q=prop(w,h,h);F0=force(y0);p=C*y0+Si*u0-P*F0
 F=F0*1.23;z=p-Q*(F-F0);J=np.eye(2)+jac(z)*Q[None,:]
 fn=lambda f:f-force(p-Q*(f-F0))
 d=1e-4;Jfd=np.column_stack([(fn(F+np.eye(2)[i]*d)-fn(F-np.eye(2)[i]*d))/(2*d) for i in range(2)])
 ck(mx(J-Jfd)<=1e-7,'endpoint J right column FD')
 ck(mx(np.eye(2)+Q[:,None]*jac(z)-Jfd)>1e-5 and mx(np.eye(2)-jac(z)*Q[None,:]-Jfd)>1e-5,'wrong J negatives')
 # Explicit strong force raw gradient and stable evaluation vs independent raw.
 rng=np.random.default_rng(117);y=rng.normal(size=len(W.w))*1e-7;u=rng.normal(size=len(W.w))*1e-8;f0=rng.normal(size=len(W.w))*1e-9;f1=f0+1e-10*rng.normal(size=len(W.w))
 y*=.01 # safe manufactured small geometry, not actual initial shape
 f,g,Jf=W.true_force(y,True);g0=S.grad(W.state(y))
 ck(mx(g-g0)<=max(1e-10,1e-8*mx(g0)),'stable physically equivalent raw gradient')
 # Preserve same physical perturbation and independently validate analytic raw J direction.
 e=np.cos(np.arange(len(y))*.8)*1e-8
 jt=Jf@e;limit=max(1e-9,1e-5*mx(jt))
 def independent_action(order):
  g,w=leggauss(order);x=(g+1)/2;weight=(w*O.W*S.h/2).astype(np.longdouble)
  mm=O.herm(x,S.h);A=mm[:,1,:].astype(np.longdouble);C=mm[:,2,:].astype(np.longdouble)
  base=S.base.astype(np.longdouble).reshape(-1,2)[S.row]
  q=(W.Tl@y.astype(np.longdouble)).reshape(-1,2)[S.row]
  v=(W.Tl@e.astype(np.longdouble)).reshape(-1,2)[S.row]
  aa=A@base+A@q;bb=C@base+C@q;da=A@v;db=C@v
  ell=np.sqrt(np.sum(aa*aa,axis=-1));tau=aa/ell[...,None];nn=np.stack([-tau[...,1],tau[...,0]],axis=-1)
  k=np.sum(nn*bb,axis=-1);beta=np.sum(tau*bb,axis=-1)/ell
  de=np.sum(tau*da,axis=-1);dt=(da-tau*de[...,None])/ell[...,None];dn=np.stack([-dt[...,1],dt[...,0]],axis=-1)
  dk=np.sum(dn*bb+nn*db,axis=-1);dbe=np.sum(dt*bb+tau*db,axis=-1)/ell-beta*de/ell
  dga=np.longdouble(O.Y)*(de[...,None]*tau+(ell-1)[...,None]*dt)-np.longdouble(O.B)*((dk*beta+k*dbe)[...,None]*nn+(k*beta)[...,None]*dn)
  dgb=np.longdouble(O.B)*(dk[...,None]*nn+k[...,None]*dn)
  dg=np.einsum('qi,nqa,q->nia',A,dga,weight)+np.einsum('qi,nqa,q->nia',C,dgb,weight)
  out=np.zeros(S.nd,dtype=np.longdouble);np.add.at(out,S.ids,dg.reshape(S.n,8))
  return np.asarray(W.Tl.T@(out-W.KTl@e.astype(np.longdouble)),float),np.asarray(out,float)
 ja,physical=independent_action(16);j32,phys32=independent_action(32)
 chk_h=mx(jt-ja);chk_q=mx(ja-j32)
 ck(chk_h<=limit and chk_q<=limit and mx(physical-phys32)<=max(1e-12,1e-6*mx(phys32)),'independent analytic tangent action and quadrature')
 ck(mx(-jt-ja)>limit and mx(ja)>limit,'zero and wrong sign J negatives')
 hs=[2.**(-i) for i in range(8)];fds=[];errors=[]
 for fac in hs:
  plus,_=W.true_force(y+fac*e);minus,_=W.true_force(y-fac*e)
  fd=(plus-minus)/(2*fac);fds.append(fd);errors.append(mx(fd-ja))
 ratios=[errors[i]/errors[i+1] for i in range(4)]
 rich=[(4*fds[i+1]-fds[i])/3 for i in (0,1)]
 richerr=[mx(z-jt) for z in rich]
 # raw original failed test remains explicitly numerical fail; new independent derivative
 # check requires correct h² asymptotic signature and Richardson at fixed pairs.
 pre=HERE/'preflight'
 vals={'plan_sha256':PLAN,'source_sha256':sha(__file__),'strong_nonlinear_reference_errors':strong_errors,'strong_pair_ratio':strongratio,
       'strong_wrongJ_FD_error':mx(J-Jfd),'exact_linear_ramp_expm_max_error':max(errs),'h_multipliers':hs,'errors_vs_independent_analytic':errors,
       'first_four_ratios':ratios,'Richardson_fixed_pair_errors':richerr,'original_modal_limit':limit,'analytic_J_difference':chk_h,
       'analytic_16_32_difference':chk_q,'old_original_h1_error':mx(fds[0]-jt)}
 rawsave(pre,'FD-diagnostic-raw',dict(y=y,direction=e,source_J_action=jt,independent_16=ja,independent_32=j32,
                                    physical_direction16=physical,physical_direction32=phys32,central=np.stack(fds),Richardson=np.stack(rich)))
 jsave(pre/'stage-FD.json',vals)
 ck(mx(fds[0]-jt)>limit,'old large-step FD remains failed')
 ck(all(3.5<=x<=4.5 for x in ratios),'central FD truncation ratio')
 ck(all(x<=limit for x in richerr),'fixed Richardson vs analytic old accuracy threshold')
 # Moments including linear trend, independent dense-time quadrature.
 m,mm,tm=W.moments2(y,u,f0,f1)
 x,wt=leggauss(256);ts=(x+1)*W.h/2;wt/=2
 q,_=flow(W.w,y,u,f0,f1,ts[:,None],W.h)
 ck(mx(m-wt@q)<=1e-13 and mx(mm-q.T@(wt[:,None]*q))<=1e-16 and mx(tm-(wt*ts/W.h)@q)<=1e-13,'analytic ramp mean/torque products')
 ok,gb=W.geometry(y,u,f0,f1);ck(ok,'ramp analytic envelope synthetic');ck(not W.geometry(y*1e8,u,f0,f1)[0],'unsafe geometry negative')
 eb,ex=W.envelope(y,u,f0,f1)
 tt=np.linspace(0,W.h,257)[:,None];yy,vv=flow(W.w,y,u,f0,f1,tt,W.h)
 ck(np.all(np.max(abs(yy),axis=0)<=eb+1e-14) and np.all(np.ptp(yy,axis=0)<=ex+1e-14),'analytic envelope sample independent')
 # Exact fractions verify the direct interval alternative analytically on selected actual binary modes.
 for idx in [0,1,len(W.w)//2,len(W.w)-1]:
  xx0=Fraction(float(y[idx]));uu0=Fraction(float(u[idx]));ww0=Fraction(float(W.w[idx]));hh0=Fraction(float(W.h))
  f00=Fraction(float(f0[idx]));f10=Fraction(float(f1[idx]));df=f10-f00
  c0=-f00/ww0**2;d0=-df/ww0**2;a0=xx0-c0;b0=uu0/ww0+df/(hh0*ww0**3)
  # Bound the exact radius by both proof branches and ensure recorded envelope positive.
  r2=a0*a0+b0*b0;trend=max(abs(c0),abs(c0+d0))
  U=Fraction(float(eb[idx]))
  branchA=U>=trend and (U-trend)**2>=r2
  drive=min(hh0**2/2,2/ww0**2)*abs(f00)+min(hh0**2/6,2/ww0**2)*abs(df)
  branchB=U>=drive and (U-drive)**2>=xx0**2+(uu0/ww0)**2
  ck(branchA or branchB,'exact rational radius/VoC bound at actual modal frequencies')

 # Preflight raw structure and invalid missing/nonfinite/duplicate endpoints.
 k=2;n=len(W.w);d={'X':np.zeros((3,S.nd)),'V':np.zeros((3,S.nd)),'Y':np.zeros((3,n)),'U':np.zeros((3,n)),'Ftrue':np.zeros((3,n)),'F1approx':np.zeros((2,n)),
 'Gendpoint':np.zeros((3,S.nd)),'support_avg':np.zeros((2,S.nd)),'E':np.zeros((3,4)),'deltaU':np.zeros((2,3)),'ledger':np.zeros((2,8)),
 'geometry':np.zeros((2,5)),'newton':np.zeros(2,dtype=int),'root_residual':np.zeros(2),'meanY':np.zeros((2,n)),'tauY':np.zeros((2,n)),
 'checkpoint_steps':np.array([0,1]),'checkpoint_true_force':np.zeros((2,7)),'Phi':W.T,'omega':W.w,'M':W.M,'K0':W.K0,'base':S.base,'free':S.free,
 'mode_da':W.da,'mode_db':W.db,'mode_dp':W.dp}
 verify(d,16,k)
 for bad in ({k:v for k,v in d.items() if k!='Gendpoint'},{**d,'Gendpoint':np.full((3,S.nd),np.nan)},{**d,'checkpoint_steps':np.array([1,1])}):
  try:verify(bad,16,k)
  except ValueError:pass
  else:raise ValueError('malformed schema accepted')
 return dict(prior_pure=old,augmented_exp_max=max(errs),strong_nonlinear_reference_errors=strong_errors,strong_pair_ratio=strongratio,
  strong_J_FD_error=mx(J-Jfd),FD_oracle=vals,stable_gradient_abs=mx(g-g0),analytic_moment_error=mx(m-wt@q),analytic_yyt_error=mx(mm-q.T@(wt[:,None]*q)),analytic_tauy_error=mx(tm-(wt*ts/W.h)@q),geometry_preflight=list(gb))
def verify(d,n,steps):
 nd=4*(n+1)
 keys={'X':(steps+1,nd),'V':(steps+1,nd),'Y':None,'U':None,'Ftrue':None,'F1approx':None,'Gendpoint':(steps+1,nd),
 'support_avg':(steps,nd),'E':(steps+1,4),'deltaU':(steps,3),'ledger':(steps,8),'geometry':(steps,5),'newton':(steps,),
 'root_residual':(steps,),'meanY':None,'tauY':None,'checkpoint_steps':None,'checkpoint_true_force':None,'Phi':None,'omega':None,'M':None,'K0':None,
 'base':None,'free':None,'mode_da':None,'mode_db':None,'mode_dp':None}
 ck(set(d)>=set(keys),'schema keys')
 for k,s in keys.items():
  x=d[k];ck(type(x) is np.ndarray and x.dtype.kind in 'fibu' and np.isfinite(x).all(),'typed finite '+k)
  if s:ck(x.shape==s,'shape '+k)
 nm=len(d['omega']);ck(d['Y'].shape==d['U'].shape==d['Ftrue'].shape==(steps+1,nm),'endpoint modal shapes')
 ck(d['F1approx'].shape==d['meanY'].shape==d['tauY'].shape==(steps,nm),'modal step shapes')
 ck(d['checkpoint_true_force'].shape==(len(d['checkpoint_steps']),7) and np.array_equal(d['checkpoint_steps'],np.unique(d['checkpoint_steps'])),'checkpoints unique')
def arm(out,hz,A):
 S=O.Strip(16);W=Wave(S,hz);n=16;N=hz//2;nd=S.nd;nm=len(W.w)
 X=np.empty((N+1,nd));V=X.copy();Y=np.empty((N+1,nm));U=Y.copy();FT=Y.copy();GE=X.copy()
 F=np.empty((N,nm));MY=F.copy();TY=F.copy();SUP=np.empty((N,nd));E=np.empty((N+1,4));DU=np.empty((N,3));LED=np.empty((N,8));GB=np.empty((N,5));IT=np.empty(N,dtype=int);RR=np.empty(N)
 cst=[];csv=[];j=0;x=O.init(S,A);y=W.coeff(x-S.base);u=np.zeros(nm);f0,g0=W.true_force(y)
 X[0]=W.state(y);V[0]=W.T@u;Y[0]=y;U[0]=u;FT[0]=f0;GE[0]=g0
 ck(mx(X[0]-x)<=1e-12,'physical mode initial reconstruction')
 E[0,:3]=S.deltaU(S.base,X[0]);E[0,3]=.5*u@u;exc=float(E[0].sum());ck(exc>0 if A else abs(exc)<1e-15,'actual initial energy')
 checkpoints=sorted(set([0,N//2,N-1]+list(range(0,N,96))))
 def pack(j):
  return dict(X=X[:j+1],V=V[:j+1],Y=Y[:j+1],U=U[:j+1],Ftrue=FT[:j+1],F1approx=F[:j],Gendpoint=GE[:j+1],
   support_avg=SUP[:j],E=E[:j+1],deltaU=DU[:j],ledger=LED[:j],geometry=GB[:j],newton=IT[:j],root_residual=RR[:j],meanY=MY[:j],tauY=TY[:j],
   checkpoint_steps=np.array(cst,dtype=int),checkpoint_true_force=np.asarray(csv).reshape(-1,7),Phi=W.T,omega=W.w,M=W.M,K0=W.K0,base=S.base,free=S.free,
   mode_da=W.da,mode_db=W.db,mode_dp=W.dp,amp=np.array([A]),hz=np.array([hz]))
 name=f'hz{hz}_A{round(A*1e6)}um'
 try:
  for k in range(N):
   if k%8==0:budget()
   y1,u1,f1,ft,g1,gb,it,res=W.step(y,u,f0,g0)
   dm,led,sup,rt,mn,tm=W.ledgers2(y,u,y1,u1,f0,f1,ft,g0,g1)
   ck(abs(led[3])<=max(1e-15,1e-8*exc),'actual true work closure')
   xx=W.state(y1);vv=W.T@u1;E[k+1]=np.r_[S.deltaU(S.base,xx),.5*u1@u1]
   X[k+1]=xx;V[k+1]=vv;Y[k+1]=y1;U[k+1]=u1;FT[k+1]=ft;GE[k+1]=g1;F[k]=f1;MY[k]=mn;TY[k]=tm;SUP[k]=sup;DU[k]=dm;LED[k]=led;GB[k]=gb;IT[k]=it;RR[k]=res;j=k+1
   if k in checkpoints:
    W.S32=O.Strip(16,32) if not hasattr(W,'S32') else W.S32
    dm32=W.S32.deltaU(W.state(y),xx);ck(mx(dm32-dm)<=max(1e-14,1e-7*exc),'same material quadrature work')
    vq=W.independent_time2(y,u,y1,u1,f0,f1,g0,g1,sup,rt);cst.append(k);csv.append(vq)
   y,u,f0,g0=y1,u1,ft,g1
  raw=pack(N);rawsave(out,name,raw);verify(raw,n,N);ck(cst==checkpoints,'all exact checkpoints')
  chord=O.full_geometry(n,X,hz)
  drift=mx(E.sum(axis=1)-exc);defect=float(np.sum(abs(LED[:,1])));err=float(np.sum(abs(LED[:,2])))
  if A:ck(drift<=1e-3*exc and defect<=.02*exc and err<=1e-4*exc,'same old accumulated energy/work')
  else:ck(O.absbound(O.controls(X-S.base,n)[2])<.01*60e-6 and drift<=1e-14,'zero release physical drift')
  P=S.probe_matrix(np.linspace(0,O.L,65));p=np.einsum('pi,tia->tpa',P,(X-S.base).reshape(N+1,-1,2));vv=np.einsum('pi,tia->tpa',P,V.reshape(N+1,-1,2))
  ans=dict(steps=N,hz=hz,A=A,excitation_J=exc,relative_energy_drift=drift/exc if A else 0.,energy_abs_drift_J=drift,
   abs_defect_J=defect,abs_root_work_J=err,max_physical_root_error_N=mx(RR),max_newton=int(max(IT)),analytic_geometry_max=[float(max(GB[:,i])) for i in range(4)]+[float(min(GB[:,4]))],frame_chord=chord,
   physical_checkpoints_max=np.max(csv,axis=0).tolist(),analytic_force_torque_residuals=np.max(abs(LED[:,4:7]),axis=0).tolist(),true_endpoint_count=N+1,checkpoints=cst,
   algorithmic_internal_torque_defect_max=mx(LED[:,7]))
  jsave(out/(name+'.json'),ans);return ans,p,vv
 except Exception as e:
  if not (out/(name+'.npz')).exists():rawsave(out,name+'-partial',pack(j))
  jsave(out/(name+'-failure.json'),dict(status='HOLD',reason=str(e),accepted_steps_before_checkpoint=j,planned=N,source_sha256=sha(__file__),plan_sha256=PLAN));raise
def run(out):
 stage='start';allr={};data={}
 try:
  for hz,A in [(384,0.),(384,60e-6),(768,60e-6),(1536,60e-6)]:
   budget();stage=f'hz{hz}_A{round(A*1e6)}um';res,p,v=arm(out,hz,A);allr[stage]=res;data[hz,A]=(p,v);print(stage,'PASS individual',flush=True)
   if hz==1536:jsave(out/'linear-check.json',O.linear_check(O.Strip(16),p,v,hz))
  A=60e-6;stage='same temporal comparison';d384=data[384,A];d768=data[768,A];d1536=data[1536,A]
  a=O.compare(d384,(d768[0][::2],d768[1][::2]),A,False)
  b=O.compare((d768[0][::2],d768[1][::2]),(d1536[0][::4],d1536[1][::4]),A,False)
  extra=O.compare(d768,(d1536[0][::2],d1536[1][::2]),A,False)
  jsave(out/'temporal.json',dict(coarse_mid=a.tolist(),mid_fine=b.tolist(),all_768_shared=extra.tolist(),ratio=[float(x/y) if y else 'zero' for x,y in zip(a,b)],limit=[.005,.05,.01,.05]))
  ck(np.all(b<=[.005,.05,.01,.05]) and np.all(extra<=[.005,.05,.01,.05]),'same temporal absolute gate')
  for x,y in zip(a,b):
   if max(x,y)<=1e-7:continue
   ck(y>0 and 2.5<=x/y<=5.5,'same time order ratio gate')
  jsave(out/'evidence.json',dict(status='PASS_SCOPED_X2_60UM_ONLY',results=allr,wall_s=time.monotonic()-START,cpu_s=time.process_time()-CPU,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
   source_sha256=sha(__file__),plan_sha256=PLAN,old_V2_and_X1_HOLD=True,full_width='NOT_TESTED',heavy_curtain='NOT_PROVEN'))
 except Exception as e:
  jsave(out/'failure.json',dict(status='HOLD',stage=stage,error=str(e),completed_arms=list(allr),source_sha256=sha(__file__),plan_sha256=PLAN,wall_s=time.monotonic()-START,cpu_s=time.process_time()-CPU,oldHOLD=True));raise
if __name__=='__main__':
 START=time.monotonic();CPU=time.process_time();a=argparse.ArgumentParser();a.add_argument('mode',choices=['preflight','actual']);arg=a.parse_args()
 ck(os.environ.get('OPENBLAS_NUM_THREADS')=='1','CPU1');X1=source();O=X1.O
 if arg.mode=='preflight':
  out=HERE/'preflight';out.mkdir(exist_ok=False);d=preflight();jsave(out/'evidence.json',dict(status='SYNTHETIC_PASS',source_sha256=sha(__file__),plan_sha256=PLAN,result=d));print('SYNTHETIC_PASS')
 else:
  d=json.loads((HERE/'preflight/evidence.json').read_text());ck(d['source_sha256']==sha(__file__) and d['plan_sha256']==PLAN and d['status']=='SYNTHETIC_PASS','frozen preflight')
  out=HERE/'actual';out.mkdir(exist_ok=False);run(out)
