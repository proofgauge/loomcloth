"""Single small-load raw-continuum symmetric shell reference. No production solver."""
from pathlib import Path
from fractions import Fraction as Q
import hashlib,json,math,time,resource,os,argparse,sys
import numpy as np
from scipy.integrate import solve_bvp,solve_ivp
from scipy.optimize import brentq
from scipy.linalg import eigvalsh
from numpy.polynomial.legendre import leggauss,Legendre
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;COR=ROOT/'loomcloth-tear-curtain-local/corrected'
PLAN='2ec0a8ad4ed374572648e5442f1fb522ed3d2e2504e8b355a2adb29e0c0d6c79'
PIN={HERE/'PLAN.md':PLAN,COR/'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',COR/'material-f4-surrogate/f4_gradient.py':'1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f',COR/'f4-regge-projection/regge.py':'d41dea5e67a395260fbbe14cf7dd881ac6e77983592696206eb75d4c8f7c133f',COR/'f4-hhj-curvature/hhj.py':'70a3779e57b42473ec2135c7214d2c5d63b976090d8e5d0c7d89b220fb378662',COR/'f4-elastica-strip/elastica.py':'7d9ffe7584ea47039fd2f566e97ed2339a52d3ffa8ae9516c3d4464256dae086',COR/'f4-elastica-strip/actual/curves.npz':'8bff6772093c90d790a54cb664461aa66e7357191e946633926af2efaa3f73f9',COR/'f4-c1-strip-equilibrium/strip.py':'cd5b1b227b4200a761d8a5133fe778392953165586dd75f7c00150c3a4ebab72',COR/'f4-c1-strip-equilibrium/actual/arrays.npz':'2eab5523af9d0d7559c3f0889ca867e4cf65e2843769d158f2cedea01d28797b',COR/'f4-g1-split-radial/actual/arrays.npz':'670dcdc4b48369f517165fe6024770fea5cd73fd73196b917c2415e7ef335c52',COR/'face-invariant-certificate/face_exact.py':'0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57',ROOT/'loomcloth-width-virtual-work-private-20261225/PLAN.md':'11f74f7d6e33a7c357ac47b9cd27f3ff0da71749346a870ee431eddd9543b7b6',ROOT/'loomcloth-width-virtual-work-private-20261225/actual/evidence.json':'b8b49b2cdaeb867540fb25dfa9e801129b4c09847f6d796cbfb4eeb4870667bd',ROOT/'loomcloth-free-boundary-independent-root-20261225/actual/raw.npz':'d5ecdb16d2e0d233af9c4c5ca9491e574122ba5b030a264fb69fab0ffa550196',ROOT/'loomcloth-free-boundary-independent-root-20261225/actual/evidence.json':'9b11a0e63449629c3bfc7d2706602ddc2f5652b0cdf4282c4f0911348c28bea7'}
L=.06;W=.005;SIG=.1618;YS=98.07/.014;YT=98.07/.049;GS=33.;BS=7.6e-6;BT=3.9e-6;MIX=.5*math.sqrt(BS*BT)
LOAD=.025;G=9.81;QLOAD=LOAD*SIG*G;WT=QLOAD*W*L;BETA=QLOAD*L**3/BS;GAM=BS/(YS*L**2);E0=BS*W/L
EL0=.999;EL1=1.001
LOW=max(Q(.92),Q(23,25));HIGH=min(Q(1.08),Q(27,25));TLO=max(Q(.98),Q(49,50));THI=min(Q(1.02),Q(51,50));THICK=Q(439,2_000_000);CLEAR=max(Q(.000440),Q(44,100000));STEP=min(Q(.0125),Q(1,80))
SPACES=((8,2),(16,2),(8,4));QUADS=(8,16,32)
def ck(x,msg):
 if not bool(x):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ba(x):return hashlib.sha256(x.tobytes()).hexdigest()
def norm(x):return float(np.linalg.norm(np.asarray(x).ravel()))
def mx(x):return float(np.max(np.abs(x))) if np.size(x) else 0.
def near(x,y,atol,rtol):return mx(x-y)<=max(atol,rtol*mx(y))
def arr(x,s,label):
 ck(type(x) is np.ndarray and x.shape==s and x.dtype==np.float64 and np.isfinite(x).all(),label+' shape/finite/type')
 return x
def save_json(out,name,z):
 target=out/name;ck(not target.exists(),'overwrite '+name)
 tmp=out/(name+'.tmp'); ss=json.dumps(z,allow_nan=False,sort_keys=True,indent=2)
 with tmp.open('x') as f:f.write(ss+'\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,target)
def save_raw(out,name,data,source):
 target=out/(name+'.npz');ck(not target.exists(),'overwrite raw')
 with (out/(name+'.tmp')).open('xb') as f:np.savez(f,**data);f.flush();os.fsync(f.fileno())
 os.replace(out/(name+'.tmp'),target)
 manifest={k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':ba(v)} for k,v in data.items()}
 save_json(out,name+'-receipt.json',{'state':'RAW_PRESERVED_BEFORE_SUMMARY','plan_sha256':PLAN,'source_sha256':source,'raw_sha256':sha(target),'arrays':manifest})
def strict_tree(z):
 if type(z) is dict:
  ck(all(type(k) is str for k in z),'tree keys')
  for v in z.values():strict_tree(v)
 elif type(z) is list:
  for v in z:strict_tree(v)
 elif type(z) in (int,float):ck(math.isfinite(z),'tree finite')
 else:ck(type(z) is bool or type(z) is str,'tree type')
def budget(t):ck(time.monotonic()-t<56,'internal 56s cap')
def F(ell,u,th,mu):return ell-1+GAM*(mu*mu/ell**3-BETA*(1-u)*np.sin(th))
def el_newton(u,th,mu):
 u,th,mu=np.broadcast_arrays(u,th,mu)
 ck(np.isfinite(u).all() and np.isfinite(th).all() and np.isfinite(mu).all() and np.all((u>=0)&(u<=1)) and mx(th)<=.5 and mx(mu)<=2*BETA,'local branch box')
 lo=np.full_like(th,EL0);hi=np.full_like(th,EL1);ck(np.all(F(lo,u,th,mu)<0) and np.all(F(hi,u,th,mu)>0),'ell bracket')
 e=np.ones_like(th)
 for _ in range(12):
  f=F(e,u,th,mu)
  if mx(f)<=5e-14:return e
  done=np.abs(f)<=5e-14
  lo=np.where((f<0)&~done,e,lo);hi=np.where((f>=0)&~done,e,hi)
  z=e-f/(1-3*GAM*mu*mu/e**4)
  e=np.where(done,e,np.where((z>lo)&(z<hi),z,(lo+hi)*.5))
 raise ValueError('ell local Newton cap')
def el_brent(u,th,mu):
 ck(0<=u<=1 and abs(th)<=.5 and abs(mu)<=2*BETA,'shoot branch box')
 def f(e):return e-1+GAM*(mu*mu/e**3-BETA*(1-u)*math.sin(th))
 ck(f(EL0)<0<f(EL1),'shoot bracket')
 a=brentq(f,EL0,EL1,xtol=5e-15,rtol=1e-15,maxiter=12);ck(abs(f(a))<=5e-14,'shoot scalar root')
 return a
def rhs(u,z):
 th,mu=z[:2];e=el_newton(u,th,mu)
 return np.stack((mu/e**2,-BETA*(1-u)*e*np.cos(th)))
def bc(a,b):return np.array([a[0],b[1]])
def shoot(t):
 count=0
 def run(theta,full=False):
  nonlocal count;count+=1;ck(count<=50,'shoot cost cap');budget(t)
  def fun(u,y):
   th,mu=y[:2];e=el_brent(u,th,mu)
   return [mu/e**2,-BETA*(1-u)*e*math.cos(th),e*math.cos(th),e*math.sin(th)]
  sol=solve_ivp(fun,(1.,0.),[theta,0.,0.,0.],method='DOP853',rtol=1e-11,atol=1e-13,max_step=1/64,dense_output=True)
  ck(sol.success and np.isfinite(sol.y).all(),'shoot IVP')
  return sol if full else float(sol.y[0,-1])
 theta=brentq(run,0.,.25,xtol=1e-13,rtol=1e-13,maxiter=48)
 sol=run(theta,True);ck(abs(sol.y[0,-1])<=1e-10,'shoot root endpoint')
 return sol,count
def branch_preflight():
 # conservative solver box, independent of actual output: sin<=1, cos<=1.
 c=1-3*GAM*(2*BETA)**2/EL0**4
 upper_lo=EL0-1+GAM*((2*BETA)**2/EL0**3+BETA)
 lower_hi=EL1-1-GAM*BETA
 ck(c>0 and upper_lo<0<lower_hi and BETA*EL1/(6*EL0**2)<.189,'analytic positive stable branch')
 e=el_newton(np.array([0.,.5,1.]),np.array([0.,.1,.18]),np.array([BETA/2,BETA/8,0.]))
 a=np.array([el_brent(u,h,m) for u,h,m in zip([0.,.5,1.],[0.,.1,.18],[BETA/2,BETA/8,0.])])
 ck(near(e,a,5e-13,0.),'independent local root')
 for v in (np.nan,4.,-.6):
  try:el_newton(0.,float(v),0.)
  except ValueError:pass
  else:raise ValueError('invalid branch accepted')
 return {'beta':BETA,'gamma':GAM,'F_ell_lower':c,'upper_F_at_lower':upper_lo,'lower_F_at_upper':lower_hi}
def ff(x):return Q(float(x))
def fv(a):return [ff(v) for v in a]
def fstr(x):return str(x)
def poly(c,t):return ((c[3]*t+c[2])*t+c[1])*t+c[0]
def bern_coeff(c):
 return [c[0],c[0]+c[1]/3,c[0]+2*c[1]/3+c[2]/3,sum(c)]
def qhull(c,h):
 # c in normalized t, return all predeclared derivative bounds in u.
 b=bern_coeff(c);d=[3*(b[i+1]-b[i])/h for i in range(3)];d2=[2*(d[i+1]-d[i])/h for i in range(2)]
 return (min(b),max(b),max(map(abs,d)),max(map(abs,d2)))
class Curve:
 def __init__(self,sol):
  self.x=np.array(sol.x);self.xq=fv(self.x);self.y=np.array(sol.y);self.yp=np.array(sol.yp)
  ck(self.y.shape==self.yp.shape==(2,len(self.x)),'bvp y shape')
  # Authoritative boundary values as predeclared, residual checked against original. Shared slopes.
  self.bc_error=np.array([self.y[0,0],self.y[1,-1]])
  ck(mx(self.bc_error)<=1e-12,'BC representation tolerance')
  self.orig_y=self.y.copy();self.y[0,0]=0.;self.y[1,-1]=0.
  self.cq=[[],[]];self.bound=[]
  for k in range(2):
   bb=[]
   for i in range(len(self.x)-1):
    h=self.xq[i+1]-self.xq[i];a,b=ff(self.y[k,i]),ff(self.y[k,i+1]);da,db=ff(self.yp[k,i])*h,ff(self.yp[k,i+1])*h
    c=[a,da,3*(b-a)-2*da-db,2*(a-b)+da+db];self.cq[k].append(c)
    ck(poly(c,Q(1))==b and c[1]/h==ff(self.yp[k,i]) and (c[1]+2*c[2]+3*c[3])/h==ff(self.yp[k,i+1]),'exact shared Hermite')
    bb.append(qhull(c,h))
   self.bound.append((min(v[0] for v in bb),max(v[1] for v in bb),max(v[2] for v in bb),max(v[3] for v in bb)))
  self.c=np.array(self.cq,dtype=float)
  # Independent represented SciPy polynomial comparison with exact normalized interval Bernstein error.
  dif=Q(0)
  for k in range(2):
   for i in range(len(self.x)-1):
    h=self.xq[i+1]-self.xq[i];p=[ff(sol.sol.c[3-j,i,k])*h**j for j in range(4)]
    d=[v-w for v,w in zip(self.cq[k][i],p)];dif=max(dif,*map(abs,bern_coeff(d)))
  ck(dif<=Q(1,10**12),'BVP/authoritative Hermite difference')
  self.representation_error=float(dif)
 def idx(self,u):
  return np.clip(np.searchsorted(self.x,u,side='right')-1,0,len(self.x)-2)
 def state(self,u):
  u=np.asarray(u,dtype=float);i=self.idx(u);h=np.diff(self.x)[i];t=(u-self.x[i])/h
  c=self.c[:,i];v=((c[...,3]*t+c[...,2])*t+c[...,1])*t+c[...,0];d=(c[...,1]+2*c[...,2]*t+3*c[...,3]*t*t)/h;dd=(2*c[...,2]+6*c[...,3]*t)/(h*h)
  e=el_newton(u,v[0],v[1]);Th,Mu=v;th1,mu1=d;th2,mu2=dd
  fu=GAM*(2*Mu*mu1/e**3+BETA*np.sin(Th)-BETA*(1-u)*np.cos(Th)*th1)
  ell1=-fu/(1-3*GAM*Mu*Mu/e**4)
  return v,d,dd,e,ell1
 def exact(self,u):
  import bisect
  i=max(0,min(len(self.xq)-2,bisect.bisect_right(self.xq,u)-1));t=(u-self.xq[i])/(self.xq[i+1]-self.xq[i])
  return tuple(poly(c[i],t) for c in self.cq)
def gauss01(n):
 a,b=leggauss(n);return (a+1)/2,b/2
def quadrature(curve,n,breaks):
 b=np.unique(np.r_[curve.x,np.asarray(breaks),0.,1.]);x,w=gauss01(n)
 return (b[:-1,None]+np.diff(b)[:,None]*x).ravel(),(np.diff(b)[:,None]*w).ravel()
def fields(curve,u):
 v,d,dd,e,ep=curve.state(u);th,mu=v;th1,mu1=d;th2,mu2=dd
 tau=np.stack((np.cos(th),np.zeros_like(th),np.sin(th)),axis=-1);nor=np.stack((-np.sin(th),np.zeros_like(th),np.cos(th)),axis=-1)
 es=np.broadcast_to([0.,1.,0.],tau.shape)
 fs=tau*e[:,None];ft=es;hss=(ep[:,None]*tau+e[:,None]*th1[:,None]*nor)/L
 k=e*th1/L;m=BS*e*e*th1/L;bmd=BS*(2*e*ep*th1+e*e*th2)/L**2
 cal=YS*(e-1)+BS*e*(th1/L)**2-QLOAD*L*(1-u)*np.sin(th);rth=-bmd-QLOAD*L*(1-u)*e*np.cos(th)
 return dict(v=v,d=d,dd=dd,ell=e,ell_u=ep,tau=tau,n=nor,fs=fs,ft=ft,hss=hss,K=k,m=m,m_s=bmd,Ce=cal,Rth=rth)
def geomints(curve,order,points):
 # All node/end quadratures independently partitioned by exact known representation knots.
 seq=np.unique(np.r_[curve.x,points]);xx,ww=gauss01(order);hh=np.diff(seq)
 u=(seq[:-1,None]+hh[:,None]*xx).ravel();wt=(hh[:,None]*ww).ravel()
 z=fields(curve,u);dx=z['fs'][:,0];dz=z['fs'][:,2];el=z['ell'];k=z['K']
 dat=np.stack((dx,dz,el,.5*YS*(el-1)**2,.5*BS*k*k,QLOAD*L*(1-u)*dz,QLOAD*L*(1-u)*dx),axis=1)
 vals=np.sum((wt[:,None]*dat).reshape(len(seq)-1,order,7),axis=1)*L
 cs=np.vstack((np.zeros(7),np.cumsum(vals,axis=0)))
 return cs[np.searchsorted(seq,points)]
def trig(x):
 a=abs(x);ck(a<=Q(1,2),'Taylor domain')
 ss=sum(((-1)**k*x**(2*k+1)/math.factorial(2*k+1) for k in range(6)),Q(0))
 cc=sum(((-1)**k*x**(2*k)/math.factorial(2*k) for k in range(6)),Q(0))
 se=a**13/math.factorial(13);ce=a**12/math.factorial(12)
 return (ss-se,ss+se),(cc-ce,cc+ce)
def mulint(a,b):
 c=[u*v for u in a for v in b];return min(c),max(c)
def qdown(a,bits=80):return (a.numerator*(1<<bits))//a.denominator
def qup(a,bits=80):return -qdown(-a,bits)
def certified(curve,nodeu,r,fx,t):
 l0,l1=ff(EL0),ff(EL1);ga,be=ff(GAM),ff(BETA)
 th,mu=curve.bound
 tm=max(abs(th[0]),abs(th[1]));mm=max(abs(mu[0]),abs(mu[1]))
 # accepted branch, allow mathematical zero endpoints only via predeclared exact BC.
 ck(th[0]>=0 and mu[0]>=0 and th[1]<Q(189,1000) and mu[1] <= be*l1/2,'exact accepted convex monotone branch')
 cf=1-3*ga*mm*mm/l0**4;ck(cf>0,'proof F_ell positive')
 # Monotone branch throughout each polynomial interval; sin bound <=1.
 e_dev=ga*(mm**2/l0**3+be);elo=1-ga*mm**2/l0**3;ehi=1+ga*be
 ck(l0<elo<=ehi<l1 and e_dev<Q(14,1000),'source small-strain proxy range')
 fu=ga*(2*mm*mu[2]/l0**3+be*(1+th[2]))
 fuu=ga*(2*(mu[2]**2+mm*mu[3])/l0**3+be*(2*th[2]+th[2]**2+th[3]))
 fule=6*ga*mm*mu[2]/l0**4;felee=12*ga*mm**2/l0**5
 ep=fu/cf;epp=(fuu+2*fule*ep+felee*ep*ep)/cf
 d2=epp+2*ep*th[2]+l1*(th[3]+th[2]**2)
 m=min(Q(1),elo*(1-tm*tm/2));D=ehi*tm
 ck(m>D,'tangent cone')
 c=(m*m-D*D)/(m*m+D*D);Ut=(ep+ehi*th[2])/(ff(L)*m);tube=m*c-THICK*Ut
 ck(tube>0,'tube focal margin')
 ck(m>=LOW and max(Q(1),ehi)<=HIGH and m>=TLO and max(Q(1),ehi)<=THI,'continuous curve/area whole chord')
 # Exact midpoint rational output intervals. Quantize outward to fixed dyadic to prevent huge accumulated rational denominators.
 points=sorted(set([Q(i,1024) for i in range(1025)]+curve.xq+nodeu))
 lo=[0,0];hi=[0,0];nd={Q(0):[0,0,0,0]};want=set(nodeu)
 for i,(a,b) in enumerate(zip(points[:-1],points[1:])):
  if i%64==0:budget(t)
  u=(a+b)/2;th0,mu0=curve.exact(u);si,co=trig(th0)
  ee=ff(float(el_newton(float(u),float(th0),float(mu0))));de=Q(1,2**40);el,eu=ee-de,ee+de
  ck(l0<=el<eu<=l1,'certified midpoint bracket domain')
  f=lambda e,s:e-1+ga*(mu0*mu0/e**3-be*(1-u)*s)
  ck(f(el,si[0])<0<f(eu,si[1]),'outward local root sign')
  du=b-a;err=ff(L)*d2*du**3/24
  for j,tr in enumerate((co,si)):
   low,high=mulint((el,eu),tr);dv=ff(L)*du
   lo[j]+=qdown(dv*low-err);hi[j]+=qup(dv*high+err)
  if b in want:nd[b]=[lo[0],hi[0],lo[1],hi[1]]
 ck(set(nd)==want,'all material nodes certified')
 # Exact represented midpoint error (L1 bounds, stronger than Euclidean needed).
 bounds=[];proxy=Q(0)
 for u,v in zip(nodeu,r):
  bo=[Q(x,1<<80) for x in nd[u]]
  ck(bo[0]<=ff(v[0])<=bo[1] and bo[2]<=ff(v[1])<=bo[3],'numeric node inside certified enclosure')
  proxy=max(proxy,max(ff(v[0])-bo[0],bo[1]-ff(v[0]))+max(ff(v[1])-bo[2],bo[3]-ff(v[1])))
  bounds.append([str(x) for x in bo])
 ck(proxy<=Q(1,10000),'node proxy error')
 return dict(m=m,c=c,D=D,Ut=Ut,tube=tube,elo=elo,ehi=ehi,proxy=proxy,bounds=np.array(bounds,dtype='U120'),d2=d2,theta_bound=tm,mu_bound=mm,count=len(points)-1,ell_min=elo,ell_max=ehi,fc=cf)
def import_guards():
 for k in ['f4-c1-strip-equilibrium','material-f4-surrogate','f4-elastica-strip','f4-ruled-patch','f4-regge-projection','f4-hhj-curvature','face-invariant-certificate']:sys.path.insert(0,str(COR/k))
 sys.path.insert(0,str(ROOT/'research-common-preflight-private-20261225'))
 import face_exact as FX
 import strip as ST
 return FX,ST
def geometry_check(curve,src,pts,cert,FX,ST,t):
 r=src['r'];f=src['f3'];ck(r.shape==(165,2) and f.shape==(64,3),'old material topology')
 p0=np.column_stack((r,np.zeros(len(r))));p1=p0.copy();p1[:,0]=np.repeat(pts[:,0],5);p1[:,2]=np.repeat(pts[:,1],5)
 ck(np.array_equal(p1[:5],p0[:5]),'exact clamp geometry')
 ds=[ff(x) for x in r[0::10,0]]
 lens=[];lo=Q(0);hi=Q(0);minx=Q(1)
 for i in range(16):
  d0=(Q(1),Q(0));d1=tuple((ff(p1[10*(i+1),j])-ff(p1[10*i,j]))/(ds[i+1]-ds[i]) for j in (0,2))
  a,b=ST.convex_minmax([d0,d1]);ck(a>=LOW**2 and b<=HIGH**2,'old represented P1 full edge & area')
  lens.append((a,b));lo+=(ds[i+1]-ds[i])*FX.sqrt_enclosure(a,bits=160)[0];hi+=(ds[i+1]-ds[i])*FX.sqrt_enclosure(b,bits=160)[1];minx=min(minx,d1[0])
 ck(lo>=TLO*(ds[-1]-ds[0]) and hi<=THI*(ds[-1]-ds[0]),'old P1 full total')
 step=max(sum((ff(a)-ff(b))**2 for a,b in zip(x,y)) for x,y in zip(p1,p0));ck(step<=STEP**2,'old step')
 ms,ref=ST.ref_pair_gap(dict(r=r,f3=f));budget(t);ck(ref['counts'].get('0')==1771,'fixed nonincident count')
 d0=FX.sqrt_enclosure(ms,bits=160)[0];gap=d0*min(Q(1),cert['m']*cert['c']);p1gap=d0*min(Q(1),minx)
 ck(gap>=CLEAR and gap-2*THICK>0 and gap-2*cert['proxy']>=CLEAR and p1gap>=CLEAR,'finite curve/rounded reference nonincident')
 fcert=[FX.certify_face(p0[z],p0[z],p1[z]) for z in f];ck(all(z.status=='PASS' for z in fcert),'old exact P1 face certificate')
 st,alo,ahi=FX.certify_total_endpoint(p0,p1,f);ck(st=='PASS','old total endpoint')
 tris=p0[f];a=[]
 for i in range(3):
  u=tris[:,(i+1)%3]-tris[:,i];v=tris[:,(i+2)%3]-tris[:,i];a.extend(np.degrees(np.arccos(np.clip(np.sum(u*v,axis=1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)),-1,1))))
 ck(min(a)>=20,'old rest aspect')
 d={'exact_curve_tube_margin':float(cert['tube']),'curve_thickness_m':float(2*THICK),'curve_contact_lower_m':float(gap),'p1_contact_lower_m':float(p1gap),'rounded_curve_proxy_error_m':float(cert['proxy']),'rounded_curve_clearance_lower_m':float(gap-2*cert['proxy']),'curve_metric_chord':[float(cert['m']),float(cert['ehi'])], 'curve_total_chord':[float(cert['m']),float(cert['ehi'])], 'P1_full_edge_area':[float(FX.sqrt_enclosure(min(a for a,b in lens))[0]),float(FX.sqrt_enclosure(max(b for a,b in lens))[1])],'P1_total_chord':[float(lo/(ds[-1]-ds[0])),float(hi/(ds[-1]-ds[0]))],'P1_total_endpoint':[float(alo),float(ahi)],'P1_faces_pass':64,'P1_step_upper_m':float(FX.sqrt_enclosure(step,bits=160)[1]),'reference':ref,'P1_rest_min_angle_deg':float(min(a))}
 strict_tree(d)
 return p0,p1,d
# Slots [Vs,Vt,Vss,Vst,Vtt], with three Cartesian components each.
I15=np.eye(15).reshape(15,5,3)
VS,VT,VSS,VST,VTT=[I15[:,i,:] for i in range(5)]
D2C=np.cross(VS[:,None,:],VT[None,:,:])+np.cross(VS[None,:,:],VT[:,None,:])
SORDER=np.repeat([1,0,2,1,0],3);TORDER=np.repeat([0,1,0,1,2],3);AX=np.tile(np.arange(3),5)
def dot(a,b):return np.sum(a*b,axis=-1)
def material_tensor(z):
 e=z['ell'];tau=z['tau'];n=z['n'];fs=z['fs'];ft=z['ft'];H=z['hss'];K=z['K']
 da=np.cross(VS[None,:,:],ft[:,None,:])+np.cross(fs[:,None,:],VT[None,:,:])
 nc=dot(da,n[:,None,:]);dn=(da-n[:,None,:]*nc[...,None])/e[:,None,None]
 hdn=dot(dn,H[:,None,:]);dK=VSS[None,:,:]@n[:,:,None];dK=dK[:,:,0]+hdn
 dKt=(VTT[None,:,:]@n[:,:,None])[:,:,0];dKs=(VST[None,:,:]@n[:,:,None])[:,:,0]
 le=(VS[None,:,:]@tau[:,:,None])[:,:,0];te=(VT[None,:,:]@ft[:,:,None])[:,:,0]
 sh=(VT[None,:,:]@tau[:,:,None])[:,:,0]+(VS[None,:,:]@ft[:,:,None])[:,:,0]/e[:,None]
 grad=YS*(e-1)[:,None]*le+BS*K[:,None]*dK
 outer=lambda a,b:a[:,:,None]*b[:,None,:]
 # Hss dot second normal derivative. Hss tangent projection.
 Ht=H-n*dot(H,n)[:,None]
 d2nh=np.einsum('qi,abi->qab',Ht,D2C)/e[:,None,None] -(outer(hdn,nc)+outer(nc,hdn))/e[:,None,None]-dot(H,n)[:,None,None]*np.einsum('qai,qbi->qab',dn,dn)
 add=np.einsum('qai,bi->qab',dn,VSS)
 d2k=d2nh+add+np.swapaxes(add,1,2)
 HM=YS*outer(le,le)+YT*outer(te,te)+GS*outer(sh,sh)+YS*((e-1)/e)[:,None,None]*((VS@VS.T)[None,:,:]-outer(le,le))
 HB=BS*outer(dK,dK)+BT*outer(dKt,dKt)+4*MIX*outer(dKs,dKs)+BS*K[:,None,None]*d2k
 return grad,HM+HB
def raw_local(q,gradient=True):
 x=np.asarray(q).reshape(5,3);u,v,A,B,C=x
 l=np.linalg.norm(u);t=np.linalg.norm(v);cr=np.cross(u,v);ar=np.linalg.norm(cr);ck(min(ar,l,t)>1e-8,'raw metric nondegenerate')
 tau=u/l;eta=v/t;n=cr/ar;co=float(tau@eta);ck(abs(co)<.98,'raw shear domain')
 angle=math.asin(co);K=np.array([n@A,n@B,n@C])
 energy=.5*(YS*(l-1)**2+YT*(t-1)**2+GS*angle**2+BS*K[0]**2+4*MIX*K[1]**2+BT*K[2]**2)
 if not gradient:return float(energy)
 dc=np.cross(VS,v)+np.cross(u,VT);dn=(dc-n[None,:]*(dc@n)[:,None])/ar
 dl=VS@tau;dt=VT@eta
 dang=((VS@(eta-co*tau))/l+(VT@(tau-co*eta))/t)/math.sqrt(1-co*co)
 dk=np.stack((dn@A+VSS@n,dn@B+VST@n,dn@C+VTT@n))
 g=YS*(l-1)*dl+YT*(t-1)*dt+GS*angle*dang+((np.array([BS,4*MIX,BT])*K)@dk)
 return float(energy),g
def synthetic_material():
 # Known source tests and general FD in physically dimensioned virtual derivative slots.
 flat=np.array([[1.,0,0],[0,1.,0],[0,0,0],[0,0,0],[0,0,0]])
 a=flat.copy();a[0,0]=1.014;E,g=raw_local(a);ck(abs(g[0]-98.07)<1e-10 and abs(E-.5*YS*.014**2)<1e-12,'known tensile resultant')
 b=flat.copy();b[1,1]=1.049;E,g=raw_local(b);ck(abs(g[4]-98.07)<1e-10 and abs(E-.5*YT*.049**2)<1e-12,'known width extension')
 b=flat.copy();b[1]=[math.sin(.07),math.cos(.07),0.];E,g=raw_local(b);ck(abs(E-.5*GS*.07**2)<1e-12 and norm(g)>0,'actual shear')
 b=flat.copy();b[3,2]=2.;E,g=raw_local(b);ck(abs(E-2*MIX*4)<1e-18 and norm(g)>0,'actual mixed curvature')
 t=.18;ta=np.array([math.cos(t),0.,math.sin(t)]);n=np.array([-math.sin(t),0.,math.cos(t)])
 el=.9998;H=el*7*n+.002*ta;z=dict(ell=np.array([el]),tau=ta[None],n=n[None],fs=(el*ta)[None],ft=np.array([[0.,1.,0.]]),hss=H[None],K=np.array([n@H]))
 x=np.array([z['fs'][0],z['ft'][0],H,[0.,0.,0.],[0.,0.,0.]]).ravel()
 val,g=raw_local(x);a,M=material_tensor(z);ck(near(g,a[0],1e-11,1e-9),'analytic raw independent gradient')
 # Scale direction to physically dimensioned derivatives, centered FD for full multi-slot work.
 V=np.sin(np.arange(15)*1.13+.17)*np.repeat([1/L,1/L,1/L**2,1/L**2,1/L**2],3)
 U=np.cos(np.arange(15)*.77+.03)*np.repeat([1/L,1/L,1/L**2,1/L**2,1/L**2],3)
 ge=[];he=[]
 for h in (1e-8,5e-9):
  a0,g0=raw_local(x+h*V);b0,g1=raw_local(x-h*V)
  fd=(a0-b0)/(2*h);ex=float(g@V);fdh=float(U@(g0-g1)/(2*h));exh=float(U@M[0]@V)
  ge.append(abs(fd-ex));he.append(abs(fdh-exh))
  ck(abs(fd-ex)<=max(1e-7,1e-6*abs(ex)) and abs(fdh-exh)<=max(1e-6,1e-6*abs(exh)),'synthetic raw complete FD')
 # Rotation invariance using all derivative vectors; rigid flat zero.
 T=np.array([[math.cos(.7),0.,math.sin(.7)],[0,1,0],[-math.sin(.7),0,math.cos(.7)]])
 ck(abs(raw_local(x.reshape(5,3)@T,False)-val)<1e-12 and raw_local(flat@T,False)<1e-20,'rigid frame')
 # True nonzero bending-stretch radial derivative, not decoupled alternative.
 ths=7.;ell=YS/(YS+BS*ths*ths)
 B=np.array([[ell,0.,0.],[0.,1.,0.],[0.,0.,ell*ths],[0.,0.,0.],[0.,0.,0.]])
 EE,gg=raw_local(B);rad=gg[0]+ths*gg[8];ck(abs(rad)<1e-8 and ell!=1.,'analytic stretch/bend radial coupled root')
 for bad in (np.zeros((5,3)),np.full((5,3),np.nan)):
  try:raw_local(bad)
  except ValueError:pass
  else:raise ValueError('invalid raw geometry accepted')
 return {'FD_force_abs':ge,'FD_Hess_abs':he,'synthetic_radial':float(rad),'synthetic_coupled_ell':ell}
def hermite(x,h):
 # order value left, h-scaled slope left, value right, h-scaled slope right.
 v=np.stack((2*x**3-3*x*x+1,x**3-2*x*x+x,-2*x**3+3*x*x,x**3-x*x),axis=1)
 d=np.stack((6*x*x-6*x,3*x*x-4*x+1,-6*x*x+6*x,3*x*x-2*x),axis=1)/h
 dd=np.stack((12*x-6,6*x-4,-12*x+6,6*x-2),axis=1)/h**2
 return np.stack((v,d,dd),axis=1)
def width_poly(p,n):
 # p<=4: all products of up to degree 4 exactly integrated by 8+ Gauss.
 x,w=leggauss(n);B=np.array([[Legendre.basis(i).deriv(j)(x)*(2/W)**j for i in range(p+1)] for j in range(3)])
 gram=np.einsum('apq,brq,q->abpr',B,B,w)*(W/2)
 integ=np.einsum('apq,q->ap',B,w)*(W/2)
 return gram,integ
def modes(n,p):
 dof=2*(n+1)*(p+1)*3;free=np.ones((2*(n+1),p+1,3),dtype=bool);free[0,:,:]=False;free[1,:,2]=False
 return dof,free.ravel()
def localindex(n,p,i):
 return np.arange(2*(n+1)*(p+1)*3).reshape(2*(n+1),p+1,3)[2*i:2*i+4]
def assemble(curve,n,p,order,t):
 nd,free=modes(n,p);gg=np.zeros(nd);rr=np.zeros(nd);K=np.zeros((nd,nd));gram,integ=width_poly(p,order)
 # Orthogonality of width-average modes on this exact measure; first variable work before numerical small rounding.
 ck(abs(integ[0,0]-W)<1e-15 and mx(integ[0,1:])<1e-15,'width measure')
 energy=np.zeros(3);eqerr=np.zeros(3); # actual integrated material, bend, gravity
 for i in range(n):
  budget(t);lo=i/n;hi=(i+1)/n
  seq=np.unique(np.r_[lo,curve.x[(curve.x>lo)&(curve.x<hi)],hi]);xx,ww=gauss01(order);h=np.diff(seq)
  u=(seq[:-1,None]+h[:,None]*xx).ravel();wt=(h[:,None]*ww).ravel()*L
  z=fields(curve,u);B=hermite((u-lo)*n,L/n);g,T=material_tensor(z)
  # raw point dens + direct physical full gradient for each virtual basis.
  grad=np.zeros((4,p+1,3));red=np.zeros_like(grad);mat=np.zeros((4,p+1,3,4,p+1,3))
  for a in range(15):
   so,to,ax=SORDER[a],TORDER[a],AX[a];sh=B[:,so,:]
   q=np.einsum('q,q,qh->h',wt,g[:,a],sh)
   grad[:,:,ax]+=q[:,None]*integ[to][None,:]
  grad[:,:,2]-=QLOAD*np.einsum('q,qh->h',wt,B[:,0,:])[:,None]*integ[0][None,:]
  # IBP comparison from actual chart differential residual (not stored mu).
  r=z['Ce'][:,None]*z['tau']+z['Rth'][:,None]*z['n']/z['ell'][:,None]
  red+=np.einsum('q,qh,qa,p->hpa',wt,B[:,1,:],r,integ[0])
  # Add endpoint moments ON THE GLOBAL DOMAIN boundary only (C1 cancels interior).
  for side,u0,sgn in ((0,lo,-1),(1,hi,1)):
   if (i==0 and side==0) or (i==n-1 and side==1):
    b0=hermite(np.array([float(side)]),L/n)[0,1];e=fields(curve,np.array([u0]))
    z0=e['m'][0]*e['n'][0]/e['ell'][0]*sgn
    red+=np.einsum('h,p,a->hpa',b0,integ[0],z0)
  # analytic full local Hessian, tensor factorization in width for all mode terms.
  # derivative slots only have one axis component, so sum a,b pair local blocks in s and width independently.
  for a in range(15):
   so,to,ax=SORDER[a],TORDER[a],AX[a];BSx=B[:,so,:]
   for b in range(15):
    sb,tb,bx=SORDER[b],TORDER[b],AX[b]
    if not np.any(gram[to,tb]):continue
    V=B[:,sb,:];small=BSx.T@((wt*T[:,a,b])[:,None]*V)
    mat[:,:,ax,:,:,bx]+=np.einsum('ij,kl->ikjl',small,gram[to,tb])
  idx=localindex(n,p,i).ravel();gg[idx]+=grad.ravel();rr[idx]+=red.ravel();K[np.ix_(idx,idx)]+=mat.reshape(len(idx),len(idx))
  energy+=W*np.array([np.sum(wt*.5*YS*(z['ell']-1)**2),np.sum(wt*.5*BS*z['K']**2),-np.sum(wt*(QLOAD*L*(1-u)*z['fs'][:,2]))])
  eqerr=np.maximum(eqerr,[mx(z['Ce'])/YS,mx(z['Rth'])/max(QLOAD*L,1e-20),mx(z['v'][1]-z['m']*L/BS)])
 ck(np.isfinite(K).all() and np.isfinite(gg).all(),'finite modal field')
 # direct and reduced weak derivative should agree, including constrained support modes.
 diag=np.diag(K)[free];ck(np.all(diag>0),'positive diagonal scale')
 return dict(g=gg,g_reduced=rr,H=K,energy=energy,free=free,eqerr=eqerr)
def armname(n,p,o):return f'n{n}_p{p}_q{o}'
def summary_keys():
 keys=set()
 for n,p in SPACES:
  for o in QUADS:
   for k in ('g','g_reduced','H','energy','free','eqerr'):keys.add(armname(n,p,o)+'_'+k)
 return keys
def summary(raw):
 ck(type(raw) is dict and set(raw)==summary_keys(),'complete modal report keys')
 out={}
 for n,p in SPACES:
  nd,free=modes(n,p);data=[]
  for o in QUADS:
   z=armname(n,p,o)
   g=arr(raw[z+'_g'],(nd,),z+' g')
   r=arr(raw[z+'_g_reduced'],(nd,),z+' reduced')
   H=arr(raw[z+'_H'],(nd,nd),z+' H')
   en=arr(raw[z+'_energy'],(3,),z+' energy')
   eq=arr(raw[z+'_eqerr'],(3,),z+' eqerr')
   f=raw[z+'_free'];ck(type(f) is np.ndarray and f.shape==(nd,) and f.dtype==bool and np.array_equal(f,free),'modal mask')
   ck(np.all(en[:2]>=0) and np.all(eq>=0),'positive energy and residual')
   data.append((g,r,H,en,eq))
  gg,rr,H,en,eq=data[-1];diag=np.diag(H)[free];ck(np.all(diag>0),'positive modal scale')
  scale=1/np.sqrt(diag);Hs=[];sym=0.;errs=[];gerrs=[];enerrs=[];rows=[]
  for g,r,A,e,z in data:
   M=A[np.ix_(free,free)]*scale[:,None]*scale[None,:];sym=max(sym,mx(M-M.T));Hs.append(.5*(M+M.T))
   weak=norm(g[free])/WT;inf=mx(g[free])/WT;diff=mx(g-r)
   ok=weak<=1e-4 and inf<=1e-5 and diff<=max(1e-11,1e-6*mx(g)) and mx(z)<=1e-7
   rows.append({'weak_l2_W':weak,'weak_inf_W':inf,'direct_IBP_error_N':diff,'weak_pass':bool(ok),'actual_eqerr':z.tolist(),'energy_J':e.tolist()})
  for j in (0,1):
   d=Hs[j+1]-Hs[j];er=eigvalsh(d,check_finite=True);errs.append(mx(er))
   gerrs.append(mx(data[j+1][0]-data[j][0]));enerrs.append(mx(data[j+1][3]-data[j][3]))
  eig=eigvalsh(Hs[-1],check_finite=True);lam=float(eig[0]);limit=max(1e-8,8*max(errs))
  qpass=(sym<=1e-8 and max(gerrs)<=max(1e-11,1e-6*mx(gg)) and max(enerrs)<=max(1e-14,2e-8*mx(en)))
  out[f'n{n}_p{p}']={'ndof':nd,'free_dof':int(free.sum()),'orders':rows,'scaled_hessian_symmetry':sym,'scaled_H_diff':errs,'scaled_min_eig':lam,'scaled_max_eig':float(eig[-1]),'stability_threshold':limit,'stability_pass':bool(lam>limit and qpass),'quadrature_pass':bool(qpass),'force_qdiff_N':gerrs,'energy_qdiff_J':enerrs,'weak_pass':bool(all(r['weak_pass'] for r in rows) and qpass)}
 strict_tree(out);ck(json.loads(json.dumps(out,allow_nan=False))==out,'modal summary JSON roundtrip')
 return out
def synthetic_summary():
 z={}
 for n,p in SPACES:
  d,f=modes(n,p)
  for o in QUADS:
   a=armname(n,p,o);z.update({a+'_g':np.zeros(d),a+'_g_reduced':np.zeros(d),a+'_H':np.eye(d),a+'_energy':np.zeros(3),a+'_free':f,a+'_eqerr':np.zeros(3)})
 base=summary(z);ck(all(v['stability_pass'] and v['weak_pass'] for v in base.values()),'synthetic summary baseline')
 a=armname(*SPACES[0],QUADS[0]);d,_=modes(*SPACES[0])
 bad=[{**z,'x':1},{k:v for k,v in z.items() if k!=a+'_g'}, {**z,a+'_g':np.zeros((1,d))},
 {**z,a+'_g':np.zeros(d,dtype=bool)},{**z,a+'_g':np.full(d,np.nan)},{**z,a+'_energy':np.array([-1.,0.,0.])},
 {**z,a+'_H':np.ones((d+1,d+1))},{**z,a+'_free':np.ones(d,dtype=bool)},{**z,a+'_H':np.full((d,d),np.inf)},
 {**z,a+'_eqerr':np.array([-1.,0.,0.])},{**z,a+'_g':[0.]*d}]
 for r in bad:
  try:summary(r)
  except (ValueError,TypeError):pass
  else:raise ValueError('synthetic malformed summary accepted')
 return {'negative_report_controls':len(bad),'full_report_shape_roundtrip':True}
def root_data(curve,shot,src):
 u=np.linspace(0.,1.,257)
 y,d,dd,e,ep=curve.state(u);ss=shot.sol(u);th,mu=ss[:2]
 ell=np.array([el_brent(a,b,c) for a,b,c in zip(u,th,mu)])
 solpos=(ss[2:]-shot.sol(0.)[2:,None]).T*L
 vals={n:geomints(curve,n,u) for n in QUADS};xy=vals[32][:,:2]
 qstate=fields(curve,u)
 ref=src['load0.025_BVP'];ck(ref.shape==(4,257),'old reference shape')
 raw=dict(u=u,curve_x=curve.x,curve_y=curve.y,curve_yp=curve.yp,original_y=curve.orig_y,
          coeff=curve.c,coeff_fraction=np.array([[[str(x) for x in c] for c in a] for a in curve.cq],dtype='U160'),
          state=y,state_d=d,state_dd=dd,ell=e,ell_u=ep,shoot_state=ss,shoot_ell=ell,
          shoot_positions=solpos,actual_positions=xy,old_reference=ref,root_Ce=qstate['Ce'],root_Rtheta=qstate['Rth'],root_m=qstate['m'],
          root_m_s=qstate['m_s'])
 for n,z in vals.items():raw[f'integrals_q{n}']=z
 return raw,vals
def compare_root(curve,root,vals,src,shot):
 v,d,e=root['state'],root['state_d'],root['ell'];u=root['u']
 # Independent actual derivatives, residual against branch equations; m used separately in actual curvature diagnostic.
 rhs0=rhs(u,v);eq1=mx(d-rhs0);rootf=mx(F(e,u,*v));dcomp=mx(root['root_Ce'])/YS
 rhs2=mx(root['root_Rtheta'])/(QLOAD*L)
 ck(eq1<=1e-7 and rootf<=5e-14 and dcomp<=1e-7,'actual root ODE/ell residual')
 # Strong second derivative R_theta may be less accurate than weak work; threshold in plan for underlying actual equation.
 ck(rhs2<=1e-7,'actual raw moment derivative residual')
 ck(mx(v-root['shoot_state'][:2])<=1e-7 and mx(e-root['shoot_ell'])<=1e-7,'independent shooting state')
 poserr=mx(root['actual_positions']-root['shoot_positions']);ck(poserr<=1e-8,'independent shooting geometry')
 # Independent shooter energy and moment integrated from independent IVP.
 xx,ww=gauss01(32);grid=np.linspace(0,1,65);h=np.diff(grid)
 x=(grid[:-1,None]+h[:,None]*xx).ravel();w=(h[:,None]*ww).ravel()*L
 sh=shot.sol(x);le=np.array([el_brent(a,b,c) for a,b,c in zip(x,sh[0],sh[1])]);th=sh[0];mu=sh[1];bcur=mu/(le*L)
 se=W*np.array([np.sum(w*.5*YS*(le-1)**2),np.sum(w*.5*BS*bcur**2),-np.sum(w*QLOAD*L*(1-x)*le*np.sin(th))])
 e1=W*vals[32][-1,3:6]*np.array([1.,1.,-1.]);oldm=BS*W/L*root['old_reference'][1,0]
 mom=W*root['root_m'][0];momsh=BS*W/L*shot.sol(0.)[1]
 ck(abs(np.sum(e1)-np.sum(se))<=1e-6*abs(np.sum(e1)) and abs(mom-momsh)<=1e-6*abs(mom),'independent shoot energy/moment')
 err=norm((root['actual_positions']-root['old_reference'][2:,:].T).reshape(-1,2)) # report max separately
 maxpos=float(np.max(np.linalg.norm(root['actual_positions']-root['old_reference'][2:,:].T,axis=1)))
 tip=abs(root['actual_positions'][-1,1]-root['old_reference'][3,-1]);arc=vals[32][-1,2]
 refrel=abs(mom-oldm)/abs(oldm);ck(maxpos<=.005*L and tip<=max(.0001,.02*abs(root['old_reference'][3,-1])) and abs(arc-L)<=.02*L and refrel<=.02,'old reference geometry/moment')
 tipm=abs(W*root['root_m'][-1]);ck(tipm<=1e-8*WT*L,'free tip moment')
 torque=W*vals[32][-1,6];ck(abs(mom-torque)<=1e-4*WT*L,'independent raw support moment')
 # Body rigid rotation around y: gravity direction and moment, no internal net torque (rigid invariance analytic).
 return dict(ODE_max_eq=eq1,ell_equation_max=rootf,axial_relative=dcomp,strong_theta_relative=rhs2,
 shoot_position_diff_m=poserr,shoot_energy_J=float(np.sum(se)),energy_J=float(np.sum(e1)),
 energy_parts_J=e1.tolist(),shoot_moment_Nm=float(momsh),raw_moment_Nm=float(mom),gravity_moment_Nm=float(torque),
 tip_moment_Nm=tipm,reference_moment_relative=refrel,reference_curve_max_m=maxpos,reference_tip_error_m=tip,arc_m=float(arc),
 theta_tip_rad=float(v[0,-1]),ell_min=float(np.min(e)),ell_max=float(np.max(e)),tip_actual_m=root['actual_positions'][-1].tolist(),quad_err_m=mx(vals[8][:,:3]-vals[32][:,:3]))
def reaction_test(curve,raw,rootcheck):
 ans={}
 for n,p in SPACES:
  a=armname(n,p,32);g=raw[a+'_g'].reshape(2*(n+1),p+1,3)
  force=g[0,0,:];ell=curve.state(np.array([0.]))[3][0]
  moment=np.array([g[0,1,2]*W/2,-g[1,0,2]*(L/n)*ell,-g[0,1,0]*W/2])
  net=np.sum(g[::2,0,:],axis=0);expected=np.array([0.,0.,-WT]);tm=np.array([0.,rootcheck['gravity_moment_Nm'],0.])
  force_err=norm(force-expected);moment_err=norm(moment-tm);neterr=norm(net-expected)
  passed=bool(force_err<=1e-4*WT and moment_err<=1e-4*WT*L and neterr<=1e-4*WT and norm(moment-np.array([0.,rootcheck['raw_moment_Nm'],0.]))<=1e-4*WT*L)
  ans[f'n{n}_p{p}']={'support_force_N':force.tolist(),'support_moment_Nm':moment.tolist(),'force_error_N':force_err,'moment_error_Nm':moment_err,'rigid_translation_error_N':neterr,'pass':passed}
 return ans
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-sha',required=True);args=ap.parse_args();source=sha(Path(__file__))
 ck(source==args.source_sha,'source SHA')
 for p,h in PIN.items():ck(sha(p)==h,'frozen source '+str(p))
 t=time.monotonic();cpu=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False);stage='PREFLIGHT'
 try:
  pre={'branch':branch_preflight(),'material':synthetic_material(),'report':synthetic_summary()}
  # Exact Hermite interpolation endpoint map and full width polynomial independence.
  h0=hermite(np.array([0.,1.]),1.)
  canon=np.vstack((h0[0,0],h0[0,1],h0[1,0],h0[1,1]))
  ck(np.array_equal(canon,np.eye(4)),'Hermite value/slope rank')
  for n,p in SPACES:
   z=np.linspace(-1.,1.,p+1);V=np.column_stack([Legendre.basis(k)(z) for k in range(p+1)])
   ck(np.linalg.matrix_rank(V,tol=1e-10)==p+1,'full width rank')
   _,free=modes(n,p);ck(int(free.sum())==2*(n+1)*(p+1)*3-4*(p+1),'constraint mode count')
  # Exact analytic focal/metric positive-negative controls, independent of actual.
  ck(Q(1)-THICK*Q(1)>0 and Q(1)-THICK*Q(10000)<0 and Q(1,2)<LOW and Q(1)>LOW,'tube focal/metric negatives')
  ck(trig(Q(0))==((Q(0),Q(0)),(Q(1),Q(1))),'exact trig zero')
  pre['basis_rank_and_tube_controls']=True
  FX,ST=import_guards()
  ck(ST.YW==YS and ST.YF==YT and ST.BW==BS and ST.BF==BT and ST.SIGMA==SIG and ST.D==MIX,'source property equality')
  # Guard negative controls without any actual solve: represented invalid squash/flip and finite metric.
  T=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
  ck(FX.certify_face(T,T,T).status=='PASS' and FX.certify_face(T,T,T*.5).status!='PASS','old face exact negatives')
  budget(t);save_json(out,'preflight.json',{'passed':True,'source_sha256':source,'plan_sha256':PLAN,**pre})
  stage='BVP_SHOOT'
  save_json(out,'actual-start.json',{'state':stage,'plan_sha256':PLAN,'source_sha256':source,'old_HOLD_unchanged':True})
  uu=np.linspace(0.,1.,65);guess=np.stack((BETA*(1-(1-uu)**3)/6,BETA*(1-uu)**2/2))
  bvp=solve_bvp(rhs,bc,uu,guess,tol=1e-10,bc_tol=1e-12,max_nodes=4097)
  # Preserve solver arrays immediately, even if the root needs rejecting.
  save_raw(out,'bvp-raw',{'x':bvp.x,'y':bvp.y,'yp':bvp.yp,'rms_residuals':bvp.rms_residuals},source)
  ck(bvp.success and bvp.status==0,'BVP solver success')
  curve=Curve(bvp);budget(t)
  ss,nshoot=shoot(t);save_raw(out,'shoot-raw',{'times':ss.t,'states':ss.y},source)
  budget(t)
  with np.load(COR/'f4-c1-strip-equilibrium/actual/arrays.npz',allow_pickle=False) as f:src={k:f[k] for k in ('r','f3','s','load0.025_BVP')}
  root,vals=root_data(curve,ss,src);save_raw(out,'root-raw',root,source)
  stage='ROOT_READBACK';rc=compare_root(curve,root,vals,src,ss)
  save_json(out,'root-diagnostics.json',{'status':'ROOT_NUMERICAL_SCREEN_PASS','root':rc,'bc_original':curve.bc_error.tolist(),'Hermite_exact_outward_error':curve.representation_error,'BVP_nodes':len(bvp.x),'BVP_iterations':int(bvp.niter),'shoot_count':int(nshoot)})
  budget(t)
  stage='GEOMETRY';nodes=src['r'][::5,0];nodeu=[ff(v)/ff(L) for v in nodes];floatu=np.array([float(v) for v in nodeu]);pts=geomints(curve,32,floatu)[:,:2]
  save_raw(out,'geometry-nodes-raw',{'actual_node_u':floatu,'actual_node_xy':pts},source)
  cert=certified(curve,nodeu,pts,FX,t)
  p0,p1,geom=geometry_check(curve,src,pts,cert,FX,ST,t)
  save_raw(out,'geometry-raw',{'material_r':src['r'],'faces':src['f3'],'flat':p0,'actual':p1,'root_node_bounds_fraction':cert['bounds']},source)
  save_json(out,'geometry-diagnostics.json',{'status':'CURVE_AND_P1_GEOMETRY_PASS','geometry':geom,'rational_bounds':{k:str(v) for k,v in cert.items() if k!='bounds'}})
  budget(t)
  stage='FULL_WEAK_MODAL'
  raw={}
  for n,p in SPACES:
   for o in QUADS:
    a=armname(n,p,o);z=assemble(curve,n,p,o,t)
    part={a+'_'+k:v for k,v in z.items()};raw.update(part)
    save_raw(out,a+'-raw',part,source)
    budget(t)
  save_raw(out,'full-weak-raw',raw,source);stage='RAW_PRESERVED'
  # Save raw before complete summary/reaction and decision.
  result=summary(raw);rt=reaction_test(curve,raw,rc)
  first=all(v['weak_pass'] for v in result.values()) and all(v['pass'] for v in rt.values())
  stable=all(v['stability_pass'] for v in result.values())
  e={'status':'NUMERICAL_SYMMETRIC_RAW_REFERENCE_PASS__GENERAL_CLOTH_HOLD' if first and stable else 'HOLD',
     'old_HOLD_unchanged':True,'scope':'Small symmetric raw F4 secant surrogate only; full smooth weak reference and finite modal stability, no material measurement, real cloth, general stability or dynamics',
     'finite_modal_pass':bool(stable),'full_weak_pass':bool(first),'preflight':pre,'geometry':geom,'root':rc,'modal':result,'reaction':rt,
     'source_sha256':source,'plan_sha256':PLAN,'wall_s':time.monotonic()-t,'cpu_s':time.process_time()-cpu,'RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
  strict_tree(e);save_json(out,'evidence.json',e)
  print(e['status'],time.monotonic()-t)
 except Exception as e:
  save_json(out,'failure.json',{'status':'HOLD','stage':stage,'error':str(e),'old_HOLD_unchanged':True,'source_sha256':source,'plan_sha256':PLAN,'wall_s':time.monotonic()-t,'cpu_s':time.process_time()-cpu,'RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
  raise
if __name__=='__main__':main()
