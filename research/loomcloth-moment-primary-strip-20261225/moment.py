"""Moment-primary exact-law chart from frozen mu only. No BVP rerun."""
from pathlib import Path
from fractions import Fraction as Q
import sys,math,time,json,argparse,resource,bisect,os
import numpy as np
from scipy.integrate import solve_ivp
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'loomcloth-raw-extensible-strip-private-20261225'
sys.path.insert(0,str(OLD));import reference as R
PLAN='3b70dcdd07898fb36ef6725f7d4aeb8484db711a8dc7fe1318830b2f1ba51788'
PIN={HERE/'PLAN.md':PLAN,OLD/'PLAN.md':'2ec0a8ad4ed374572648e5442f1fb522ed3d2e2504e8b355a2adb29e0c0d6c79',OLD/'reference.py':'fa60a5bc296560357009cd732d65efaae649752b9da59603efd51a7a6a418ede',OLD/'actual/bvp-raw.npz':'f4f95950a43a2065f8fb7c7b0fe72726d9b1375c459859711d71f7a1b7b33f51',OLD/'actual/shoot-raw.npz':'1a7a8cc4d37b786a9728ec33cda798928bc0ebd3a24116e2bd7f3ae9399a16f9',OLD/'actual/root-raw.npz':'848e71726eb7e53365f5cec5148f4c5d79baf2ca9d4c5c8e0072c1ff502a0484',OLD/'actual/root-raw-receipt.json':'46800643454ce2723cd3083bc8f0d080f25b34e3e249dd8f90861e8b9f92d8fc',OLD/'actual/failure.json':'744e324a9d8fddcbfca3e4866ee030ed69ad30696ff946d8601d28751a2aa643',OLD/'RESULT.md':'7318462314b8a4d6d4ee27c435fb66e475bb6970ce561f516b9b60eef992fd9d',OLD/'DERIVATIVE-READBACK.md':'7745da787ece9c0975293706cfc93692da43a42dff9b019903fe489bad1344ff'}
ck=R.ck;ff=R.ff;mx=R.mx
BE=ff(R.BETA);GA=ff(R.GAM);LQ=ff(R.L);ZERO=Q(0);ONE=Q(1)
def dylo(x):return Q(R.qdown(x),2**80)
def dyhi(x):return Q(R.qup(x),2**80)
def interval(x):return (dylo(x[0]),dyhi(x[1]))
def save_raw(out,name,data,source):
 target=out/(name+'.npz');ck(not target.exists(),'overwrite')
 tmp=out/(name+'.tmp')
 with tmp.open('xb') as f:np.savez(f,**data);f.flush();os.fsync(f.fileno())
 os.replace(tmp,target)
 manifest={k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':R.ba(v)} for k,v in data.items()}
 R.save_json(out,name+'-receipt.json',{'state':'RAW_PRESERVED_BEFORE_SUMMARY','plan_sha256':PLAN,'source_sha256':source,'raw_sha256':R.sha(target),'arrays':manifest})
def ipoly(c,t):return sum((c[j]*t**(j+1)/(j+1) for j in range(len(c))),ZERO)
class Moment:
 def __init__(self,x,y,yp,saved=None):
  self.x=np.asarray(x);self.xq=R.fv(self.x)
  self.y=np.asarray(y);self.yp=np.asarray(yp)
  ck(self.x.ndim==1 and self.y.shape==self.x.shape==self.yp.shape and self.x[0]==0 and self.x[-1]==1 and np.all(np.diff(self.x)>0),'moment knots')
  ck(np.isfinite(self.x).all() and np.isfinite(self.y).all() and np.isfinite(self.yp).all() and self.y[-1]==0,'moment free tip')
  self.cq=[];self.cum=[ZERO];bounds=[]
  for i in range(len(x)-1):
   h=self.xq[i+1]-self.xq[i];a,b=ff(y[i]),ff(y[i+1]);da,db=ff(yp[i])*h,ff(yp[i+1])*h
   c=[a,da,3*(b-a)-2*da-db,2*(a-b)+da+db]
   ck(R.poly(c,ONE)==b and c[1]/h==ff(yp[i]) and (c[1]+2*c[2]+3*c[3])/h==ff(yp[i+1]),'exact moment Hermite')
   if saved is not None:ck([str(v) for v in c]==list(saved[i]),'unchanged frozen mu coefficient')
   self.cq.append(c);bounds.append(R.qhull(c,h));self.cum.append(self.cum[-1]+h*ipoly(c,ONE))
  self.c=np.asarray(self.cq,dtype=float);self.cumf=np.asarray(self.cum,dtype=float)
  self.b=(min(v[0] for v in bounds),max(v[1] for v in bounds),max(v[2] for v in bounds),max(v[3] for v in bounds))
 def index(self,u):return max(0,min(len(self.xq)-2,bisect.bisect_right(self.xq,u)-1))
 def exact(self,u):
  i=self.index(u);h=self.xq[i+1]-self.xq[i];z=(u-self.xq[i])/h;c=self.cq[i]
  return R.poly(c,z),(c[1]+2*c[2]*z+3*c[3]*z*z)/h,self.cum[i]+h*ipoly(c,z)
 def values(self,u):
  u=np.asarray(u);i=np.clip(np.searchsorted(self.x,u,side='right')-1,0,len(self.x)-2);h=np.diff(self.x)[i];t=(u-self.x[i])/h;c=self.c[i]
  a,b,d,e=np.moveaxis(c,-1,0)
  return ((e*t+d)*t+b)*t+a, (b+2*d*t+3*e*t*t)/h,(2*d+6*e*t)/h**2,self.cumf[i]+h*t*((((e/4)*t+d/3)*t+b/2)*t+a)
class Bounds:
 def __init__(self,m):
  self.m=m;zero,mu,M1,M2=m.b
  ck(zero>=0 and mu<=BE*ff(R.EL1)/2,'exact convex moment branch')
  self.el0=ONE-GA*mu*mu/ff(R.EL0)**3;self.el1=ONE+GA*BE*Q(189,1000)
  ck(ff(R.EL0)<self.el0<=ONE<=self.el1<ff(R.EL1),'stable stretch global bracket')
  self.thmax=m.cum[-1]/self.el0**2;ck(self.thmax<=Q(189,1000),'existence/angle branch')
  self.cf=ONE-3*GA*mu*mu/self.el0**4;ck(self.cf>0,'Fell positive')
  self.th1=mu/self.el0**2
  fu=GA*(2*mu*M1/self.el0**3+BE*(self.thmax+self.th1))
  self.ep=fu/self.cf;self.th2=M1/self.el0**2+2*mu*self.ep/self.el0**3
  fuu=GA*(2*(M1*M1+mu*M2)/self.el0**3+BE*(2*self.th1+self.thmax*self.th1**2+self.th2))
  fule=6*GA*mu*M1/self.el0**4;felle=12*GA*mu*mu/self.el0**5
  self.epp=(fuu+2*fule*self.ep+felle*self.ep**2)/self.cf
  self.D2=self.epp+2*self.ep*self.th1+self.el1*(self.th2+self.th1**2)
  self.Mf2=BE*(2*(self.ep+self.el1*self.thmax*self.th1)+self.epp+2*self.ep*self.thmax*self.th1+self.el1*(self.th1**2+self.thmax*self.th2))
  self.Klip=2*mu*GA*BE/(self.el0**3*self.cf)
  ck(self.Klip<Q(1,10**6),'angle Picard contraction')
  self.picard=self.Klip*max(m.cum[-1]/self.el0**2-m.cum[-1],m.cum[-1]-m.cum[-1]/self.el1**2)
  self.mu=mu
 def endpoint(self,u):
  mu,md,theta0=self.m.exact(u)
  theta=interval((theta0/self.el1**2,theta0/self.el0**2))
  ck(theta[0]>=0 and theta[1]<Q(1,2),'positive exact angle enclosure')
  s0,c0=R.trig(theta[0]);s1,c1=R.trig(theta[1]);si=interval((s0[0],s1[1]));co=interval((c1[0],c0[1]))
  e=interval((ONE+GA*(BE*(ONE-u)*si[0]-mu*mu/self.el0**3),ONE+GA*(BE*(ONE-u)*si[1]-mu*mu/self.el1**3)))
  e=(max(e[0],self.el0),min(e[1],self.el1));ck(e[0]<=e[1],'exact local stretch enclosure')
  f=interval((BE*(ONE-u)*e[0]*co[0],BE*(ONE-u)*e[1]*co[1]))
  return theta,e,si,co,f,md
def strong_certificate(m,b,t):
 grid=sorted(set([Q(i,4096) for i in range(4097)]+m.xq))
 rows=[];exact=[];last=b.endpoint(grid[0]);worst=ZERO;wi=(grid[0],grid[1])
 for i,(a,c) in enumerate(zip(grid[:-1],grid[1:])):
  if i%128==0:R.budget(t)
  nex=b.endpoint(c);f0,f1=last[4],nex[4]
  m0=last[5];m2=nex[5];m1=2*m.exact((a+c)/2)[1]-(m0+m2)/2
  err=b.Mf2*(c-a)**2/8
  lo=min(m0+f0[0],m1+(f0[0]+f1[0])/2,m2+f1[0])-err
  hi=max(m0+f0[1],m1+(f0[1]+f1[1])/2,m2+f1[1])+err
  z=dyhi(max(abs(lo),abs(hi))/BE);rows.append([float(a),float(c),float(z)]);exact.append([str(a),str(c),str(z)])
  if z>worst:worst=z;wi=(a,c)
  last=nex
 return worst,wi,np.array(rows),np.array(exact,dtype="U96")
class Integrated:
 def __init__(self,m,t,method):
  self.m=m;self.x=m.x;self.method=method
  def fn(u,y):
   mu=float(m.values(u)[0]);theta=float(y[0]);e=float(R.el_newton(u,theta,mu)) if method=='DOP853' else R.el_brent(u,theta,mu)
   return [mu/e**2]
  self.sol=solve_ivp(fn,(0.,1.),[0.],method=method,rtol=1e-12 if method=='DOP853' else 1e-11,atol=1e-14 if method=='DOP853' else 1e-13,max_step=1/128,dense_output=True)
  ck(self.sol.success and np.isfinite(self.sol.y).all(),'angle IVP '+method);R.budget(t)
 def state(self,u):
  u=np.asarray(u,dtype=float);theta=self.sol.sol(u)[0];mu,mu1,mu2,theta0=self.m.values(u)
  e=R.el_newton(u,theta,mu);th1=mu/e**2
  fu=R.GAM*(2*mu*mu1/e**3+R.BETA*np.sin(theta)-R.BETA*(1-u)*np.cos(theta)*th1)
  ep=-fu/(1-3*R.GAM*mu*mu/e**4);th2=mu1/e**2-2*mu*ep/e**3
  return np.stack((theta,mu)),np.stack((th1,mu1)),np.stack((th2,mu2)),e,ep
def picard(m,u,n):
 seq=np.unique(np.r_[m.x,u]);xx,ww=R.gauss01(n);h=np.diff(seq)
 s=(seq[:-1,None]+h[:,None]*xx).ravel();mu,_,_,th0=m.values(s)
 f=mu/R.el_newton(s,th0,mu)**2
 cs=np.r_[0,np.cumsum(np.sum(f.reshape(-1,n)*ww[None,:],axis=1)*h)]
 return cs[np.searchsorted(seq,u)]
def cert_geom(m,b,points,xy,t):
 grid=sorted(set([Q(i,1024) for i in range(1025)]+m.xq+points))
 lo=[0,0];hi=[0,0];wanted=set(points);out={Q(0):[0,0,0,0]}
 for i,(a,c) in enumerate(zip(grid[:-1],grid[1:])):
  if i%64==0:R.budget(t)
  th,e,si,co,_,_=b.endpoint((a+c)/2);du=c-a;err=LQ*b.D2*du**3/24
  for j,z in enumerate((co,si)):
   l,h=R.mulint(e,z);lo[j]+=R.qdown(LQ*du*l-err);hi[j]+=R.qup(LQ*du*h+err)
  if c in wanted:out[c]=[lo[0],hi[0],lo[1],hi[1]]
 ck(set(out)==wanted,'all certified material nodes')
 proxy=ZERO;bb=[]
 for u,v in zip(points,xy):
  z=[Q(w,2**80) for w in out[u]]
  ck(z[0]<=ff(v[0])<=z[1] and z[2]<=ff(v[1])<=z[3],'actual integrated node inside interval')
  proxy=max(proxy,max(ff(v[0])-z[0],z[1]-ff(v[0]))+max(ff(v[1])-z[2],z[3]-ff(v[1])))
  bb.append([str(w) for w in z])
 ck(proxy<=Q(1,10000),'geometry proxy')
 mm=min(ONE,b.el0*(ONE-b.thmax*b.thmax/2));D=b.el1*b.thmax
 ck(mm>D,'tangent cone');c=(mm**2-D**2)/(mm**2+D**2)
 U=(b.ep+b.el1*b.th1)/(LQ*mm);tube=mm*c-R.THICK*U
 ck(tube>0 and mm>=R.LOW and max(ONE,b.el1)<=R.HIGH and mm>=R.TLO and max(ONE,b.el1)<=R.THI,'all-alpha material/curve thick tube')
 return dict(m=mm,c=c,D=D,Ut=U,tube=tube,elo=b.el0,ehi=b.el1,proxy=proxy,bounds=np.array(bb,dtype='U120'))
def angular_fd(sol,u,h):
 u=np.asarray(u);f=lambda x:sol.sol(x)[0];out=np.empty_like(u)
 a=u<2*h;b=u>1-2*h;c=~(a|b)
 s=u[c];out[c]=(f(s-2*h)-8*f(s-h)+8*f(s+h)-f(s+2*h))/(12*h)
 s=u[a];out[a]=(-25*f(s)+48*f(s+h)-36*f(s+2*h)+16*f(s+3*h)-3*f(s+4*h))/(12*h)
 s=u[b];out[b]=(25*f(s)-48*f(s-h)+36*f(s-2*h)-16*f(s-3*h)+3*f(s-4*h))/(12*h)
 return out
def preflight():
 p={'branch':R.branch_preflight(),'material':R.synthetic_material(),'report':R.synthetic_summary()}
 # Manufactured exact cubic moment: no geometry/old root. Integral/rate and invalid controls.
 x=np.array([0.,.5,1.]);y=np.array([.25,.125,0.]);yp=np.full(3,-.25);m=Moment(x,y,yp)
 for u in (ZERO,Q(1,3),Q(1,2),ONE):
  a,d,c=m.exact(u);ck(a==(ONE-u)/4 and d==-Q(1,4) and c==u/4-u*u/8,'manufactured exact μ polynomial integral')
 ck(ipoly([Q(1,3)],Q(3,4))==Q(1,4),'manufactured constant moment gamma=0 angle integral')
 b=Bounds(m);q=b.endpoint(Q(1,3));ck(q[0][0]<=q[0][1] and q[1][0]<=q[1][1] and b.Klip<Q(1,10**6),'manufactured interval')
 for X,Y,P in [(x,y+1e-4,yp),(np.array([0.,0.,1.]),y,yp),(x,np.array([.25,np.nan,0.]),yp)]:
  try:Moment(X,Y,P)
  except ValueError:pass
  else:raise ValueError('malformed moment accepted')
 # independent quadratic Bernstein + linear interpolation residual control.
 a,c=Q(0),Q(1);f=lambda x:x*x-x/2
 c0,c2=f(a),f(c);c1=2*f((a+c)/2)-(c0+c2)/2
 ck((c0,c1,c2)==(ZERO,-Q(1,4),Q(1,2)),'quadratic exact Bernstein positive/negative')
 ck(abs(f(Q(1,2))-(c0+c2)/2)==Q(1,4),'linear interpolation second-derivative bound')
 h0=R.hermite(np.array([0.,1.]),1.);ck(np.array_equal(np.vstack((h0[0,0],h0[0,1],h0[1,0],h0[1,1])),np.eye(4)),'C1 basis rank preflight')
 for n,p0 in R.SPACES:
  z=np.linspace(-1.,1.,p0+1);M=np.column_stack([R.Legendre.basis(i)(z) for i in range(p0+1)]);ck(np.linalg.matrix_rank(M,tol=1e-10)==p0+1,'width basis rank')
 p['manufactured_moment_exact']=True;p['strong_Bernstein_control']=True
 return p
def root_summary_shape(root):
 fields={'theta_shoot_max','mu_shoot_max','ell_shoot_max','position_shoot_max_m','angle_ivp_max','picard_max','picard_bound','actual_raw_R_max','F_ell_max','force_energy_diff','reference_max_m','reference_tip_error_m','reference_moment_relative','gravity_moment_Nm','raw_moment_Nm','tip_moment_Nm','ell_min','ell_max','arc_m','energy_J','independent_moment_fd_max_Nm','independent_moment_derivative_fd_Nm','certificate_R_upper'}
 ck(type(root) is dict and set(root)==fields,'root summary exact keys')
 for k,v in root.items():ck(type(v) is float and math.isfinite(v),'root finite scalar '+k)
 ck(all(root[k]>=0 for k in ('theta_shoot_max','mu_shoot_max','ell_shoot_max','position_shoot_max_m','angle_ivp_max','picard_max','picard_bound','actual_raw_R_max','F_ell_max','force_energy_diff','reference_max_m','reference_tip_error_m','reference_moment_relative','tip_moment_Nm','independent_moment_fd_max_Nm','independent_moment_derivative_fd_Nm','certificate_R_upper')),'root metric negatives')
 ck(root['ell_max']>=root['ell_min']>0 and root['arc_m']>0,'root metric geometry')
 R.strict_tree(root)
 return root
def report(root,geom,modal,reaction,pre,certificate,wall,cpu,rss,source,status):
 root_summary_shape(root);d={'status':status,'old_HOLD_unchanged':True,'scope':'same-load symmetric raw F4 numerical reference only; no arbitrary cloth/dynamics/real measured cloth','root':root,'geometry':geom,'modal':modal,'reaction':reaction,'preflight':pre,'strong_certificate':certificate,'wall_s':float(wall),'cpu_s':float(cpu),'RSS_KiB':int(rss),'plan_sha256':PLAN,'source_sha256':source}
 R.strict_tree(d);ck(json.loads(json.dumps(d,allow_nan=False))==d,'whole report JSON')
 return d
def summary_pre():
 keys='theta_shoot_max mu_shoot_max ell_shoot_max position_shoot_max_m angle_ivp_max picard_max picard_bound actual_raw_R_max F_ell_max force_energy_diff reference_max_m reference_tip_error_m reference_moment_relative gravity_moment_Nm raw_moment_Nm tip_moment_Nm ell_min ell_max arc_m energy_J independent_moment_fd_max_Nm independent_moment_derivative_fd_Nm certificate_R_upper'.split()
 a={k:1. for k in keys};d=report(a,{}, {}, {}, {}, {},1.,1.,1,'x','SYNTHETIC')
 for z in ({**a,'x':1}, {k:v for k,v in a.items() if k!='arc_m'}, {**a,'arc_m':[1.]},{**a,'ell_min':False},{**a,'ell_min':-1.},{**a,'energy_J':float('nan')},{**a,'position_shoot_max_m':-1.}):
  try:root_summary_shape(z)
  except ValueError:pass
  else:raise ValueError('malformed new summary accepted')
 return 7
def numeric_root(m,b,c,d,old,src,worst,t,out,source):
 u=np.linspace(0.,1.,257);test=np.unique(np.r_[u,.5*(m.x[:-1]+m.x[1:])])
 a=c.state(test);aa=d.state(test)
 # Independently bound numerical angle pointwise; exact rational intervals can be wide but must contain both IVPs.
 theta0=m.values(test)[3];lower=theta0/float(b.el1)**2;upper=theta0/float(b.el0)**2
 save_raw(out,'angle-comparison-raw',{'u':test,'DOP_state':a[0],'RK_state':aa[0],'theta_lo':lower,'theta_hi':upper},source)
 ck(np.all(a[0][0]>=lower-2e-15) and np.all(a[0][0]<=upper+2e-15) and np.all(aa[0][0]>=lower-2e-15) and np.all(aa[0][0]<=upper+2e-15),'actual numeric IVP vs exact angle enclosure')
 # Exact global interval accepts all continuous points independent of sample; numerical cross-check retained separately.
 angle_diff=mx(a[0][0]-aa[0][0]);ck(angle_diff<=1e-7,'two independent angle IVPs')
 pic={n:picard(m,test,n) for n in R.QUADS}
 save_raw(out,'picard-raw',{'u':test,**{f'picard_q{n}':v for n,v in pic.items()}},source)
 pd=mx(pic[32]-a[0][0]);ck(mx(pic[8]-pic[32])<=1e-11 and mx(pic[16]-pic[32])<=1e-11 and pd<=float(b.picard)+1e-11,'independent Picard contraction/numeric quadrature')
 root,dd,ddd,e,ep=c.state(u);z=R.fields(c,u);z2=R.fields(d,u);vals={n:R.geomints(c,n,u) for n in R.QUADS}
 xy=vals[32][:,:2];ref2=R.geomints(d,32,u)
 save_raw(out,'root-prefix-raw',{'u':u,'state':root,'d':dd,'dd':ddd,'ell':e,'ell_u':ep,'xy':xy,'independent_xy':ref2[:,:2],'actual_Rtheta':z['Rth'],'actual_Ce':z['Ce'],'actual_m':z['m'],**{f'quad{o}':x for o,x in vals.items()}},source)
 thetaerr=mx(root[0]-old['shoot_state'][0]);muerr=mx(root[1]-old['shoot_state'][1]);ellerr=mx(e-old['shoot_ell']);xyerr=mx(xy-old['shoot_positions'])
 ck(max(thetaerr,muerr,ellerr)<=1e-7 and xyerr<=1e-8 and mx(xy-ref2[:,:2])<=1e-8,'saved independent shooting/new IVP comparison')
 actual_R=mx(R.fields(c,test)['Rth'])/(R.QLOAD*R.L);ck(actual_R<=1e-7 and worst<=Q(1,10**7),'actual numerical and exact all-domain strong residual')
 fmax=mx(R.F(e,u,*root));ck(fmax<=5e-14 and mx(z['Ce'])/R.YS<=1e-7,'same actual stretch equation')
 ck(mx(root[0,0])<=1e-12 and root[1,-1]==0.,'actual exact BC')
 md=[];mdv=[]
 for h in (2**-16,2**-17):
  e2=d.state(u)[3];mom=R.BS*R.W/R.L*e2*e2*angular_fd(d.sol,u,h);exact=R.W*z['m'];err=mx(mom-exact);md.append(err)
  ck(err<=max(1e-12,1e-6*mx(exact)),'actual independently differentiated angle moment')
  # Differentiating independent FD moment only at source cell midpoints with full stencil inside one C1 cell.
  v=.5*(m.x[:-1]+m.x[1:]);v=v[np.diff(m.x)>8*h]
  ck(len(v)>0,'independent interior FD moment subset')
  def momf(s):
   return R.BS*R.W/R.L*d.state(s)[3]**2*angular_fd(d.sol,s,h)
  dm=(momf(v+h)-momf(v-h))/(2*h);dm0=R.BS*R.W/R.L*m.values(v)[1]
  mdv.append(mx(dm-dm0))
 en=R.W*vals[32][-1,3:6]*np.array([1.,1.,-1.])
 en0=R.W*old['integrals_q32'][-1,3:6]*np.array([1.,1.,-1.])
 de=abs(float(np.sum(en)-np.sum(en0)));ck(de<=1e-6*abs(float(np.sum(en0))),'unchanged energy source comparison')
 ck(mx(vals[8]-vals[32])<=max(1e-11,1e-8*mx(vals[32])),'new integrated geometry quadrature')
 ref=src['load0.025_BVP'];mref=R.BS*R.W/R.L*ref[1,0];mroot=R.W*z['m'][0];mtip=abs(R.W*z['m'][-1]);torq=R.W*vals[32][-1,6]
 maxref=float(np.max(np.linalg.norm(xy-ref[2:].T,axis=1)));tip=abs(xy[-1,1]-ref[3,-1]);arc=vals[32][-1,2];refm=abs(mroot-mref)/abs(mref)
 ck(maxref<=.005*R.L and tip<=max(.0001,.02*abs(ref[3,-1])) and abs(arc-R.L)<=.02*R.L and refm<=.02,'same reference curve/moment')
 ck(abs(mroot-torq)<=1e-4*R.WT*R.L and mtip<=1e-8*R.WT*R.L,'same actual raw/free support moment')
 data=dict(u=u,theta_mu=root,state_d=dd,state_dd=ddd,ell=e,ell_u=ep,actual_xy=xy,independent_xy=ref2[:,:2],old_shoot_positions=old['shoot_positions'],test_u=test,test_DOP=a[0],test_RK=aa[0],test_picard_8=pic[8],test_picard_16=pic[16],test_picard_32=pic[32],theta_exact_coarse_lo=lower,theta_exact_coarse_hi=upper,actual_Rtheta=R.fields(c,test)['Rth'],root_m=z['m'],root_Ce=z['Ce'])
 for o,arr in vals.items():data[f'integral_q{o}']=arr
 q=dict(theta_shoot_max=float(thetaerr),mu_shoot_max=float(muerr),ell_shoot_max=float(ellerr),position_shoot_max_m=float(xyerr),
        angle_ivp_max=float(angle_diff),picard_max=float(pd),picard_bound=float(b.picard),actual_raw_R_max=float(actual_R),F_ell_max=float(fmax),force_energy_diff=float(de),
        reference_max_m=maxref,reference_tip_error_m=float(tip),reference_moment_relative=float(refm),gravity_moment_Nm=float(torq),raw_moment_Nm=float(mroot),tip_moment_Nm=float(mtip),ell_min=float(np.min(e)),ell_max=float(np.max(e)),arc_m=float(arc),energy_J=float(np.sum(en)),independent_moment_fd_max_Nm=float(max(md)),independent_moment_derivative_fd_Nm=float(max(mdv)),certificate_R_upper=float(worst))
 return data,root_summary_shape(q)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-sha',required=True);args=ap.parse_args();source=R.sha(Path(__file__));ck(source==args.source_sha,'source SHA')
 for p,h in {**R.PIN,**PIN}.items():ck(R.sha(p)==h,'immutable '+str(p))
 t=time.monotonic();cpu=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False);stage='PREFLIGHT'
 try:
  pre=preflight();pre['new_summary_negative']=summary_pre();FX,ST=R.import_guards();ck(ST.D==R.MIX and ST.YW==R.YS and ST.BW==R.BS and ST.SIGMA==R.SIG,'immutable source properties')
  T=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
  ck(FX.certify_face(T,T,T).status=='PASS' and FX.certify_face(T,T,T*.5).status!='PASS','old face unchanged negative')
  R.budget(t);R.save_json(out,'preflight.json',{'passed':True,'source_sha256':source,'plan_sha256':PLAN,**pre})
  R.save_json(out,'actual-start.json',{'state':'ACTUAL','plan_sha256':PLAN,'source_sha256':source,'old_HOLD_unchanged':True})
  stage='FROZEN_MOMENT_STRONG_CERTIFICATE'
  with np.load(OLD/'actual/bvp-raw.npz',allow_pickle=False) as f:x=f['x'];y=f['y'];yp=f['yp']
  with np.load(OLD/'actual/root-raw.npz',allow_pickle=False) as f:old={k:f[k] for k in f.files}
  m=Moment(x,y[1],yp[1],old['coeff_fraction'][1]);b=Bounds(m)
  save_raw(out,'mu-raw',{'x':x,'mu_y':y[1],'mu_yp':yp[1],'mu_coeff_rational':np.array([[str(v) for v in a] for a in m.cq],dtype='U160'),'theta0_cumulative_rational':np.array([str(v) for v in m.cum],dtype='U160')},source)
  worst,wi,table,exact=strong_certificate(m,b,t)
  save_raw(out,'strong-raw',{'interval_bounds_display':table,'interval_bounds_rational':exact,'worst_rational':np.array(str(worst)),'worst_interval_rational':np.array([str(a) for a in wi])},source)
  certificate={'upper':float(worst),'upper_rational':str(worst),'worst_interval':[str(a) for a in wi],'interval_count':len(table),'ell_global':[float(b.el0),float(b.el1)],'theta_upper':float(b.thmax),'Mf2':float(b.Mf2),'picard_Lipschitz':float(b.Klip)}
  R.save_json(out,'strong-certificate.json',{**certificate,'pass':bool(worst<=Q(1,10**7))})
  ck(worst<=Q(1,10**7),'strict whole-domain moment residual')
  R.budget(t);stage='INDEPENDENT_ANGLE_IVP'
  c=Integrated(m,t,'DOP853');d=Integrated(m,t,'RK45')
  save_raw(out,'angle-ivp-raw',{'DOP_u':c.sol.t,'DOP_values':c.sol.y,'RK_u':d.sol.t,'RK_values':d.sol.y},source)
  with np.load(R.COR/'f4-c1-strip-equilibrium/actual/arrays.npz',allow_pickle=False) as f:src={k:f[k] for k in ('r','f3','s','load0.025_BVP')}
  data,rc=numeric_root(m,b,c,d,old,src,worst,t,out,source)
  save_raw(out,'root-raw',data,source);R.save_json(out,'root-diagnostics.json',rc)
  R.budget(t);stage='GEOMETRY'
  u=[ff(v)/LQ for v in src['r'][::5,0]];xy=R.geomints(c,32,np.array([float(v) for v in u]))[:,:2]
  save_raw(out,'geometry-nodes-raw',{'u':np.array([float(v) for v in u]),'xy':xy},source)
  ce=cert_geom(m,b,u,xy,t);p0,p1,geom=R.geometry_check(c,src,xy,ce,FX,ST,t)
  save_raw(out,'geometry-raw',{'flat':p0,'actual':p1,'f3':src['f3'],'r':src['r'],'bounds':ce['bounds']},source)
  R.save_json(out,'geometry-diagnostics.json',geom);R.budget(t);stage='FULL_WEAK_MODAL'
  raw={}
  for n,p in R.SPACES:
   for o in R.QUADS:
    a=R.armname(n,p,o);z=R.assemble(c,n,p,o,t);part={a+'_'+k:v for k,v in z.items()};raw.update(part)
    save_raw(out,a+'-raw',part,source);R.budget(t)
  save_raw(out,'full-weak-raw',raw,source);stage='RAW_PRESERVED'
  result=R.summary(raw);re=R.reaction_test(c,raw,rc)
  passed=all(v['weak_pass'] and v['stability_pass'] for v in result.values()) and all(v['pass'] for v in re.values())
  final=report(rc,geom,result,re,pre,certificate,time.monotonic()-t,time.process_time()-cpu,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source,'NUMERICAL_SYMMETRIC_RAW_REFERENCE_PASS__GENERAL_CLOTH_HOLD' if passed else 'HOLD')
  R.save_json(out,'evidence.json',final);print(final['status'],final['wall_s'])
 except Exception as e:
  R.save_json(out,'failure.json',{'status':'HOLD','stage':stage,'error':str(e),'old_HOLD_unchanged':True,'source_sha256':source,'plan_sha256':PLAN,'wall_s':time.monotonic()-t,'cpu_s':time.process_time()-cpu,'RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
  raise
if __name__=='__main__':main()
