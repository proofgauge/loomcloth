"""One independent narrow-strip gravity bend reference; planar inextensible proxy."""
from pathlib import Path
import hashlib,json,time,resource,math
import numpy as np
from scipy.integrate import solve_bvp,solve_ivp
from f4_unit import SIGMA,BW,BF,YW,YF
ROOT=Path(__file__).resolve().parent; REF=ROOT.parent
PLAN='36574c4cd0ace434f5cd9889c407db35738a3d3c19865b921c2e4bcb336a3c41'
FROZEN={'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'cusick-arclength/actual-n5/evidence.json':'6264c51289c61e7d7417d0f755950ba37706415f272e564a0526ea8e344cf908',
'cusick-ptc/actual-n5/evidence.json':'34432ad915dd4217dd46bd4d9ce2c8bc7ad34712ad40a8436c6a5327ec92938c',
'f4-elastica-strip/PLAN.md':PLAN}
L=.06; BWIDTH=.005; GRAV=9.81; BETA_SMALL=.02; ANG_TOL=1e-10; CAP=27.
G={n:np.polynomial.legendre.leggauss(n) for n in (32,64)}
GRID=np.linspace(0.,1.,257)
def ck(p,msg):
 if not bool(p):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lin_theta(beta,t):return beta*(1-(1-t)**3)/6
def lin_k(beta,t):return .5*beta*(1-t)**2

def quad(fun,a,b,n):
 a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float));nodes,wt=G[n]
 mid=(a+b)*.5;half=(b-a)*.5;t=mid[...,None]+half[...,None]*nodes
 ans=np.sum(fun(t)*wt,axis=-1)*half
 return ans

def full_evaluator(sol,reverse=False):
 def eval_(t):
  t=np.asarray(t,float);shape=t.shape
  if reverse:
   s=sol(1.-t.reshape(-1));return (math.pi/2-s[0].reshape(shape),s[1].reshape(shape))
  x=sol(t.reshape(-1));return x[0].reshape(shape),x[1].reshape(shape)
 return eval_

def bvp(beta,deadline):
 def fun(t,z):
  ck(time.monotonic()<deadline,'bvp CPU deadline');return np.vstack([z[1],-beta*(1-t)*np.cos(z[0])])
 def bc(a,b):return np.array([a[0],b[1]])
 t=np.linspace(0,1,65)
 if beta<=1.:guess=np.vstack([lin_theta(beta,t),lin_k(beta,t)])
 else:
  k=beta**(1/3);e=np.exp(-k*(t-.5*t*t));guess=np.vstack([math.pi/2*(1-e),math.pi/2*k*(1-t)*e])
 ans=solve_bvp(fun,bc,t,guess,tol=1e-10,max_nodes=4097,verbose=0)
 ck(ans.success,'BVP not converged: '+ans.message);ck(np.isfinite(ans.y).all(),'BVP finite state')
 check=np.linspace(0,1,1025);val=ans.sol(check);dval=ans.sol(check,1);f=fun(check,val);res=float(np.max(abs(dval-f)))
 # Analytic derivative extrema of the piecewise cubic theta interpolant.
 minima=[];maxima=[]
 for i,delta in enumerate(np.diff(ans.sol.x)):
  c0,c1,c2,_=ans.sol.c[:,i,0];pts=[0.,delta]
  if c0!=0:
   t0=-c1/(3*c0)
   if 0<t0<delta:pts.append(t0)
  vals=[3*c0*x*x+2*c1*x+c2 for x in pts];minima.append(min(vals));maxima.append(max(vals))
 min_der=float(min(minima));ck(min_der>=-ANG_TOL,'BVP cubic monotonicity unresolved')
 out=dict(nodes=len(ans.x),iterations=int(ans.niter),ode_residual_inf=res,bvp_report_max_rms=float(np.max(ans.rms_residuals)),cubic_theta_derivative_min=min_der,cubic_theta_derivative_max=float(max(maxima)))
 ck(res<=1e-7*max(1.,beta),'dense BVP ODE residual')
 return full_evaluator(ans.sol),out

def shoot(beta,deadline):
 neval=0
 def f(t,state):
  nonlocal neval;neval+=1
  ck(time.monotonic()<deadline,'shooting CPU deadline');return [state[1],beta*t*math.sin(state[0])]
 def hit(t,state):return state[0]-math.pi/2
 hit.terminal=True;hit.direction=1
 def iv(a,event):return solve_ivp(f,(0.,1.),[a,0.],method='DOP853',rtol=1e-11,atol=1e-13,max_step=1/32,events=hit if event else None,dense_output=not event)
 lo=0.;hi=math.pi/2;iters=0
 for it in range(64):
  mid=(lo+hi)/2
  if mid==lo or mid==hi:break
  z=iv(mid,True);ck(z.success and np.isfinite(z.y).all(),'shooting IVP failure');iters+=1
  crossed=bool(len(z.t_events[0]));
  if crossed:hi=mid
  else:
   ck(z.t[-1]==1. and z.y[0,-1]<math.pi/2,'shooting branch unresolved without event');lo=mid
  if hi-lo<=4e-15:break
 root=(lo+hi)/2;z=iv(root,False);ck(z.success and z.t[-1]==1. and np.isfinite(z.y).all(),'shooting final integration')
 ck(abs(z.y[0,-1]-math.pi/2)<=1e-9,'independent shooting endpoint error')
 return full_evaluator(z.sol,True),dict(bracket=[lo,hi],initial_angle_from_vertical=root,bisections=iters,nfev_all=neval,final_steps=len(z.t),final_clamp_error_rad=float(abs(z.y[0,-1]-math.pi/2)))

def metrics(fn,beta,EI,w,n=64):
 th,k=fn(GRID);dense=np.linspace(0,1,1025);td,kd=fn(dense);ck(np.isfinite(td).all() and np.isfinite(kd).all(),'finite solution')
 # Coordinate integrals independent of integrator states, same curve for shape/forces.
 def xx(t,ng=n):return L*quad(lambda s:np.cos(fn(s)[0]),0.,t,ng)
 def yy(t,ng=n):return L*quad(lambda s:np.sin(fn(s)[0]),0.,t,ng)
 x=xx(GRID);y=yy(GRID);x32=xx(GRID,32);y32=yy(GRID,32)
 ep=float(quad(lambda t:.5*fn(t)[1]**2-beta*(1-t)*np.sin(fn(t)[0]),0.,1.,n));ep32=float(quad(lambda t:.5*fn(t)[1]**2-beta*(1-t)*np.sin(fn(t)[0]),0.,1.,32))
 # Moment balance at every dense sample via independent quadrature of gravity moment.
 ki=beta*quad(lambda t:(1-t)*np.cos(fn(t)[0]),dense,1.,n);mr=float(np.max(abs(kd-ki)))
 # Vertical reaction in this angle-only BVP is reconstructed statically from distributed weight, not a solved translational DOF.
 weight=w*L;reaction=float(L*quad(lambda t:np.full_like(t,w),0.,1.,n));clamp=EI/L*float(k[0]);moment=float(w*L*quad(lambda t:xx(t),0.,1.,n))
 arc=float(L*quad(lambda t:np.hypot(np.cos(fn(t)[0]),np.sin(fn(t)[0])),0.,1.,n));speederr=float(np.max(abs(L*np.hypot(np.cos(td),np.sin(td))-L)))
 anglemin=float(td.min());anglemax=float(td.max());kmin=float(kd.min());bc0=float(abs(th[0]));bc1=float(abs(k[-1]));qerr=float(max(np.max(abs(x-x32)),np.max(abs(y-y32))));qe=abs(ep-ep32)
 clamp_err=abs(clamp-moment)/max(1e-30,abs(moment)) if beta>0 else abs(clamp-moment)
 m=dict(clamp_angle_error_rad=bc0,tip_derivative_error=bc1,rotation_min_rad=anglemin,rotation_max_rad=anglemax,theta_derivative_min=kmin,tip_theta_rad=float(th[-1]),tip_x_m=float(x[-1]),tip_y_m=float(y[-1]),max_curvature_m_inv=float(np.max(abs(kd))/L),integral_moment_equation_error=mr,arc_m=arc,speed_error_m=speederr,quad_coord_difference_m=qerr,quad_energy_dimensionless_diff=qe,energy_dimensionless=ep,energy_J=ep*EI/L,vertical_weight_N=weight,reconstructed_upward_reaction_N=reaction,reconstructed_reaction_rel=abs(reaction-weight)/max(1e-30,weight) if beta>0 else abs(reaction-weight),clamp_moment_Nm=clamp,integrated_gravity_moment_Nm=moment,moment_rel=clamp_err,tip_moment_Nm=EI/L*float(k[-1]),min_cos_theta=float(np.min(np.cos(td))),second_variation_dimless_lower=math.pi**2/4,scope='computed planar centreline, exact analytic arc construction; no physical finite shell or actual stretch')
 ck(bc0<=1e-9 and bc1<=1e-9 and mr<=1e-7*max(1.,beta),'BC/integral moment gate')
 ck(anglemin>=-ANG_TOL and anglemax<math.pi/2-ANG_TOL and kmin>=-ANG_TOL and m['min_cos_theta']>0,'monotone stable branch')
 ck(qerr<=max(1e-12,1e-7*L) and qe<=max(1e-12,1e-7*abs(ep)),'quadrature convergence')
 ck(speederr<=1e-12 and abs(arc-L)<=1e-12,'analytic arc speed')
 ck(m['reconstructed_reaction_rel']<=1e-6 and clamp_err<=1e-6 and abs(m['tip_moment_Nm'])<=EI/L*1e-9,'force/moment gate')
 ck(ep<0 if beta>0 else abs(ep)<=1e-12,'energy compared to flat')
 return m,np.stack([th,k,x,y])

def negative_controls():
 def dummy(theta,k,beta):
  t=GRID;integral=beta*quad(lambda s:(1-s)*np.cos(theta(s)),t,1,64)
  v=max(abs(theta(np.array([0.]))[0]),abs(k(np.array([1.]))[0]));r=float(np.max(abs(k(t)-integral)))
  return dict(bc_error=float(v),integral_residual=r,passed=bool(v<=1e-9 and r<=1e-7*max(1.,beta)))
 zero=lambda x:np.zeros_like(x)
 flat=dummy(zero,zero,0.);badflat=dummy(zero,zero,BETA_SMALL);clamp=dummy(lambda x:np.full_like(x,.01),zero,0.);tip=dummy(lambda x:.01*x,lambda x:np.full_like(x,.01),0.)
 ck(flat['passed'] and not any(a['passed'] for a in (badflat,clamp,tip)),'analytic positive/negative controls');return dict(flat_zero_load=flat,flat_under_gravity_bad=badflat,wrong_clamp=clamp,nonzero_tip_moment=tip)

def run(out):
 start=time.monotonic();cp0=time.process_time();deadline=start+CAP;out.mkdir(exist_ok=False);ev=dict(scope='F4 narrow strip 1D inextensible planar static numerical baseline only',plan_sha=sha(ROOT/'PLAN.md'),source_sha=sha(__file__),passed=False,stop_reason=None,cases=[]);samples=[];names=[]
 try:
  hashes={k:sha(REF/k) for k in FROZEN};ev['frozen']=hashes;ck(hashes==FROZEN,'frozen sources mismatch')
  ck((SIGMA,BW,BF)==(.1618,7.6e-6,3.9e-6),'F4 exact constants')
  ev['physical']=dict(sigma=SIGMA,Bwarp_Nm=BW,Bweft_Nm=BF,Ywarp_N_m=YW,Yweft_N_m=YF,L_m=L,b_m=BWIDTH,mline_kg_m=SIGMA*BWIDTH,mass_kg=SIGMA*BWIDTH*L,gravity_m_s2=GRAV,source='F4 direction measured low-load effective B and secant, geometry ours')
  ev['analytic_controls']=negative_controls()
  for name,B,Y,small in [('small_control',BW,YW,True),('warp',BW,YW,False),('weft',BF,YF,False)]:
   t0=time.monotonic();EI=B*BWIDTH;w=SIGMA*BWIDTH*GRAV;beta=w*L**3/EI
   if small:beta=BETA_SMALL;w=beta*EI/L**3
   row=dict(name=name,beta=float(beta),EI_Nm2=EI,line_weight_N_m=w,gravity_scale=w/(SIGMA*BWIDTH*GRAV),ideal_tension_only_extension_upper=w*L/(Y*BWIDTH),passed=False);ev['cases'].append(row)
   ba,tb=bvp(beta,deadline);row['collocation']=tb
   ma,pa=metrics(ba,beta,EI,w);row['collocation_metrics']=ma;samples.append(pa);names.append(name+'_collocation')
   sh,ts=shoot(beta,deadline);row['shooting']=ts;ms,ps=metrics(sh,beta,EI,w);row['shooting_metrics']=ms;samples.append(ps);names.append(name+'_shooting')
   ae=float(np.max(abs(pa[0]-ps[0])));ke=float(np.max(abs(pa[1]-ps[1])));xy=float(np.max(abs(pa[2:]-ps[2:])));mom=abs(ma['clamp_moment_Nm']-ms['clamp_moment_Nm'])/abs(ma['clamp_moment_Nm']);energy=abs(ma['energy_J']-ms['energy_J'])/abs(ma['energy_J'])
   row['independent_difference']=dict(theta_rad=ae,theta_t=ke,xy_m=xy,clamp_moment_rel=mom,energy_rel=energy);ck(ae<=1e-7 and xy<=1e-8 and mom<=1e-6 and energy<=1e-6,'independent BVP and shooting disagreement')
   if small:
    analytic=lin_theta(beta,GRID);thetaerr=float(np.max(abs(pa[0]-analytic))/(beta/6));tiperr=abs(ma['tip_theta_rad']-beta/6)/(beta/6);yerr=abs(ma['tip_y_m']/L-beta/8)/(beta/8)
    row['small_analytic']=dict(theta_max_rel=thetaerr,theta_tip_rel=tiperr,tip_y_rel=yerr,theory_theta_bound=beta**2/72,theory_y_bound=beta**2/54)
    ck(max(thetaerr,tiperr)<=beta**2/72+1e-8 and yerr<=beta**2/54+1e-8,'small load analytic remainder limit')
   row.update(passed=True,wall_s=time.monotonic()-t0);print('PASS',name,'beta',beta,'tip',ma['tip_y_m'],ma['tip_x_m'],'wall',row['wall_s'],flush=True)
  ck(time.monotonic()<deadline,'overall time cap');ev['passed']=True
 except Exception as ex:ev['stop_reason']=str(ex);ev['exception_type']=type(ex).__name__
 finally:
  ev.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cp0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  np.savez(out/'curves.npz',t=GRID,names=np.array(names),curves=np.array(samples));ev['curves_sha']=sha(out/'curves.npz');(out/'evidence.json').write_text(json.dumps(ev,allow_nan=False,indent=2)+'\n')
  print(json.dumps({k:ev[k] for k in ('passed','stop_reason','wall_s','cpu_s','maxrss_KiB')},ensure_ascii=False),flush=True)
if __name__=='__main__':run(ROOT/'actual')
