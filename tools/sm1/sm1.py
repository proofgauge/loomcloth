"""Small analytical same-increment constrained quadratic comparison, not cloth."""
from itertools import combinations
import numpy as np, math
H=1/144
ALPHA=(1-.97)/.97*2e-6
GUARD=.002001
RESPONSE=.00225
TOL=1e-10
def require(q,m):
 if not q:raise ValueError(m)
def solve(m,w,J,c,alpha,E,e,G,b):
 m=np.asarray(m,float);w=np.asarray(w,float);n=len(m)
 J=np.asarray(J,float).reshape(-1,n);c=np.asarray(c,float);alpha=np.asarray(alpha,float)
 E=np.asarray(E,float).reshape(-1,n);e=np.asarray(e,float)
 G=np.asarray(G,float).reshape(-1,n);b=np.asarray(b,float)
 require(np.all(m>0) and np.all(alpha>0) and all(np.isfinite(x).all() for x in (m,w,J,c,alpha,E,e,G,b)),"finite positive material")
 require(n<=2 and len(G)<=4,"bounded analytic fixtures only")
 A=np.diag(m)+H*H*J.T@(J/alpha[:,None]);rhs=m*w-H*J.T@(c/alpha)
 choices=[]
 # Exact active-set enumeration for these small teaching fixtures. No
 # pseudoinverse that could silently accept an inconsistent equality.
 for k in range(len(G)+1):
  for ids in combinations(range(len(G)),k):
   i=np.array(ids,dtype=int);M=np.vstack((E,G[i]));v=np.concatenate((e,b[i]))
   K=np.block([[A,-M.T],[M,np.zeros((len(M),len(M)))]]);r=np.concatenate((rhs,v))
   try:x=np.linalg.solve(K,r)
   except np.linalg.LinAlgError:continue
   u=x[:n];lh=x[n:n+len(E)];mu=np.zeros(len(G));mu[i]=x[n+len(E):]
   station=m*(u-w)+H*J.T@((c+H*J@u)/alpha)-E.T@lh-G.T@mu
   gap=G@u-b
   err=max(float(np.max(abs(station),initial=0.)),float(np.max(abs(E@u-e),initial=0.)),float(np.max(abs(mu*gap),initial=0.)))
   if err<=TOL and np.min(gap,initial=0.)>=-TOL and np.min(mu,initial=0.)>=-TOL:
    objective=.5*np.sum(m*(u-w)**2)+.5*np.sum((c+H*J@u)**2/alpha)
    choices.append((float(objective),u,lh,mu,err,gap))
 if not choices:return {"status":"HOLD","reason":"no certified feasible active set"}
 objective,u,lh,mu,err,gap=min(choices,key=lambda x:x[0])
 delta=H*J@u;dK=.5*np.sum(m*(u*u-w*w));dU=.5*np.sum(((c+delta)**2-c*c)/alpha)
 metric=.5*np.sum(m*(u-w)**2);mat_diss=.5*np.sum(delta*delta/alpha)
 # This fixture uses fixed material anchors. Contact moving pin work=mu*b;
 # hard equality target work=l_h*e. Nonzero hard initial residual recorded.
 contact_work=float(mu@b);hard_work=float(lh@e)
 energy_error=float(dK+dU+metric+mat_diss-contact_work-hard_work)
 require(abs(energy_error)<=TOL,"affine passive work accounting")
 return dict(status="PASS",u=u.tolist(),lambda_h=lh.tolist(),mu=mu.tolist(),gap=gap.tolist(),kkt_residual=err,
             kinetic_delta_J=float(dK),material_delta_J=float(dU),metric_dissipation_J=float(metric),material_dissipation_J=float(mat_diss),
             contact_work_J=contact_work,hard_rhs_work_J=hard_work,energy_residual_J=energy_error,objective_J=objective)
def units():
 a=.01;k=H*H/ALPHA;results=[]
 def case(name,m,w,J,G,b,expected,mu_expected,E=(),e=()):
  x=solve(m,w,J,[0.]*len(J),[ALPHA]*len(J),E,e,G,b)
  y=solve(m,w,J,[0.]*len(J),[ALPHA]*len(J),E,e,G,b)
  require(x==y,"deterministic unit output")
  if expected is None:require(x["status"]=="HOLD","contradiction must not be accepted")
  else:
   require(x["status"]=="PASS" and np.max(abs(np.asarray(x["u"])-expected),initial=0.)<=TOL and np.max(abs(np.asarray(x["mu"])-mu_expected),initial=0.)<=TOL,"analytic solution "+name)
  results.append(dict(name=name,result=x))
 case("no_contact",[1],[-a],[[1]],[],[],[-a/(1+k)],[])
 case("stationary_active",[1],[-a],[[1]],[[1]],[0],[0],[a])
 case("separating",[1],[a],[[1]],[[1]],[0],[a/(1+k)],[0])
 case("moving_wall",[1],[-a],[[1]],[[1]],[a],[a],[(2+k)*a])
 u2=-2*a/(2+k)
 case("two_mass_coupled_wall",[1,2],[-2*a,-a],[[-1,1]],[[1,0]],[0],[0,u2],[2*a-k*u2])
 case("free_mutual_contact",[1,2],[a,-a],[[-1,1]],[[-1,1]],[0],[-a/3,-a/3],[4*a/3])
 case("hard_wall_contradiction",[1],[-a],[],[[1]],[a],None,None,E=[[1]],e=[0])
 # gap-aware teaching controls at same old hard/soft distances. Contact
 # affine row is not an exact curved-geometry/finite feature proof.
 gap=.0021;bound=-(gap-GUARD)/H;u0=-a/(1+k)
 require(u0>bound and gap+H*u0>GUARD,"gap-aware no-contact geometric control")
 case("gap_aware_safe_approach",[1],[-a],[[1]],[[1]],[bound],[u0],[0])
 # Strong closing would cross the guard; only the affine bound is
 # active. Endpoint equals guard algebraically, so explicitly not CCD pass.
 strong=(1+k)*bound-a # analytically derived active control, not measured cloth speed
 case("gap_aware_active_bound",[1],[strong],[[1]],[[1]],[bound],[bound],[a])
 # Same algebraic hard RHS can mean artificial initial residual work OR
 # prescribed pin work. Keep them explicitly distinct before real data.
 hard=solve([1],[0],[],[],[],[[1]],[a],[],[])
 require(hard["status"]=="PASS" and abs(hard["u"][0]-a)<=TOL and abs(hard["lambda_h"][0]-a)<=TOL,"active hard residual fixture")
 c0=-H*a;wh=-hard["lambda_h"][0]*c0/H
 require(abs(wh-hard["hard_rhs_work_J"])<=TOL and abs(wh-a*a)<=TOL,"hard residual work split")
 results.append(dict(name="hard_active_initial_residual",result=hard,W_hard_residual_J=wh,W_pin_J=0.))
 wp=hard["lambda_h"][0]*a
 require(abs(wp-hard["hard_rhs_work_J"])<=TOL,"hard pin work split")
 results.append(dict(name="hard_active_moving_pin",result=hard,W_hard_residual_J=0.,W_pin_J=wp))
 # Move the wall while there is still positive initial geometric gap.
 wall=a;moving_bound=wall+bound;w=(1+k)*moving_bound-a
 moving=solve([1],[w],[[1]],[0.],[ALPHA],[],[],[[1]],[moving_bound])
 require(moving["status"]=="PASS" and abs(moving["u"][0]-moving_bound)<=TOL and abs(moving["mu"][0]-a)<=TOL,"gap-aware moving wall fixture")
 wp=moving["mu"][0]*wall;wg=moving["mu"][0]*bound
 require(wg<0 and abs(wp+wg-moving["contact_work_J"])<=TOL,"separate moving pin and closure work")
 results.append(dict(name="gap_aware_moving_wall",result=moving,W_pin_J=wp,W_gap_dissipation_J=wg))
 return dict(passed=True,h=H,alpha=ALPHA,kappa=k,guard_m=GUARD,response_m=RESPONSE,results=results,
             scope="analytic affine teaching fixtures; no actual cloth/contact path proof or method adoption")
