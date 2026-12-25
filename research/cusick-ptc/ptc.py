"""Fixed lambda=.025 isolated numerical equilibrium feasibility, no physical time."""
from pathlib import Path
import json,time,resource,hashlib,math
import numpy as np
from scipy.linalg import eigh
from geometry import mesh,topology,ExactGraphGuard,ck
from energy import setup,full,curvature,D as BEND_MIX
from f4_gradient import membrane
from f4_unit import SIGMA,YW,YF,GS,BW,BF
from static_run import proof,residual
from trust import free_idx,flatten,inject
import arclength as A
ROOT=Path(__file__).resolve().parent; REF=ROOT.parent
PLAN='9fa7847d33b59f4fd2c01437f284f5ce3c9aeccc69cf6ca4214a080d662779e0'
FROZEN={**A.EXPECTED,'cusick-arclength/arclength.py':'9091b79281c38718be71989c7cf1bdb2c39d77a44af700b6933d134ccdef42b0',
'cusick-arclength/actual-n5/actual.npz':'af3d077fb07b5c3f1c8ee003dc1b999604e0986c383d9493ecac89e6759d8985',
'cusick-arclength/actual-n5/evidence.json':'6264c51289c61e7d7417d0f755950ba37706415f272e564a0526ea8e344cf908',
'cusick-arclength/RESULT.md':'6fadb3d5c92043a42f09f25f945101103d4fce1f59d4edd23f3430bf8d42b80e',
'cusick-ptc/PLAN.md':PLAN}
LAM=.025;CAP=56.;MAX=32;RTOL=1e-4;EPS=np.finfo(float).eps

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(out):
 start=time.monotonic();cpu0=time.process_time();deadline=start+CAP;out.mkdir(exist_ok=False)
 ev=dict(scope='Only fixed lambda=.025 F4 same-objective numerical root',lam=LAM,plan_sha=sha(ROOT/'PLAN.md'),source_sha=sha(__file__),stop_reason=None,passed=False,linear_solves=[],hessian_audits=[],pseudosteps=[],probes=[],rejections=0,timing_s=dict(derivatives=0.,linear=0.,geometry_proof=0.,eigen=0.,independent=0.))
 states=[];kinds=[];accepted=[];R=F=E=pins=d=p0=p=None
 try:
  hashes={k:sha(REF/k) for k in FROZEN};ev['frozen_hashes']=hashes;ck(hashes==FROZEN,'source/old-evidence hash mismatch')
  r,R,F,pins=mesh(5);E,meta=topology(r,F);d=setup(r,F,E,pins);G=ExactGraphGuard(F);L=np.linalg.norm(R[E[:,1]]-R[E[:,0]],axis=1);area=d['a'];ids=free_idx(d);V=A.basis(d['N'],ids);free=~pins;m=d['m'][free];M=float(m.sum());qw=np.tile(np.sqrt(m/M)/A.HREF,3);gw=np.tile(1/(9.81*np.sqrt(m*M)),3)
  old=np.load(REF/'cusick-arclength/actual-n5/actual.npz',allow_pickle=False);prev=json.loads((REF/'cusick-arclength/actual-n5/evidence.json').read_text());ix=prev['accepted_nodes'][0]['state_index'];ck(ix==5 and old['lambdas'][ix]==0. and prev['completed_nodes']==1 and not prev['passed'],'old zero-root identity')
  ck(all(np.array_equal(x,y) for x,y in ((R,old['rest']),(F,old['faces']),(E,old['edges']),(d['m'],old['mass']),(np.flatnonzero(pins),old['pins']))),'old physical arrays mismatch')
  p0=old['positions'][ix].copy();p=p0.copy();ck(np.array_equal(p0[pins],R[pins]) and np.max(abs(full(p0,d,0.)['gradient'][free]))<=1e-9,'zero load actual root not fixed')
  ev.update(meta=meta,free_dof=len(ids),start_zero_root_sha=hashlib.sha256(p0.tobytes()).hexdigest(),material=dict(SIGMA=SIGMA,YW=YW,YF=YF,GS=GS,BW=BW,BF=BF,D=BEND_MIX),material_array_sha=hashlib.sha256(np.concatenate([R.ravel(),d['m'],area,L]).tobytes()).hexdigest(),previous_A_scope='none at positive load accepted; .025 not same-load comparison with .25 trust')
  ck(ev['material_array_sha']==prev['material_array_sha'],'old material byte identity')
  def save_shape(q,kind):states.append(q.copy());kinds.append(kind);return len(states)-1
  accepted.append(save_shape(p,'exact zero-root seed at fixed load .025'))
  def rr(q):return flatten(full(q,d,LAM)['gradient'],ids)*gw
  def jmatrix(H):return H*gw[:,None]/qw[None,:]
  def calch(q,fd=False,where=''):
   t=time.monotonic();H,g,hm=A.hessian(q,d,LAM,ids,V,deadline,fd);ev['timing_s']['derivatives']+=time.monotonic()-t;ev['hessian_audits'].append(dict(at=where,**hm));J=jmatrix(H);ck(np.linalg.norm(J-J.T,'fro')/np.linalg.norm(J,'fro')<1e-8,'mass-coordinate Jacobian symmetry');return J,g*gw,hm
  def lin(K,y,kind):
   ck(time.monotonic()<deadline and len(ev['linear_solves'])<MAX,'32 solve or time cap')
   t=time.monotonic();sv=np.linalg.svd(K,compute_uv=False);item=dict(kind=kind,condition=float(sv[0]/sv[-1]) if sv[-1]>0 else None,min_singular=float(sv[-1]),max_singular=float(sv[0]),matrix_size=len(y));ev['linear_solves'].append(item);ck(sv[-1]>64*EPS*len(y)*sv[0] and np.isfinite(K).all() and np.isfinite(y).all(),'unresolved numerical rank')
   x=np.linalg.solve(K,y);err=float(np.linalg.norm(K@x-y)/max(1e-30,np.linalg.norm(y)));item['relative_linear_residual']=err;ev['timing_s']['linear']+=time.monotonic()-t;ck(np.isfinite(x).all() and err<=1e-8,'true linear residual');return x
  def shift(q,z):return inject(q,ids,flatten(q,ids)+z/qw)
  def valid(a,b):
   if not np.isfinite(b).all():return dict(passed=False,reason='nonfinite')
   try:full(b,d,LAM)
   except ValueError as ex:return dict(passed=False,reason=str(ex))
   t=time.monotonic();pr=proof(a,b,R,F,E,L,area,pins,G,deadline);ev['timing_s']['geometry_proof']+=time.monotonic()-t;return pr
  def audit(q):
   t=time.monotonic();a=A.root_audit(q,d,LAM);a.pop('passes')
   a['passes_fixed_025']=bool(max(a['old_normalized_residual'],a['independent_old_normalized_residual'])<=RTOL and a['forward_vs_frozen_gradient_max_N']<1e-9 and a['free_l2_rel']<=RTOL and a['free_infinity_N']<=a['free_infinity_limit_N'] and a['force_balance_rel']<=RTOL and a['torque_balance_rel']<=RTOL)
   ev['timing_s']['independent']+=time.monotonic()-t;return a
  J0,g0,hm0=calch(p,False,'initial exact zero root under fixed lambda');hprev=[x for x in prev['hessian_audits'] if x['at']=='zero-load stationary seed'][0];ck(hprev['resolved_positive'] and hm0['min_eigen_N_m']>hprev['fd_uncertainty_screen_N_m'] and abs(hprev['min_eigen_N_m']-hm0['min_eigen_N_m'])<=1e-12,'same D initial FD safety not resolved')
  D=.5*(J0+J0.T);chol=np.linalg.cholesky(D);ds=np.linalg.eigvalsh(D);ck(ds[0]>64*EPS*ds[-1] and np.isfinite(chol).all(),'D positivity/rank');ev['D']=dict(min_eigen=float(ds[0]),max_eigen=float(ds[-1]),condition=float(ds[-1]/ds[0]),cholesky_relative=float(np.linalg.norm(chol@chol.T-D,'fro')/np.linalg.norm(D,'fro')),sha256=hashlib.sha256(D.tobytes()).hexdigest(),old_two_FD_screen=hprev['fd_uncertainty_screen_N_m'])
  r0=float(np.linalg.norm(g0));ev['initial_scaled_residual']=r0;ck(r0>0 and math.isfinite(r0),'initial residual')
  dn=lin(J0,-g0,'one initial Newton direction for probe only');mx=float(np.max(np.linalg.norm((dn/qw).reshape(3,-1).T,axis=1)));ck(mx>0 and math.isfinite(mx),'initial direction degenerate');eps=min(1/1024,.001*float(L.min())/mx);ck(eps>0,'probe step')
  gp=[]
  for sign in (1,-1):
   probe=shift(p,sign*eps*dn);ix=save_shape(probe,'direction probe unpublished');pr=valid(p,probe);ev['probes'].append(dict(state_index=ix,sign=sign,proof=pr));ck(pr['passed'],'direction probe geometry/domain');gp.append(rr(probe))
  b=float(np.linalg.norm(gp[0]+gp[1]-2*g0)/(eps*eps));ck(math.isfinite(b),'initial nonlinear probe')
  alpha=min(.5,.1*float(L.min())/mx,.5*r0/b if b>0 else .5);tau=alpha/(1-alpha);ev['initial_tau']=dict(tau=tau,alpha=alpha,epsilon=eps,Newton_max_node_m=mx,probe_quadratic_norm=b,initial_approx_model_defect_ratio=float(.5*alpha*alpha*b/r0),initial_predicted_linear_residual_reduction_fraction=alpha)
  ck(math.isfinite(tau) and tau>0,'initial pseudo time')
  for step in range(MAX):
   ck(time.monotonic()<deadline,'time cap before step');J,g,hm=calch(p,False,'pseudo-step '+str(step));rn=float(np.linalg.norm(g));
   if rn<=RTOL*LAM:
    Jf,gf,hmf=calch(p,True,'final true static stability');qa=audit(p);ev['final_force']=qa;ck(hmf['resolved_positive'] and qa['passes_fixed_025'],'strict actual final force/stability gate');ev['passed']=True;break
   # Generalized spectrum of symmetric J versus fixed SPD D, no new physical parameter.
   t=time.monotonic();nu=eigh(.5*(J+J.T),D,eigvals_only=True,check_finite=True);ev['timing_s']['eigen']+=time.monotonic()-t;ck(np.isfinite(nu).all(),'generalized eigenvalue inspection')
   nm=float(nu[0]);nM=float(nu[-1]);tcap=min(1e6,.5/(-nm) if nm<0 else 1e6);tau=min(tau,tcap);successful=False
   for attempt in range(2):
    ck(time.monotonic()<deadline and tau>0 and math.isfinite(tau),'pseudo time finite and bounded');shifted=nm+1/tau;ck(shifted>64*EPS*max(abs(nm),1/tau),'generalized shifted numerical positivity unresolved')
    delta=lin(J+D/tau,-g,'fixed load PTC displacement');q=shift(p,delta);ix=save_shape(q,'PTC trial');rec=dict(step=step,attempt=attempt,state_index=ix,tau=tau,current_scaled_residual=rn,nu_min=nm,nu_max=nM,tau_cap=tcap,shifted_generalized_min=shifted,max_step_m=float(np.max(np.linalg.norm(q-p,axis=1))));ev['pseudosteps'].append(rec)
    pr=valid(p,q);rec['proof']=pr;new=None
    if pr['passed']:
     new=float(np.linalg.norm(rr(q)));rec['trial_scaled_residual']=new
     if math.isfinite(new) and new<=2*rn and not np.array_equal(q,p):
      rec['accepted']=True;accepted.append(ix);p=q;successful=True
      if new>0:tau=min(1e6,tau*rn/new)
      rec['next_SER_tau']=tau;break
    rec['rejected']='geometry/domain, residual growth>2, or unrepresentable increment';ev['rejections']+=1
    ck(ev['rejections']<=2,'global two rejection cap');ck(attempt==0,'single local retry exhausted')
    tau*=min(.5,rn/new) if new is not None and math.isfinite(new) and new>0 else .5
   ck(successful,'no accepted PTC increment')
   if step%8==0:print('PTC',step,'r',new/LAM,'tau',tau,'wall',time.monotonic()-start,flush=True)
   if len(ev['linear_solves'])>=MAX:
    # At cap, evaluate root without further displacement solves.
    if new<=RTOL*LAM:
     Jf,gf,hmf=calch(p,True,'final true static stability at cap');qa=audit(p);ev['final_force']=qa;ck(hmf['resolved_positive'] and qa['passes_fixed_025'],'strict actual final force/stability gate');ev['passed']=True
    break
  ck(ev['passed'],'32 solve cap without actual force root')
 except Exception as ex:
  ev['stop_reason']=str(ex);ev['exception_type']=type(ex).__name__
 finally:
  if p is not None and d is not None:
   try:
    ck(time.monotonic()<deadline,'diagnostic time cap');qa=audit(p);em,gm,cons,_=membrane(p,F,d['a'],d['c'],True);eb,gb,k=curvature(p,d);q=full(p,d,LAM);q.pop('gradient');ev['last_diagnostic']=dict(force=qa,energy=q,membrane_force_scaled=float(np.linalg.norm(flatten(gm,ids)*gw)),bend_force_scaled=float(np.linalg.norm(flatten(gb,ids)*gw)),sag_m=float(-p[:,2].min()),last_state_index=accepted[-1])
   except Exception as ex:ev['diagnostic_hold']=str(ex)
  ev.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,linear_solve_count=len(ev['linear_solves']),accepted_count=max(0,len(accepted)-1))
  if R is not None:
   np.savez(out/'actual.npz',rest=R,faces=F,edges=E,pins=np.flatnonzero(pins),mass=d['m'],positions=np.array(states),kind=np.array(kinds),accepted=np.array(accepted),lam=np.float64(LAM));ev['actual_sha256']=sha(out/'actual.npz')
  (out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n');print(json.dumps({k:ev[k] for k in ('passed','stop_reason','wall_s','linear_solve_count','accepted_count','rejections')}),flush=True)
if __name__=='__main__':run(ROOT/'actual-n5')
