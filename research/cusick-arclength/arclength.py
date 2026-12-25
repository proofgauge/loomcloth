"""One bounded static force-root comparator; no production/mesh changes."""
from pathlib import Path
import hashlib,json,math,resource,time
import numpy as np
from geometry import mesh,topology,ExactGraphGuard,ck
from energy import setup,full,D
from f4_unit import YW,YF,GS,BW,BF,SIGMA
from static_run import proof,residual
from trust import free_idx,inject,flatten
ROOT=Path(__file__).resolve().parent; REF=ROOT.parent
EXPECTED={
 'cusick-trust/trust.py':'c6d01b0d21e0cf5ecbc6f989724d8ad3c1713227ec3ba364da6435d0b8b4a717',
 'cusick-trust/actual-n5/actual.npz':'1af2b7c9dd9a5da7d959bcda4f804f308f6264f7938490c639bb49d67420b681',
 'cusick-trust/actual-n5/evidence.json':'3742a465e539d6323333a776fb07c4e9699e94da1f22fbeec5b051b770909777',
 'cusick-n10/energy.py':'8e66ba5e90f2fc89ffa20bf35c0eaf117e6e23823a8410ff2c58a31799a40d0e',
 'cusick-n10/static_run.py':'61e69042b07af32882340b35517e59ab536968f15ea42bb91a52ac9dda820af7',
 'cusick-n10/geometry.py':'caf38eb07cc75b4217bb00e8b79f96cdef5c1581bfb8bf8acffdd1ddb1327f21',
 'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
 'material-f4-surrogate/f4_gradient.py':'1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f',
 'face-invariant-certificate/face_exact.py':'0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57',
 'sc9-exact-dyadic/dyadic_edges.py':'60f8a0fcb82a8c93018dccce348304d6ab22b416cb9f2682b254c9513c73bc80',
 'sc1-selfcontact/probe_sc1.py':'a84bf52e4698e95912f06309116dee3845e907e315d15fcb1ace44dc25825941',
 'sc5c-dykstra-interior-units/probe_sc5c_units.py':'ba11d070474a8e9b6cf838d347abbc255d38b9dd23942125748a4e8b19ad52a6',
 'b0-s2/probe_b0_loomcloth.py':'4c572eb90614b05912a202a5dce24543ac0ae7d0aaec0c02af66fcbd56824cb7',
 'tear.py':'d3668848de5ab4dca773a6ec57398ac62b45ad8e2f8e8730ebae08c0bab4bf3a',
 'cusick-arclength/PLAN.md':'deef104ed404a1a816567ea5fe99d6f130d25f358887040511c43dd0fc113702',
}
CAP=56.;LMAX=.25;MAX_SOLVES=32;HREF=.03;MAX_NODES=12;RTOL=1e-4;EPS=np.finfo(float).eps
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dot(a,b):return np.sum(a*b,axis=-1)
def mv(M,V):
 k,n,j=V.shape
 return (M@V.transpose(1,0,2).reshape(n,k*j)).reshape(n,k,j).transpose(1,0,2)
def basis(n,ids):
 v=np.zeros((len(ids),3*n));v[np.arange(len(ids)),ids]=1.
 return v.reshape(len(ids),3,n).transpose(0,2,1).copy()
def differentiate(p,d,V,with_H=True):
 """Forward derivative of energy and of frozen reverse gradient."""
 F,c,area=d['F'],d['c'],d['a'];x=p[F];DX=V[:,F]
 w=np.einsum('tid,ti->td',x,c[:,:,0]);q=np.einsum('tid,ti->td',x,c[:,:,1]);dw=np.einsum('ktid,ti->ktd',DX,c[:,:,0]);dq=np.einsum('ktid,ti->ktd',DX,c[:,:,1])
 lw=np.linalg.norm(w,axis=-1);lq=np.linalg.norm(q,axis=-1);nw=w/lw[:,None];nq=q/lq[:,None]
 dlw=dot(dw,nw);dlq=dot(dq,nq);dnw=(dw-dlw[:,:,None]*nw)/lw[:,None];dnq=(dq-dlq[:,:,None]*nq)/lq[:,None]
 C=dot(nw,nq);dC=dot(dnw,nq)+dot(nw,dnq);den=np.sqrt(1-C*C);ang=np.arcsin(C);dang=dC/den
 ck(np.all(lw>0) and np.all(lq>0) and np.all(abs(C)<.98), 'forward membrane domain')
 energy_derivative=np.sum(area*(YW*(lw-1)*dlw+YF*(lq-1)*dlq+GS*ang*dang),axis=1)
 M=d['Ds'];a,b=M[0]@p,M[1]@p;second=[M[i]@p for i in (2,3,4)];da,db=mv(M[0],V),mv(M[1],V);dsecond=[mv(M[i],V) for i in (2,3,4)]
 s=np.cross(a,b);rho=np.linalg.norm(s,axis=-1);ck(np.min(rho)>1e-8,'forward normal rank');n=s/rho[:,None]
 ds=np.cross(da,b)+np.cross(a,db);drho=dot(ds,n);dn=(ds-drho[:,:,None]*n)/rho[:,None]
 k=np.stack([dot(v,n) for v in second],axis=0);dk=np.stack([dot(dv,n)+dot(v,dn) for v,dv in zip(second,dsecond)],axis=0)
 wt=np.array([BW,4*D,BF])[:,None]*d['av'][None,:];mul=wt*k;dmul=wt[:,None,:]*dk
 energy_derivative+=np.sum(mul[:,None,:]*dk,axis=(0,2))
 if not with_H:return energy_derivative
 gw=(nq-C[:,None]*nw)/(lw*den)[:,None];gq=(nw-C[:,None]*nq)/(lq*den)[:,None]
 dgw=(dnq-dC[:,:,None]*nw-C[None,:,None]*dnw)/(lw*den)[None,:,None]-gw*(dlw/lw-C*dC/(den*den))[:,:,None]
 dgq=(dnw-dC[:,:,None]*nq-C[None,:,None]*dnq)/(lq*den)[None,:,None]-gq*(dlq/lq-C*dC/(den*den))[:,:,None]
 gw2=area[:,None]*(YW*(dlw[:,:,None]*nw+(lw-1)[:,None]*dnw)+GS*(dang[:,:,None]*gw+ang[:,None]*dgw))
 gq2=area[:,None]*(YF*(dlq[:,:,None]*nq+(lq-1)[:,None]*dnq)+GS*(dang[:,:,None]*gq+ang[:,None]*dgq))
 dg=np.zeros_like(V)
 for i in range(3):
  local=gw2*c[None,:,i,0,None]+gq2*c[None,:,i,1,None];np.add.at(dg.transpose(1,0,2),F[:,i],local.transpose(1,0,2))
 gn=sum(mul[i,:,None]*second[i] for i in range(3));dgn=sum(dmul[i,:,:,None]*second[i]+mul[i,:,None]*dsecond[i] for i in range(3))
 inn=dot(gn,n);dinn=dot(dgn,n)+dot(gn,dn);gs=(gn-n*inn[:,None])/rho[:,None]
 dgs=(dgn-dn*inn[:,None]-n*dinn[:,:,None])/rho[:,None]-gs*(drho/rho)[:,:,None]
 dga=np.cross(db,gs)+np.cross(b,dgs);dgb=np.cross(dgs,a)+np.cross(gs,da)
 dg+=mv(M[0].T,dga)+mv(M[1].T,dgb)
 for i in range(3):dg+=mv(M[i+2].T,dmul[i,:,:,None]*n+mul[i,:,None]*dn)
 return energy_derivative,dg

def independent_gradient(p,d,lam,ids):
 v=basis(d['N'],ids);return differentiate(p,d,v,False)+lam*9.81*np.sum(v[:,:,2]*d['m'],axis=1)
def fdh(p,d,lam,ids,delta,deadline):
 q=flatten(p,ids);K=len(ids);H=np.empty((K,K))
 for i in range(K):
  ck(time.monotonic()<deadline,'FD audit time cap');u=q.copy();v=q.copy();u[i]+=delta;v[i]-=delta
  a=flatten(full(inject(p,ids,u),d,lam)['gradient'],ids);b=flatten(full(inject(p,ids,v),d,lam)['gradient'],ids);H[:,i]=(a-b)/(u[i]-v[i])
 return H

def hessian(p,d,lam,ids,V,deadline,fd=False):
 ck(time.monotonic()<deadline,'analytic time cap');x=full(p,d,lam);grad=flatten(x['gradient'],ids)
 gh,dg=differentiate(p,d,V);gh+=lam*9.81*np.sum(V[:,:,2]*d['m'],axis=1)
 gf=float(np.max(abs(gh-grad)));ck(gf<1e-9,'forward/reverse energy derivative consistency')
 H=dg.transpose(0,2,1).reshape(len(ids),-1)[:,ids].T;ck(np.isfinite(H).all(),'finite Hessian')
 fro=float(np.linalg.norm(H,'fro'));skew=float(np.linalg.norm(H-H.T,'fro'));ck(skew/max(1e-12,fro)<1e-8,'analytic Hessian symmetry')
 Hs=.5*(H+H.T);ev,Q=np.linalg.eigh(Hs);op=float(max(abs(ev[0]),abs(ev[-1])));eigres=float(np.linalg.norm(Hs@Q[:,0]-ev[0]*Q[:,0]));roundfloor=64*EPS*op;eps_screen=10*max(skew,eigres,roundfloor)
 report=dict(forward_reverse_max_N=gf,asymmetry=skew/max(1e-12,fro),min_eigen_N_m=float(ev[0]),max_eigen_N_m=float(ev[-1]),eigen_residual_N_m=eigres,rounding_floor_N_m=roundfloor,analytic_resolution_screen_N_m=eps_screen)
 ck(np.all(np.isfinite(ev)),'finite eigenvalues')
 if fd:
  first=fdh(p,d,lam,ids,HREF*1e-6,deadline);second=fdh(p,d,lam,ids,HREF*.5e-6,deadline)
  e1=float(np.linalg.norm(Hs-first,2));e2=float(np.linalg.norm(Hs-second,2));ep=float(np.linalg.norm(first-second,2));err=max(e1,e2,ep)
  v=np.sin(np.arange(len(ids))*1.234+.7);v/=np.linalg.norm(v);q=flatten(p,ids);s=HREF*.5e-6
  a=flatten(full(inject(p,ids,q+s*v),d,lam)['gradient'],ids);b=flatten(full(inject(p,ids,q-s*v),d,lam)['gradient'],ids)
  hv=Hs@v;fdv=(a-b)/(2*s);mixed=float(np.linalg.norm(hv-fdv)/max(1e-12,np.linalg.norm(hv),np.linalg.norm(fdv)))
  eps_screen=10*max(err,skew,eigres,roundfloor)
  report.update(fd1_spectral_N_m=e1,fd2_spectral_N_m=e2,fd_pair_spectral_N_m=ep,fd_relative=err/max(1e-12,op),mixed_hvp_relative=mixed,fd_uncertainty_screen_N_m=eps_screen,resolved_positive=bool(ev[0]>eps_screen),scope='numerical resolution screen, not a formal interval bound')
  ck(err/max(1e-12,op)<=1e-5 and mixed<=1e-4,'two-scale independent derivative audit')
 return Hs,grad,report

def root_audit(p,d,lam):
 g=full(p,d,lam)['gradient'];gi=independent_gradient(p,d,lam,np.arange(d['N']*3)).reshape(3,d['N']).T
 w=lam*9.81*d['m'];f=np.zeros_like(p);f[:,2]=-w;react=gi[d['pins']];force=react.sum(0)+f.sum(0);torque=np.cross(p[d['pins']],react).sum(0)+np.cross(p,f).sum(0)
 res=residual(g,d,lam);ri=residual(gi,d,lam);W=float(w.sum());x=gi[~d['pins']];fg=float(np.linalg.norm(w[~d['pins']]));fr=float(np.linalg.norm(x)/fg);inf=float(np.max(abs(x)))
 fer=float(np.linalg.norm(force)/W);ter=float(np.linalg.norm(torque)/(W*.15));df=float(np.max(abs(g-gi)))
 return dict(old_normalized_residual=res,independent_old_normalized_residual=ri,free_l2_rel=fr,free_infinity_N=inf,free_infinity_limit_N=1e-5*W,weight_N=W,pin_reaction_N=react.sum(0).tolist(),force_balance_rel=fer,torque_balance_rel=ter,forward_vs_frozen_gradient_max_N=df,passes=bool(lam==LMAX and max(res,ri)<=.02 and ri<=RTOL and df<1e-9 and fr<=RTOL and inf<=1e-5*W and fer<=RTOL and ter<=RTOL))

def run(out):
 start=time.monotonic();cpu0=time.process_time();deadline=start+CAP;out.mkdir(exist_ok=False)
 ev=dict(scope='N5 modern F4 static numerical comparator only',accepted_nodes=[],trials=[],linear_solves=[],hessian_audits=[],stage_gates=[],timing_s=dict(derivatives=0.,linear=0.,proof=0.,independent=0.),plan_sha=sha(ROOT/'PLAN.md'),source_sha=sha(__file__),half_count=0,stop_reason=None,passed=False)
 states=[];state_lam=[];record=[];R=F=E=pins=d=None
 try:
  actual={k:sha(REF/k) for k in EXPECTED};ev['source_hashes']=actual;ck(actual==EXPECTED,'frozen source/old arrays hash mismatch')
  r,R,F,pins=mesh(5);E,meta=topology(r,F);d=setup(r,F,E,pins);G=ExactGraphGuard(F);ids=free_idx(d);free=~pins;V=basis(d['N'],ids);m=d['m'][free];M=float(m.sum());L=np.linalg.norm(R[E[:,1]]-R[E[:,0]],axis=1);A=d['a'];zweight=np.tile(np.sqrt(m/M)/HREF,3);gweight=np.tile(1./(9.81*np.sqrt(m*M)),3)
  rhs=np.zeros_like(R);rhs[:,2]=9.81*d['m'];drlambda=flatten(rhs,ids)*gweight;N=len(ids);zref=flatten(R,ids)*zweight
  ev.update(meta=meta,material=dict(SIGMA=SIGMA,YW=YW,YF=YF,GS=GS,BW=BW,BF=BF,D=D),material_array_sha=hashlib.sha256(np.concatenate([R.ravel(),d['m'],A,L]).tobytes()).hexdigest(),free_dof=N,coeff_note='same measured modern principal values and unmeasured mixed surrogate as old F4')
  old=np.load(REF/'cusick-trust/actual-n5/actual.npz',allow_pickle=False);oldj=json.loads((REF/'cusick-trust/actual-n5/evidence.json').read_text());ev['old']={k:oldj[k] for k in ('last_residual','ideal_weight','pin_reaction_N','wall_s')}
  ck(all(np.array_equal(a,b) for a,b in [(old['rest'],R),(old['faces'],F),(old['edges'],E),(old['mass'],d['m']),(old['pins'],np.flatnonzero(pins))]),'old F4 arrays not exact')
  rad=np.linalg.norm(r,axis=1);theta=np.arctan2(r[:,1],r[:,0]);seed=R.copy();seed[:,2]=-1e-5*(np.maximum(rad-.09,0)/.06)**2*(.9+.1*np.cos(3*theta));seed[pins]=R[pins];ck(np.array_equal(seed,old['positions'][1]),'old seed mismatch')
  def checkpoint(x,l,kind):
   states.append(x.copy());state_lam.append(float(l));record.append(kind);return len(states)-1
  def certified(a,b):
   t=time.monotonic();v=proof(a,b,R,F,E,L,A,pins,G,deadline);ev['timing_s']['proof']+=time.monotonic()-t;return v
  def calch(x,l,fd=False):
   t=time.monotonic();H,g,hm=hessian(x,d,l,ids,V,deadline,fd);ev['timing_s']['derivatives']+=time.monotonic()-t;return H,g,hm
  def lin(K,y,tag):
   ck(time.monotonic()<deadline,'linear deadline');ck(len(ev['linear_solves'])<MAX_SOLVES,'32 linear solve cap')
   t=time.monotonic();s=np.linalg.svd(K,compute_uv=False);cond=float(s[0]/s[-1]) if s[-1]>0 else None
   row=dict(tag=tag,condition=cond,minimum_singular=float(s[-1]),maximum_singular=float(s[0]),matrix_size=len(y));ev['linear_solves'].append(row)
   ck(s[-1]>64*EPS*len(y)*s[0] and np.isfinite(K).all() and np.isfinite(y).all(),'unresolved scaled Jacobian numerical rank')
   v=np.linalg.solve(K,y);err=float(np.linalg.norm(K@v-y)/max(1e-30,np.linalg.norm(y)));row['relative_linear_force_error']=err;ev['timing_s']['linear']+=time.monotonic()-t;ck(np.isfinite(v).all() and err<=1e-8,'linear algebra residual');return v
  def z_of(x,l):return np.r_[flatten(x,ids)*zweight-zref,l]
  def p_of(z):return inject(R,ids,(z[:-1]+zref)/zweight)
  def jac(H):return H*gweight[:,None]/zweight[None,:]
  def trial(a,b,l,kind):
   ix=checkpoint(b,l,kind);rec=dict(kind=kind,state_index=ix,lam=l);ev['trials'].append(rec)
   if not (0<=l<=LMAX and np.isfinite(b).all()):rec['rejected']='outside load/finite domain';return False,rec
   try:full(b,d,l)
   except ValueError as ex:rec['rejected']=str(ex);return False,rec
   pr=certified(a,b);rec['proof']=pr;return pr['passed'],rec
  def res_z(z,tangent,pred,fix):
   l=float(z[-1]);x=p_of(z);g=flatten(full(x,d,l)['gradient'],ids)*gweight;tail=float(l-LMAX) if fix else float(tangent@(z-pred));return np.r_[g,tail]
  H0,g0,hm0=calch(R,0.,True);ev['hessian_audits'].append(dict(at='flat convention verification',**hm0));ck(np.max(abs(g0))<=1e-9,'flat zero gravity not stationary');ck(hm0['resolved_positive'],'flat Hessian numerical smallest eigenvalue unresolved')
  checkpoint(R,0.,'old flat');ok,rec=trial(R,seed,0.,'old exact seed');ck(ok,'old seed geometry proof');rec['accepted']=True;p=seed.copy();lam=0.
  for it in range(6):
   H,g,hm=calch(p,0.);ev['hessian_audits'].append(dict(at='zero-load corrector',iteration=it,**hm))
   if np.max(abs(g))<=1e-9:break
   v=lin(jac(H),-g*gweight,'zero-load correction');z=z_of(p,0.);solved=False
   for half in range(3):
    if half:ck(ev['half_count']<2,'global correction halving cap');ev['half_count']+=1
    zz=z.copy();zz[:-1]+=v*(2.**-half);q=p_of(zz);ok,rec=trial(p,q,0.,'zero-load correction')
    if ok and np.linalg.norm(flatten(full(q,d,0.)['gradient'],ids)*gweight)<np.linalg.norm(g*gweight):rec['accepted']=True;p=q;solved=True;break
    rec['rejected']='proof or residual merit'
   ck(solved,'zero load correction cannot accept')
  else:ck(False,'zero load corrector cap')
  H,g,hm=calch(p,0.,True);ev['hessian_audits'].append(dict(at='zero-load stationary seed',**hm));ck(hm['resolved_positive'] and np.max(abs(g))<=1e-9,'initial stationary/root resolution')
  ev['accepted_nodes'].append(dict(lam=lam,state_index=checkpoint(p,lam,'stationary load root'),absolute_inf_N=float(np.max(abs(g)))))
  z=z_of(p,lam);T=None;stride=None
  for stage in range(MAX_NODES):
   ck(time.monotonic()<deadline,'stage deadline');H,g,hm=calch(p,lam);ev['hessian_audits'].append(dict(at='stationary tangent',stage=stage,**hm));ck(hm['min_eigen_N_m']>hm['analytic_resolution_screen_N_m'],'stationary discrete branch stability unresolved')
   row=np.r_[np.zeros(N),1.] if T is None else T;K=np.block([[jac(H),drlambda[:,None]],[row[None,:]]]);Tnew=lin(K,np.r_[np.zeros(N),1.],'path tangent');Tnew/=np.linalg.norm(Tnew)
   ck(Tnew[-1]>0 and (T is None or Tnew@T>0),'load fold/branch flip');T=Tnew
   tangentmax=float(np.max(np.linalg.norm((T[:-1]/zweight).reshape(3,-1).T,axis=1)));ck(tangentmax>0 and math.isfinite(tangentmax),'invalid tangent displacement')
   if stride is None:stride=min((LMAX/8)/T[-1],.1*float(L.min())/tangentmax);ev['fixed_initial_stride']=float(stride)
   fix=bool(z[-1]+stride*T[-1]>=LMAX);ss=(LMAX-z[-1])/T[-1] if fix else stride;pred=z+ss*T
   if fix:pred[-1]=LMAX
   q=p_of(pred);l=float(pred[-1]);ok,rec=trial(p,q,l,'path predictor');ck(ok,'predictor proof failed');rec['accepted_search']=True
   prevroot=p.copy();current=pred.copy();pc=q.copy();complete=False
   for it in range(6):
    rr=res_z(current,T,pred,fix);l=float(current[-1]);rn=float(np.linalg.norm(rr));progress=float(np.linalg.norm(rr[:-1]));tail=float(abs(rr[-1]));ev['stage_gates'].append(dict(stage=stage,iteration=it,lam=l,residual_norm=rn,scaled_free_residual=progress,arc_residual=tail,fixed_final_load=fix))
    if ((not fix or l==LMAX) and progress<=RTOL*l and tail<=1e-10):complete=True;break
    H,g,hm=calch(pc,l);ev['hessian_audits'].append(dict(at='path corrector',stage=stage,iteration=it,**hm));K=np.block([[jac(H),drlambda[:,None]],[(np.r_[np.zeros(N),1.] if fix else T)[None,:]]]);dz=lin(K,-rr,'arc force corrector')
    success=False
    for half in range(3):
     if half:ck(ev['half_count']<2,'global correction halving cap');ev['half_count']+=1
     tt=current+(2.**-half)*dz
     if fix:ck(abs(float(dz[-1]))<=1e-12,'fixed lambda corrector linear residual');tt[-1]=LMAX
     qt=p_of(tt);lt=float(tt[-1]);ok,rec=trial(pc,qt,lt,'arc correction')
     if ok and np.linalg.norm(res_z(tt,T,pred,fix))<rn:rec['accepted_search']=True;current=tt;pc=qt;success=True;break
     rec['rejected']='proof or joint residual merit'
    ck(success,'bounded corrector trial rejected')
   ck(complete,'6 corrector evaluations cap')
   l=float(current[-1]);pnew=pc.copy();ck(l>lam and l<=LMAX,'nonmonotone accepted load');whole=certified(prevroot,pnew);ck(whole['passed'],'whole equilibrium chord proof');root_idx=checkpoint(pnew,l,'stationary load root')
   ev['accepted_nodes'].append(dict(lam=l,state_index=root_idx,old_normalized_residual=residual(full(pnew,d,l)['gradient'],d,l),whole_chord=whole));p=pnew;z=current;lam=l
   if fix:
    ck(lam==LMAX,'final lambda exact');H,g,hm=calch(p,lam,True);ev['hessian_audits'].append(dict(at='final discrete stability',**hm));t=time.monotonic();qa=root_audit(p,d,lam);ev['timing_s']['independent']+=time.monotonic()-t;ev['final_force_audit']=qa
    ck(hm['resolved_positive'] and qa['passes'],'final force/derivative/stability gate');ev['passed']=True;break
   print('ROOT',stage,'lambda',lam,'residual',ev['accepted_nodes'][-1]['old_normalized_residual'],'wall',time.monotonic()-start,flush=True)
  ck(ev['passed'],'12 load node cap')
 except Exception as ex:
  ev['stop_reason']=str(ex);ev['exception_type']=type(ex).__name__
 finally:
  ev.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,completed_nodes=len(ev['accepted_nodes']),linear_solve_count=len(ev['linear_solves']))
  if R is not None:
   np.savez(out/'actual.npz',rest=R,faces=F,edges=E,pins=np.flatnonzero(pins),mass=d['m'],positions=np.array(states),lambdas=np.array(state_lam),kind=np.array(record));ev['actual_sha256']=sha(out/'actual.npz')
  (out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n')
  print(json.dumps({k:ev[k] for k in ('passed','stop_reason','wall_s','completed_nodes','linear_solve_count','half_count')}),flush=True)
if __name__=='__main__':run(ROOT/'actual-n5')
