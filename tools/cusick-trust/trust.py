"""Bounded spectral trust-region research comparator, original implementation."""
from pathlib import Path
import time,math,json,hashlib
import numpy as np
from geometry import mesh,topology,ExactGraphGuard,ck
from energy import setup,full
from static_run import proof,residual
ROOT=Path(__file__).parent
def free_idx(d):
 N=d["N"];f=np.flatnonzero(~d["pins"])
 return np.concatenate([f+i*N for i in range(3)])
def inject(p,ids,z):
 q=p.T.copy();q.ravel()[ids]=z;return q.T.copy()
def flatten(g,ids):return g.T.ravel()[ids]
def hessian(p,d,lam,h,deadline):
 ids=free_idx(d);x=p.T.ravel()[ids].copy();n=len(ids);H=np.empty((n,n));step=1e-6*h
 for i in range(n):
  ck(time.monotonic()<deadline,"Hessian time cap")
  a=x.copy();b=x.copy();a[i]+=step;b[i]-=step
  ga=flatten(full(inject(p,ids,a),d,lam)["gradient"],ids)
  gb=flatten(full(inject(p,ids,b),d,lam)["gradient"],ids)
  H[:,i]=(ga-gb)/(a[i]-b[i])
 scale=max(1e-12,np.linalg.norm(H,ord="fro"))
 asym=float(np.linalg.norm(H-H.T,ord="fro")/scale);ck(asym<1e-5,"finite derivative Hessian asymmetry")
 H=.5*(H+H.T)
 # Deterministic independent mixed-direction check at half step.
 v=np.sin(np.arange(n)*1.234+0.7);v/=np.linalg.norm(v);a=x+.5*step*v;b=x-.5*step*v
 ga=flatten(full(inject(p,ids,a),d,lam)["gradient"],ids);gb=flatten(full(inject(p,ids,b),d,lam)["gradient"],ids)
 Hv=(ga-gb)/step;hv=H@v
 err=float(np.linalg.norm(Hv-hv)/max(1e-12,np.linalg.norm(Hv),np.linalg.norm(hv)));ck(err<1e-4,"Hessian-vector independent audit")
 return H,dict(asymmetry=asym,directional_relative_err=err,fd_step_m=step,n_free_dof=n)
def eig_model(H,g):
 lam,Q=np.linalg.eigh(H);return lam,Q,Q.T@g
def subproblem(model,H,g,radius):
 lam,Q,z=model;n=len(lam);ck(radius>0,"nonpositive trust radius")
 # Handle a regular interior Newton solution, then PSD spectral endpoint
 # including the hard case, or the positive-shift secular root.
 scale=max(1.,float(np.max(abs(lam))));eps=32*np.finfo(float).eps*scale
 shift0=max(0.,-float(lam[0]));den=lam+shift0;null=abs(den)<=eps
 c=np.zeros(n);good=~null;c[good]=-z[good]/den[good]
 null_force=float(np.linalg.norm(z[null]))
 if shift0==0 and not np.any(null) and np.linalg.norm(c)<=radius:
  shift=0.;kind="interior"
 elif np.any(null) and null_force<=1e-10*max(1.,np.linalg.norm(z)) and np.linalg.norm(c)<=radius:
  shift=shift0;kind="hard_case"
  if shift>0:
   i=int(np.flatnonzero(null)[0]);length=math.sqrt(max(0.,radius*radius-float(c@c)))
   c[i]=-length if z[i]>=0 else length
 else:
  kind="boundary";lo=shift0;hi=shift0+max(1.,np.linalg.norm(z)/radius)
  def coord(s):return -z/(lam+s)
  while np.linalg.norm(coord(hi))>radius:hi=shift0+2*(hi-shift0)
  for _ in range(100):
   mid=.5*(lo+hi)
   if np.min(lam+mid)<=0 or np.linalg.norm(coord(mid))>radius:lo=mid
   else:hi=mid
  shift=hi;c=coord(shift)
 p=Q@c;norm=float(np.linalg.norm(p));station=float(np.linalg.norm((H+shift*np.eye(n))@p+g))
 scale2=max(1.,float(np.linalg.norm(g)),float(np.linalg.norm(H@p)))
 comp=abs(shift*(norm-radius));pred=-float(g@p+.5*p@H@p)
 ck(np.min(lam)+shift>=-eps and norm<=radius*(1+1e-10) and station<=1e-9*scale2 and comp<=1e-8*scale2 and pred>0,"trust model KKT")
 return p,dict(kind=kind,shift=float(shift),stationarity=station,comp=comp,predicted_reduction_J=pred,step_norm_m=norm,min_eigen=float(lam[0]),max_eigen=float(lam[-1]))
def unit():
 rows=[]
 for name,H,g,R in [("SPD",np.diag([2.,3.]),np.array([-1.,-.3]),1.0),("bound",np.diag([2.,3.]),np.array([-1.,-.3]),.1),
      ("negative_mode",np.diag([-2.,3.]),np.array([.2,-.1]),.7),("hard",np.diag([-2.,3.]),np.array([0.,-.5]),.7)]:
  p,r=subproblem(eig_model(H,g),H,g,R);rows.append(dict(name=name,step=p.tolist(),**r))
 R,p,F,pins=mesh(5);E,_=topology(R,F);d=setup(R,F,E,pins)
 rad=np.linalg.norm(R,axis=1);p[:,2]=-.001*np.maximum((rad-.09)/.06,0)**2;p[pins]=0.;p[pins,:2]=R[pins]
 x=full(p,d,.25);H,hess=hessian(p,d,.25,.03,time.monotonic()+25)
 g=flatten(x["gradient"],free_idx(d));q,s=subproblem(eig_model(H,g),H,g,.03*np.sqrt((~pins).sum())*.5)
 return dict(passed=True,models=rows,hessian=hess,geometry_model=s,scope="research numerical unit only")
def run(N,out,stages):
 start=time.monotonic();deadline=start+85;out.mkdir(exist_ok=False)
 r,R,F,pins=mesh(N);E,meta=topology(r,F);d=setup(r,F,E,pins);G=ExactGraphGuard(F)
 L=np.linalg.norm(R[E[:,1]]-R[E[:,0]],axis=1);A=d["a"];ids=free_idx(d);free=~pins
 # Same fixed source seed, no material/scene change. Radius is an RMS-
 # scaled numerical search contract, physical max vertex step separate.
 h=.15/N;radius=.5*h*np.sqrt(free.sum());rmax=.0125*np.sqrt(free.sum());radius=min(radius,rmax)
 p=R.copy();rad=np.linalg.norm(r,axis=1);theta=np.arctan2(r[:,1],r[:,0])
 q=p.copy();q[:,2]=-1e-5*(np.maximum(rad-.09,0)/.06)**2*(.9+.1*np.cos(3*theta));q[pins]=R[pins]
 pp=[p.copy()];accepted=[];records=[];stop=None
 try:
  seed=proof(p,q,R,F,E,L,A,pins,G,deadline);ck(seed["passed"],"seed refused");p=q;pp.append(p.copy());accepted.append(dict(lam=0,seed=True,proof=seed))
  for lam in stages:
   st=dict(lam=lam,passed=False,attempts=[],accepted=0);records.append(st)
   for it in range(61):
    ck(time.monotonic()<deadline,"85s cap")
    x=full(p,d,lam);gn=residual(x["gradient"],d,lam);st["last_residual"]=gn
    if gn<=(.01 if lam==1. else .02):st["passed"]=True;st["iterations"]=it;break
    ck(it<60,"accepted iteration cap")
    H,hm=hessian(p,d,lam,h,deadline);g=flatten(x["gradient"],ids);M=eig_model(H,g)
    xvec=p.T.ravel()[ids]
    good=False
    for attempt in range(16):
     ck(time.monotonic()<deadline,"85s cap")
     dx,sub=subproblem(M,H,g,radius);trial=inject(p,ids,xvec+dx);rec=dict(iteration=it,attempt=attempt,radius_m=radius,hessian=hm,model=sub)
     step=float(np.max(np.linalg.norm(trial-p,axis=1)));rec["max_step_m"]=step
     if step>.0125:rec["rejected"]="physical max step";st["attempts"].append(rec);radius*=.25;continue
     try:y=full(trial,d,lam)
     except ValueError as ex:rec["rejected"]=str(ex);st["attempts"].append(rec);radius*=.25;continue
     decrease=x["energy_J"]-y["energy_J"];rho=decrease/sub["predicted_reduction_J"];rec.update(actual_reduction_J=decrease,model_ratio=rho)
     if not decrease>0 or rho<.1:
      rec["rejected"]="trust model ratio";st["attempts"].append(rec);radius*=.25;continue
     pr=proof(p,trial,R,F,E,L,A,pins,G,deadline)
     if not pr["passed"]:
      rec["rejected"]=pr["reason"];rec["proof"]=pr;st["attempts"].append(rec);radius*=.25;continue
     rec["accepted"]=True;st["attempts"].append(rec)
     accepted.append(dict(lam=lam,iteration=it,energy_J=y["energy_J"],residual_before=gn,proof=pr,model_ratio=rho,
       radius_m=radius,max_warp=y["max_warp_tensile"],max_weft=y["max_weft_tensile"],compression=y["max_compression"],max_shear_rad=y["max_shear_rad"]))
     pp.append(trial.copy());p=trial;st["accepted"]+=1
     if rho<.25:radius*=.25
     elif rho>.75 and sub["step_norm_m"]>=.9*radius:radius=min(2*radius,rmax)
     good=True;break
    ck(good,"bounded trust searches fail")
    if st["accepted"]%5==0:print("trust",N,lam,st["accepted"],gn,"wall",time.monotonic()-start,flush=True)
   ck(st["passed"],"stage did not converge")
   print("trust COMPLETE",N,lam,st["accepted"],st["last_residual"],time.monotonic()-start,flush=True)
 except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as ex:
  stop=str(ex)
 last=records[-1]["lam"] if records else 0.;x=full(p,d,last);g=x.pop("gradient")
 done=bool(stop is None and len(records)==len(stages) and all(s["passed"] for s in records))
 np.savez(out/"actual.npz",rest=R,positions=np.asarray(pp),faces=F,edges=E,pins=np.flatnonzero(pins),mass=d["m"])
 evidence=dict(scope="contact-free modern F4 numerical static surrogate, no actual held-out DC or historical cloth",N=N,completed_stages=done,stop_reason=stop,
    meta=meta,stages=records,accepted=accepted,accepted_segments=len(accepted),last_residual=None if last==0 else residual(g,d,last),last_energy=x,
    ideal_weight=float(last*9.81*np.sum(d["m"])),pin_reaction_N=g[pins].sum(0).tolist(),wall_s=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (out/"evidence.json").write_text(json.dumps(evidence,allow_nan=False,indent=2)+"\n")
 print({k:evidence[k] for k in ("N","completed_stages","stop_reason","accepted_segments","last_residual","wall_s")},flush=True)
