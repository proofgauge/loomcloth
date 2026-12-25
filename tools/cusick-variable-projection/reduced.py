"""Targeted reduced static continuation, no physical time integration."""
from pathlib import Path
import hashlib,json,time,math
import numpy as np
from geometry import mesh,topology,ExactGraphGuard,ck
from energy import setup,full
from static_run import proof
from trust import inject,flatten,eig_model,subproblem,hessian,free_idx
from frozen_xy import residuals,xy_hessian,LAM
ROOT=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def algebra():
 H=np.array([[3.,.4,.7],[.4,2.,-.5],[.7,-.5,1.4]])
 g=np.array([.2,-.3,.7]);A=H[:2,:2];B=H[:2,2:];C=H[2:,2:];gx=g[:2];gz=g[2:]
 red=C-B.T@np.linalg.solve(A,B);gr=gz-B.T@np.linalg.solve(A,gx)
 for z in (-.3,0.,.2):
  dz=np.array([z]);dx=-np.linalg.solve(A,gx+B@dz);p=np.r_[dx,dz]
  actual=float(g@p+.5*p@H@p);pred=float(-.5*gx@np.linalg.solve(A,gx)+gr@dz+.5*dz@red@dz)
  ck(abs(actual-pred)<1e-15 and np.linalg.norm((g+H@p)[:2])<1e-15,"Schur reduction algebra")
 return True
def inner(p,d,ix,h,R,F,E,L,A,pins,G,deadline):
 # Trial x/y stationary solve, preserving trial z. Every committed inner
 # line segment is certified, no simulation time changes.
 zfix=p[:,2].copy();rad=.5*h*np.sqrt((~pins).sum());rmax=.0125*np.sqrt((~pins).sum());rad=min(rad,rmax)
 rows=[];attempts=[]
 for it in range(9):
  ck(time.monotonic()<deadline,"nested time cap")
  x=full(p,d,LAM);rr=residuals(x["gradient"],d)
  if rr["xy"]<=.02:return p,dict(passed=True,residual=rr,accepted=rows,attempts=attempts)
  if it==8:return p,dict(passed=False,reason="nested actual xy cap",residual=rr,accepted=rows,attempts=attempts)
  H,asy=xy_hessian(p,d,ix,h,deadline);g=flatten(x["gradient"],ix);model=eig_model(H,g)
  old=p.T.ravel()[ix];success=False
  for a in range(16):
   ck(time.monotonic()<deadline,"nested time cap")
   dx,s=subproblem(model,H,g,rad);q=inject(p,ix,old+dx);rec=dict(it=it,attempt=a,model=s)
   ck(np.array_equal(q[:,2],zfix),"nested vertical identity")
   if np.max(np.linalg.norm(q-p,axis=1))>.0125:rec["rejected"]="step";attempts.append(rec);rad*=.25;continue
   try:y=full(q,d,LAM)
   except ValueError as ex:rec["rejected"]=str(ex);attempts.append(rec);rad*=.25;continue
   dec=x["energy_J"]-y["energy_J"];rho=dec/s["predicted_reduction_J"];rec["ratio"]=rho
   if dec<=0 or rho<.1:rec["rejected"]="inner model ratio";attempts.append(rec);rad*=.25;continue
   pr=proof(p,q,R,F,E,L,A,pins,G,deadline)
   if not pr["passed"]:rec["rejected"]=pr["reason"];attempts.append(rec);rad*=.25;continue
   rec["accepted"]=True;attempts.append(rec);rows.append(dict(proof=pr,energy_J=y["energy_J"],residual=residuals(y["gradient"],d),positions=q.tolist()));p=q;success=True
   if rho<.25:rad*=.25
   elif rho>.75 and s["step_norm_m"]>=.9*rad:rad=min(2*rad,rmax)
   break
  if not success:return p,dict(passed=False,reason="inner no certified accept",accepted=rows,attempts=attempts,residual=rr)
 raise RuntimeError("unreachable")
def run(out):
 start=time.monotonic();deadline=start+75;out.mkdir(exist_ok=False)
 source=ROOT/"actual-frozen";j=json.loads((source/"evidence.json").read_text());ck(j["diagnostic_support"] and j["z_fixed_bytes"],"frozen block support")
 z=np.load(source/"frozen-diagnostic.npz",allow_pickle=False)
 r,R,F,pins=mesh(5);E,_=topology(r,F);d=setup(r,F,E,pins);G=ExactGraphGuard(F);p=z["positions"][-1].copy()
 ck(np.array_equal(z["rest"],R) and np.array_equal(z["faces"],F) and np.array_equal(z["z_fixed"],p[:,2]),"fixed relaxed state")
 L=np.linalg.norm(R[E[:,1]]-R[E[:,0]],axis=1);A=d["a"];h=.03
 idx=free_idx(d);n=len(idx)//3;ix=idx[:2*n];iz=idx[2*n:];cap=.0125*np.sqrt(n);rad=min(.5*h*np.sqrt(n),cap)
 pos=[p.copy()];rows=[];stop=None;done=False;initial=residuals(full(p,d,LAM)["gradient"],d)
 ck(algebra(),"Schur unit")
 try:
  for it in range(13):
   ck(time.monotonic()<deadline,"75s cap")
   x=full(p,d,LAM);rr=residuals(x["gradient"],d)
   ck(rr["xy"]<=.02,"base xy stationarity")
   H,ha=hessian(p,d,LAM,h,deadline);g=flatten(x["gradient"],idx)
   Axx=H[:2*n,:2*n];B=H[:2*n,2*n:];C=H[2*n:,2*n:]
   ev=np.linalg.eigvalsh(Axx);ck(ev[0]>0,"xy Hessian SPD")
   Ainvg=np.linalg.solve(Axx,g[:2*n]);AinvB=np.linalg.solve(Axx,B)
   gr=g[2*n:]-B.T@Ainvg;Hr=C-B.T@AinvB;Hr=.5*(Hr+Hr.T);model=eig_model(Hr,gr)
   eig=model[0]
   if rr["full"]<=.02 and eig[0]>=-1e-8*max(1.,abs(eig[-1])):
    done=True;rows.append(dict(it=it,stationary=True,residual=rr,xy_min_eigen=float(ev[0]),reduced_min_eigen=float(eig[0]),reduced_max_eigen=float(eig[-1]),hessian=ha));break
   ck(it<12,"12 reduced accepted cap")
   accepted=False
   for a in range(16):
    ck(time.monotonic()<deadline,"75s cap")
    dz,s=subproblem(model,Hr,gr,rad);dx=-Ainvg-AinvB@dz;move=np.r_[dx,dz]
    q=inject(p,idx,p.T.ravel()[idx]+move)
    rec=dict(it=it,attempt=a,model=s,radius=rad,hessian=ha,residual_before=rr,xy_min_eigen=float(ev[0]))
    if np.max(np.linalg.norm(q-p,axis=1))>.0125:rec["rejected"]="predictor max step";rows.append(rec);rad*=.25;continue
    try:full(q,d,LAM)
    except ValueError as ex:rec["rejected"]=str(ex);rows.append(rec);rad*=.25;continue
    pr=proof(p,q,R,F,E,L,A,pins,G,deadline)
    if not pr["passed"]:rec["rejected"]="predictor "+pr["reason"];rows.append(rec);rad*=.25;continue
    rec["predictor_proof"]=pr;rec["predictor_positions"]=q.tolist()
    final,ir=inner(q,d,ix,h,R,F,E,L,A,pins,G,deadline);rec["inner"]=ir
    if not ir["passed"]:rec["rejected"]=ir["reason"];rows.append(rec);rad*=.25;continue
    y=full(final,d,LAM);dec=x["energy_J"]-y["energy_J"];pred=s["predicted_reduction_J"]+.5*float(g[:2*n]@Ainvg);ratio=dec/pred
    rec.update(predicted_full_reduction_J=pred,actual_reduction_J=dec,model_ratio=ratio)
    if dec<=0 or ratio<.1:rec["rejected"]="reduced trust ratio";rows.append(rec);rad*=.25;continue
    pr=proof(p,final,R,F,E,L,A,pins,G,deadline)
    if not pr["passed"]:rec["rejected"]="entire chord "+pr["reason"];rows.append(rec);rad*=.25;continue
    rec.update(accepted=True,whole_chord_proof=pr,residual_after=residuals(y["gradient"],d),energy_J=y["energy_J"])
    p=final;pos.append(p.copy());rows.append(rec);accepted=True
    if ratio<.25:rad*=.25
    elif ratio>.75 and s["step_norm_m"]>=.9*rad:rad=min(2*rad,cap)
    print("reduced",it,"res",rec["residual_after"],"wall",time.monotonic()-start,flush=True);break
   ck(accepted,"bounded reduced trial refused")
 except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as ex:stop=str(ex)
 x=full(p,d,LAM);final=residuals(x["gradient"],d)
 np.savez(out/"actual.npz",positions=np.asarray(pos),rest=R,faces=F,edges=E,pins=np.flatnonzero(pins),mass=d["m"])
 report=dict(scope="targeted static N5 continuation at quarter gravity; not full drape or dynamic physics",
   solved_stage=done,stop=stop,initial_resid=initial,final_resid=final,accepted_vertical=len(pos)-1,records=rows,last_energy_J=x["energy_J"],
   pin_reaction_N=x["gradient"][pins].sum(0).tolist(),ideal_weight_N=float(LAM*9.81*d["m"].sum()),
   wall_s=time.monotonic()-start,source_sha=sha(__file__),frozen_source_sha=sha(source/"frozen-diagnostic.npz"))
 (out/"evidence.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
 print({k:report[k] for k in ("solved_stage","stop","initial_resid","final_resid","accepted_vertical","wall_s")})
if __name__=="__main__":run(ROOT/"actual-reduced")
