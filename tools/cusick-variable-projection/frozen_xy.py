"""Frozen exact source N5 xy relaxation; never advances vertical or time."""
from pathlib import Path
import json,time,hashlib,math
import numpy as np
from geometry import mesh,topology,ExactGraphGuard,ck
from energy import setup,full
from static_run import proof
from trust import inject,flatten,eig_model,subproblem,hessian,free_idx
ROOT=Path(__file__).parent
DATA="1af2b7c9dd9a5da7d959bcda4f804f308f6264f7938490c639bb49d67420b681"
EVID="3742a465e539d6323333a776fb07c4e9699e94da1f22fbeec5b051b770909777"
LAM=.25
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def residuals(g,d):
 m=d["m"][~d["pins"]];f=g[~d["pins"]];res=np.sqrt(np.sum(f*f/m[:,None],axis=0)/m.sum())/(LAM*9.81)
 return dict(xy=float(np.linalg.norm(res[:2])),z=float(res[2]),full=float(np.linalg.norm(res)))
def xy_hessian(p,d,ids,h,deadline):
 x=p.T.ravel()[ids].copy();n=len(ids);H=np.empty((n,n));eps=1e-6*h
 for i in range(n):
  ck(time.monotonic()<deadline,"xy Hessian cap")
  a=x.copy();b=x.copy();a[i]+=eps;b[i]-=eps
  ga=flatten(full(inject(p,ids,a),d,LAM)["gradient"],ids);gb=flatten(full(inject(p,ids,b),d,LAM)["gradient"],ids)
  H[:,i]=(ga-gb)/(a[i]-b[i])
 asym=float(np.linalg.norm(H-H.T,ord="fro")/max(1e-12,np.linalg.norm(H,ord="fro")))
 ck(asym<1e-5,"xy Hessian symmetry");return .5*(H+H.T),asym
def run(out):
 start=time.monotonic();deadline=start+30.;out.mkdir(exist_ok=False)
 source=ROOT.parent/"cusick-trust/actual-n5"
 ck(sha(source/"actual.npz")==DATA and sha(source/"evidence.json")==EVID,"fixed N5 held state")
 z=np.load(source/"actual.npz",allow_pickle=False);r,R,F,pins=mesh(5);E,meta=topology(r,F);d=setup(r,F,E,pins);G=ExactGraphGuard(F)
 ck(np.array_equal(R,z["rest"]) and np.array_equal(F,z["faces"]) and np.array_equal(pins.nonzero()[0],z["pins"]),"frozen mesh")
 p=z["positions"][-1].copy();zfixed=p[:,2].copy()
 L=np.linalg.norm(R[E[:,1]]-R[E[:,0]],axis=1);A=d["a"]
 n=len(p);fr=np.flatnonzero(~pins);ids=np.r_[fr,fr+n];h=.15/5
 x=full(p,d,LAM);initial=residuals(x["gradient"],d);current=initial;initial_energy=x["energy_J"]
 pos=[p.copy()];accepted=[];attempts=[];stop=None;schur=None;radius=min(.5*h*np.sqrt(len(fr)),.0125*np.sqrt(len(fr)))
 try:
  for it in range(9):
   ck(time.monotonic()<deadline,"30s cap")
   x=full(p,d,LAM);current=residuals(x["gradient"],d)
   if current["xy"]<=.02:break
   ck(it<8,"8 block accepted cap")
   H,asym=xy_hessian(p,d,ids,h,deadline);g=flatten(x["gradient"],ids);model=eig_model(H,g);old=p.T.ravel()[ids];ok=False
   for a in range(16):
    ck(time.monotonic()<deadline,"30s cap")
    dx,sub=subproblem(model,H,g,radius);q=inject(p,ids,old+dx);rec=dict(it=it,attempt=a,model=sub,radius=radius,hessian_asymmetry=asym)
    ck(np.array_equal(q[:,2],zfixed),"fixed z bits")
    step=float(np.max(np.linalg.norm(q-p,axis=1)))
    if step>.0125:rec["rejected"]="max step";attempts.append(rec);radius*=.25;continue
    try:y=full(q,d,LAM)
    except ValueError as ex:rec["rejected"]=str(ex);attempts.append(rec);radius*=.25;continue
    dec=x["energy_J"]-y["energy_J"];rho=dec/sub["predicted_reduction_J"]
    rec.update(model_ratio=rho,actual_reduction_J=dec)
    if not dec>0 or rho<.1:rec["rejected"]="model ratio";attempts.append(rec);radius*=.25;continue
    pr=proof(p,q,R,F,E,L,A,pins,G,deadline)
    if not pr["passed"]:rec["rejected"]=pr["reason"];attempts.append(rec);radius*=.25;continue
    rec["accepted"]=True;attempts.append(rec);p=q;pos.append(p.copy())
    accepted.append(dict(energy_J=y["energy_J"],residual=residuals(y["gradient"],d),proof=pr));ok=True
    if rho<.25:radius*=.25
    elif rho>.75 and sub["step_norm_m"]>=.9*radius:radius=min(radius*2,.0125*np.sqrt(len(fr)))
    break
   ck(ok,"no block trust accept")
  x=full(p,d,LAM);current=residuals(x["gradient"],d)
  if current["xy"]<=.02 and current["full"]<initial["full"]:
   H,ha=hessian(p,d,LAM,h,deadline);f=free_idx(d);k=2*len(fr);Axx=H[:k,:k];B=H[:k,k:];C=H[k:,k:]
   ev=np.linalg.eigvalsh(Axx);ck(ev[0]>0,"xy block not SPD; reduced Hessian unsupported")
   sh=C-B.T@np.linalg.solve(Axx,B);sh=.5*(sh+sh.T);ev2=np.linalg.eigvalsh(sh)
   schur=dict(xy_min_eigen=float(ev[0]),xy_max_eigen=float(ev[-1]),reduced_min_eigen=float(ev2[0]),reduced_max_eigen=float(ev2[-1]),hessian_audit=ha)
 except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as exc:stop=str(exc)
 y=full(p,d,LAM);current=residuals(y["gradient"],d)
 support=bool(stop is None and current["xy"]<=.02 and current["full"]<initial["full"] and schur is not None)
 np.savez(out/"frozen-diagnostic.npz",positions=np.asarray(pos),rest=R,faces=F,edges=E,pins=np.flatnonzero(pins),mass=d["m"],z_fixed=zfixed)
 report=dict(source_sha=sha(__file__),input_npz_sha=DATA,input_evidence_sha=EVID,scope="frozen xy block diagnostic only; no cloth advance",
   initial_residual=initial,final_residual=current,initial_energy_J=initial_energy,final_energy_J=y["energy_J"],accepted=accepted,attempts=attempts,
   z_fixed_bytes=np.array_equal(p[:,2],zfixed),max_full_move_m=float(np.max(np.linalg.norm(p-pos[0],axis=1))),
   pin_reaction_N=y["gradient"][pins].sum(0).tolist(),diagnostic_support=support,schur=schur,stop=stop,wall_s=time.monotonic()-start)
 (out/"evidence.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
 print({k:report[k] for k in ("initial_residual","final_residual","initial_energy_J","final_energy_J","z_fixed_bytes","diagnostic_support","schur","stop","wall_s")})
if __name__=="__main__":run(ROOT/"actual-frozen")
