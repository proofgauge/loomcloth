"""Bounded N10 contact-free F4 surrogate variational static preflight."""
import hashlib,json,time,math,resource
from pathlib import Path
import numpy as np
from geometry import mesh,topology,guard,ck,ExactGraphGuard
from energy import setup,full
import face_exact as FX
from dyadic_edges import dispatch
import probe_sc1 as S
ROOT=Path(__file__).parent
CAP=85.;ALPHAS=(.25,.5,.75,1.)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def num(x):return None if x is None else float(x)
def residual(g,d,lam):
 free=~d["pins"];mu=d["m"][free];x=g[free]
 return float(np.sqrt(np.sum(x*x/mu[:,None])/np.sum(mu))/(lam*9.81))
def proof(P,Q,R,F,E,L,A,pins,G,deadline):
 if not np.array_equal(Q[pins],R[pins]):return {"passed":False,"reason":"pinned center differs"}
 step=float(np.max(np.linalg.norm(Q-P,axis=1)))
 if step>.0125:return {"passed":False,"reason":"increment max step","step_m":step}
 old=S.metric(P,Q,F,E,L,A)
 edges=dispatch(P,Q,E,L)
 if not all(x["exact_binary_pass"] and x["exact_decimal_pass"] for x in edges):
  return {"passed":False,"reason":"exact edge chord","legacy":old}
 vals=[]
 for f in F:
  if time.monotonic()>deadline:return {"passed":False,"reason":"material time cap"}
  # All faces tested against same rest, full true area norm chord.
  a=FX.certify_face(R[f],P[f],Q[f]);vals.append(a)
  if a.status!="PASS":return {"passed":False,"reason":"exact true face chord "+a.status,"legacy":old}
 total,lo,hi=FX.certify_total_endpoint(R,Q,F)
 if total!="PASS":return {"passed":False,"reason":"exact total area "+total,"legacy":old}
 g=guard(P,Q,F,E,G,deadline)
 if not g["passed"]:return {"passed":False,"reason":"geometry "+g.get("reason","unknown"),"guard":g,"legacy":old}
 # Log complete exact proof digest, not claim projected orientation is
 # a true-area property. Geometry guard independently ensures injectivity.
 edge_sha=hashlib.sha256(json.dumps(edges,sort_keys=True).encode()).hexdigest()
 return dict(passed=True,step_m=step,legacy=old,edge_proof_sha256=edge_sha,
     exact_face_count=len(vals),true_area_lower=math.sqrt(float(min(x.lower_sq for x in vals))),
     true_area_upper=math.sqrt(float(max(x.upper_sq for x in vals))),
     exact_total_interval=[float(lo),float(hi)],guard=g)
def run(out):
 started=time.monotonic();deadline=started+CAP;out.mkdir(exist_ok=False)
 r,R,F,pins=mesh(10);E,meta=topology(r,F);d=setup(r,F,E,pins);G=ExactGraphGuard(F)
 L=np.linalg.norm(R[E[:,1]]-R[E[:,0]],axis=1);A=d["a"]
 checkpoints=[R.copy()];accepted=[];stage=[];stop=None;p=R.copy();attempts=0
 rad=np.linalg.norm(r,axis=1);theta=np.arctan2(r[:,1],r[:,0])
 q=p.copy();q[:,2]=-1e-5*(np.maximum(rad-.09,0)/.06)**2*(.9+.1*np.cos(3*theta));q[pins]=R[pins]
 try:
  base=full(p,d,0.);ck(abs(base["energy_J"])<1e-18 and np.max(abs(base["gradient"]))<1e-9,"flat material baseline")
  seedproof=proof(p,q,R,F,E,L,A,pins,G,deadline);ck(seedproof["passed"],"seed proof refused")
  checkpoints.append(q.copy());accepted.append(dict(lam=0.,step="initial deterministic seed",proof=seedproof));p=q
  for lam in ALPHAS:
   st=dict(lam=lam,passed=False,attempts=[],accepted=0);stage.append(st)
   for iteration in range(61):
    ck(time.monotonic()<deadline,"internal 85s cap")
    x=full(p,d,lam,with_P=True);norm=residual(x["gradient"],d,lam);st["last_residual"]=norm
    if norm<=(.01 if lam==1. else .02):
     st["passed"]=True;st["iterations"]=iteration;st["last_energy_J"]=x["energy_J"];break
    ck(iteration<60,"fixed continuation accepted iteration limit")
    slope=x["descent"];ck(slope<0. and math.isfinite(slope),"no certified descent")
    direction=x["direction"];ck(np.all(direction[pins]==0.),"pin direction")
    step=float(np.max(np.linalg.norm(direction,axis=1)))
    ok=False
    for half in range(17):
     ck(time.monotonic()<deadline,"internal 85s cap")
     alpha=2.**(-half);attempts+=1
     row=dict(iteration=iteration,half=half,alpha=alpha)
     if alpha*step>.0125:
      row["rejected"]="max step";st["attempts"].append(row);continue
     q=p+alpha*direction;q[pins]=R[pins]
     try:
      y=full(q,d,lam)
     except ValueError as ex:
      row["rejected"]=str(ex);st["attempts"].append(row);continue
     row["energy_J"]=y["energy_J"]
     if y["energy_J"]>x["energy_J"]+1e-4*alpha*slope:
      row["rejected"]="Armijo";st["attempts"].append(row);continue
     g=proof(p,q,R,F,E,L,A,pins,G,deadline)
     if not g["passed"]:
      row["rejected"]=g["reason"];row["guard"]=g;st["attempts"].append(row);continue
     row["accepted"]=True;st["attempts"].append(row)
     accepted.append(dict(lam=lam,iteration=iteration,alpha=alpha,energy_J=y["energy_J"],residual_before=norm,proof=g,
       max_warp=y["max_warp_tensile"],max_weft=y["max_weft_tensile"],compression=y["max_compression"],
       max_shear_rad=y["max_shear_rad"],max_curvature=y["max_curvature_m_inv"]))
     checkpoints.append(q.copy());p=q;st["accepted"]+=1;ok=True
     if st["accepted"]%5==0:print("STAGE",lam,"accepted",st["accepted"],"residual",norm,"wall",time.monotonic()-started,flush=True)
     break
    ck(ok,"bounded line search no certified energy descent")
   if not st["passed"]:raise ValueError("continuation stage incomplete")
   print("COMPLETE",lam,st["iterations"],st["last_residual"],time.monotonic()-started,flush=True)
 except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError) as ex:
  stop=str(ex)
 last_lam=stage[-1]["lam"] if stage else 0.
 ff=full(p,d,last_lam);g=ff.pop("gradient");pin_reaction=g[pins].sum(0)
 # Certified graph positive area at every accepted state means projected
 # triangle sum equals polygonal union. This is not actual DC scoring.
 x=p[F][:,:,:2];u=x[:,1]-x[:,0];v=x[:,2]-x[:,0];pa=float(np.sum((u[:,0]*v[:,1]-u[:,1]*v[:,0])/2))
 diagnostic_dc=(pa-math.pi*.09**2)/(math.pi*(.15**2-.09**2))
 done=bool(stop is None and len(stage)==4 and all(s["passed"] for s in stage))
 np.savez(out/"actual.npz",rest=R,positions=np.asarray(checkpoints),faces=F,edges=E,pins=np.flatnonzero(pins),mass=d["m"])
 report=dict(scope="N10 measured modern F4 surrogate static contact-free graph preflight only; no DC score, no dynamics",
   completed_static=done,stop_reason=stop,meta=meta,stencil_cond=d["cond_max"],stencil_size=[d["stencil_min"],d["stencil_max"]],
   stages=stage,accepted_segments=len(accepted),accepted=accepted,attempt_count=attempts,last_state_energy=ff,
   last_residual=None if last_lam==0 else residual(g,d,last_lam),pin_reaction_N=pin_reaction.tolist(),
   ideal_total_weight_N=float(last_lam*np.sum(d["m"])*9.81),diagnostic_projected_area_m2=pa,diagnostic_dc_unscored=diagnostic_dc,
   historical_material_pass=False,actual_dynamic_pass=False,wall_s=time.monotonic()-started,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
   source_sha256=sha(__file__),actual_sha256=sha(out/"actual.npz"))
 (out/"evidence.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
 print({k:report[k] for k in ("completed_static","stop_reason","accepted_segments","attempt_count","last_residual","diagnostic_dc_unscored","wall_s")},flush=True)
if __name__=="__main__":run(ROOT/"actual-n10")
