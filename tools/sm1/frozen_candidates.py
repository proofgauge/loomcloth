"""Read-only frozen SM1 candidates; no time integration or solver mutation."""
from pathlib import Path
from fractions import Fraction as Q
from itertools import combinations
import hashlib,json,time,math
import numpy as np
import probe_sc7 as C
import face_exact as FX
import sm1 as SM
RDIR=Path("loomcloth-tear-curtain-local/corrected")
H=SM.H
GUARD=max(Q(C.S.GUARD_NUM,C.S.GUARD_DEN),Q(float(SM.GUARD)))
SC9_DATA="a7ba42a7706d59ddd134af6d9fe6e3e98eddef8e44ca0e7bc13a566ffa099d2e"
SC9_EVID="e3fd41718b7723209eab925eaff71454851041c0e2532bb955cb9f570c17d2a8"
UNIT_SHA="1b1cb5e12bcba039bdf5de167b0ebb2987f120ced60f351b0c868d875e09e292"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(q,m):
 if not q:raise ValueError(m)
def maximum(x):return float(np.max(np.abs(x),initial=0.))
def upward(q):
 v=float(q)
 if Q(v)<q:v=np.nextafter(v,np.inf)
 require(Q(float(v))>=q,"directed upward float conversion")
 return float(v)
def contact_bound(p,kind,n):
 # Supporting-axis minimum of ALL vertex differences at the initial
 # finite convex features, exact rational dot in represented positions.
 nv=FX.vec(n);nv2=FX.norm2(nv);lo,hi=FX.sqrt_enclosure(nv2)
 require(lo>0,"undefined normal")
 left=(0,) if kind==0 else (0,1);right=(1,2,3) if kind==0 else (2,3)
 support=min(FX.dot(nv,FX.sub(FX.vec(p[i]),FX.vec(p[j]))) for i in left for j in right)
 req=GUARD*hi
 require(support>=req,"no exact supporting-axis initial guard")
 return upward((req-support)/Q(H)),float(support/hi)
def external_w(p,v,c,pins):
 # Original B0 external-only velocity, without material iteration.
 # c.pos/vel never updated here: compute normals from frozen geometry.
 n=c.vertex_normals(p)
 prm=c.params;rel=-v;vn=np.sum(rel*n,axis=1);speed=np.linalg.norm(rel,axis=1)+1e-9
 f=n*(prm.drag*vn*abs(vn)*c.area)[:,None];tang=rel-vn[:,None]*n
 f+=tang*(prm.tangent_drag*speed*c.area)[:,None]
 acc=f*c.inv_mass[:,None];acc[:,1]-=prm.gravity
 return (v+acc*H)*np.exp(-prm.damping*H)
def construct(c,p,v,target,pins,F,E,pairs,pi,policy):
 free=~pins;pinv=((target-p)/H)[pins].ravel()
 mm=np.repeat((c.area[free]*c.params.mass),3)
 w=external_w(p,v,c,pins)[free].ravel()
 sh=[];hc=[];fixed=[]
 for name,bs in c.constraints.items():
  alpha=C.S.compliance(getattr(c.params,{"struct":"structural","shear":"shear","bend":"bending"}[name]))
  for ed,ls in bs:
   for (i,j),L in zip(ed,ls):
    d=p[i]-p[j];l=float(np.linalg.norm(d));require(l>1e-12,"zero material edge");n=d/l;J=np.zeros_like(p);J[i]=n;J[j]=-n
    c0=l-float(L);Jf=J[free].ravel();Jp=J[pins].ravel();row=dict(name=name,edge=[int(i),int(j)],rest=float(L),alpha=alpha,c0=c0,Jf=Jf,Jp=Jp)
    if not np.any(Jf):fixed.append(row)
    elif alpha==0:hc.append(row)
    else:sh.append(row)
 def arr(rows,key):return np.asarray([r[key] for r in rows],float)
 J=arr(sh,"Jf");JP=arr(sh,"Jp");c0=arr(sh,"c0");aa=arr(sh,"alpha")
 Ec=arr(hc,"Jf");EP=arr(hc,"Jp");e0=arr(hc,"c0")
 c_eff=c0+H*(JP@pinv);b_h=-e0/H-EP@pinv
 contact=[];cand,total,_=C.S.broad(p,p,F,E,pi)
 for kind,ids in enumerate(cand):
  for k in ids:
   ix=pairs[kind][k];dist,weights,vec=C.S.near(p[ix],kind)
   if dist>C.S.RESPONSE+C.ALMOST:continue
   require(dist>1e-12,"ambiguous contact normal");n=vec/dist;G=np.zeros_like(p);G[ix]=weights[:,None]*n
   Gf=G[free].ravel();Gp=G[pins].ravel();require(np.any(Gf),"uncontrollable fixed contact")
   if policy=="B":bg,lower=contact_bound(p[ix],kind,n)
   else:bg,lower=0.,None
   # Upward rounding of the reduced RHS to keep gap-aware bound
   # conservative relative to the represented fixed pin velocities.
   eps=Q(bg)-sum((Q(float(a))*Q(float(b)) for a,b in zip(Gp,pinv)),Q(0))
   if policy=="B":rhs=upward(eps)
   else:rhs=bg-float(Gp@pinv)
   contact.append(dict(kind=kind,id=int(k),dist=dist,lower=lower,gap_rhs=bg,rhs=rhs,Gf=Gf,Gp=Gp))
 G=arr(contact,"Gf");GP=arr(contact,"Gp");b=arr(contact,"rhs");bg=arr(contact,"gap_rhs")
 require(len(contact)>0 and len(contact)<=12,"bounded frozen contact count")
 # Fixed-only hard and soft rows defined by kinematic driver, not unknowns.
 fix=dict(hard_count=sum(r["alpha"]==0 for r in fixed),soft_count=sum(r["alpha"]>0 for r in fixed),
          max_hard_affine_residual=max(abs(r["c0"]+H*r["Jp"]@pinv) for r in fixed if r["alpha"]==0))
 fixedE=np.array([r["edge"] for r in fixed if r["alpha"]==0],int);fixedL=np.array([r["rest"] for r in fixed if r["alpha"]==0],float)
 qfixed=p.copy();qfixed[pins]=target[pins]
 fix["hard_kinematic_exact_edge_gate"]=C.exact_edge_chord(p,qfixed,fixedE,fixedL)
 fix["fixed_soft_actual_delta_energy_J"]=sum(((np.linalg.norm(qfixed[r["edge"][0]]-qfixed[r["edge"][1]])-r["rest"])**2-r["c0"]**2)/(2*r["alpha"]) for r in fixed if r["alpha"]>0)
 require(fix["hard_kinematic_exact_edge_gate"]["passed"],"fixed driver edge contradiction")
 return dict(m=mm,w=w,J=J,JP=JP,c0=c0,aa=aa,Ec=Ec,EP=EP,e0=e0,c_eff=c_eff,b_h=b_h,G=G,GP=GP,b=b,bg=bg,pinv=pinv,contact=contact,fixed=fix)
def solve(d,deadline):
 m,w,J,aa,Ec,b_h,G,b=[d[x] for x in ("m","w","J","aa","Ec","b_h","G","b")]
 Hm=np.diag(m)+H*H*J.T@(J/aa[:,None]);rhs=m*w-H*J.T@(d["c_eff"]/aa)
 unique={};groups=[]
 for i in range(len(G)):
  k=(G[i].tobytes(),float(b[i]).hex())
  if k in unique:groups[unique[k]].append(i)
  else:unique[k]=len(groups);groups.append([i])
 keep=np.array([g[0] for g in groups],int);require(len(keep)<=12,"enumeration budget")
 best=None;count=sing=0
 for k in range(len(keep)+1):
  for ii in combinations(keep,k):
   require(time.monotonic()<deadline,"frozen global time cap")
   i=np.array(ii,int);M=np.vstack((Ec,G[i]));t=np.concatenate((b_h,b[i]));K=np.block([[Hm,-M.T],[M,np.zeros((len(M),len(M)))]])
   count+=1
   try:
    # Rank-deficient active sets are skipped, not regularized.
    if np.linalg.matrix_rank(M)<len(M):sing+=1;continue
    x=np.linalg.solve(K,np.concatenate((rhs,t)))
   except np.linalg.LinAlgError:sing+=1;continue
   n=len(m);u=x[:n];lh=x[n:n+len(Ec)];mu=np.zeros(len(G));mu[i]=x[n+len(Ec):]
   cs=d["c_eff"]+H*J@u;ls=-H*cs/aa;g=G@u-b
   station=m*(u-w)-J.T@ls-Ec.T@lh-G.T@mu
   er=max(maximum(station),maximum(Ec@u-b_h),maximum(mu*g))
   if er>1e-10 or np.min(g)<-1e-10 or np.min(mu)<0:continue
   obj=float(.5*np.sum(m*(u-w)**2)+.5*np.sum(cs*cs/aa))
   if best is None or obj<best[0]:best=(obj,u,lh,mu,ls,er,cs,g)
 if best is None:return dict(status="HOLD",reason="no feasible verified active set",tested=count,singular=sing,groups=groups)
 obj,u,lh,mu,ls,er,cs,g=best
 pin=d["pinv"];du=cs-d["c0"]
 dkin=float(.5*np.sum(m*(u*u-w*w)));dpot=float(.5*np.sum((cs*cs-d["c0"]**2)/aa))
 md=float(.5*np.sum(m*(u-w)**2));sd=float(.5*np.sum(du*du/aa))
 wps=-float(ls@(d["JP"]@pin));wph=-float(lh@(d["EP"]@pin));wpc=-float(mu@(d["GP"]@pin))
 wh=-float(lh@d["e0"])/H;wg=float(mu@d["bg"])
 # B reduced RHS was rounded upward, so actual complementarity work
 # relative to the original geometric decomposition may include error.
 rounding_work=float(mu@(b-(d["bg"]-d["GP"]@pin)))
 energy=dkin+dpot+md+sd-(wps+wph+wpc+wh+wg+rounding_work)
 require(abs(energy)<=1e-10,"affine work closure")
 material=(J.T@ls+Ec.T@lh)/m;contact=(G.T@mu)/m
 dot=float(np.sum(m*material*contact));den=math.sqrt(float(np.sum(m*material**2)*np.sum(m*contact**2)))
 return dict(status="CANDIDATE",u=u,lh=lh,mu=mu,ls=ls,objective=obj,kkt=er,groups=groups,tested=count,singular=sing,
             c_after=cs,gap=g,kinetic_J=dkin,material_J=dpot,metric_dissipation_J=md,soft_dissipation_J=sd,
             soft_pin_work_J=wps,hard_pin_work_J=wph,contact_pin_work_J=wpc,hard_initial_residual_work_J=wh,
             gap_closure_work_J=wg,rounding_rhs_work_J=rounding_work,energy_residual_J=energy,
             material_delta_v_mass_norm=float(np.sqrt(np.sum(m*material**2))),contact_delta_v_mass_norm=float(np.sqrt(np.sum(m*contact**2))),
             material_contact_cos=None if den==0 else dot/den,material_delta_v=material,contact_delta_v=contact)
def motion_metrics(prior_p,q,free):
 a=np.concatenate((prior_p[-3:],q[None]),axis=0);d=np.diff(a,axis=0)/H;acc=np.diff(d,axis=0)/H;j=np.diff(acc,axis=0)/H
 def stats(v):
  z=np.linalg.norm(v[-1,free],axis=-1);return dict(max=float(z.max()),p95=float(np.quantile(z,.95)),rms=float(np.sqrt(np.mean(z*z))))
 return dict(accel=stats(acc),jerk=stats(j))
def pack(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,np.generic):return v.item()
 raise TypeError(type(v).__name__)
def run(out):
 start=time.monotonic();deadline=start+30.
 p=RDIR/"sc9-exact-dyadic/actual-sc9";require(sha(p/"actual.npz")==SC9_DATA and sha(p/"evidence.json")==SC9_EVID,"fixed SC9")
 require(sha(RDIR/"sm1-incremental-unit/unit-evidence-v2.json")==UNIT_SHA,"fixed 12 units")
 z=C.load(p/"actual.npz");ref=C.load(RDIR/"sc1-selfcontact/actual-sc1/ON-actual.npz")
 c,R,P0,pins,F,E,L,A,pairs,pi=C.S.make()
 require(np.array_equal(z["rest"],R) and np.array_equal(z["faces"],F) and np.array_equal(z["edges"],E),"fixed mesh")
 C.SHARED=C.SI.old_module();records=[]
 for tick in (14,15):
  ix=int(np.flatnonzero(z["ticks"]==tick-1)[0]);p0=z["positions"][ix];v=z["velocities"][ix];target=C.S.driver(P0,tick);free=~pins
  for policy in ("A","B"):
   r=dict(tick=tick,policy=policy,accepted=False)
   try:
    d=construct(c,p0,v,target,pins,F,E,pairs,pi,policy)
    r["input"]=d
    s=solve(d,deadline);r["solution"]=s
    if s["status"]!="CANDIDATE":records.append(r);continue
    vel=np.empty_like(p0);vel[pins]=((target-p0)/H)[pins];vel[free]=s["u"].reshape(-1,3)
    q=p0+H*vel;q[pins]=target[pins];r["candidate"]=q;r["velocity"]=vel
    m=C.S.metric(p0,q,F,E,L,A);r["legacy_material"]=m
    r["edge_exact"]=C.exact_edge_chord(p0,q,E,L);r["true_area_shared"]=C.comparison_area(R,p0,q,F,m,start)
    r["guard"]=C.S.cert(p0,q,F,E,pairs,pi);r["finite"]=C.S.finite_check(q,F)
    r["integral_error_m"]=float(np.max(C.norm(q-p0-H*vel)));r["step_m"]=float(np.max(C.norm(q-p0)))
    r["pin_exact"]=np.array_equal(q[pins],target[pins])
    r["candidate_motion"]=motion_metrics(z["positions"][:ix+1],q,free)
    r["sc9_same_window"]=motion_metrics(z["positions"][:ix+1],z["positions"][ix+1],free)
    # SC1 ON same absolute tick, not re-simulated
    r["sc1_same_window"]=motion_metrics(ref["positions"][:tick],ref["positions"][tick],free)
    r["geometry_pass"]=bool(m["material_gate"] and r["edge_exact"]["passed"] and r["true_area_shared"]["passed"] and r["guard"]["certified"] and r["finite"]["static_finite_pass"] and r["integral_error_m"]<=1e-12 and r["step_m"]<=C.S.MAXSTEP and r["pin_exact"])
    r["motion_nonworse"]=all(r["candidate_motion"][a][b]<=r["sc1_same_window"][a][b] and r["candidate_motion"][a][b]<=r["sc9_same_window"][a][b] for a in ("accel","jerk") for b in ("max","p95","rms"))
    r["work_support"]=s["hard_initial_residual_work_J"]<=1e-12 and s["gap_closure_work_J"]<=1e-12
    # Always not accepted; this is a fixed-proposal test only.
    r["research_support"]=bool(r["geometry_pass"] and r["motion_nonworse"] and r["work_support"])
   except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
    r["failure"]=str(exc)
   records.append(r)
 report=dict(scope="frozen affine candidate diagnostic only; old SC9 unchanged",records=records,wall_s=time.monotonic()-start,source_sha256=sha(Path(__file__)))
 out.write_text(json.dumps(report,default=pack,allow_nan=False,indent=2)+"\n")
 for r in records:
  print(r["tick"],r["policy"],r.get("failure"),r.get("solution",{}).get("status"),"geom",r.get("geometry_pass"),"motion",r.get("motion_nonworse"),"work",r.get("work_support"),"support",r.get("research_support"))
 print("wall",report["wall_s"])
if __name__=="__main__":run(RDIR/"sm1-incremental-unit/frozen-evidence.json")
