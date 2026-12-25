import json,math,pathlib,hashlib
import numpy as np
from fractions import Fraction as F
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-curved-element");r=p.parent
ev=json.loads((p/"actual/evidence.json").read_text());Z=np.load(p/"actual/geometry.npz",allow_pickle=False)
C=np.load(r/"f4-elastica-strip/actual/curves.npz",allow_pickle=False); old=json.loads((r/"f4-isometry-chords/actual/evidence.json").read_text())
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(p/"PLAN.md")==ev["plan_sha"] and sha(p/"curved.py")==ev["source_sha"] and sha(p/"actual/geometry.npz")==ev["geometry_sha"]
for k,v in ev["frozen"].items():assert sha(r/k)==v
X=ev["physical"];L=X["L_m"];b=X["width_m"];assert (L,b,X["BW"],X["BF"],X["sigma"])==(.06,.005,7.6e-6,3.9e-6,.1618)
u,w=np.polynomial.legendre.leggauss(48);u=(u+1)/2;w=w/2
max_pos=max_arc=max_E=max_g=max_m=max_eig=0.;max_relfd1=max_relfd2=0.;count=0; area_fails=[];chord_fails=[];straight_total_fails=[]
Q=F.from_float
# exact rational enclosure for stored chord length and total area of straight extrusion with constant width.
def sqroot(q):
 S=1<<90;k=math.isqrt(q.numerator*S*S//q.denominator)
 return F(k,S),F(k+1,S)
def close(a,b,at=2e-14,rt=1e-9):return abs(a-b)<=at+rt*max(abs(a),abs(b))
for group in ev["groups"]:
 d=group["direction"];n=group["n"];h=L/n;EA=X["YW" if d=="warp" else "YF"]*b;EI=X["BW" if d=="warp" else "BF"]*b
 D=np.eye(n,n+1,k=1)-np.eye(n,n+1)
 for row in group["fixtures"]:
  name=row["name"];key=f"{d}_{n}_{name}";P=Z[key+"_nodes"];lam=Z[key+"_lambda"];theta=Z[key+"_theta"];dt=D@theta
  assert P.shape==(n+1,2) and lam.shape==(n,) and theta.shape==(n+1,) and all(np.isfinite(x).all() for x in (P,lam,theta)) and min(lam)>=.92 and max(lam)<=1.08 and max(abs(dt))<=math.pi/2
  angle=theta[:-1,None]+dt[:,None]*u; tangent=np.stack([np.cos(angle),np.sin(angle)],-1);normal=tangent[...,::-1]*[-1,1];tangent*=lam[:,None,None]
  # independent quadrature integrates analytic tangent; no source position routine.
  dp=h*np.einsum("ijk,j->ik",tangent,w);pred=P[0]+np.concatenate([np.zeros((1,2)),np.cumsum(dp,axis=0)])
  err=float(np.max(abs(pred-P)));max_pos=max(max_pos,err);assert err<=1e-10
  speed=np.linalg.norm(tangent,axis=-1);arc=h*(speed@w);ae=abs(arc-h*lam).max();max_arc=max(max_arc,ae);assert ae<=1e-10 and close(sum(arc),row["actual_arc_m"],1e-10,0)
  curvature=lam*dt/h # material curvature n dot second s derivative, not physical spatial curvature
  Em=h*EA/2*float(np.dot(lam-1,lam-1));Eb=h*EI/2*float(np.dot(curvature,curvature))
  quad=.5*h*np.sum(w*(EA*(speed-1)**2+EI*curvature[:,None]**2))
  assert close(Em,row["membrane_J"],1e-16,1e-8) and close(Eb,row["bending_J"],1e-16,1e-8) and close(quad,row["quadrature_J"],1e-16,1e-8)
  max_E=max(max_E,abs(Em-row["membrane_J"]),abs(Eb-row["bending_J"]),abs(quad-row["quadrature_J"]))
  gL=h*EA*(lam-1)+EI/h*lam*dt**2;gT=EI/h*D.T@(lam*lam*dt)
  # exact analytic Hessian assembly using incidence matrix; eigen computation is diagnostic, no solver.
  K=np.diag(h*EA+EI/h*dt**2);J=2*EI/h*np.diag(lam*dt)@D;A=EI/h*D.T@np.diag(lam**2)@D
  H=np.block([[K,J],[J.T,A]]);ev0=np.linalg.eigvalsh(H); cl=np.r_[np.arange(n),np.arange(n+1,2*n+1)];clamp=np.linalg.eigvalsh(H[np.ix_(cl,cl)])
  tol=64*np.finfo(float).eps*(2*n+3)*max(1e-30,float(ev0[-1]));assert np.sum(ev0>tol)==2*n==row["free_rank"] and ev0[0]>=-tol and clamp[0]>tol and close(tol,row["zero_threshold"],2e-16,1e-9) and close(clamp[0],row["clamped_min_eigen"],2e-14,1e-8)
  max_eig=max(max_eig,abs(clamp[0]-row["clamped_min_eigen"]))
  assert row["gradient_max_fd_error"]<=row["gradient_limit"] and row["actual_fd_derivative_rel"]<=1e-6 and row["actual_fd_material_curvature_rel"]<=1e-5
  max_relfd1=max(max_relfd1,row["actual_fd_derivative_rel"]);max_relfd2=max(max_relfd2,row["actual_fd_material_curvature_rel"])
  if "expected_axial_work_force_N" in row:
   force=sum(gL)/L
   assert close(force,row["expected_axial_work_force_N"],1e-10,1e-8) and close(force,row["actual_axial_work_force_N"],1e-10,1e-6)
   max_g=max(max_g,abs(force-row["actual_axial_work_force_N"]))
   if name=="uniform_source_extension":assert abs(force/b-98.07)<=98.07e-6
  if "expected_bend_work_moment_Nm" in row:
   moment=gT@np.linspace(0,1,n+1);assert close(moment,row["expected_bend_work_moment_Nm"],1e-12,1e-6) and close(moment,row["actual_bend_work_moment_Nm"],1e-12,1e-6)
   max_m=max(max_m,abs(moment-row["actual_bend_work_moment_Nm"]))
  # Exact fractional squared ratios of actual stored endpoints; separately compute straight chord/extrusion area.
  c2=[sum((Q(float(x))-Q(float(y)))**2 for x,y in zip(a,b))/(Q(h)**2) for a,b in zip(P[1:],P[:-1])]
  lof=max(Q(.92)**2,F(23,25)**2);hif=min(Q(1.08)**2,F(27,25)**2);nf=sum(not lof<=x<=hif for x in c2);assert nf==row["old_straight_chord_count_failed"]
  if nf:chord_fails.append((key,nf,math.sqrt(float(min(c2)))))
  ql,qh=zip(*map(sqroot,c2));stlo=sum(ql)/n;sthi=sum(qh)/n
  if sthi<F(49,50) or stlo>F(51,50):straight_total_fails.append((key,float(stlo),float(sthi)))
  curved_ratio=sum(lam)/n;assert close(curved_ratio,row["area_from_curve_ratio"],1e-14,1e-12)
  if not (max(.98,float(F(49,50)))<=curved_ratio<=min(1.02,float(F(51,50)))):area_fails.append(key);assert not row["old_total_area_gate"]
  else:assert row["old_total_area_gate"]
  if name.startswith("elastica_"):
   kind=name.split("_",1)[1];cc=C["curves"][C["names"].tolist().index(d+"_"+kind)];ix=np.arange(0,257,256//n);target=Z[f"{d}_{n}_{kind}_target"]
   assert np.array_equal(lam,np.ones(n)) and np.array_equal(theta,cc[0,ix]) and np.array_equal(target,cc[2:,ix].T) and Em==0
   err=np.linalg.norm(P-target,axis=1).max();assert close(err,row["saved_original_node_max_difference_m"],1e-15,1e-9)
   ref=old["reference"][d]["bend_reference_J"];assert Eb<=ref+1e-11 and close(Eb/ref,row["bend_over_reference"])
   if n==16:print(key,"bend",Eb,"relative_error",1-Eb/ref,"pos_difference_m",err,"curve_arc",sum(arc),"chord_area_ratio",float(stlo))
  count+=1
 assert group["rigid_flat_error_m"]<=1e-10 and group["bent_rigid_error_m"]<=1e-10
for d,v in ev["refinement"].items():
 for k,v in v.items():assert all(y>=x-1e-12 for x,y in zip(v["bend_J"],v["bend_J"][1:]))
assert len(ev["negative_controls"])==7 and all(r["rejected"] for r in ev["negative_controls"]) and count==88
print("readback",count,"max pos_GL48",max_pos,"arc",max_arc,"energy",max_E,"force",max_g,"moment",max_m,"eig",max_eig,"source_fd_bounds",max_relfd1,max_relfd2)
print("curved area fails",area_fails,"straight chord failed steps",chord_fails,"straight extrusion total-area fails",straight_total_fails)
