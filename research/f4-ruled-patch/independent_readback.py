import math,hashlib,json,pathlib
import numpy as np
from fractions import Fraction as Q
from collections import Counter
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-ruled-patch");root=p.parent;ev=json.loads((p/"actual/evidence.json").read_text());z=np.load(p/"actual/patches.npz",allow_pickle=False)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(p/"PLAN.md")==ev["plan_sha"] and sha(p/"ruled.py")==ev["source_sha"] and sha(p/"actual/patches.npz")==ev["patches_sha"]
for f,h in ev["frozen"].items():assert sha(root/f)==h
assert not ev["passed"] and ev["stop_reason"]=="bad operand type for abs(): 'list'"
x=ev["physical"];L=x["L_m"];b=x["width_m"];A0=L*b;assert (x["BW"],x["BF"],x["sigma"])==(7.6e-6,3.9e-6,.1618)
G=x["GS"];D=x["D_mixed_ours"]
u,w=np.polynomial.legendre.leggauss(48);t=u*b/2;ww=w*L*b/2
cs=math.cos;sn=math.sin;RX=np.array([[1,0,0],[0,cs(.42),-sn(.42)],[0,sn(.42),cs(.42)]]);RZ=np.array([[cs(.61),-sn(.61),0],[sn(.61),cs(.61),0],[0,0,1]]);rot=RZ@RX;trans=np.array([.021,-.017,.03])
# independent local analytic geometry in rotating directors: r(s) integral, metric derived from actual tangent and second derivative cross products.
def energy(par,Ys,Yt,Bs,Bt):
 l,m,g,k=par;A=m*np.sin(g);C=m*np.cos(g);a=t*A*k
 s1=l*l+a*a;s2=m*m;s12=l*A;N=np.sqrt(s1*s2-s12*s12)
 ks=C*k*s1/N;km=A*k*l*C/N
 em=.5*(Ys*(np.sqrt(s1)-1)**2+Yt*(m-1)**2+G*np.arcsin(s12/np.sqrt(s1*s2))**2)
 eb=.5*(Bs*ks*ks+4*D*km*km)
 return ww@em,ww@eb,ww@N
def close(a,b,at=1e-16,rt=1e-8):return abs(a-b)<=max(at,rt*abs(a))
def F(v):return tuple(Q.from_float(float(x)) for x in v)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def norm2(a):return sum(q*q for q in a)
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sqrt_bound(x):
 S=1<<100; k=math.isqrt(x.numerator*S*S//x.denominator)
 return Q(k,S),Q(k+1,S)
lo=max(Q(.92),Q(23,25))**2;hi=min(Q(1.08),Q(27,25))**2
counts=Counter();oldfail=Counter();maxpos=maxen=maxgrad=maxgfd=maxmetric=maxcurv=0.;minrank=float("inf")
for gr in ev["groups"]:
 direction=gr["direction"];n=gr["n"];axis=0 if direction=="warp" else 1;Ys,Yt=(x["YW"],x["YF"]) if axis==0 else (x["YF"],x["YW"]);Bs,Bt=(x["BW"],x["BF"]) if axis==0 else (x["BF"],x["BW"])
 for a in gr["fixtures"]:
  key=f"{direction}_{n}_{a['name']}";par=z[key+"_params"];P=z[key+"_positions"];U=z[key+"_uv"];face=z[key+"_faces"];assert np.array_equal(par,a["parameters"])
  l,m,g,k=par;assert np.all(np.isfinite(P)) and .92<=l<=1.08 and .92<=m<=1.08 and abs(g)<=math.radians(8) and abs(k)*L/n<=math.pi/2
  ss,tt=U[:,axis],U[:,1-axis];assert P.shape==U.shape==(3*(n+1),3) and face.shape==(4*n,3)
  assert np.array_equal(ss,np.repeat(np.linspace(0,L,n+1),3)) and np.array_equal(tt,np.tile(np.linspace(-b/2,b/2,3),n+1))
  A=m*np.sin(g);C=m*np.cos(g);angle=k*ss;d=np.column_stack([np.cos(angle),np.zeros(len(ss)),np.sin(angle)])
  # Independent center integration by Gauss quadrature over each stored s, no node generation persisted.
  phi=k*(ss[:,None]*(u+1)/2);c=np.column_stack([l*ss/2*(np.cos(phi)@w),np.zeros(len(ss)),l*ss/2*(np.sin(phi)@w)])
  q=c+A*tt[:,None]*d+np.column_stack([np.zeros(len(ss)),C*tt,np.zeros(len(ss))])
  if a["name"].startswith("rigid"):q=q@rot.T+trans
  pe=float(abs(q-P).max());maxpos=max(maxpos,pe);assert pe<=1e-10
  em,eb,area=energy(par,Ys,Yt,Bs,Bt)
  # complex-step derivatives of independent scalar integral
  grad=np.array([np.imag(sum(energy(par.astype(complex)+1j*1e-24*np.eye(4)[j],Ys,Yt,Bs,Bt)[:2]))/1e-24 for j in range(4)])
  assert len(a["quad"])==3
  for rec in a["quad"]:
   assert close(em,rec["membrane_J"]) and close(eb,rec["bend_J"]) and close(area,rec["area_m2"])
   maxen=max(maxen,abs(em-rec["membrane_J"]),abs(eb-rec["bend_J"]),abs(area-rec["area_m2"]))
   err=max(abs(grad-np.array(rec["parameter_gradient"])));maxgrad=max(maxgrad,err);assert err<=max(1e-10,1e-8*max(abs(grad)))
   # Cross products of actual derivative vectors at gauss t and s=0; rotationally invariant.
   v=np.column_stack([np.full_like(t,l),np.zeros_like(t),t*A*k]);u1=np.broadcast_to([A,C,0.],v.shape);v2=np.column_stack([-t*A*k*k,np.zeros_like(t),np.full_like(t,l*k)]);m2=np.broadcast_to([0.,0.,A*k],v.shape)
   normal=np.cross(v,u1);jac=np.linalg.norm(normal,axis=1);normal=normal/jac[:,None]
   metric=np.column_stack([(v*v).sum(1),(u1*u1).sum(1),(v*u1).sum(1)])
   curv=np.column_stack([(normal*v2).sum(1),np.zeros_like(t),(normal*m2).sum(1)])
   Gc=np.column_stack([l*l+(t*A*k)**2,np.full_like(t,m*m),np.full_like(t,l*A)]);Kc=np.column_stack([C*k*Gc[:,0]/jac,np.zeros_like(t),A*k*l*C/jac])
   maxmetric=max(maxmetric,float(abs(metric-Gc).max()));maxcurv=max(maxcurv,float(abs(curv-Kc).max()));minrank=min(minrank,float(jac.min()))
   assert jac.min()>=l*m*math.cos(g)-1e-12 and max(abs(metric-Gc).ravel())<=1e-10 and max(abs(curv-Kc).ravel())<=1e-10
  gfd=max(abs(grad-np.array(a["energy_gradient_FD"])));maxgfd=max(maxgfd,gfd);assert gfd<=max(1e-10,1e-6*max(abs(grad)))
  assert a["actual_position_first_derivative_FD_rel"]<=1e-6 and a["actual_position_curvature_FD_rel"]<=1e-5
  if "long_resultant_N_m" in a:assert abs(grad[0]/A0-98.07)<=98.07e-6
  if "cross_resultant_N_m" in a:assert abs(grad[1]/A0-98.07)<=98.07e-6
  if "shear_work_resultant_N_m" in a:assert abs(grad[2]/A0-G*g)<=abs(G*g)*1e-6
  if "generalized_bend_moment_Nm" in a:assert close(grad[3]/L,a["generalized_bend_moment_Nm"],1e-10,1e-6)
  # independent exact static old mesh guard, no collision claim.
  PP=list(map(F,P));UU=list(map(F,U));EE=np.unique(np.sort(np.concatenate([face[:,[0,1]],face[:,[1,2]],face[:,[2,0]]]),axis=1),axis=0)
  rr=[norm2(sub(PP[i],PP[j]))/norm2(sub(UU[i],UU[j])) for i,j in EE];e_bad=sum(not lo<=v<=hi for v in rr)
  f_bad=0;al=Q(0);au=Q(0);ar=Q(0)
  for i,j,k0 in face:
   rr=norm2(cross(sub(PP[j],PP[i]),sub(PP[k0],PP[i])));rv=cross(sub(UU[j],UU[i]),sub(UU[k0],UU[i]));r2=norm2(rv);assert r2>0 and rv[2]>0
   f_bad+=not lo<=rr/r2<=hi
   v0,v1=sqrt_bound(rr);al+=v0/2;au+=v1/2;ar+=rv[2]/2
  old=a["old_straight_geometry"];assert e_bad==old["edge_failures"] and f_bad==old["face_failures"]
  ok=Q(.98)<=al/ar<=au/ar<=Q(1.02) and Q(49,50)<=al/ar<=au/ar<=Q(51,50)
  assert old["total_area"]==("PASS" if ok else "FAIL")
  if e_bad:oldfail["edge"]+=1
  if f_bad:oldfail["face"]+=1
  if not ok:oldfail["total"]+=1
  if not old["old_aspect_pass"]:oldfail["aspect"]+=1
  if not a["actual_curved_area_gate"]:oldfail["curve_area"]+=1
  counts["case"]+=1;counts["edge"]+=len(EE);counts["face"]+=len(face)
 H=gr["flat_material_Hessian"];expected=np.diag(A0*np.array([Ys,Yt,G,Bs]));assert np.array_equal(expected,np.array(H["expected"])) and np.max(abs(np.array(H["computed"])-expected))<=max(1e-12,1e-6*abs(expected).max()) and np.linalg.eigvalsh(np.array(H["computed"]))[0]>0
assert counts["case"]==48
maxdiff=[0.,0.,0.,0.]
for d in ("warp","weft"):
 a,b=[g for g in ev["groups"] if g["direction"]==d];assert a["n"]==4 and b["n"]==16
 for x,y in zip(a["fixtures"],b["fixtures"]):
  assert x["name"]==y["name"]
  q=x["quad"][-1];r=y["quad"][-1]
  for i,k in enumerate(["membrane_J","bend_J","area_m2"]):
   assert close(q[k],r[k]);maxdiff[i]=max(maxdiff[i],abs(q[k]-r[k]))
  gd=max(abs(np.array(q["parameter_gradient"])-r["parameter_gradient"]));assert gd<=max(1e-10,1e-8*max(abs(np.array(q["parameter_gradient"]))));maxdiff[3]=max(maxdiff[3],gd)
  P=z[f"{d}_4_{x['name']}_positions"];Qp=z[f"{d}_16_{x['name']}_positions"].reshape(17,3,3)[::4].reshape(-1,3);assert np.max(abs(P-Qp))<=1e-12
  counts["resolution_pairs"]+=1
assert counts["resolution_pairs"]==24 and len(ev["negative_controls"])==8 and all(x["rejected"] for x in ev["negative_controls"])
print("readback",counts,"old fails",oldfail,"max pos",maxpos,"energy+area",maxen,"grad",maxgrad,"FD",maxgfd,"metric",maxmetric,"curv",maxcurv,"min surface jac",minrank,"n4/16 diff",maxdiff)
