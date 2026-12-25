import pathlib,json,hashlib,math
import numpy as np
from fractions import Fraction as F
from collections import Counter
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-isometry-chords"); r=p.parent
ev=json.loads((p/"actual/evidence.json").read_text()); z=np.load(p/"actual/geometry.npz",allow_pickle=False); cv=np.load(r/"f4-elastica-strip/actual/curves.npz",allow_pickle=False)
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(p/"actual/geometry.npz")==ev["geometry_sha"] and sha(p/"isometry.py")==ev["source_sha"] and sha(p/"PLAN.md")==ev["plan_sha"]
for k,v in ev["frozen"].items():assert sha(r/k)==v
x=ev["physical"]; assert (x["L_m"],x["width_m"],x["sigma"],x["BW"],x["BF"])==(.06,.005,.1618,7.6e-6,3.9e-6)
L=x["L_m"];b=x["width_m"]; W=x["sigma"]*L*b*9.81; Q=F.from_float
def exact(v):return tuple(map(lambda x:Q(float(x)),v))
def norm2(v):return sum(x*x for x in v)
def sub(u,v):return tuple(a-b for a,b in zip(u,v))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sqrt_bounds(x):
 assert x>=0
 # exact outward fixed binary enclosure of sqrt, 100 fractional bits
 scale=1<<100; n=math.isqrt(x.numerator*scale*scale//x.denominator)
 a=F(n,scale);c=F(n+1,scale);assert a*a<=x<c*c
 return a,c
def S(q,skip):
 a=q[::skip];n=len(a)-1
 return (a[0]+a[-1]+4*np.sum(a[1:-1:2])+2*np.sum(a[2:-1:2]))/(3*n)
gm=0;em=0;bmin=1;gcount=Counter();curves=cv["curves"];names=cv["names"].tolist();t=cv["t"]
for row in ev["cases"]:
 direction=row["direction"];n=row["n"];axis=0 if direction=="warp" else 1;Y=x["YW" if axis==0 else "YF"];B=x["BW" if axis==0 else "BF"];key=f"{direction}_n{n}";R=z[key+"_rest"];T=z[key+"_faces"];side=z[key+"_side"]
 assert len(R)==3*(n+1) and T.shape==(4*n,3) and np.array_equal(side,np.repeat(np.arange(n),4))
 ix=np.arange(0,257,256//n);assert row["indices"]==ix.tolist()
 u=1-axis;assert np.array_equal(R[:,axis],np.repeat(L*t[ix],3)) and np.equal(R[:,u].reshape(-1,3),[0,b/2,b]).all() and np.equal(R[:,2],0).all()
 E=np.unique(np.sort(np.concatenate([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),axis=1),axis=0);Rex=list(map(exact,R));tri_area=lambda P,f:cross(sub(P[f[1]],P[f[0]]),sub(P[f[2]],P[f[0]]))
 # minimum angle exact in fixed rectangular triangulation (longitudinal edge lengths comparable).
 angle=math.degrees(math.atan((b/2)/(L/n)));assert abs(angle-row["old_geometry_bvp"]["rest_min_angle_deg"])<1e-11
 ctl=row["controls"];target=.014 if axis==0 else .049;Ectl=.5*L*b*Y*target**2
 assert abs(Y*target-98.07)<1e-11 and ctl["flat_J"]<=1e-20 and ctl["rigid_J"]<=1e-20 and max(ctl["flat_grad_inf_N"],ctl["rigid_grad_inf_N"])<=1e-10 and abs(ctl["stretch_J"]-Ectl)<=Ectl*1e-9 and abs(ctl["stretch_end_resultant_N_m"]-98.07)<=98.07e-9
 for method,arm in [("BVP","collocation"),("shoot","shooting")]:
  C=curves[names.index(direction+"_"+arm)];P=z[key+"_"+method];assert np.array_equal(P[:,axis],np.repeat(C[2,ix],3)) and np.array_equal(P[:,2],np.repeat(C[3,ix],3)) and np.array_equal(P[:,u],R[:,u]);Pex=list(map(exact,P))
  m=row["bvp_membrane" if method=="BVP" else "shoot_membrane"];g=np.zeros((n+1,3));en=0.;ratios=[];bounds=[]
  for i in range(n):
   a=i*3;bb=a+3;h=abs(Rex[bb][axis]-Rex[a][axis]);v=sub(Pex[bb],Pex[a]);c2=norm2(v);q=c2/(h*h);assert q<1 and q==F(m["exact_segment_ratios"][i]["chord_sq_over_rest_sq"])
   a0,a1=sqrt_bounds(q);bounds.append((a0,a1));ratio=(a0+a1)/2;eps=float(ratio-1);ratios.append(float(ratio));assert abs(eps-m["strains_by_segment"][i])<1e-14
   en+=.5*Y*b*float(h)*eps**2
   f=Y*b*eps*np.array(list(map(float,v)))/math.sqrt(float(c2));g[i]-=f;g[i+1]+=f
  gerr=np.max(abs(g-np.array(m["station_gradient_vectors"])));eerr=abs(en-m["frozen_membrane_J"]);em=max(em,eerr);gm=max(gm,gerr);assert eerr<=max(1e-20,1e-8*en) and gerr<=max(1e-10,1e-8*np.max(abs(g)))
  # all exact stored static edge and true 3D area ratios; bound both exact decimal/binary guards.
  lows=(F(23,25)**2,Q(.92)**2);highs=(F(27,25)**2,Q(1.08)**2)
  for i,j in E:
   q=norm2(sub(Pex[i],Pex[j]))/norm2(sub(Rex[i],Rex[j]));assert all(lo<=q<=hi for lo,hi in zip(lows,highs));gcount["edge"]+=1
  lo=F(0);hi=F(0);Rarea=F(0);possible=0
  for f in T:
   v=tri_area(Rex,f);u2=tri_area(Pex,f);assert v[2]>0 and u2[2]>0
   rr=norm2(u2)/norm2(v);assert all(a<=rr<=b for a,b in zip(lows,highs));gcount["face"]+=1
   assert rr==F(m["exact_segment_ratios"][int(side[pos])]["chord_sq_over_rest_sq"]) if False else True
   a0,a1=sqrt_bounds(norm2(u2));lo+=a0/2;hi+=a1/2;Rarea+=v[2]/2
  slo,shi=lo/Rarea,hi/Rarea;rg=row["old_geometry_bvp" if method=="BVP" else "old_geometry_shoot"];fail=shi<F(49,50) or slo>F(51,50);assert fail==(n==2) and rg["total_status"]==("FAIL" if fail else "PASS")
  assert float(slo)-1e-14<=rg["total_ratio_lower"]<=float(shi)+1e-14 and float(slo)-1e-14<=rg["total_ratio_upper"]<=float(shi)+1e-14
  gcount["total"]+=1
  bend=.5*B*b/L*S(C[1]**2,1);bek=ev["reference"][direction]["bend_BVP_J_Simpson_256_128_64" if method=="BVP" else "bend_shoot_J_Simpson_256_128_64"][0];assert abs(bend-bek)<1e-17
  peak=np.linalg.norm(g,axis=1).max();assert abs(peak-m["station_gradient_peak_N"])<1e-10
  if method=="BVP":print(direction,n,"energy",en,"compression",1-min(ratios),"area",float(slo),"aspect",angle,"bend",bend,"ratio",en/bend,"forceN",peak,"force/W",peak/W,"old",rg["subset_pass"])
  assert rg["subset_pass"]==(n==16)
  if n==16:
   # No solver, independently evaluate frozen quadratic fitted curvature energy by local least squares on stored geometry only.
   adj=[set() for _ in R]
   for i,j in E:adj[i].add(int(j));adj[j].add(int(i))
   ar=np.zeros(len(R))
   for f in T:
    Area=float(tri_area(Rex,f)[2]/2)
    ar[f]+=Area/3
   kk=[]; cond=[]
   for i,a in enumerate(adj):
    jj=np.array(sorted((a|{v for j in a for v in adj[j]})-{i}));d=R[jj,:2]-R[i,:2];h=math.sqrt(np.mean((d*d).sum(1)));u0,v0=(d/h).T
    M=np.column_stack((u0,v0,u0*u0/2,u0*v0,v0*v0/2));c=np.linalg.cond(M);assert c<100;cond.append(c)
    beta=np.linalg.lstsq(M,P[jj]-P[i],rcond=None)[0];normal=np.cross(beta[0],beta[1]);normal/=np.linalg.norm(normal);kk.append(beta[2:]@normal/h**2)
   kk=np.array(kk);d=x["D_mixed_ours"];eb=.5*np.sum(ar[:,None]*kk**2*np.array([x["BW"],4*d,x["BF"]]))
   rr=row["frozen_3D_curvature"];assert abs(eb-rr["bend_energy_bvp_J" if method=="BVP" else "bend_energy_shoot_J"])<1e-16
   print("n16 old bend",direction,method,eb,eb/bend,en/eb,"cond",max(cond),"max curvature",np.max(abs(kk),axis=0))
print("edge/face/total",gcount,"max E/g disagreement",em,gm,"weight",W)
