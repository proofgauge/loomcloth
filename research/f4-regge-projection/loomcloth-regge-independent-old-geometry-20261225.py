import hashlib,json,pathlib,math
from fractions import Fraction as F
from collections import Counter
import numpy as np
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-regge-projection");e=json.loads((p/"actual/evidence.json").read_text());z=np.load(p/"actual/geometry.npz",allow_pickle=False)
assert hashlib.sha256((p/"actual/geometry.npz").read_bytes()).hexdigest()==e["geometry_sha"]
Q=lambda a:tuple(F.from_float(float(x)) for x in a)
sub=lambda a,b:tuple(x-y for x,y in zip(a,b))
n2=lambda v:sum(x*x for x in v)
cross=lambda a,b:(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sqrtb(x):
 s=1<<100;k=math.isqrt(x.numerator*s*s//x.denominator);return F(k,s),F(k+1,s)
lo=max(F(.92),F(23,25))**2;hi=min(F(1.08),F(27,25))**2;co=Counter()
for gr in e["groups"]:
 n=gr["n"];axis=gr["axis"];r=z[f"n{n}_r"];R=list(map(Q,np.column_stack([r,np.zeros(len(r))])));fs=z[f"n{n}_f3"];E=np.unique(np.sort(np.concatenate([fs[:,[0,1]],fs[:,[1,2]],fs[:,[2,0]]]),axis=1),axis=0)
 angle=math.degrees(math.atan((.005/2)/(.06/n)))
 for rec in gr["fixtures"]:
  P=list(map(Q,z[f"{axis}_n{n}_{rec['name']}_P"]));old=rec["old_p1"]
  edge_bad=sum(not lo<=n2(sub(P[i],P[j]))/n2(sub(R[i],R[j]))<=hi for i,j in E)
  assert edge_bad==old["edge_failures"]
  total0=F(0);al=F(0);au=F(0);face_bad=0
  for i,j,k in fs:
   r=cross(sub(R[j],R[i]),sub(R[k],R[i]));q=cross(sub(P[j],P[i]),sub(P[k],P[i]));assert r[2]>0
   face_bad+=not lo<=n2(q)/n2(r)<=hi;a,b=sqrtb(n2(q));al+=a/2;au+=b/2;total0+=r[2]/2
  assert face_bad==old["face_failures"];ok=max(F(.98),F(49,50))<=al/total0<=au/total0<=min(F(1.02),F(51,50))
  assert old["total_area"]==("PASS" if ok else "FAIL")
  assert abs(old["min_rest_angle_deg"]-angle)<1e-10
  co["edges"]+=len(E);co["faces"]+=len(fs);co["area"]+=1;co["edge_fail_cases"]+=bool(edge_bad);co["face_fail_cases"]+=bool(face_bad);co["area_fail_cases"]+=not ok;co["aspect_fail_cases"]+=not old["old_aspect_pass"]
  hold=not ok or not old["old_aspect_pass"] or bool(edge_bad or face_bad);assert hold==("legacy P1 endpoint/aspect geometry" in rec["diagnostic_holds"])
  co["P1_hold"]+=hold
print(co)
