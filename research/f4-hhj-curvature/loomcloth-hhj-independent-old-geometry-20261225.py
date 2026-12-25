import pathlib,json,hashlib,math
from fractions import Fraction as Q
import numpy as np
from collections import Counter
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-hhj-curvature");e=json.loads((p/"actual/evidence.json").read_text());Z=np.load(p/"actual/geometry.npz",allow_pickle=False)
assert hashlib.sha256((p/"actual/geometry.npz").read_bytes()).hexdigest()==e["geometry_sha"]
V=lambda v:tuple(Q.from_float(float(x)) for x in v)
sub=lambda a,b:tuple(x-y for x,y in zip(a,b))
n2=lambda v:sum(x*x for x in v)
cross=lambda a,b:(a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sqrtb(x):
 s=1<<100;k=math.isqrt(x.numerator*s*s//x.denominator);return Q(k,s),Q(k+1,s)
lo=max(Q(.92),Q(23,25))**2;hi=min(Q(1.08),Q(27,25))**2;co=Counter()
def bound(E):
 A=2*E;A[:,:,:2]+=1;l=A.min(1);h=A.max(1);mx=np.maximum(abs(l[:,2]),abs(h[:,2]));mn=np.where(l[:,2]*h[:,2]<=0,0,np.minimum(abs(l[:,2]),abs(h[:,2])));d0=l[:,0]*l[:,1]-mx*mx;d1=h[:,0]*h[:,1]-mn*mn
 return [np.sqrt(l[:,:2].min()),np.sqrt(h[:,:2].max()),max(mx/np.sqrt(l[:,0]*l[:,1])),d0.min()],(np.sqrt(d0.min()),np.sqrt(d1.max()))
uv6=np.array([[0.,0.],[1.,0.],[0.,1.],[.5,0.],[.5,.5],[0.,.5]]);edges=[(0,1),(1,2),(2,0)]
l=np.column_stack([1-uv6.sum(1),uv6]);m=e["F4"]
for g in e["groups"]:
 n=g["n"];key=f'n{n}_alt{int(g["alt"])}';r=Z[key+"_r"];fs=Z[key+"_f3"];f=Z[key+"_f6"];E=Z[key+"_ey"];R=list(map(V,np.column_stack([r,np.zeros(len(r))])))
 rr=r[fs];X=np.stack([rr[:,1]-rr[:,0],rr[:,2]-rr[:,0]],axis=2);inv=np.linalg.inv(X);B=np.concatenate([-inv.sum(1)[:,None,:],inv],axis=1)
 dN=np.concatenate([B[:,None,:,:]*(4*l[None,:,:,None]-1),np.stack([4*(l[None,:,a,None]*B[:,None,b,:]+l[None,:,b,None]*B[:,None,a,:]) for a,b in edges],axis=2)],axis=2)
 for rec in g["fixtures"]:
  prefix=key+"_"+rec["name"];P=Z[prefix+"_P"];F=np.einsum("tai,tqaj->tqij",P[f],dN);a,b=F[...,0],F[...,1];E6=np.stack([(a*a).sum(-1)/2-.5,(b*b).sum(-1)/2-.5,(a*b).sum(-1)/2],axis=2)
  assert np.max(abs(E6-Z[prefix+"_raw_E6"]))<1e-12
  EB=E6.copy()
  for j,(a,b) in enumerate(edges):EB[:,j+3]=2*EB[:,j+3]-.5*(EB[:,a]+EB[:,b])
  proj=np.einsum("qp,tpc->tqc",np.column_stack([np.ones(3),uv6[:3]]),Z[prefix+"_projected_Ecoeff"].reshape(len(f),3,3))
  rg,rb=bound(EB);pg,_=bound(proj);z=rec["geometry"]
  for k,v in [("raw_p2_metric",rg),("regge1_metric",pg)]:
   gt=z[k];assert np.allclose(v,[gt["min_length_bound"],gt["max_length_bound"],gt["max_abs_cos_bound"],gt["det_lower_bound"]],atol=1e-12,rtol=1e-8)
   assert v[0]>=.92-1e-12 and v[1]<=1.08+1e-12 and v[2]<=math.sin(math.radians(8))+1e-12 and v[3]>0
  assert np.allclose(rb,z["raw_curved_local_area_ratio_bound"],atol=1e-12,rtol=1e-8) and rb[0]>=.92-1e-12 and rb[1]<=1.08+1e-12;co["physical_metric_and_area_local"]+=1
  rawTotal=z["raw_curved_total_area_ratio"];assert z["raw_curved_total_area_gate"]==(.98<=rawTotal<=1.02);co["curved_total_fail"]+=not z["raw_curved_total_area_gate"]
  PP=list(map(V,P));old=z["old_p1"]
  edge_bad=sum(not lo<=n2(sub(PP[i],PP[j]))/n2(sub(R[i],R[j]))<=hi for i,j in E);assert edge_bad==old["edge_failures"]
  face_bad=0;sum0=Q(0);al=Q(0);au=Q(0)
  for i,j,k in fs:
   v=cross(sub(R[j],R[i]),sub(R[k],R[i]));a=cross(sub(PP[j],PP[i]),sub(PP[k],PP[i]));assert v[2]>0;face_bad+=not lo<=n2(a)/n2(v)<=hi
   q,qq=sqrtb(n2(a));al+=q/2;au+=qq/2;sum0+=v[2]/2
  assert face_bad==old["face_failures"];ok=max(Q(.98),Q(49,50))<=al/sum0<=au/sum0<=min(Q(1.02),Q(51,50));assert old["total_area"]==("PASS" if ok else "FAIL")
  angle=math.degrees(math.atan((.005/2)/(.06/n)));assert abs(angle-old["min_rest_angle_deg"])<1e-10
  co["edges"]+=len(E);co["faces"]+=len(fs);co["old_area_fail"]+=not ok;co["old_aspect_fail"]+=not old["old_aspect_pass"];co["edge_fail"]+=bool(edge_bad);co["face_fail"]+=bool(face_bad)
  hold=not ok or not old["old_aspect_pass"] or bool(edge_bad or face_bad);assert hold==("legacy P1 geometry threshold" in z["physical_holds"]);co["P1_hold"]+=hold
print("old and actual metric independent",co)
