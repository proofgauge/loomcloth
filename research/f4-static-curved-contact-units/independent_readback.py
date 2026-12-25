import json,pathlib,hashlib,math
from fractions import Fraction as Q
from itertools import combinations
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-static-curved-contact-units");e=json.loads((p/"evidence.json").read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(p/"PLAN.md")==e["plan_sha256"] and sha(p/"contact_units.py")==e["source_sha256"]
rho=Q(e["rho"]);guard=Q(e["guard"]);gap=Q(e["required_gap"]);assert rho==Q(439,2000) and guard==Q(1,1000) and gap==2*rho+guard==Q(11,25)
V=lambda x:tuple(map(Q,x))
def P(x):return tuple(map(V,x))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def scale(s,v):return tuple(s*x for x in v)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def square(v):return dot(v,v)
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sumv(vs):return tuple(map(sum,zip(*vs)))
U=((Q(1),Q(0),Q(0)),(Q(0),Q(1),Q(0)),(Q(0),Q(0),Q(1)))
pairs=((0,1),(1,2),(2,0)); mids=lambda u:tuple(scale(Q(1,2),add(u[i],u[j])) for i,j in pairs)
AB,BC,CA=mids(U);RED=((U[0],AB,CA),(AB,U[1],BC),(CA,BC,U[2]),(AB,BC,CA))
def lag(nodes,u):
 w=[v*(2*v-1) for v in u]+[4*u[i]*u[j] for i,j in pairs]
 return sumv([scale(a,b) for a,b in zip(w,nodes)])
def bern_from_samples(nodes,u):
 corners=tuple(lag(nodes,v) for v in u);edge_nodes=tuple(lag(nodes,v) for v in mids(u))
 return corners+tuple(sub(scale(2,edge_nodes[k]),scale(Q(1,2),add(corners[i],corners[j]))) for k,(i,j) in enumerate(pairs))
def evalbern(B,u):
 w=[v*v for v in u]+[2*u[i]*u[j] for i,j in pairs]
 return sumv([scale(a,b) for a,b in zip(w,B)])
def glob(path):
 uv=U
 for step in path:
  child=RED[int(step)];uv=tuple(sumv([scale(c,v) for c,v in zip(u,uv)]) for u in child)
 return uv
def norm_bracket(q):
 s=10**12;k=math.isqrt(q.numerator*s*s//q.denominator);lo=Q(k,s);hi=lo if lo*lo==q else Q(k+1,s)
 assert lo*lo<=q<=hi*hi;return lo,hi
def dev(b):return max(square(sub(b[k+3],scale(Q(1,2),add(b[i],b[j])))) for k,(i,j) in enumerate(pairs))
def boxdist(A,B):
 return sum(max(Q(0),min(x[i] for x in A)-max(y[i] for y in B),min(y[i] for y in B)-max(x[i] for x in A))**2 for i in range(3))
def pair(A,B,rec):
 h=boxdist(A,B);l=boxdist(A[:3],B[:3]);a=Q(2,3)*norm_bracket(dev(A))[1];b=Q(2,3)*norm_bracket(dev(B))[1]
 out={"hull_gap2":h,"proxy_gap2":l,"deltaA_upper":a,"deltaB_upper":b,"hull_lower":norm_bracket(h)[0],"proxy_lower":norm_bracket(l)[0]-a-b}
 assert all(v==Q(rec[k]) for k,v in out.items())
 assert rec["hull_clear"]==(h>=gap**2) and rec["proxy_clear"]==(l>=(gap+a+b)**2)
 return max(out["hull_lower"],out["proxy_lower"])
# Stored synthetic preflight: actual interpolation and all 4 child restrictions by exact Lagrange (no source import).
pre=e["preflight"];S=P(pre["sample_nodes"]);B=P(pre["sample_controls"]);assert bern_from_samples(S,U)==B
def evalpoly(co,x,y):return sumv([scale(k,v) for k,v in zip((1,x,y,x*x,x*y,y*y),co)])
for u in U+mids(U)+((Q(1,3),)*3,(Q(1,7),Q(2,7),Q(4,7)),(Q(3,8),Q(5,16),Q(5,16))):
 assert lag(S,u)==evalbern(B,u)==evalpoly(P(pre["sample_poly"]),10*u[1],10*u[2])
for uv in RED:
 B2=bern_from_samples(S,uv);assert dev(B2)==dev(B)/16
assert pre["exact_child_checks"]==36
for rec in e["cases"]:
 for k in ("A","B"):
  if k in rec:
   a=rec[k];nn=P(a["nodes"]);bc=P(a["bernstein"]);assert bc==bern_from_samples(nn,U)
   xy=P(a["chart"])
   for u,pt in zip(U+mids(U),nn):
    assert sumv([scale(l,v) for l,v in zip(u,xy)])==pt[:2] and lag(nn,u)==evalbern(bc,u)==pt
 if rec["status"]=="CLEAR":
  A=P(rec["A"]["nodes"]);B=P(rec["B"]["nodes"]);pair(bern_from_samples(A,U),bern_from_samples(B,U),rec["initial"])
  leaves=[];mins=[]
  for q in rec["leaves"]:
   a,b=q["pathA"],q["pathB"];leaves.append((a,b));A2=bern_from_samples(A,glob(a));B2=bern_from_samples(B,glob(b))
   assert A2==P(q["A"]) and B2==P(q["B"])
   mins.append(pair(A2,B2,q));assert q["hull_clear"] or q["proxy_clear"]
  # disjoint product cells and exact measure 1 = complete cover; closed triangular cells overlap only on boundary.
  prefix=lambda a,b:a.startswith(b) or b.startswith(a)
  assert all(not(prefix(a,c) and prefix(b,d)) for (a,b),(c,d) in combinations(leaves,2))
  assert sum(Q(1,4**(len(a)+len(b))) for a,b in leaves)==1
  assert min(mins)==Q(rec["leaf_min_lower"])>=gap and rec["leaf_count"]==len(leaves)
  print(rec["fixture"],"leaf coverage",len(leaves),"min gap lower mm",float(min(mins)))
def deriv(C,x,y):return (sumv([C[1],scale(2*x,C[3]),scale(y,C[4])]),sumv([C[2],scale(x,C[4]),scale(2*y,C[5])]))
def hessian(C):return (scale(2,C[3]),C[4],C[4],scale(2,C[5]))
def graph(C):return C[0][:2]==(0,0) and C[1][:2]==(1,0) and C[2][:2]==(0,1) and all(v[:2]==(0,0) for v in C[3:])
def verify_poly(co,nodes):
 assert graph(co)
 for x,y,z in P(nodes):assert evalpoly(co,x,y)==(x,y,z)
def hessnorm2(C):return sum(square(v) for v in hessian(C))
c=e["cases"][2];A=P(c["polyA"]);B=P(c["polyB"]);verify_poly(A,c["A"]["nodes"]);verify_poly(B,c["B"]["nodes"])
u=V(c["barycentric"]);assert all(x>0 for x in u) and sum(u)==1
pa=lag(P(c["A"]["nodes"]),u);pb=lag(P(c["B"]["nodes"]),u);assert pa==V(c["pA"]) and pb==V(c["pB"]) and pa[2]==0 and pb[2]==Q(2,5)
na=cross(*deriv(A,*pa[:2]));nb=cross(*deriv(B,*pb[:2]));assert na==nb==(0,0,1)
wa=Q(c["wA"]);wb=Q(c["wB"]);pt=add(pa,scale(wa,na));assert pt==add(pb,scale(wb,nb))==V(c["point"]) and abs(wa)<rho and abs(wb)<rho
for C,w,k in [(A,wa,"A"),(B,wb,"B")]:
 bound=Q(c["H_"+k+"_upper"]);assert bound**2>=hessnorm2(C) and abs(w)*bound<1
 assert Q(c["focal_regular_margin_"+k])==1-abs(w)*bound
assert all(v[2]>gap for v in P(c["B"]["nodes"]))
print("actual overlap interior common point",pt,"margin",float(rho-max(abs(wa),abs(wb))),"regular B",c["focal_regular_margin_B"])
for c in e["cases"][3:5]:
 A=P(c["polyA"]);B=P(c["polyB"]);verify_poly(A,c["A"]["nodes"]);verify_poly(B,c["B"]["nodes"])
 assert P(c["A"]["chart"])==((0,0),(10,0),(0,10)) and P(c["B"]["chart"])==((10,10),(0,10),(10,0))
 for row in c["shared_edge"]:
  x,y=V(row["xy"]);assert evalpoly(A,x,y)==evalpoly(B,x,y)==V(row["pA"])==V(row["pB"]) and deriv(A,x,y)==P(row["gradA"]) and deriv(B,x,y)==P(row["gradB"])
 assert c["C0"]
 if c["C1"]:
  assert A==B;H=Q(c["hessian_upper"]);assert H**2>=hessnorm2(A) and Q(c["m"])==1
  # common C1 graph => |deltaP|² >= |v-u|², Taylor normal projections <= H/2 |v-u|² each.
  # equality of normal offsets would force |deltaP|² <= rho*H*|v-u|², contradicting m² > rho*H.
  assert 1>rho*H and 1-rho*H==Q(c["strict_margin"])
  print("C1 common polynomial injectivity margin",float(1-rho*H))
 else:
  a=cross(*deriv(A,Q(5),Q(5)));b=cross(*deriv(B,Q(5),Q(5)))
  assert a==V(c["normalA"]) and b==V(c["normalB"]) and square(cross(a,b))==Q(c["normal_cross2"])>0 and c["status"]=="HOLD_C0_SEAM"
  print("C0 normals cross²",square(cross(a,b)),"HOLD")
c=e["cases"][5];A=P(c["poly"]);verify_poly(A,c["A"]["nodes"]);u=V(c["barycentric"]);p0=lag(P(c["A"]["nodes"]),u);assert all(x>0 for x in u) and p0==(0,0,0)
px,py=deriv(A,0,0);nn=cross(px,py);H=hessian(A);nx=(-H[0][2],-H[2][2],0);ny=(-H[1][2],-H[3][2],0);w=Q(c["w"]);assert 0<w<rho and nx==V(c["normal_x"]) and ny==V(c["normal_y"])
Fx=add(px,scale(w,nx));Fy=add(py,scale(w,ny));assert Fx==(0,0,0) and dot(cross(Fx,Fy),nn)==0==Q(c["determinant"])
print("focal rank loss exact offset",w,"margin",rho-w)
assert e["overall"]=="UNIT_SCREEN_GO_EXPECTED_CLASSIFICATIONS_ONLY" and len(e["cases"])==6
