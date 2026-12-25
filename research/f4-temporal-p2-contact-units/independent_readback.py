import json,pathlib,hashlib,math,time
from fractions import Fraction as Q
from itertools import combinations
from functools import lru_cache
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-temporal-p2-contact-units")
e=json.loads((p/"evidence.json").read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(p/"PLAN.md")==e["plan_sha256"] and sha(p/"temporal_units.py")==e["source_sha256"]
rho=Q(e["rho"]);guard=Q(e["guard"]);gap=Q(e["gap"]);assert rho==Q(439,2000) and guard==Q(1,1000) and gap==Q(11,25)
V=lambda x:tuple(map(Q,x))
def mat(a):return tuple(map(V,a))
def net(a):return tuple(map(mat,a))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def mul(a,v):return tuple(a*x for x in v)
def sv(v):return tuple(map(sum,zip(*v)))
def dot(a,b):return sum(a*b for a,b in zip(a,b))
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def bbox(v):return tuple((min(y[i] for y in v),max(y[i] for y in v)) for i in range(3))
def boxq(B):return sum(max(Q(0),a,-b)**2 for a,b in B)
u=((Q(1),Q(0),Q(0)),(Q(0),Q(1),Q(0)),(Q(0),Q(0),Q(1)));pairs=[(0,1),(1,2),(2,0)]
def mids(q):return tuple(mul(Q(1,2),add(q[a],q[b])) for a,b in pairs)
AB,BC,CA=mids(u);red=((u[0],AB,CA),(AB,u[1],BC),(CA,BC,u[2]),(AB,BC,CA))
uv=u+mids(u)
def evalxy(b):return (10*b[1],10*b[2])
def bern_samples(a,b,c):return a,sub(mul(2,b),mul(Q(1,2),add(a,c))),c
def space_samples(N):return N[:3]+tuple(sub(mul(2,N[i+3]),mul(Q(1,2),add(N[a],N[b]))) for i,(a,b) in enumerate(pairs))
def direct(C,b,t,order=0):
 w=[z*(2*z-1) for z in b]+[4*b[a]*b[c] for a,c in pairs]
 tv=[1,t,t*t] if order==0 else ([0,1,2*t] if order==1 else [0,0,2])
 return sv([mul(wi*ti,v) for wi,X in zip(w,C) for ti,v in zip(tv,X)])
def bspace(C,b):
 w=[z*z for z in b]+[2*b[a]*b[c] for a,c in pairs];return sv([mul(a,v) for a,v in zip(w,C)])
def btime(C,t):return [sv([mul(a,v) for a,v in zip(((1-t)**2,2*t*(1-t),t*t),X)]) for X in zip(*C)]
def timepath(s):
 a=Q(0);b=Q(1)
 for v in s:
  assert v in "01";mid=(a+b)/2
  if v=="0":b=mid
  else:a=mid
 return a,b
def spacepath(s):
 a=u
 for v in s:a=tuple(sv([mul(w,y) for w,y in zip(x,a)]) for x in red[int(v)])
 return a
# Independent actual restrictions from authored power-coeff evaluated at the 6 spatial Lagrange nodes in each time sample and time endpoints/midpoint.
@lru_cache(None)
def restriction(C,tpath,spath):
 a,b=timepath(tpath);s=spacepath(spath);uv_=s+mids(s)
 mid=(a+b)/2
 ns=tuple(space_samples(tuple(direct(C,v,q) for v in uv_)) for q in (a,mid,b))
 return tuple(tuple(bern_samples(*n)[k] for n in zip(*ns)) for k in range(3))
def direct108(A,B):
 return bbox([sub(b,a) for t in range(3) for a in A[t] for b in B[t]])
def sqrtlo(q):return Q(math.isqrt(q.numerator*10**24//q.denominator),10**12)
def checkbound(A,B,r):
 box=direct108(A,B);d=boxq(box)
 assert box==mat(r["relative_box"]) and d==Q(r["gap2"]) and sqrtlo(d)==Q(r["gap_lower"]) and r["clear"]==(d>=gap*gap)
 return d
def kinematic(C,dt,r):
 v=tuple(tuple(mul(2/dt,sub(b,a)) for a,b in zip(C[k],C[k+1])) for k in (0,1))
 acc=tuple(mul(1/dt,sub(b,a)) for a,b in zip(*v));dp=tuple(tuple(sub(b,a) for a,b in zip(C[0],D)) for D in C)
 assert v==net(r["velocity_controls"]) and acc==mat(r["acceleration_controls"]) and dp==net(r["displacement_controls"])
 for k,x in [("velocity_range",[v for c in v for v in c]),("acceleration_range",acc),("displacement_range",[v for c in dp for v in c]),("position_range",[v for c in C for v in c])]:
  assert bbox(x)==mat(r[k])
def poly(C,x,y):return sv([mul(w,v) for w,v in zip([1,x,y,x*x,x*y,y*y],C)])
def deriv(C,x,y):return sv([C[1],mul(2*x,C[3]),mul(y,C[4])]),sv([C[2],mul(x,C[4]),mul(2*y,C[5])])
def hess(C):return mul(2,C[3]),C[4],C[4],mul(2,C[5])
def regular(S,C,r):
 pol=net(r["polynomial_controls"]);H=net(r["hessian_controls"])
 common=mat(r["chart_common_translation"]);assert common==((0,0,-1),(Q(1,2),0,0),(1,0,1))
 for k in range(3):
  c=pol[k];assert c[0][:2]==(0,0) and c[1][:2]==(1,0) and c[2][:2]==(0,1) and all(x[:2]==(0,0) for x in c[3:])
  assert all(add(poly(c,*evalxy(v)),common[k])==bspace(C[k],v) for v in uv)
  assert hess(c)==H[k]
 h=tuple(tuple(max(abs(H[k][i][j]) for k in range(3)) for j in range(3)) for i in range(4));assert h==mat(r["componentwise_hessian_abs_upper"])
 B=Q(r["B_upper"]);assert B**2>=sum(dot(v,v) for v in h) and rho*B<1 and Q(r["m"])==1 and 1-rho*B==Q(r["strict_margin"])
 return pol,B
def source(a,b,c):return V([a,b,c])
zero=source(0,0,0)
def six(a,b=None):return (a,)*3+((a if b is None else b),)*3
spec=[
 ("affine_common_clear",six(zero),six(source(".8",0,0))),
 ("curved_time_space_clear",six(zero,source("-.1",0,0)),six(source(".95","-1.4","1.4"),source(".85","-1.4","1.4"))),
 ("curvature_changes_clear",six(zero),six(source(".8",0,0),source(".8","-.4",".4"))),
 ("interior_time_overlap",six(zero),six(source("1.2","-1.6","1.6"),source(".9","-1.6","1.6"))),
 ("guard_only_hold",six(zero),six(source(".8","-1.442","1.442"))),
 ("affine_cross_negative",six(zero),six(source(".8","-1.6",0)))]
assert len(e["cases"])==6 and e["preflight"]["status"]=="PASS"
count=0;positions=0;derivatives=0
for rec,(name,aa,bb) in zip(e["cases"],spec):
 assert rec["fixture"]==name
 powers=[];roots=[];regs=[]
 for side,z in zip(("A","B"),(aa,bb)):
  R=rec[side];assert mat(R["z_power_coeffs"])==z and mat(R["chart"])==((0,0),(10,0),(0,10))
  C=tuple(((x,y,a-1),(1,0,b+2),(0,0,c)) for (x,y),(a,b,c) in zip(map(evalxy,uv),z));assert net(R["node_xyz_power_coeffs"])==C
  roots.append(restriction(C,"",""));assert roots[-1]==net(R["net"]);powers.append(C)
  LN=tuple(tuple(bern_samples(*v)[k] for v in zip(*[tuple(direct(C,b,t) for b in uv) for t in (Q(0),Q(1,2),Q(1))])) for k in range(3))
  assert LN==net(R["lagrange_temporal_controls"])
  regs.append(regular(R,roots[-1],rec["regularity"+side]))
  kinematic(roots[-1],Q(1),rec["kinematics"+side])
  # root and child exact derivative continuity and sampled polynomial evaluation.
  for b in uv+((Q(1,3),)*3,(Q(1,7),Q(2,7),Q(4,7))):
   for t in (Q(0),Q(1,4),Q(1,2),Q(3,4),Q(1)):
    assert bspace(btime(roots[-1],t),b)==direct(C,b,t);positions+=1
    v=tuple(tuple(mul(2,sub(c,a)) for a,c in zip(roots[-1][i],roots[-1][i+1])) for i in (0,1))
    acc=tuple(sub(c,a) for a,c in zip(*v));assert bspace(tuple(add(mul(1-t,a),mul(t,c)) for a,c in zip(*v)),b)==direct(C,b,t,1) and bspace(acc,b)==direct(C,b,t,2);derivatives+=1
   for path,j in [("0",1),("1",0)]:
    D=restriction(C,path,"");Vd=tuple(mul(4,sub(b,a)) for a,b in zip(D[j],D[j+1]))
    assert bspace(Vd,b)==direct(C,b,Q(1,2),1)
 A,B=roots;CA,CB=powers
 def static(T,t):
  x=tuple(btime(T,t));return (x,x,x)
 for k,t in [("end0",Q(0)),("end1",Q(1))]:
  assert checkbound(static(A,t),static(B,t),rec[k])>=gap*gap
 Aasync=bbox([v for g in A for v in g]);Basync=bbox([v for g in B for v in g]);Dasync=tuple((bl-ah,bh-al) for (al,ah),(bl,bh) in zip(Aasync,Basync))
 assert Aasync==mat(rec["asynchronous"]["A"]) and Basync==mat(rec["asynchronous"]["B"]) and Dasync==mat(rec["asynchronous"]["difference_unsynchronized"]) and boxq(Dasync)==Q(rec["asynchronous"]["gap2"])
 if "proof" in rec:
  leaf=[];nodes=[0];splits={"T":0,"A":0,"B":0};calls=[0]
  def go(r,paths):
   assert tuple(r[k] for k in ["t_path","a_path","b_path"])==paths;pt,pa,pb=paths
   A=restriction(CA,pt,pa);B=restriction(CB,pt,pb);assert A==net(r["A"]) and B==net(r["B"]) and timepath(pt)==V(r["time"])
   d=checkbound(A,B,r["bound"]);nodes[0]+=1
   if "children" not in r:
    assert r["status"]=="CLEAR" and d>=gap*gap;leaf.append((paths,sqrtlo(d)));a,b=timepath(pt)
    kinematic(A,b-a,r["kinematicsA"]);kinematic(B,b-a,r["kinematicsB"]);return
   assert d<gap*gap and r["status"]=="CLEAR"
   scores={}
   for j,key in enumerate("TAB"):
    if len(paths[j])>=8:continue
    ds=[]
    for k in range(2 if j==0 else 4):
     n=list(paths);n[j]+=str(k);v,a,b=n;ds.append(boxq(direct108(restriction(CA,v,a),restriction(CB,v,b))))
    scores[key]=min(ds);calls[0]+=len(ds)
   assert scores=={k:Q(v) for k,v in r["lookahead_scores2"].items()}
   pick=max(scores,key=lambda k:(scores[k],-"TAB".index(k)));assert pick==r["split"];splits[pick]+=1;j="TAB".index(pick)
   assert len(r["children"])==(2 if j==0 else 4)
   for k,rr in enumerate(r["children"]):
    pp=list(paths);pp[j]+=str(k);go(rr,tuple(pp))
  proof=rec["proof"];go(proof["tree"],("","",""));measure=sum(Q(1,2**len(t)*4**(len(a)+len(b))) for (t,a,b),v in leaf)
  prefix=lambda x,y:x.startswith(y) or y.startswith(x)
  assert all(not all(prefix(a,b) for a,b in zip(x,y)) for (x,_),(y,_) in combinations(leaf,2))
  assert measure==1==Q(proof["covered_param_fraction"]) and len(leaf)==proof["leaf_count"] and nodes[0]==proof["visited"] and splits==proof["splits"] and calls[0]+1==proof["bound_evaluations"]
  assert min(v for _,v in leaf)==Q(proof["leaf_min_gap_lower"])
  print(name,"nodes",nodes[0],"splits",splits,"leaves",len(leaf),"clearance lower",float(min(v for _,v in leaf)))
  count+=nodes[0]
 elif name=="guard_only_hold":
  checkbound(A,B,rec["initial_full_bound"]);t=Q(1,2);b=(Q(1,3),)*3;v=direct(CB,b,t)[2]-direct(CA,b,t)[2]
  assert aa==six(zero) and bb==six(source(".8","-1.442","1.442"))
  assert v==Q(879,2000)==Q(rec["analytic_min_mid_surface_gap"]) and v-2*rho==Q(1,2000)==Q(rec["physical_offset_gap"]) and 2*rho<v<gap
  print(name,"all-time exact physical offset min",v-2*rho,"HOLD guard",guard)
 else:
  checkbound(A,B,rec["initial_full_bound"]);w=rec["witness"];t=Q(w["t"]);assert t==Q(1,2)
  point=[]
  for idx,(C,(pol,Bu),key) in enumerate(zip(powers,regs,("A","B"))):
   b=V(w["bary"+key]);assert b==(Q(1,3),)*3 and sum(b)==1
   pp=direct(C,b,t);assert pp==V(w["midpoint"+key]);P=tuple(btime(pol,t));x,y=evalxy(b);dx,dy=deriv(P,x,y)
   assert (dx,dy)==mat(w["chart_jac"+key]) and cross(dx,dy)==(0,0,1)
   wo=Q(w["w"+key]);assert abs(wo)<rho and 1-abs(wo)*Bu==Q(w["regular_margin"+key])>0
   point.append(add(pp,(0,0,wo)))
  assert point[0]==point[1]==V(w["point"]) and Q(w["interior_offset_margin"])==rho-max(abs(Q(w["wA"])),abs(Q(w["wB"])))
  if name=="interior_time_overlap":
   checkbound(static(A,t),static(B,t),rec["actual_middle_bound"])
   lin=lambda C:(C[0],tuple(mul(Q(1,2),add(a,b)) for a,b in zip(C[0],C[2])),C[2])
   assert checkbound(lin(A),lin(B),rec["false_endpoint_linear_bound"])>=gap*gap
   assert all(direct(CB,u,t)[2]-direct(CA,u,t)[2]>gap for u in uv)
  print(name,"actual interior regular same-time common offset",point[0],"margin",w["interior_offset_margin"])
# preflight deliberate depth0 HOLD root not clear and no children; saved exact minimum .05, no witness.
c=e["preflight"]["depth0_control"];assert c["status"]=="HOLD_DEPTH" and c["leaf_count"]==0 and Q(c["tree"]["bound"]["gap_lower"])==Q(1,20)
assert count==sum(c["proof"]["visited"] for c in e["cases"] if "proof" in c)
assert positions==derivatives==480 and e["overall"]=="UNIT_SCREEN_GO_EXPECTED_CLASSIFICATIONS_ONLY"
print("readback direct positions/derivatives",positions,derivatives,"tree nodes",count,"root preflight depth0 HOLD")
