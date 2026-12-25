"""Independent exact represented-chord feasibility tester; no solver/render.
Inputs dyadic integer coordinates. Non-adjacent clearance >94mm is a
conditional shell enclosure check, NOT complete physical thick-shell proof.
Thin adjacent faces need a separate shared-simplex certificate.
"""
from __future__ import annotations
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path
import numpy as np
import hashlib,json,math,resource,time
GAP=Q(94,1000)
MAX_DEPTH=6
MAX_CALLS=40000
WALL=25.0
ROOT=Path("loomcloth-tear-curtain-local/corrected/c80-fullness")
SHA="908a5a51db3aae463686eba8bda6d921e7ba7e11ae7215fa507e7f281677d204"
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def neg(a):return tuple(-x for x in a)
def mul(a,t):return tuple(x*t for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def norm2(a):return dot(a,a)
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sumv(v):return tuple(sum(x) for x in zip(*v))
def norm1(v):return sum(map(abs,v))
def edges(t):return ((t[0],t[1]),(t[1],t[2]),(t[2],t[0]))
def diffs(t):return tuple(sub(b,a) for a,b in edges(t))
def normal(t):return cross(sub(t[1],t[0]),sub(t[2],t[0]))
def to_int(X):
    X=np.asarray(X)
    if X.ndim!=3 or X.shape[0]!=2 or X.shape[-1]!=3 or X.dtype!=np.float64 or not np.isfinite(X).all():
        raise ValueError("finite float64 two key poses")
    rats=[float(x).as_integer_ratio() for x in X.flat]
    S=max(d for _,d in rats)
    assert all(S%d==0 for _,d in rats)
    z=[n*(S//d) for n,d in rats]
    pts=[tuple(z[i:i+3]) for i in range(0,len(z),3)]
    return tuple(pts[:X.shape[1]]),tuple(pts[X.shape[1]:]),S
def interp2(a,b):return tuple(add(x,y) for x,y in zip(a,b)) # scale doubles
def scale2(a):return tuple(mul(x,2) for x in a)
def pseg(p,a,b):
    e=sub(b,a);u=sub(p,a);ee=norm2(e);assert ee>0
    s=dot(e,u)
    if s<=0:return Q(norm2(u))
    if s>=ee:return Q(norm2(sub(p,b)))
    return Q(norm2(u)*ee-s*s,ee)
def ptri(p,t):
    a,b,c=t;n=normal(t);nn=norm2(n);assert nn>0;u,v,w=sub(b,a),sub(c,a),sub(p,a)
    d00,d01,d11,d20,d21=dot(u,u),dot(u,v),dot(v,v),dot(w,u),dot(w,v)
    D=d00*d11-d01*d01;assert D==nn
    s=d11*d20-d01*d21;z=d00*d21-d01*d20
    if s>=0 and z>=0 and s+z<=D:return Q(dot(w,n)**2,nn)
    return min(pseg(p,x,y) for x,y in edges(t))
def segseg(a,b,c,d):
    u,v,w=sub(b,a),sub(d,c),sub(a,c)
    uu,uv,vv,uw,vw=dot(u,u),dot(u,v),dot(v,v),dot(u,w),dot(v,w)
    det=uu*vv-uv*uv;assert uu>0 and vv>0 and det>=0
    if det:
        ss=uv*vw-vv*uw;tt=uu*vw-uv*uw
        if 0<=ss<=det and 0<=tt<=det:return Q(dot(w,cross(u,v))**2,det)
    return min(pseg(a,c,d),pseg(b,c,d),pseg(c,a,b),pseg(d,a,b))
def pierce(a,b,T):
    n=normal(T);x=dot(sub(a,T[0]),n);y=dot(sub(b,T[0]),n)
    if (x>0 and y>0) or (x<0 and y<0) or x==y:return False
    D=x-y;P=sub(mul(b,x),mul(a,y))
    if D<0:D=-D;P=neg(P)
    # P/D in the face plane. Oriented edge halfspaces.
    return all(dot(cross(sub(v,u),sub(P,mul(u,D))),n)>=0 for u,v in edges(T))
def dist2(A,B):
    if not norm2(normal(A)) or not norm2(normal(B)):raise ValueError("degenerate triangle")
    if any(pierce(a,b,B) for a,b in edges(A)) or any(pierce(a,b,A) for a,b in edges(B)):
        return Q(0),"finite_edge_face"
    vals=[(ptri(x,B),"VF") for x in A]+[(ptri(x,A),"VF") for x in B]
    vals.extend((segseg(a,b,c,d),"EE") for a,b in edges(A) for c,d in edges(B))
    return min(vals,key=lambda k:k[0])
def ncontrol(a,b):
    u0,v0=sub(a[1],a[0]),sub(a[2],a[0]);u1,v1=sub(b[1],b[0]),sub(b[2],b[0])
    return (mul(cross(u0,v0),2),add(cross(u0,v1),cross(u1,v0)),mul(cross(u1,v1),2)) # 2*Bernstein controls
def nvalid(a,b):
    n=ncontrol(a,b)
    return any(all(x>0 for x in k) or all(x<0 for x in k) for k in zip(*n))
def normal_dot_positive(a,b):
    # Bernstein coefficients denominators positive; use their numerator signs.
    return all(sum(math.comb(2,i)*math.comb(2,j)*dot(a[i],b[j]) for i,j in product(range(3),repeat=2) if i+j==k)>0 for k in range(5))
def axis_candidates(A,B):
    na,nb=normal(A),normal(B)
    ea,eb=diffs(A),diffs(B)
    yield from ((1,0,0),(0,1,0),(0,0,1),na,nb)
    yield from ea;yield from eb
    yield from (cross(na,e) for e in ea)
    yield from (cross(nb,e) for e in eb)
    yield from (cross(a,b) for a in ea for b in eb)
def separated_axis(A0,A1,B0,B1,n,gap):
    nn=norm2(n)
    if not nn:return False
    a=[tuple(dot(n,v) for v in T) for T in (A0,A1)]
    b=[tuple(dot(n,v) for v in T) for T in (B0,B1)]
    hi=min(min(bi)-max(ai) for ai,bi in zip(a,b))
    lo=min(min(ai)-max(bi) for ai,bi in zip(a,b))
    v=max(hi,lo)
    return v>0 and v*v>gap*gap*nn
def pair_child(A0,A1,B0,B1):
    am=interp2(A0,A1);bm=interp2(B0,B1)
    return (scale2(A0),am,scale2(B0),bm),(am,scale2(A1),bm,scale2(B1))
class Budget:
    def __init__(self):self.start=time.monotonic();self.calls=0;self.axes=0;self.exact=0;self.deep=0;self.clear_axis=0;self.split=0
    def tick(self,depth=0):
        self.calls+=1;self.deep=max(depth,self.deep)
        if self.calls>MAX_CALLS or time.monotonic()-self.start>=WALL:raise TimeoutError("declared exact call/wall cap")
    def stats(self):return {k:getattr(self,k) for k in ("calls","axes","exact","deep","clear_axis","split")}
def nonadj(A0,A1,B0,B1,S,budget,depth=0):
    budget.tick(depth);gap=GAP*S
    if not (nvalid(A0,A1) and nvalid(B0,B1)):
        if not norm2(normal(interp2(A0,A1))) or not norm2(normal(interp2(B0,B1))):return "HOLD_degenerate",None
    else:
        # A fixed separating axis at both endpoints certifies the entire chord.
        for n in axis_candidates(A0,B0):
            budget.axes+=1
            if separated_axis(A0,A1,B0,B1,n,gap):
                budget.clear_axis+=1;return "CLEAR",None
        am,bm=interp2(A0,A1),interp2(B0,B1)
        budget.exact+=1
        d2,kind=dist2(am,bm) # integer coordinates have doubled scale
        halfgap=GAP*(2*S)
        if d2<=halfgap*halfgap:
            return "CONTACT_or_DEFICIT",dict(distance2_m=str(d2/(2*S)**2),distance_m=math.sqrt(float(d2))/ (2*S),feature=kind)
        # Hausdorff bound at midpoint: original endpoint displacement norm1,
        # in doubled integer coordinate units, since interval length=1.
        B=max(norm1(sub(x,y)) for x,y in zip(A0,A1))+max(norm1(sub(x,y)) for x,y in zip(B0,B1))
        if d2>(halfgap+B)**2:return "CLEAR",None
    if depth>=MAX_DEPTH:return "HOLD_unresolved",None
    budget.split+=1
    for i,c in enumerate(pair_child(A0,A1,B0,B1)):
        status,w=nonadj(*c,2*S,budget,depth+1)
        if status!="CLEAR":return status,dict(subinterval=i,child=w)
    return "CLEAR",None
def common_edge_ori(F,edge):
    for i,j in zip(F,(F[1],F[2],F[0])):
        if {i,j}==set(edge):return (i,j)
    raise AssertionError("missing edge")
def edge_triple_cert(a0,a1,b0,b1,ixA,ixB,third):
    # edge belongs to A; B's third vertex relative to same anchor.
    d=[];p=[];q=[]
    for A,B in ((a0,b0),(a1,b1)):
        a=A[ixA[0]];d.append(sub(A[ixA[1]],a));p.append(sub(A[ixA[2]],a));q.append(sub(B[third],a))
    def det(a,b,c):return dot(a,cross(b,c))
    coeff=[sum(det(d[i],p[j],q[k]) for i,j,k in product(range(2),repeat=3) if i+j+k==l) for l in range(4)]
    return all(x>0 for x in coeff) or all(x<0 for x in coeff)
def shared_edge(A0,A1,B0,B1,idsA,idsB,S,budget,depth=0):
    budget.tick(depth);shared=set(idsA)&set(idsB);assert len(shared)==2
    i,j=common_edge_ori(idsA,shared)
    if common_edge_ori(idsB,shared)!=(j,i):return "HOLD_orientation",None
    k=next(v for v in idsA if v not in shared);p=next(v for v in idsB if v not in shared)
    if nvalid(A0,A1) and nvalid(B0,B1):
        if edge_triple_cert(A0,A1,B0,B1,tuple(idsA.index(v) for v in (i,j,k)),idsB,idsB.index(p)):
            return "CLEAR",None
        if normal_dot_positive(ncontrol(A0,A1),ncontrol(B0,B1)):return "CLEAR",None
        A=interp2(A0,A1);B=interp2(B0,B1)
        na,nb=normal(A),normal(B)
        if not norm2(cross(na,nb)) and dot(na,nb)<0:
            return "EXTRA_SHARED_EDGE_OVERLAP",None
    else:
        if not norm2(normal(interp2(A0,A1))) or not norm2(normal(interp2(B0,B1))):return "HOLD_degenerate",None
    if depth>=MAX_DEPTH:return "HOLD_adjacent",None
    for i,c in enumerate(pair_child(A0,A1,B0,B1)):
        status,w=shared_edge(*c,idsA,idsB,2*S,budget,depth+1)
        if status!="CLEAR":return status,dict(subinterval=i,child=w)
    return "CLEAR",None
def rays(A,B,idsA,idsB):
    v=next(iter(set(idsA)&set(idsB)));a=A[idsA.index(v)];b=B[idsB.index(v)];assert a==b
    return tuple(sub(A[i],a) for i in range(3) if idsA[i]!=v)+tuple(sub(b,B[i]) for i in range(3) if idsB[i]!=v)
def ray_axes(r):
    yield sumv(r)
    yield from r
    for a,b in combinations(r,2):
        d=sub(b,a);dd=norm2(d)
        if dd:
            t=max(0,min(dd,-dot(a,d)));yield add(mul(a,dd),mul(d,t))
    for a,b,c in combinations(r,3):
        n=cross(sub(b,a),sub(c,a));yield mul(n,dot(a,n))
def shared_vertex(A0,A1,B0,B1,idsA,idsB,S,budget,depth=0):
    budget.tick(depth)
    if nvalid(A0,A1) and nvalid(B0,B1):
        r0=rays(A0,B0,idsA,idsB);r1=rays(A1,B1,idsA,idsB)
        for n in ray_axes(tuple(add(x,y) for x,y in zip(r0,r1))):
            if all(dot(n,r)>0 for r in r0+r1):return "CLEAR",None
    else:
        if not norm2(normal(interp2(A0,A1))) or not norm2(normal(interp2(B0,B1))):return "HOLD_degenerate",None
    if depth>=MAX_DEPTH:return "HOLD_vertex_adjacency",None
    for i,c in enumerate(pair_child(A0,A1,B0,B1)):
        status,w=shared_vertex(*c,idsA,idsB,2*S,budget,depth+1)
        if status!="CLEAR":return status,dict(subinterval=i,child=w)
    return "CLEAR",None
def bounds(V0,V1,F):
    return tuple(tuple((min(V0[i][k] for i in f),max(V0[i][k] for i in f),min(V1[i][k] for i in f),max(V1[i][k] for i in f)) for k in range(3)) for f in F)
def sweep_boxes(V0,V1,F,S,budget):
    bb=tuple(tuple((min(a,c),max(b,d)) for a,b,c,d in x) for x in bounds(V0,V1,F))
    # exact clearance threshold as integer cross-multiplication.
    gap=GAP*S; num,den=gap.numerator,gap.denominator
    ids=sorted(range(len(F)), key=lambda i:bb[i][0][0]);active=[];checks=0
    def apart(a,b,k):return max(a[k][0]-b[k][1],b[k][0]-a[k][1])*den>num
    for i in ids:
        if time.monotonic()-budget.start>=WALL:raise TimeoutError("sweep wall cap")
        box=bb[i];active=[j for j in active if (box[0][0]-bb[j][0][1])*den<=num]
        for j in active:
            checks+=1
            if not apart(box,bb[j],1) and not apart(box,bb[j],2):yield (min(i,j),max(i,j))
        active.append(i)
def tr(V,f):return tuple(V[i] for i in f)
def pair(V0,V1,f,g,S,budget):
    n=len(set(f)&set(g))
    params=(tr(V0,f),tr(V1,f),tr(V0,g),tr(V1,g))
    if n==0:return nonadj(*params,S,budget)
    if n==1:return shared_vertex(*params,f,g,S,budget)
    if n==2:return shared_edge(*params,f,g,S,budget)
    return "HOLD_duplicate_face",None
def controls(budget):
    # integer millimetres, S=1000. Exact cases not generated from actual data.
    S=1000
    a=((0,0,0),(300,0,0),(0,300,0))
    def shift(t,d):return tuple(add(x,d) for x in t)
    def check(name,A,B,A1,B1,expect):
        st,w=nonadj(A,A1,B,B1,S,budget)
        assert st.startswith(expect),(name,st,w)
        return dict(name=name,status=st,witness=w)
    out=[]
    out.append(check("strict_parallel_clear",a,shift(a,(0,0,95)),a,shift(a,(0,0,95)),"CLEAR"))
    out.append(check("equality_retained",a,shift(a,(0,0,94)),a,shift(a,(0,0,94)),"CONTACT"))
    out.append(check("midpoint_cross_endpoints_clear",a,shift(a,(0,0,200)),a,shift(a,(0,0,-200)),"CONTACT"))
    out.append(check("coplanar_overlap",a,shift(a,(30,30,0)),a,shift(a,(30,30,0)),"CONTACT"))
    out.append(check("coplanar_touch",a,shift(a,(300,0,0)),a,shift(a,(300,0,0)),"CONTACT"))
    pier=((50,50,-100),(50,50,100),(100,50,100))
    out.append(check("interior_edge_face",a,pier,a,pier,"CONTACT"))
    assert dist2(a,pier)==(Q(0),"finite_edge_face")
    A=((0,0,0),(300,0,0),(150,-300,0));B=((150,-100,50),(150,100,50),(450,0,50))
    assert segseg(A[0],A[1],B[0],B[1])==2500
    out.append(check("edge_edge_near",A,B,A,B,"CONTACT"))
    deg=(a[0],a[2],a[1]);out.append(check("collapse_midchord",a,shift(a,(0,0,200)),deg,shift(a,(0,0,200)),"HOLD"))
    # Adjacent faces with consistent shared edge winding, and same-side extra overlap
    v=a+((300,-300,0),(30,30,0),(0,-300,0),(-300,0,0),(150,150,0),(300,100,0))
    f=(0,1,2);g=(1,0,3)
    st,w=pair(v,v,f,g,S,budget);assert st=="CLEAR",(st,w);out.append(dict(name="shared_edge_planar_opposite",status=st))
    st,w=pair(v,v,f,(1,0,4),S,budget);assert st=="EXTRA_SHARED_EDGE_OVERLAP",(st,w);out.append(dict(name="shared_edge_same_side_overlap",status=st))
    st,w=pair(v,v,f,(0,5,6),S,budget);assert st=="CLEAR",(st,w);out.append(dict(name="shared_vertex_opposite_cones",status=st))
    st,w=pair(v,v,f,(0,7,8),S,budget);assert st.startswith("HOLD"),(st,w);out.append(dict(name="shared_vertex_extra_overlap",status=st))
    fs=(f,g,(1,0,4),(0,5,6),(0,7,8))
    vs=tuple(v);actual=set(sweep_boxes(vs,vs,fs,S,budget))
    bb=[tuple((min(vs[i][k] for i in f),max(vs[i][k] for i in f)) for k in range(3)) for f in fs]
    expected={(i,j) for i,j in combinations(range(len(fs)),2) if all(max(bb[i][k][0]-bb[j][k][1],bb[j][k][0]-bb[i][k][1])<=94 for k in range(3))}
    assert actual==expected
    out.append(dict(name="small exhaustive swept box equivalence",status="PASS",pairs=len(actual)))
    try:
        to_int(np.zeros((2,3,3),np.float64)+np.nan)
    except ValueError:out.append(dict(name="NaN input rejected",status="PASS"))
    else:raise AssertionError("NaN accepted")
    return out
def run():
    budget=Budget();cpu=time.process_time()
    report=dict(status="HOLD",synthetic=[],actual={},limits=dict(gap_m=str(GAP),wall_s=WALL,max_depth=MAX_DEPTH,max_calls=MAX_CALLS),
        interpretation="nonadjacent conditional R47mm clearance and thin adjacency for actual linear chord only; no full thickness/local shell or native internal trajectory")
    p=ROOT/"actual-c80/C80-actual.npz";out=ROOT/"actual-c80-chord-critical.json"
    try:
        report["synthetic"]=controls(budget);print("CONTROL_PASS",len(report["synthetic"]),flush=True)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA
        with np.load(p,allow_pickle=False) as z:
            assert np.array_equal(z["ticks"][10:12],[10,11])
            x=z["positions"][10:12].copy();f=z["faces"].copy()
            assert x.shape==(2,1891,3) and f.shape==(3600,3) and f.dtype==np.int64
        V0,V1,S=to_int(x);F=tuple(tuple(map(int,r)) for r in f)
        assert min(min(r) for r in F)>=0 and max(max(r) for r in F)<len(V0) and all(len(set(r))==3 for r in F)
        assert len(set(tuple(sorted(r)) for r in F))==len(F)
        a=report["actual"];a.update(source_sha256=SHA,ticks=[10,11],scale_int=S,total_pairs=len(F)*(len(F)-1)//2,checked_candidates=0,nonadjacent=0,shared_edge=0,shared_vertex=0)
        # Area nondegeneracy all source faces on represented chord.
        a["tri_area_certified"]=sum(nvalid(tr(V0,r),tr(V1,r)) for r in F)
        if a["tri_area_certified"]!=len(F):raise ValueError("triangle rank bound HOLD")
        for i,j in sweep_boxes(V0,V1,F,S,budget):
            a["checked_candidates"]+=1;shared=len(set(F[i])&set(F[j]))
            k=("nonadjacent","shared_vertex","shared_edge")[shared];a[k]+=1
            st,w=pair(V0,V1,F[i],F[j],S,budget)
            if st!="CLEAR":
                a.update(first_failure=dict(face_a=i,face_b=j,source_ids_a=F[i],source_ids_b=F[j],classification=st,witness=w));break
        else:
            a["culled_pairs"]=a["total_pairs"]-a["checked_candidates"];report["status"]="PASS represented chord conditional nonadjacent/adjacent thin only"
    except (TimeoutError,ValueError,AssertionError) as exc:report["failure"]=str(exc)
    report.update(budget=budget.stats(),wall_s=time.monotonic()-budget.start,cpu_s=time.process_time()-cpu,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if out.exists():raise RuntimeError("one run evidence already exists")
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
if __name__=="__main__":run()
