from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import hashlib
import json
import resource
import time

HERE=Path(__file__).resolve().parent
Z,O,H=Q(0),Q(1),Q(1,2)
RHO,GUARD=Q(".2195"),Q(".001")
GAP=2*RHO+GUARD
DEPTH,CAP=8,10000
START=time.monotonic()
COUNTER=0
EI=((0,1),(1,2),(2,0))
IJ=((0,0),(1,1),(2,2))+EI
U=((O,Z,Z),(Z,O,Z),(Z,Z,O))
UV=U+tuple(tuple((U[i][k]+U[j][k])/2 for k in range(3)) for i,j in EI)
AB,BC,CA=UV[3:]
RED=((U[0],AB,CA),(AB,U[1],BC),(CA,BC,U[2]),(AB,BC,CA))
SAMPLES=UV+((Q(1,3),)*3,(Q(1,7),Q(2,7),Q(4,7)))
TIMES=(Z,Q(1,4),H,Q(3,4),O)
CHART=((Z,Z),(Q(10),Z),(Z,Q(10)))
RESULT={"units":"mm, s","rho":RHO,"guard":GUARD,"gap":GAP,"preflight":{},"cases":[]}
class Budget(Exception): pass

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def V(x,y,z): return (Q(x),Q(y),Q(z))
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def mul(s,a): return tuple(s*x for x in a)
def tsum(values): return tuple(sum((p[k] for p in values),Z) for k in range(3))
def weighted(w,values): return tsum([mul(a,b) for a,b in zip(w,values)])
def dot(a,b): return sum((x*y for x,y in zip(a,b)),Z)
def n2(a): return dot(a,a)
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def sqrt_bracket(r):
    need(r>=0,"negative square")
    s=10**12
    k=isqrt(r.numerator*s*s//r.denominator)
    lo=Q(k,s);hi=lo if lo*lo==r else Q(k+1,s)
    need(lo*lo<=r<=hi*hi,"sqrt bracket")
    return lo,hi

def p2_xy(u):
    return tuple(sum((u[i]*CHART[i][j] for i in range(3)),Z) for j in range(2))
XY=tuple(p2_xy(u) for u in UV)
def tp(t): return ((O-t)**2,2*t*(O-t),t*t)
def sL(u): return tuple(a*(2*a-1) for a in u)+tuple(4*u[i]*u[j] for i,j in EI)
def source_poly(a,b=0,c=0): return Q(a),Q(b),Q(c)
PZERO=source_poly(0)
def six(corner,mid=None):
    if mid is None: mid=corner
    return (corner,)*3+(mid,)*3

FIXTURES=(
 ("affine_common_clear",six(PZERO),six(source_poly(".8"))),
 ("curved_time_space_clear",six(PZERO,source_poly("-.1")),six(source_poly(".95","-1.4","1.4"),source_poly(".85","-1.4","1.4"))),
 ("curvature_changes_clear",six(PZERO),six(source_poly(".8"),source_poly(".8","-.4",".4"))),
 ("interior_time_overlap",six(PZERO),six(source_poly("1.2","-1.6","1.6"),source_poly(".9","-1.6","1.6"))),
 ("guard_only_hold",six(PZERO),six(source_poly(".8","-1.442","1.442"))),
 ("affine_cross_negative",six(PZERO),six(source_poly(".8","-1.6",0))),
)

def lag_to_bern(nodes):
    need(len(nodes)==6,"P2 count")
    return nodes[:3]+tuple(sub(mul(2,nodes[k+3]),mul(H,add(nodes[i],nodes[j]))) for k,(i,j) in enumerate(EI))
def bern_map(B):
    M=[[None]*3 for _ in range(3)]
    for p,(i,j) in zip(B,IJ): M[i][j]=M[j][i]=p
    return M
def blossom(B,u,v):
    M=bern_map(B)
    return tsum([mul(u[i]*v[j],M[i][j]) for i in range(3) for j in range(3)])
def spat(B,u): return blossom(B,u,u)
def evalP(P,u,t): return weighted(tp(t),[spat(B,u) for B in P])
def evalT(P,t): return tuple(weighted(tp(t),[P[k][i] for k in range(3)]) for i in range(6))

def declared_coeffs(zpolys):
    # Common translation c(t)=(t,0,2t-1). Exact xyz power coeffs at each original material Lagrange node.
    return tuple((V(x,y,a-1),V(1,0,b+2),V(0,0,c)) for (x,y),(a,b,c) in zip(XY,zpolys))
def direct(nodes,u,t,order=0):
    if order==0: w=(O,t,t*t)
    elif order==1: w=(Z,O,2*t)
    elif order==2: w=(Z,Z,Q(2))
    else: raise ValueError("unsupported derivative")
    return weighted(sL(u),[weighted(w,C) for C in nodes])
def to_net(nodes):
    temporal=tuple((a,add(a,mul(H,b)),add(add(a,b),c)) for a,b,c in nodes)
    LN=tuple(tuple(temporal[i][k] for i in range(6)) for k in range(3))
    return LN,tuple(lag_to_bern(N) for N in LN)
def record(zpolys):
    coeff=declared_coeffs(zpolys);LN,P=to_net(coeff)
    return {"chart":CHART,"z_power_coeffs":zpolys,"node_xyz_power_coeffs":coeff,"lagrange_temporal_controls":LN,"net":P}

def space_child(P,r): return tuple(tuple(blossom(B,r[i],r[j]) for i,j in IJ) for B in P)
def time_split(P):
    x,y,z=P
    xy=tuple(mul(H,add(a,b)) for a,b in zip(x,y))
    yz=tuple(mul(H,add(a,b)) for a,b in zip(y,z))
    m=tuple(mul(H,add(a,b)) for a,b in zip(xy,yz))
    return (x,xy,m),(m,yz,z)
def lift(r,u): return weighted(u,r)
def time_at(path):
    a,b=Z,O
    for c in path:
        need(c in "01","time path")
        m=(a+b)/2
        if c=="0": b=m
        else: a=m
    return a,b

def derivative_nets(P,h):
    need(h>0,"physical time interval")
    D=tuple(tuple(mul(2/h,sub(P[k+1][i],P[k][i])) for i in range(6)) for k in range(2))
    A=tuple(mul(O/h,sub(D[1][i],D[0][i])) for i in range(6))
    return D,A
def evalD(P,u,t,h):
    D,A=derivative_nets(P,h)
    return weighted((O-t,t),[spat(B,u) for B in D]),spat(A,u)
def bbox(points): return tuple((min(p[j] for p in points),max(p[j] for p in points)) for j in range(3))
def flatten(net): return [v for layer in net for v in layer]
def bound_record(P,h):
    D,A=derivative_nets(P,h)
    X=tuple(tuple(sub(P[k][i],P[0][i]) for i in range(6)) for k in range(3))
    return {"velocity_controls":D,"acceleration_controls":A,"displacement_controls":X,
            "velocity_range":bbox(flatten(D)),"acceleration_range":bbox(A),"displacement_range":bbox(flatten(X)),
            "position_range":bbox(flatten(P))}
def inside_box(p,b): return all(lo<=v<=hi for v,(lo,hi) in zip(p,b))
def relative_box(A,B):
    # same temporal coefficient k on both surfaces, exact compressed 108-difference interval.
    return tuple((min(min(B[k][i][j] for i in range(6))-max(A[k][i][j] for i in range(6)) for k in range(3)),
                  max(max(B[k][i][j] for i in range(6))-min(A[k][i][j] for i in range(6)) for k in range(3))) for j in range(3))
def relative_direct(A,B): return bbox([sub(y,x) for k in range(3) for x in A[k] for y in B[k]])
def boxdist2(b): return sum((max(Z,lo,-hi)**2 for lo,hi in b),Z)
def async_diag(A,B):
    x,y=bbox(flatten(A)),bbox(flatten(B))
    D=tuple((bl-ah,bh-al) for (al,ah),(bl,bh) in zip(x,y))
    return {"A":x,"B":y,"difference_unsynchronized":D,"gap2":boxdist2(D),"overlap_aabb":boxdist2(D)==0}
def calc_bound(A,B):
    global COUNTER
    if COUNTER>=CAP or time.monotonic()-START>=27: raise Budget("bound evaluation/time cap")
    COUNTER+=1
    b=relative_box(A,B);d=boxdist2(b)
    return {"relative_box":b,"gap2":d,"gap_lower":sqrt_bracket(d)[0],"clear":d>=GAP*GAP}
def static_endpoint(P,t):
    B=evalT(P,t)
    return (B,B,B)
def endproof(A,B,t): return calc_bound(static_endpoint(A,t),static_endpoint(B,t))
def linear_proxy(P):
    return (P[0],tuple(mul(H,add(a,b)) for a,b in zip(P[0],P[2])),P[2])

def certify(A,B,depth):
    start=COUNTER
    visited=0; leaves=[]; split_counts={"T":0,"A":0,"B":0};visited_records=[]
    def go(a,b,pt,pa,pb,bd=None):
        nonlocal visited
        meta={"t_path":pt,"a_path":pa,"b_path":pb,"time":time_at(pt),"A":a,"B":b}
        visited_records.append(meta)
        visited+=1
        try:
            if bd is None: bd=calc_bound(a,b)
            meta["bound"]=bd
            if bd["clear"]:
                ta,tb=meta["time"]
                meta.update(status="CLEAR",kinematicsA=bound_record(a,tb-ta),kinematicsB=bound_record(b,tb-ta))
                leaves.append(meta)
                return meta
            options={}
            if len(pt)<depth:
                la,ra=time_split(a);lb,rb=time_split(b)
                options["T"]=[(la,lb,pt+"0",pa,pb),(ra,rb,pt+"1",pa,pb)]
            if len(pa)<depth:
                options["A"]=[(space_child(a,r),b,pt,pa+str(i),pb) for i,r in enumerate(RED)]
            if len(pb)<depth:
                options["B"]=[(a,space_child(b,r),pt,pa,pb+str(i)) for i,r in enumerate(RED)]
            if not options:
                meta["status"]="HOLD_DEPTH"
                return meta
            assessed={}
            for option,parts in options.items():
                assessed[option]=[(aa,bb,tt,ap,bp,calc_bound(aa,bb)) for aa,bb,tt,ap,bp in parts]
            scores={k:min(part[-1]["gap2"] for part in vals) for k,vals in assessed.items()}
            chosen=max(scores,key=lambda k:(scores[k],-("TAB".index(k))))
            split_counts[chosen]+=1
            meta.update(status="SPLIT",split=chosen,lookahead_scores2=scores,children=[])
            for part in assessed[chosen]:
                child=go(*part);meta["children"].append(child)
                if child["status"]!="CLEAR":
                    meta.update(status=child["status"],unvisited_children=len(assessed[chosen])-len(meta["children"]))
                    return meta
            meta["status"]="CLEAR"
            return meta
        except Budget as e:
            meta.update(status="HOLD_CAP",error=str(e))
            return meta
    tree=go(A,B,"","","")
    weights=sum((Q(1,2**len(c["t_path"])*4**(len(c["a_path"])+len(c["b_path"]))) for c in leaves),Z)
    if tree["status"]=="CLEAR":
        need(weights==1,"leaf volume cover")
        def coverage(n):
            if "children" not in n:
                need(n["status"]=="CLEAR","leaf not clear");return
            kids=n["children"];kind=n["split"];need(len(kids)==(2 if kind=="T" else 4),"lost child")
            for i,ch in enumerate(kids):
                expected=[n["t_path"],n["a_path"],n["b_path"]];expected["TAB".index(kind)]+=str(i)
                need([ch[k] for k in ("t_path","a_path","b_path")]==expected,"child path")
                coverage(ch)
        coverage(tree)
    return {"status":tree["status"],"tree":tree,"visited":visited,"bound_evaluations":COUNTER-start,
            "splits":split_counts,"leaf_count":len(leaves),"covered_param_fraction":weights,
            "leaf_min_gap_lower":min((l["bound"]["gap_lower"] for l in leaves),default=None),
            "max_depths":tuple(max((len(l[k]) for l in visited_records),default=0) for k in ("t_path","a_path","b_path"))}

def mono(x,y): return O,x,y,x*x,x*y,y*y
def fit_poly(values):
    M=[list(mono(x,y))+list(p) for (x,y),p in zip(XY,values)]
    for i in range(6):
        j=next((j for j in range(i,6) if M[j][i]!=0),None);need(j is not None,"chart singular")
        M[i],M[j]=M[j],M[i];a=M[i][i];M[i]=[x/a for x in M[i]]
        for j in range(6):
            if i==j: continue
            b=M[j][i];M[j]=[x-b*y for x,y in zip(M[j],M[i])]
    need(all(M[i][j]==int(i==j) for i in range(6) for j in range(6)),"exact interpolation")
    return tuple(tuple(row[6:]) for row in M)
def poly_eval(C,x,y): return weighted(mono(x,y),C)
def jac(C,x,y): return (tsum([C[1],mul(2*x,C[3]),mul(y,C[4])]),tsum([C[2],mul(x,C[4]),mul(2*y,C[5])]))
def hessian(C): return mul(2,C[3]),C[4],C[4],mul(2,C[5])
COMMON=(V(0,0,-1),V(H,0,0),V(1,0,1))
def graph_regular(r):
    C=tuple(fit_poly(tuple(sub(p,COMMON[k]) for p in r["lagrange_temporal_controls"][k])) for k in range(3))
    for k,c in enumerate(C):
        need(c[0][:2]==(Z,Z) and c[1][:2]==(O,Z) and c[2][:2]==(Z,O) and all(q[:2]==(Z,Z) for q in c[3:]),"actual graph chart identity")
        for u in SAMPLES:
            xy=p2_xy(u)
            need(add(poly_eval(c,*xy),COMMON[k])==spat(r["net"][k],u),"exact graph vs actual Bernstein")
    Hs=tuple(hessian(c) for c in C)
    Hcomponent=tuple(tuple(max(abs(Hs[k][i][j]) for k in range(3)) for j in range(3)) for i in range(4))
    bound=sqrt_bracket(sum((n2(q) for q in Hcomponent),Z))[1]
    need(RHO*bound<1,"nonfocal/injectivity sufficient condition")
    return {"chart_common_translation":COMMON,"polynomial_controls":C,"hessian_controls":Hs,
            "componentwise_hessian_abs_upper":Hcomponent,"B_upper":bound,"m":O,"strict_margin":O-RHO*bound}
def exact_centroid_normal(r,reg,t):
    u=(Q(1,3),)*3;xy=p2_xy(u)
    C=tuple(weighted(tp(t),[reg["polynomial_controls"][k][i] for k in range(3)]) for i in range(6))
    p=evalP(r["net"],u,t);P=add(poly_eval(C,*xy),V(t,0,2*t-1))
    need(p==P,"exact same-time witness point")
    dx,dy=jac(C,*xy)
    n=cross(dx,dy);need(n[:2]==(Z,Z) and n[2]>0,"expected exact vertical normal")
    return p,V(0,0,1),u,dx,dy

def witness(A,B,ra,rb,t,wa,wb):
    p,n,u,dx,dy=exact_centroid_normal(A,ra,t);q,m,v,ex,ey=exact_centroid_normal(B,rb,t)
    pp,qq=add(p,mul(wa,n)),add(q,mul(wb,m))
    need(pp==qq and all(x>0 for x in u+v) and max(abs(wa),abs(wb))<RHO,"actual common interior offset point")
    ma,mb=O-abs(wa)*ra["B_upper"],O-abs(wb)*rb["B_upper"]
    need(ma>0 and mb>0,"regular local actual offset")
    return {"t":t,"baryA":u,"baryB":v,"midpointA":p,"midpointB":q,"normalA":n,"normalB":m,
            "chart_jacA":(dx,dy),"chart_jacB":(ex,ey),"wA":wa,"wB":wb,"point":pp,"actual_offsetA":pp,"actual_offsetB":qq,
            "interior_offset_margin":RHO-max(abs(wa),abs(wb)),"regular_marginA":ma,"regular_marginB":mb}

def preflight(inputs):
    count=0; subcount=0; derivative_count=0; direct_box_count=0
    for name,A,B in inputs:
        a,b=A["net"],B["net"]
        need(relative_box(a,b)==relative_direct(a,b),"synchronized compressed vs all108")
        direct_box_count+=1
        for R in (A,B):
            P=R["net"];coeff=R["node_xyz_power_coeffs"];L,S=time_split(P)
            for u in SAMPLES:
                for t in TIMES:
                    need(evalP(P,u,t)==direct(coeff,u,t),"actual time-space interpolation")
                    count+=1
                    d,ac=evalD(P,u,t,O);need(d==direct(coeff,u,t,1) and ac==direct(coeff,u,t,2),"actual analytic time derivatives")
                    derivative_count+=1
                    if t<=H:
                        need(evalP(L,u,2*t)==evalP(P,u,t),"time split L")
                        piece,local=L,2*t
                    else:
                        need(evalP(S,u,2*t-1)==evalP(P,u,t),"time split R")
                        piece,local=S,2*t-1
                    pd,pa=evalD(piece,u,local,H);need(pd==d and pa==ac,"physical time derivative scale")
                    br=bound_record(piece,H)
                    need(inside_box(pd,br["velocity_range"]) and inside_box(pa,br["acceleration_range"]) and inside_box(sub(evalP(piece,u,local),evalP(piece,u,Z)),br["displacement_range"]),"actual derivative/displacement bound")
                dl,al=evalD(L,u,O,H);dr,ar=evalD(S,u,Z,H)
                need(dl==dr and al==ar,"time boundary derivative continuity")
            for r in RED:
                sp=space_child(P,r);sl,sr=time_split(sp)
                need(sl==space_child(L,r) and sr==space_child(S,r),"space/time subdivision commute")
                for u in SAMPLES:
                    for t in TIMES:
                        need(evalP(sp,u,t)==evalP(P,lift(r,u),t),"exact red restriction")
                        subcount+=1
    first=inputs[0];a,b=first[1]["net"],first[2]["net"]
    common=calc_bound(a,b);asyn=async_diag(a,b)
    need(asyn["overlap_aabb"] and common["gap_lower"]==Q(".8") and common["clear"],"synchronous common translation positive")
    ca,cb=inputs[1][1]["net"],inputs[1][2]["net"]
    forbid=certify(ca,cb,0)
    need(forbid["status"]=="HOLD_DEPTH" and forbid["tree"]["bound"]["gap_lower"]==Q(".05") and forbid["leaf_count"]==0,"intentional depth bound HOLD")
    # Exact guard and witness pretest without searching or resimulation.
    A,B=inputs[4][1:];g=direct(B["node_xyz_power_coeffs"],(Q(1,3),)*3,H)[2]-direct(A["node_xyz_power_coeffs"],(Q(1,3),)*3,H)[2]
    need(2*RHO<g<GAP and g==Q(".4395"),"guard-only strict comparator")
    A,B=inputs[3][1:];p=direct(A["node_xyz_power_coeffs"],(Q(1,3),)*3,H);q=direct(B["node_xyz_power_coeffs"],(Q(1,3),)*3,H)
    need(add(p,V(0,0,".2"))==add(q,V(0,0,"-.2")) and Q(".2")<RHO,"true middle negative comparator")
    return {"status":"PASS","position_exact_checks":count,"derivative_exact_checks":derivative_count,
            "red_restriction_exact_checks":subcount,"direct108_checks":direct_box_count,
            "common":common,"asynchronous":asyn,"depth0_control":forbid,"guard_min":g,
            "interior_negative_midpoints":(p,q)}

def execute():
    inputs=tuple((name,record(a),record(b)) for name,a,b in FIXTURES)
    RESULT["preflight"]=preflight(inputs)
    for i,(name,A,B) in enumerate(inputs):
        ra,rb=graph_regular(A),graph_regular(B)
        a,b=A["net"],B["net"]
        C={"fixture":name,"A":A,"B":B,"regularityA":ra,"regularityB":rb,
           "kinematicsA":bound_record(a,O),"kinematicsB":bound_record(b,O),
           "asynchronous":async_diag(a,b),"end0":endproof(a,b,Z),"end1":endproof(a,b,O)}
        RESULT["cases"].append(C)
        need(C["end0"]["clear"] and C["end1"]["clear"],"fixed clear endpoints")
        if i<=2:
            proof=certify(a,b,DEPTH);C.update(proof=proof,status=proof["status"])
            need(proof["status"]=="CLEAR","full-time numerical certificate")
            if i==0:
                need(proof["leaf_count"]==1 and C["asynchronous"]["overlap_aabb"] and proof["leaf_min_gap_lower"]==Q(".8"),"common translation")
            elif i==1:
                need(proof["splits"]["T"]>0 and proof["splits"]["A"]+proof["splits"]["B"]>0 and proof["tree"]["bound"]["gap_lower"]==Q(".05") and proof["leaf_min_gap_lower"]>=GAP,"curved time+space")
            else:
                need(proof["splits"]["T"]>0 and proof["tree"]["bound"]["gap_lower"]==Q(".4") and proof["leaf_min_gap_lower"]>=GAP,"true curvature changes")
        elif i==3:
            C["initial_full_bound"]=calc_bound(a,b)
            C["actual_middle_bound"]=endproof(a,b,H)
            C["false_endpoint_linear_bound"]=calc_bound(linear_proxy(a),linear_proxy(b))
            w=witness(A,B,ra,rb,H,Q(".2"),Q("-.2"))
            C.update(status="NEGATIVE_ACTUAL_OFFSET_OVERLAP",witness=w)
            gaps=tuple(direct(B["node_xyz_power_coeffs"],u,H)[2]-direct(A["node_xyz_power_coeffs"],u,H)[2] for u in UV)
            C["midtime_actual_lagrange_vertical_gaps"]=gaps
            need(not C["initial_full_bound"]["clear"] and C["false_endpoint_linear_bound"]["clear"] and min(gaps)==Q(".5") and min(gaps)>GAP and w["point"]==V(Q(23,6),Q(10,3),Q(1,5)),"negative direct actual witness")
        elif i==4:
            C["initial_full_bound"]=calc_bound(a,b)
            # g(t)=.4395+1.442*(t-.5)^2, same world XY, flat regular vertical normals.
            p,n,u,_,_=exact_centroid_normal(A,ra,H);q,m,v,_,_=exact_centroid_normal(B,rb,H)
            g=q[2]-p[2]
            need(all(coeff==(Q(".8"),Q("-1.442"),Q("1.442")) for coeff in B["z_power_coeffs"]) and all(coeff==PZERO for coeff in A["z_power_coeffs"]),"guard curve exact authored polynomial")
            need(ra["B_upper"]==rb["B_upper"]==0 and g==Q(".4395") and 2*RHO<g<GAP and n==m==V(0,0,1),"strict actual guard-only HOLD")
            C.update(status="HOLD_GUARD",analytic_min_time=H,analytic_min_mid_surface_gap=g,quadratic_square_coeff=Q("1.442"),
                     physical_offset_gap=g-2*RHO,guard_required=GUARD,actual_witnessA=p,actual_witnessB=q,
                     note="Physical finite solids fully separated over this known flat trajectory; engineering guard fails, no collision claim.")
        else:
            C["initial_full_bound"]=calc_bound(a,b)
            w=witness(A,B,ra,rb,H,Z,Z)
            need(not C["initial_full_bound"]["clear"] and w["point"]==V(Q(23,6),Q(10,3),0),"affine cross actual overlap")
            C.update(status="NEGATIVE_ACTUAL_OFFSET_OVERLAP",witness=w)
    need(len(RESULT["cases"])==6,"fixed cases")

def serial(o):
    if isinstance(o,Q): return str(o)
    raise TypeError(type(o))

if __name__=="__main__":
    resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    RESULT.update(plan_sha256=sha(HERE/"PLAN.md"),source_sha256=sha(Path(__file__)))
    try:
        execute()
        RESULT["overall"]="UNIT_SCREEN_GO_EXPECTED_CLASSIFICATIONS_ONLY"
    except Exception as e:
        RESULT.update(overall="HOLD",error=repr(e))
    RESULT.update(wall_s=time.monotonic()-START,cpu_s=time.process_time(),maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  bound_evaluations=COUNTER,scope="Two separate prescribed P2 graph surfaces, exact time quadratic only. General rotating/articulated/changing topology, seams, solver and whole cloth remain HOLD.")
    (HERE/"evidence.json").write_text(json.dumps(RESULT,default=serial,sort_keys=True,indent=2)+"\n")
    print(RESULT["overall"],[(c["fixture"],c.get("status","HOLD_INCOMPLETE")) for c in RESULT["cases"]],RESULT["wall_s"],COUNTER)
    if RESULT["overall"]=="HOLD":
        print(RESULT.get("error"));raise SystemExit(1)
