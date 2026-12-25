from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import hashlib
import json
import resource
import time

HERE = Path(__file__).resolve().parent
ZERO, ONE, HALF = Q(0), Q(1), Q(1,2)
RHO, GUARD = Q("0.2195"), Q("0.001")
GAP = 2*RHO + GUARD
DEPTH, CAP = 8, 100000
SCALE = 10**12
EI = ((0,1),(1,2),(2,0))
IJ = ((0,0),(1,1),(2,2)) + EI
U = ((ONE,ZERO,ZERO),(ZERO,ONE,ZERO),(ZERO,ZERO,ONE))
UV = U + tuple(tuple((U[i][k]+U[j][k])/2 for k in range(3)) for i,j in EI)
AB,BC,CA = UV[3:]
RED = ((U[0],AB,CA),(AB,U[1],BC),(CA,BC,U[2]),(AB,BC,CA))
START = time.monotonic()
NODES_VISITED = 0
RESULT = {"units":"mm","rho":RHO,"guard":GUARD,"required_gap":GAP,"preflight":None,"cases":[]}

def need(check,why):
    if not check:
        raise ValueError(why)

def v(x,y,z): return (Q(x),Q(y),Q(z))
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def mul(s,a): return tuple(s*x for x in a)
def dot(a,b): return sum((x*y for x,y in zip(a,b)),ZERO)
def n2(a): return dot(a,a)
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def total(a): return tuple(sum((p[k] for p in a),ZERO) for k in range(3))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def sqrt_bracket(q):
    need(q >= 0, "negative squared norm")
    # integer floor sqrt of exact rational scaled length squared
    l = isqrt((q.numerator*SCALE*SCALE)//q.denominator)
    lo=Q(l,SCALE)
    hi=lo if lo*lo==q else Q(l+1,SCALE)
    need(lo*lo<=q<=hi*hi,"sqrt bracket")
    return lo,hi

def to_bern(nodes):
    need(len(nodes)==6, "P2 six nodes")
    return tuple(nodes[:3])+tuple(sub(mul(2,nodes[3+k]),mul(HALF,add(nodes[i],nodes[j]))) for k,(i,j) in enumerate(EI))

def lookup(b):
    M = [[None]*3 for _ in range(3)]
    for p,(i,j) in zip(b,IJ): M[i][j]=M[j][i]=p
    return M

def blossom(b,u,w):
    M=lookup(b)
    return total([mul(u[i]*w[j],M[i][j]) for i in range(3) for j in range(3)])

def evaluate(b,u): return blossom(b,u,u)
def linear(b,u): return total([mul(u[i],b[i]) for i in range(3)])
def deviation2(b):
    return max(n2(sub(b[3+k],mul(HALF,add(b[i],b[j])))) for k,(i,j) in enumerate(EI))
def delta(b):
    return Q(2,3)*sqrt_bracket(deviation2(b))[1]

def child(b,r):
    return tuple(blossom(b,r[i],r[j]) for i,j in IJ)
def subdivide(b): return tuple(child(b,r) for r in RED)
def translation(b,t): return tuple(add(p,t) for p in b)
def box(b): return tuple((min(p[i] for p in b),max(p[i] for p in b)) for i in range(3))
def boxgap2(a,b):
    return sum((max(ZERO,bl-ah,al-bh)**2 for (al,ah),(bl,bh) in zip(box(a),box(b))),ZERO)

def pair_info(a,b):
    da,db=delta(a),delta(b)
    hg2=boxgap2(a,b)
    lg2=boxgap2(a[:3],b[:3])
    hl=sqrt_bracket(hg2)[0]
    ll=sqrt_bracket(lg2)[0]-da-db
    # decisions use exact squared comparison rather than rounded length
    hpass=hg2>=GAP**2
    lpass=lg2>=(GAP+da+db)**2
    return {"hull_gap2":hg2,"proxy_gap2":lg2,"deltaA_upper":da,"deltaB_upper":db,
            "hull_lower":hl,"proxy_lower":ll,"hull_clear":hpass,"proxy_clear":lpass}

def certify(A,B):
    global NODES_VISITED
    stack=[(A,B,"","")]; leaves=[]; interior=0; maximum=0; visited=0
    initial=pair_info(A,B)
    while stack:
        if NODES_VISITED>=CAP or time.monotonic()-START>=28:
            return {"status":"HOLD_CAP","visited":visited,"initial":initial,"leaves":leaves,"remaining":len(stack)}
        a,b,pa,pb=stack.pop()
        NODES_VISITED+=1;visited+=1; maximum=max(maximum,len(pa),len(pb))
        m=pair_info(a,b)
        if m["hull_clear"] or m["proxy_clear"]:
            leaves.append({"pathA":pa,"pathB":pb,"method":"actual_control_hull" if m["hull_clear"] else "conservative_affine_proxy","A":a,"B":b,**m})
            continue
        eligibleA=len(pa)<DEPTH and deviation2(a)>0
        eligibleB=len(pb)<DEPTH and deviation2(b)>0
        if not eligibleA and not eligibleB:
            return {"status":"HOLD_UNCERTIFIED","initial":initial,"visited":visited,"leaves":leaves,
                    "remaining":len(stack),"unresolved":{"A":a,"B":b,"pathA":pa,"pathB":pb,**m}}
        splitA=eligibleA and (not eligibleB or deviation2(a)>=deviation2(b))
        interior+=1
        if splitA:
            stack.extend((ca,b,pa+str(i),pb) for i,ca in reversed(list(enumerate(subdivide(a)))))
        else:
            stack.extend((a,cb,pa,pb+str(i)) for i,cb in reversed(list(enumerate(subdivide(b)))))
    need(visited==interior+len(leaves) and len(leaves)==3*interior+1,"full partition tree")
    return {"status":"CLEAR","initial":initial,"visited":visited,"interior":interior,"max_depth":maximum,
            "leaf_count":len(leaves),"leaf_min_lower":min(max(l["hull_lower"],l["proxy_lower"]) for l in leaves),
            "leaves":leaves}

def bary_xy(xy,u): return tuple(sum((u[i]*xy[i][k] for i in range(3)),ZERO) for k in range(2))
RIGHT=tuple((Q(x),Q(y)) for x,y in ((0,0),(10,0),(0,10)))
OTHER=tuple((Q(x),Q(y)) for x,y in ((10,10),(0,10),(10,0)))
FOCAL=tuple((Q(x),Q(y)) for x,y in ((-2,-2),(8,-2),(-2,8)))

def nodes_z(xy,zs):
    return tuple(v(*bary_xy(xy,u),z) for u,z in zip(UV,zs))
def graph_nodes(xy,f):
    return tuple(v(x,y,f(x,y)) for x,y in (bary_xy(xy,u) for u in UV))
def surface_record(xy,nodes): return {"chart":xy,"nodes":nodes,"bernstein":to_bern(nodes)}

def mono(x,y): return (ONE,x,y,x*x,x*y,y*y)
def fit_poly(nodes):
    # Exact interpolation in global chart, independent of Bernstein coefficients.
    M=[list(mono(p[0],p[1]))+list(p) for p in nodes]
    for i in range(6):
        j=next((j for j in range(i,6) if M[j][i]!=0),None)
        need(j is not None,"singular material chart interpolation")
        M[i],M[j]=M[j],M[i]
        q=M[i][i];M[i]=[k/q for k in M[i]]
        for j in range(6):
            if i==j: continue
            q=M[j][i];M[j]=[a-q*b for a,b in zip(M[j],M[i])]
    need(all(M[i][j]==int(i==j) for i in range(6) for j in range(6)),"exact chart solve")
    return tuple(tuple(row[6:]) for row in M)

def poly_eval(C,x,y): return total([mul(q,c) for q,c in zip(mono(x,y),C)])
def deriv(C,x,y):
    return (total([C[1],mul(2*x,C[3]),mul(y,C[4])]),total([C[2],mul(x,C[4]),mul(2*y,C[5])]))
def hess(C): return (mul(2,C[3]),C[4],C[4],mul(2,C[5]))
def hess_bound(C): return sqrt_bracket(sum((n2(k) for k in hess(C)),ZERO))[1]
def graph_xy(C):
    return C[0][:2]==(ZERO,ZERO) and C[1][:2]==(ONE,ZERO) and C[2][:2]==(ZERO,ONE) and all(c[:2]==(ZERO,ZERO) for c in C[3:])
SAMPLE_BARY=UV+((Q(1,3),)*3,(Q(1,7),Q(2,7),Q(4,7)),(Q(3,8),Q(5,16),Q(5,16)))
def verified_poly(xy,nodes):
    C=fit_poly(nodes)
    b=to_bern(nodes)
    for u in SAMPLE_BARY:
        x,y=bary_xy(xy,u)
        need(poly_eval(C,x,y)==evaluate(b,u),"Bernstein vs exact chart polynomial")
    return C

def bary_of(xy,x,y):
    (x0,y0),(x1,y1),(x2,y2)=xy
    det=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0)
    need(det!=0,"degenerate chart")
    b=((x-x0)*(y2-y0)-(x2-x0)*(y-y0))/det
    c=((x1-x0)*(y-y0)-(x-x0)*(y1-y0))/det
    return ONE-b-c,b,c

def up_normal_at(C,x,y):
    a,b=deriv(C,x,y);nn=cross(a,b)
    need(nn[:2]==(ZERO,ZERO) and nn[2]>0,"expected positive exact vertical normal")
    return v(0,0,1)

def bs_deriv_at(b,u):
    # lambda=(1-s-t,s,t); actual param derivatives via polar form.
    return (mul(2,blossom(b,sub(U[1],U[0]),u)),mul(2,blossom(b,sub(U[2],U[0]),u)))

def preflight():
    sample=nodes_z(RIGHT,(Q(3,10),Q(-1,5),Q(7,3),Q(-5,6),Q(9,11),Q(10,13)))
    b=to_bern(sample)
    need(tuple(evaluate(b,u) for u in UV)==sample,"interpolation nodes")
    C=verified_poly(RIGHT,sample)
    need(graph_xy(C),"identity chart")
    for r in RED:
        bc=child(b,r)
        need(deviation2(bc)==deviation2(b)/16,"quarter control sag")
        for u in SAMPLE_BARY:
            pu=total([mul(u[i],r[i]) for i in range(3)])
            need(evaluate(bc,u)==evaluate(b,pu),"exact child restriction")
            need(n2(sub(evaluate(bc,u),linear(bc,u)))<=delta(bc)**2,"proxy bound")
    flat=to_bern(nodes_z(RIGHT,(ZERO,)*6))
    need(pair_info(flat,translation(flat,v(0,0,".8")))["hull_clear"],"flat positive")
    need(not pair_info(flat,translation(flat,v(0,0,".439")))["hull_clear"],"flat guard negative")
    curved=to_bern(nodes_z(RIGHT,(Q(".8"),)*3+(Q(".5"),)*3))
    need(boxgap2(flat,curved[:3])>GAP**2 and not pair_info(flat,curved)["hull_clear"],"corner-only false clear")
    return {"status":"PASS","exact_child_checks":4*len(SAMPLE_BARY),"squared_child_sag_ratio":Q(1,16),
            "sample_nodes":sample,"sample_controls":b,"sample_poly":C}

def adjacent(mismatch):
    A=graph_nodes(RIGHT,lambda x,y: Q(".01")*x*x)
    B=graph_nodes(OTHER,lambda x,y: Q(".01")*x*x+(Q(".1")*(x+y-10) if mismatch else ZERO))
    CA1,CB1=verified_poly(RIGHT,A),verified_poly(OTHER,B)
    need(graph_xy(CA1) and graph_xy(CB1),"XY identity actual")
    # Confirm prescribed convex square: two exact CCW triangles split by common diagonal.
    need(RIGHT==((ZERO,ZERO),(Q(10),ZERO),(ZERO,Q(10))) and OTHER==((Q(10),Q(10)),(ZERO,Q(10)),(Q(10),ZERO)),"material charts")
    shared=((Q(10),ZERO),(Q(5),Q(5)),(ZERO,Q(10)))
    rows=[]
    for x,y in shared:
        p,q=poly_eval(CA1,x,y),poly_eval(CB1,x,y)
        da,db=deriv(CA1,x,y),deriv(CB1,x,y)
        rows.append({"xy":(x,y),"pA":p,"pB":q,"gradA":da,"gradB":db,"position_equal":p==q,"derivative_equal":da==db})
    c0=all(r["position_equal"] for r in rows) # quadratic seam equal at 3 distinct points
    c1=c0 and rows[0]["derivative_equal"] and rows[-1]["derivative_equal"] # affine seam gradient
    result={"fixture":"adjacent_C0_mismatch" if mismatch else "adjacent_C1_injectivity",
            "A":surface_record(RIGHT,A),"B":surface_record(OTHER,B),"polyA":CA1,"polyB":CB1,
            "shared_edge":rows,"C0":c0,"C1":c1,"convex_square":True}
    need(c0,"seam position mismatch contrary to fixture")
    if mismatch:
        need(not c1,"expected normal discontinuity")
        # Adjacent surface normals actually differ, not arbitrary tangent parameter jump alone.
        _,y=shared[1];x=shared[1][0]
        na,nb=cross(*deriv(CA1,x,y)),cross(*deriv(CB1,x,y))
        need(n2(cross(na,nb))>0,"seam normal mismatch")
        result.update(status="HOLD_C0_SEAM",normal_cross2=n2(cross(na,nb)),normalA=na,normalB=nb,
                      note="No global normal-tube injectivity proof for C0 join; not a penetration witness.")
    else:
        need(c1 and CA1==CB1,"smooth common actual polynomial")
        Bmax=max(hess_bound(CA1),hess_bound(CB1))
        m=ONE
        need(m*m>RHO*Bmax,"strict global tube injectivity")
        result.update(status="CLEAR_INJECTIVE_OFFSET",m=m,hessian_upper=Bmax,hessian_actual=hess(CA1),
                      rho_B=RHO*Bmax,strict_margin=m*m-RHO*Bmax,
                      note="Convex material chart, globally common smooth graph; intended shared seam and exterior side ribbons included.")
    return result

def execute():
    RESULT["preflight"]=preflight()
    f=nodes_z(RIGHT,(ZERO,)*6);f2=tuple(add(p,v(0,0,".8")) for p in f)
    c=certify(to_bern(f),to_bern(f2));RESULT["cases"].append({"fixture":"flat_clear","A":surface_record(RIGHT,f),"B":surface_record(RIGHT,f2),**c})
    need(c["status"]=="CLEAR" and c["visited"]==1,"flat fixture")
    a=nodes_z(RIGHT,(ZERO,)*3+(Q("-.1"),)*3);b=tuple(add(p,v(0,0,".6")) for p in a)
    c=certify(to_bern(a),to_bern(b));RESULT["cases"].append({"fixture":"curved_adaptive_clear","A":surface_record(RIGHT,a),"B":surface_record(RIGHT,b),**c})
    need(c["status"]=="CLEAR" and c["interior"]>0 and not c["initial"]["hull_clear"] and not c["initial"]["proxy_clear"],"adaptive fixture")
    b=nodes_z(RIGHT,(Q(".8"),)*3+(Q(".5"),)*3);B=to_bern(b);F=to_bern(f)
    CA1,CB1=verified_poly(RIGHT,f),verified_poly(RIGHT,b)
    u=(Q(1,3),)*3;x,y=bary_xy(RIGHT,u)
    p,q=evaluate(F,u),evaluate(B,u)
    na,nb=up_normal_at(CA1,x,y),up_normal_at(CB1,x,y)
    need(cross(*bs_deriv_at(B,u))==(ZERO,ZERO,Q(100)),"actual upper vertical derivative")
    wa,wb=Q(".2"),Q("-.2")
    offA,offB=add(p,mul(wa,na)),add(q,mul(wb,nb))
    need(all(r>0 for r in u) and p[2]==0 and q[2]==Q(".4") and all(r[2]>GAP for r in b),"interior actual witness setup")
    need(offA==offB and abs(wa)<RHO and abs(wb)<RHO,"finite offset common interior-parameter witness")
    # Establish regularity at the common point, hence both images contain a neighborhood.
    # Chart identity and ||H|| upper -> focal-free at both witnesses.
    ba,bb=hess_bound(CA1),hess_bound(CB1)
    need(graph_xy(CA1) and graph_xy(CB1) and abs(wa)*ba<ONE and abs(wb)*bb<ONE,"offset witness regularity")
    RESULT["cases"].append({"fixture":"actual_offset_centroid_overlap","status":"NEGATIVE_ACTUAL_OFFSET_OVERLAP",
        "A":surface_record(RIGHT,f),"B":surface_record(RIGHT,b),"polyA":CA1,"polyB":CB1,
        "barycentric":u,"pA":p,"pB":q,"normalA":na,"normalB":nb,"wA":wa,"wB":wb,
        "point":offA,"offsetA":offA,"offsetB":offB,"min_param_offset_margin":RHO-max(abs(wa),abs(wb)),
        "H_A_upper":ba,"H_B_upper":bb,"focal_regular_margin_A":ONE-abs(wa)*ba,"focal_regular_margin_B":ONE-abs(wb)*bb,
        "all_six_upper_Lagrange_nodes_clear":True,"coarse_bounds":pair_info(F,B),
        "note":"Common actual offset point at interior regular parameters, hence open solid overlap; not hull-only alert."})
    RESULT["cases"].append(adjacent(False))
    RESULT["cases"].append(adjacent(True))
    a=graph_nodes(FOCAL,lambda x,y:3*x*x);C=verified_poly(FOCAL,a)
    p=poly_eval(C,ZERO,ZERO);u=bary_of(FOCAL,ZERO,ZERO)
    px,py=deriv(C,ZERO,ZERO);hxx,hxy,hyx,hyy=hess(C);nn=up_normal_at(C,ZERO,ZERO)
    need(graph_xy(C) and px==v(1,0,0) and py==v(0,1,0),"focal actual tangent basis")
    need(all(k>0 for k in u),"focal interior chart")
    # Normal n=normalize((-z_x,-z_y,1)), at zero slopes exact derivative.
    nx=v(-hxx[2],-hyx[2],0);ny=v(-hxy[2],-hyy[2],0)
    w=Q(1,6);fx,fy,fw=add(px,mul(w,nx)),add(py,mul(w,ny)),nn
    determinant=dot(cross(fx,fy),fw)
    need(0<w<RHO and nx==v(-6,0,0) and fx==v(0,0,0) and determinant==0,"actual focal singularity")
    RESULT["cases"].append({"fixture":"actual_focal_singular","status":"NEGATIVE_FOCAL_SINGULAR",
        "A":surface_record(FOCAL,a),"poly":C,"barycentric":u,"p":p,"normal":nn,"w":w,
        "normal_x":nx,"normal_y":ny,"Fx":fx,"Fy":fy,"Fw":fw,"determinant":determinant,
        "actual_offset_point":add(p,mul(w,nn)),"offset_margin":RHO-w,
        "note":"Actual Jacobian rank loss; not a second parameter intersection witness."})
    need(len(RESULT["cases"])==6,"fixed six fixture count")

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
                  visited_pair_nodes=NODES_VISITED,scope="Static synthetic only. C0, general shell, solver and temporal contact remain HOLD.")
    (HERE/"evidence.json").write_text(json.dumps(RESULT,default=serial,indent=2,sort_keys=True)+"\n")
    print(RESULT["overall"],[(c["fixture"],c["status"]) for c in RESULT["cases"]],RESULT["wall_s"],RESULT["visited_pair_nodes"])
    if RESULT["overall"]=="HOLD": print(RESULT.get("error"));raise SystemExit(1)
