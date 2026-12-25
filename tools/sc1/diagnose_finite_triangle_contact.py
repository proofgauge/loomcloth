"""Opt-in finite static triangle contact diagnostic, metres, float64.

No runtime dependency or solver. Reports numerical contact/proximity,
not proof of signed volume clearance, dynamics or physical cloth safety.
Body/layer/source-layer engineering thresholds remain unchanged.
"""
from __future__ import annotations
import argparse, json, time
from collections import Counter
import numpy as np

BODY_CLEARANCE=.008
LAYER_CLEARANCE=.006
SOURCE_SHELL_CLEARANCE=.014  # source-normal layer contract, not a finite-gap substitution
DISTANCE_BAND=1e-5  # retain previous finite diagnostic deficit threshold; report band as unresolved
GEOM_EPS=1e-9       # numerical near-contact classification only, not material thickness
EDGES=((0,1),(1,2),(2,0))

def mesh(points,faces):
    p=np.asarray(points,dtype=np.float64); t=np.asarray(faces)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():raise ValueError("finite Nx3 coordinates required")
    if t.ndim!=2 or t.shape[1]!=3 or t.dtype.kind not in "iu":raise ValueError("integer Mx3 faces required")
    if t.size and (t.min()<0 or t.max()>=len(p)):raise ValueError("invalid face index")
    # Degenerate triangles remain in the diagnostic, never silently removed.
    return p,t.astype(np.int64,copy=False)

def expanded_aabb(A,B,clearance,selected=None,same_mesh=False):
    """One distinct pair per overlapping conservative expanded box.
    Sorted x-min sweep; complete x/y/z tests; no spatial cell caps.
    With same mesh, pairs have i<j and either face is selected.
    """
    A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float)
    if A.ndim!=3 or A.shape[1:]!=(3,3) or B.ndim!=3 or B.shape[1:]!=(3,3) or not np.isfinite(A).all() or not np.isfinite(B).all():raise ValueError("finite triangle arrays required")
    if not np.isfinite(clearance) or clearance<0:raise ValueError("nonnegative finite margin")
    if same_mesh and not np.array_equal(A,B):raise ValueError("self diagnostic needs same geometry")
    n=len(A);m=len(B)
    selected=np.arange(n,dtype=np.int64) if selected is None else np.asarray(selected)
    if selected.ndim!=1 or selected.dtype.kind not in "iu" or (len(selected) and (selected.min()<0 or selected.max()>=n)):raise ValueError("invalid selected IDs")
    selected=np.unique(selected.astype(np.int64));chosen=np.zeros(n,bool);chosen[selected]=True
    lo=B.min(1);hi=B.max(1);order=np.argsort(lo[:,0],kind="stable");xs=lo[order,0]
    out=set()
    for i in selected:
        # One-sided ULP extension, plus caller's explicitly declared band.
        mn=np.nextafter(A[i].min(0)-clearance,-np.inf);mx=np.nextafter(A[i].max(0)+clearance,np.inf)
        ids=order[:np.searchsorted(xs,mx[0],side="right")]
        keep=((lo[ids]<=mx)&(hi[ids]>=mn)).all(1)
        for j in ids[keep]:
            if same_mesh:
                if i==j:continue
                out.add((int(min(i,j)),int(max(i,j))))
            else:out.add((int(i),int(j)))
    return sorted(out)

def brute_aabb(A,B,clearance,selected=None,same_mesh=False):
    """Independent exhaustive vector box-gap oracle for limited scope."""
    A=np.asarray(A,dtype=float);B=np.asarray(B,dtype=float)
    sel=range(len(A)) if selected is None else sorted(set(map(int,selected)))
    b0,b1=B.min(1),B.max(1);out=set()
    for i in sel:
        a0,a1=A[i].min(0),A[i].max(0)
        # Subtraction error near exactly a margin can differ by an ULP;
        # require the sweep to include this oracle, compare equality on fixtures
        # not deliberately sitting in that arithmetic uncertainty.
        d=np.maximum(a0-b1,b0-a1).max(1)
        for j in np.flatnonzero(d<=clearance):
            if same_mesh:
                if i!=j:out.add((min(int(i),int(j)),max(int(i),int(j))))
            else:out.add((int(i),int(j)))
    return sorted(out)

def dot(a,b):return float(a@b)
def norm(a):return float(np.linalg.norm(a))
def point_segment2(p,a,b):
    v=b-a;dd=dot(v,v)
    if dd==0:return dot(p-a,p-a)
    q=p-a-np.clip(dot(p-a,v)/dd,0.,1.)*v
    return dot(q,q)
def bary(p,T):
    a,b,c=T;u=b-a;v=c-a;w=p-a;n=np.cross(u,v)
    n2=dot(n,n)
    # Orthogonal projected barycentric coordinates in the plane; the
    # cross-product formula avoids subtracting Gram determinants.
    b1=dot(np.cross(w,v),n)/n2;b2=dot(np.cross(u,w),n)/n2
    return np.array([1-b1-b2,b1,b2])
def point_triangle2(p,T):
    a,b,c=T;n=np.cross(b-a,c-a)
    bc=bary(p,T)
    d=dot(p-a,n)**2/dot(n,n) if np.min(bc)>=0 else np.inf
    return min(d,*(point_segment2(p,T[i],T[j]) for i,j in EDGES))
def segment_segment2(a,b,c,d):
    u=b-a;v=d-c;w=a-c
    n=np.cross(u,v);det=dot(n,n)
    # A genuinely parallel segment minimum is achieved by an endpoint
    # projection (including overlapping projections). Very near-parallel
    # pairs still use floating arithmetic; no exact predicate is claimed.
    least=min(point_segment2(a,c,d),point_segment2(b,c,d),
              point_segment2(c,a,b),point_segment2(d,a,b))
    if det>0:
        s=dot(np.cross(v,w),n)/det;t=dot(np.cross(u,w),n)/det
        if 0<=s<=1 and 0<=t<=1:
            q=w+s*u-t*v;least=min(least,dot(q,q))
    return least

def cross2(a,b):return float(a[0]*b[1]-a[1]*b[0])
def polygon_area(P):
    if len(P)<3:return 0.
    return .5*abs(sum(cross2(P[i],P[(i+1)%len(P)]) for i in range(len(P))))
def clipped_area(A,B,axis,eps):
    """Projected coplanar intersection area (numeric, not exact predicate)."""
    P=[p for p in np.delete(A,axis,axis=1)];Q=np.delete(B,axis,axis=1)
    sign=1. if cross2(Q[1]-Q[0],Q[2]-Q[0])>0 else -1.
    for i,j in EDGES:
        v=Q[j]-Q[i];threshold=eps*norm(v)
        if not P:return 0.
        result=[]
        for k,p in enumerate(P):
            q=P[(k+1)%len(P)]
            a=sign*cross2(v,p-Q[i]);b=sign*cross2(v,q-Q[i])
            ip=a>=-threshold;iq=b>=-threshold
            if ip:result.append(p)
            if ip!=iq and a!=b:
                # Intersection of the nominal projected clip lines.
                t=np.clip(a/(a-b),0.,1.);result.append(p+t*(q-p))
        P=result
    return polygon_area(P)

def contacts_segment_face(A,B,n,eps):
    """Directed edge/finite face plane witnesses.
    Strict transverse interior and uncertain boundary separately.
    """
    dd=(A-B[0])@n; strict=boundary=0
    for i,j in EDGES:
        a,b=dd[i],dd[j]
        if (a>eps and b< -eps) or (a< -eps and b>eps):
            k=a/(a-b);p=A[i]+k*(A[j]-A[i]);bc=bary(p,B)
            # eps is relative to local normalized geometry, not a physical
            # clearance. Near-barycentric-boundary cases remain explicit.
            if min(bc)>eps and eps<k<1-eps:strict+=1
            elif min(bc)>=-eps:boundary+=1
        else:
            # Endpoints near/on target plane and inside target count as
            # boundary contact. Coplanar edge interiors also covered by EE.
            for k,dist in ((i,a),(j,b)):
                if abs(dist)<=eps and min(bary(A[k],B))>=-eps:boundary+=1
    return strict,boundary,dd

def classify(A,B,clearance,shared=0):
    """Classify one pair, no coordinates emitted. Near-zero and exact
    predicates are intentionally not conflated with certified proof.
    """
    A=np.asarray(A,float);B=np.asarray(B,float)
    if A.shape!=(3,3) or B.shape!=(3,3) or not np.isfinite(A).all() or not np.isfinite(B).all():raise ValueError("finite 3x3 triangles required")
    if not np.isfinite(clearance) or clearance<0:raise ValueError("nonnegative finite clearance required")
    if shared not in (0,1,2,3):raise ValueError("invalid shared vertex count")
    if np.spacing(float(max(abs(A).max(),abs(B).max())))>GEOM_EPS:
        return dict(contact="coordinate_precision_unresolved",distance_m=None,clearance="unresolved",strict_witnesses=0,boundary_witnesses=0,shared=shared,topology="duplicate" if shared==3 else "unresolved")
    shift=A[0].copy()
    A=A-shift;B=B-shift
    S=max(*(norm(X[j]-X[i]) for X in (A,B) for i,j in EDGES))
    if S<=GEOM_EPS:
        return dict(contact="degenerate_unresolved",distance_m=None,clearance="unresolved",strict_witnesses=0,boundary_witnesses=0,shared=shared,topology="duplicate" if shared==3 else "unresolved")
    A/=S;B/=S;eps=GEOM_EPS/S
    na=np.cross(A[1]-A[0],A[2]-A[0]);nb=np.cross(B[1]-B[0],B[2]-B[0])
    # A minimum normalized altitude below numerical coordinate uncertainty
    # prevents a reliable face-plane/barycentric decision.
    scaleA=max(norm(A[j]-A[i]) for i,j in EDGES);scaleB=max(norm(B[j]-B[i]) for i,j in EDGES)
    if norm(na)<=eps*scaleA or norm(nb)<=eps*scaleB:
        return dict(contact="degenerate_unresolved",distance_m=None,clearance="unresolved",strict_witnesses=0,boundary_witnesses=0,shared=shared,topology="duplicate" if shared==3 else "unresolved")
    na/=norm(na);nb/=norm(nb)
    sa,ba,da=contacts_segment_face(A,B,nb,eps)
    sb,bb,db=contacts_segment_face(B,A,na,eps)
    strict=sa+sb;boundary=ba+bb
    d2=min(*(point_triangle2(p,B) for p in A),*(point_triangle2(p,A) for p in B),
           *(segment_segment2(A[i],A[j],B[k],B[l]) for i,j in EDGES for k,l in EDGES))
    gap=np.sqrt(max(0.,d2))*S
    coplanar=float(max(abs(da).max(),abs(db).max()))<=eps
    # An edge may cross a face interior without a zero VF/EE distance.
    if strict:
        gap=0.;kind="strict_interior_cross"
    elif coplanar:
        area=clipped_area(A,B,int(np.argmax(abs(na))),eps)
        if area>eps*max(scaleA,scaleB):
            kind="coplanar_overlap_or_near";gap=0. if gap<=GEOM_EPS else gap
        elif gap<=GEOM_EPS or boundary:kind="coplanar_boundary_or_near"
        else:kind="separated"
    elif boundary or gap<=GEOM_EPS:
        kind="boundary_contact_or_near"
    else:kind="separated"
    # Classify the *geometric* pair separately from its topology.
    topology="unrelated"
    if shared==3:topology="duplicate"
    elif shared==2:
        if kind=="strict_interior_cross" or kind=="coplanar_overlap_or_near":topology="shared_edge_extra_overlap"
        elif not coplanar and norm(np.cross(na,nb))>eps:topology="shared_edge_expected_contact"
        else:topology="shared_edge_unresolved"
    elif shared==1:
        topology="shared_vertex_extra_overlap" if kind in ("strict_interior_cross","coplanar_overlap_or_near") else "shared_vertex_unresolved"
    # Strict crossing always has zero gap. Near-contact/overlap classes are
    # conservative unresolved when clearance=0; no numerical touch is 'clear'.
    if kind!="separated" or shared==3:
        status="deficit" if clearance>DISTANCE_BAND and gap<clearance-DISTANCE_BAND else "unresolved_contact"
    elif gap<clearance-DISTANCE_BAND:status="deficit"
    elif gap<=clearance+DISTANCE_BAND:status="threshold_band"
    else:status="diagnostic_separated"
    return dict(contact=kind,distance_m=float(gap),clearance=status,strict_witnesses=strict,
                boundary_witnesses=boundary,shared=shared,topology=topology)

def audit(points,faces,other_points,other_faces,clearance,selected=None,same_mesh=False,check_brute=False):
    P,T=mesh(points,faces);Q,U=mesh(other_points,other_faces)
    if same_mesh and not (np.array_equal(P,Q) and np.array_equal(T,U)):raise ValueError("same_mesh means same index space")
    A=P[T];B=Q[U]
    # Validate scope indices through broadphase. Numerical band intentionally
    # extends beyond the threshold; no omitted boxes can be within the band,
    # subject to floating representation and the documented finite inputs.
    start=time.perf_counter();radius=clearance+DISTANCE_BAND+GEOM_EPS
    keys=expanded_aabb(A,B,radius,selected,same_mesh)
    bp=time.perf_counter()-start;oracle=None
    if check_brute:
        t=time.perf_counter();brute=brute_aabb(A,B,radius,selected,same_mesh)
        oracle=dict(brute_pairs=len(brute),missing=len(set(brute)-set(keys)),extra=len(set(keys)-set(brute)),seconds=time.perf_counter()-t)
        if oracle["missing"]:raise AssertionError("expanded broadphase dropped oracle pair")
    t=time.perf_counter()
    rows={}
    for i,j in keys:
        shared=len(set(T[i].tolist())&set(U[j].tolist())) if same_mesh else 0
        rows[(i,j)]=classify(A[i],B[j],clearance,shared)
    narrow=time.perf_counter()-t
    counts=lambda key:dict(Counter(r[key] for r in rows.values()))
    return rows,dict(checked_pairs=len(rows),broadphase_s=bp,narrowphase_s=narrow,oracle=oracle,
                     contact_counts=counts("contact"),clearance_counts=counts("clearance"),topology_counts=counts("topology"),
                     strict_primitive_witnesses=sum(r["strict_witnesses"] for r in rows.values()),
                     boundary_primitive_witnesses=sum(r["boundary_witnesses"] for r in rows.values()),
                     scope_faces=len(A) if selected is None else len(np.unique(selected)),
                     other_faces=len(B),clearance_m=clearance,band_m=DISTANCE_BAND,
                     signed_inside_outside=False,continuous_time=False,physical_pass=False)

def controls():
    A=np.array([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.]])
    vertical=np.array([[.02,.02,-.03],[.02,.04,.03],[.04,.02,.03]])
    K=classify(A,vertical,BODY_CLEARANCE)
    assert K["contact"]=="strict_interior_cross" and K["distance_m"]==0 and K["strict_witnesses"]>0
    # Every vertex-to-other-face and edge-edge distance is positive.
    assert min(*(point_triangle2(p,vertical) for p in A),*(point_triangle2(p,A) for p in vertical),
               *(segment_segment2(A[i],A[j],vertical[k],vertical[l]) for i,j in EDGES for k,l in EDGES))>BODY_CLEARANCE**2
    touch=np.array([[.02,.02,0.],[.03,.02,.02],[.02,.03,.02]])
    assert classify(A,touch,.008)["contact"]=="boundary_contact_or_near"
    assert classify(A,A.copy(),.008)["contact"]=="coplanar_overlap_or_near"
    adjacent=np.array([[0.,0.,0.],[.1,0.,0.],[0.,-.1,0.]])
    assert classify(A,adjacent,.008)["contact"]=="coplanar_boundary_or_near"
    normal_adjacent=np.array([[0.,0.,0.],[.1,0.,0.],[0.,0.,.1]])
    assert classify(A,normal_adjacent,0.,2)["topology"]=="shared_edge_expected_contact"
    assert classify(A,A.copy(),0.,3)["topology"]=="duplicate"
    assert classify(A,np.array([[0.,0.,0.],[.02,0.,0.],[.04,0.,0.]]),.008)["contact"]=="degenerate_unresolved"
    assert classify(A,A+[0,0,.007],BODY_CLEARANCE)["clearance"]=="deficit"
    assert classify(A,A+[0,0,.008],BODY_CLEARANCE)["clearance"]=="threshold_band"
    assert classify(A,A+[0,0,.009],BODY_CLEARANCE)["clearance"]=="diagnostic_separated"
    assert classify(A,A+[0,0,GEOM_EPS*.4],BODY_CLEARANCE)["contact"]=="coplanar_overlap_or_near"
    assert classify(A+1e8,A+1e8+[0,0,.007],BODY_CLEARANCE)["contact"]=="coordinate_precision_unresolved"
    rng=np.random.default_rng(20261225);A0=rng.uniform(-.5,.5,(71,3,3));B0=rng.uniform(-.5,.5,(64,3,3))
    # Explicit long/slender face spanning many putative grid cells, negative coords,
    # and two boxes just inside/outside the physical threshold band.
    A0[0]=[[-2.,-.5,0.],[2.,-.5,0.],[0.,-.4999,0.]]
    B0[0]=A0[0]+[0.,0.,.00799];B0[1]=A0[0]+[0.,0.,.0081]
    selected=np.array([0,1,3,5,7,19,30,70])
    x=expanded_aabb(A0,B0,BODY_CLEARANCE+DISTANCE_BAND+GEOM_EPS,selected)
    y=brute_aabb(A0,B0,BODY_CLEARANCE+DISTANCE_BAND+GEOM_EPS,selected)
    assert x==y
    x2=expanded_aabb(A0,A0,.008,selected,True);y2=brute_aabb(A0,A0,.008,selected,True)
    assert x2==y2 and len(x2)==len(set(x2)) and all(i<j for i,j in x2)
    # Face permutation and coordinate axes must preserve the identified pair.
    for i in ([0,1,2],[0,2,1],[1,2,0]):
        assert classify(A[i],vertical[::-1],BODY_CLEARANCE)["contact"]=="strict_interior_cross"
    print(json.dumps(dict(phase="controls",strict_interior_positive=True,point_distance_only_false_clear=True,
        boundary=True,coplanar=True,near_coplanar_unresolved=True,coordinate_precision_unresolved=True,duplicate=True,shared_edge_separate=True,degenerate=True,
        gap_deficit_band_separate=True,brute_cross_pairs=len(x),brute_self_pairs=len(x2),permutation=True)),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--controls",action="store_true",required=True);a.parse_args();controls()
