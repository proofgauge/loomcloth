"""Opt-in batched finite-triangle diagnostic accelerator.

The existing scalar diagnostic is the reference. Same candidate pair IDs,
clearance/band, contact/topology decisions and uncertainty classifications.
Near-degenerate, near-boundary, shared, or uncertain rows deliberately
fall back to the original scalar implementation. Not runtime/physics.
"""
from __future__ import annotations
import argparse,time,json,math
from collections import Counter
from numbers import Real
import numpy as np
import diagnose_finite_triangle_contact as F

BATCH=2048
# These are *dispatch* margins to the original scalar implementation.
# They never change a physical clearance or a diagnostic class boundary.
DISPATCH_REL=1e-8
DISPATCH_GAP=1e-7
MIN_SHAPE=1e-4

def _real_scalar(value,name):
    if not isinstance(value,Real) or isinstance(value,(bool,np.bool_)):
        raise ValueError(f"{name} must be a finite real scalar")
    try:value=float(value)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    if not math.isfinite(value):raise ValueError(f"{name} must be a finite real scalar")
    return value

def _margin(value):
    value=_real_scalar(value,"clearance")
    if value<0:raise ValueError("nonnegative finite clearance required")
    return value

def _raw_numeric(value,name):
    """No mask, lossy complex/object/text or mixed bool coercion.
    Ordinary real arrays and concrete nested real lists/tuples remain valid.
    """
    def inspect(item,depth):
        if type(item) is np.ndarray:
            if item.dtype.kind not in "fiu":raise ValueError(f"{name} requires real numeric data")
        elif type(item) in (list,tuple) and depth<3:
            for v in item:inspect(v,depth+1)
        elif isinstance(item,(int,float,np.integer,np.floating)) and not isinstance(item,(bool,np.bool_)):
            return
        else:raise ValueError(f"{name} requires unmasked real numeric data")
    inspect(value,0)
    try:a=np.asarray(value)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError(f"{name} requires a regular numeric array") from exc
    if a.dtype.kind not in "fiu":raise ValueError(f"{name} requires real numeric data")
    return a

def _coordinates(value,name,ndim,shape):
    a=_raw_numeric(value,name)
    if a.ndim!=ndim or a.shape[1:]!=shape:
        raise ValueError(f"{name} has invalid coordinate shape")
    lim=np.finfo(np.float64).max
    if not np.isfinite(a).all() or np.any(a>lim) or np.any(a< -lim):
        raise ValueError(f"{name} requires finite float64-representable coordinates")
    return a.astype(np.float64,copy=False)

def _mesh(points,faces):
    p=_coordinates(points,"points",2,(3,))
    t=_raw_numeric(faces,"faces")
    # Original reference still checks index shape/range and keeps degenerates.
    return F.mesh(p,t)

def _bool_mode(value):
    if type(value) is not bool:raise ValueError("same_mesh must be bool")
    return value

def sweep(A,B,clearance,selected=None,same_mesh=False):
    A=_coordinates(A,"A",3,(3,3));B=_coordinates(B,"B",3,(3,3))
    clearance=_margin(clearance);same_mesh=_bool_mode(same_mesh)
    if same_mesh and not np.array_equal(A,B):raise ValueError("self diagnostic needs same geometry")
    n=len(A)
    selected=np.arange(n,dtype=np.int64) if selected is None else _raw_numeric(selected,"selected")
    if selected.ndim!=1 or selected.dtype.kind not in "iu" or (len(selected) and (selected.min()<0 or selected.max()>=n)):raise ValueError("invalid selected IDs")
    selected=np.unique(selected.astype(np.int64))
    if not len(selected) or not len(B):return []
    # Infinite limits from outward rounding at float64's extremes are
    # conservative boxes, not omitted candidates. Avoid overflow warnings.
    with np.errstate(over="ignore"):
        a0=np.nextafter(A[selected].min(1)-clearance,-np.inf)
        a1=np.nextafter(A[selected].max(1)+clearance,np.inf)
    b0,b1=B.min(1),B.max(1)
    # Half-extents avoid opposite-sign finite extreme subtraction overflow;
    # the axis choice affects performance only, not the inclusive XYZ filter.
    axis=int(np.argmax(.5*b1.max(0)-.5*b0.min(0)))
    ao=np.argsort(a0[:,axis],kind="stable");bo=np.argsort(b0[:,axis],kind="stable");hi=np.argsort(b1[:,axis],kind="stable")
    enter=leave=0;active=set();out=set()
    for k in ao:
        mn,mx=a0[k],a1[k];i=int(selected[k])
        while leave<len(B) and b1[hi[leave],axis]<mn[axis]:
            active.discard(int(hi[leave]));leave+=1
        while enter<len(B) and b0[bo[enter],axis]<=mx[axis]:
            j=int(bo[enter]);enter+=1
            if b1[j,axis]>=mn[axis]:active.add(j)
        # A max can decrease, so previously entered obstacles may extend
        # beyond this query's max; exact original tri-axis filter retained.
        cand=np.fromiter(active,dtype=np.int64,count=len(active))
        if len(cand):
            keep=((b0[cand]<=mx)&(b1[cand]>=mn)).all(1)
            for j in cand[keep]:
                if same_mesh:
                    if i!=j:out.add((min(i,int(j)),max(i,int(j))))
                else:out.add((i,int(j)))
    return sorted(out)

def dot(a,b):return np.einsum("...i,...i->...",a,b)
def norm(a):return np.sqrt(dot(a,a))
def edge_vectors(X):return np.stack([X[:,j]-X[:,i] for i,j in F.EDGES],axis=1)
def bary(p,T,n,n2):
    a,b,c=T[:,0],T[:,1],T[:,2]
    u=b-a;v=c-a;w=p-a
    x=np.divide(dot(np.cross(w,v),n),n2,out=np.zeros_like(n2),where=n2>0)
    y=np.divide(dot(np.cross(u,w),n),n2,out=np.zeros_like(n2),where=n2>0)
    return np.stack([1-x-y,x,y],axis=1)
def point_segment2(p,a,b):
    v=b-a;w=p-a;dd=dot(v,v)
    t=np.clip(np.divide(dot(w,v),dd,out=np.zeros_like(dd),where=dd>0),0.,1.)
    q=w-t[:,None]*v
    return dot(q,q)
def point_triangle2(p,T,n,n2):
    a,b,c=T[:,0],T[:,1],T[:,2]
    bc=bary(p,T,n,n2)
    v=np.divide(dot(p-a,n)**2,n2,out=np.full_like(n2,np.inf),where=n2>0)
    v=np.where(bc.min(1)>=0,v,np.inf)
    return np.minimum.reduce([v,point_segment2(p,a,b),point_segment2(p,b,c),point_segment2(p,c,a)])
def segment_segment2(a,b,c,d):
    u=b-a;v=d-c;w=a-c
    n=np.cross(u,v);det=dot(n,n);rel=dot(u,u)*dot(v,v)
    # Near parallel but nonzero determinant: original scalar reference.
    uncertain=(det<=1e-14*rel)
    least=np.minimum.reduce([point_segment2(a,c,d),point_segment2(b,c,d),point_segment2(c,a,b),point_segment2(d,a,b)])
    s=np.divide(dot(np.cross(v,w),n),det,out=np.zeros_like(det),where=det>0)
    t=np.divide(dot(np.cross(u,w),n),det,out=np.zeros_like(det),where=det>0)
    q=w+s[:,None]*u-t[:,None]*v
    valid=(det>0)&(s>=0)&(s<=1)&(t>=0)&(t<=1)
    least=np.minimum(least,np.where(valid,dot(q,q),np.inf))
    return least,uncertain

def directed(A,B,n,nb,n2,eps):
    dd=np.einsum("nvi,ni->nv",A-B[:,0,None,:],n)
    # Any point near either target plane => original scalar logic
    # (including coplanar and boundary witnesses). Extra margin is
    # only fallback dispatch, not geometry or threshold relaxation.
    risk=(np.abs(dd)<=eps[:,None]+DISPATCH_REL).any(1)
    strict=np.zeros(len(A),np.int32)
    for i,j in F.EDGES:
        a,b=dd[:,i],dd[:,j]
        trans=((a>eps)&(b< -eps))|((a< -eps)&(b>eps))
        k=np.divide(a,a-b,out=np.zeros_like(a),where=a!=b)
        p=A[:,i]+k[:,None]*(A[:,j]-A[:,i])
        bc=bary(p,B,nb,n2);m=bc.min(1)
        strict+=trans&(m>eps)&(k>eps)&(k<1-eps)
        # Near either strict or inclusive barycentric and phase gates
        # goes to scalar, with the exact original comparisons.
        risk|=trans&((m>=-eps-DISPATCH_REL)&(m<=eps+DISPATCH_REL) |
                     (abs(k-eps)<=DISPATCH_REL)|(abs(k-(1-eps))<=DISPATCH_REL))
    return strict,risk

def _partition(A,B,clearance,shared,risk):
    """Return known fallback rows directly and evaluate only remaining rows."""
    rows=[None]*len(A)
    bad=np.flatnonzero(risk);good=np.flatnonzero(~risk)
    for i in bad:rows[i]=F.classify(A[i],B[i],clearance,int(shared[i]))
    fallback=len(bad)
    if len(good):
        regular,n=_batched_regular(A[good],B[good],clearance,shared[good])
        for i,r in zip(good,regular,strict=True):rows[i]=r
        fallback+=n
    return rows,fallback

def batched(A,B,clearance,shared):
    """Batch only regular unrelated rows. Return reference rows for
    uncertain situations; no tolerance is widened in their decisions."""
    A=_coordinates(A,"A",3,(3,3));B=_coordinates(B,"B",3,(3,3))
    clearance=_margin(clearance)
    shared=_raw_numeric(shared,"shared")
    if (len(A)!=len(B) or shared.shape!=(len(A),) or shared.dtype.kind not in "iu"
            or np.any(shared<0) or np.any(shared>3)):
        raise ValueError("pair arrays or shared vertex counts invalid")
    shared=shared.astype(np.int64,copy=False)
    if not len(A):return [],0
    # The reference returns coordinate_precision_unresolved before any
    # translation/norm. Do not evaluate these or shared rows in float64
    # vector arithmetic first. spacing(maxfloat)==inf remains conservative.
    with np.errstate(over="ignore"):
        risk=(shared!=0)|(np.spacing(np.maximum(abs(A).max((1,2)),abs(B).max((1,2))))>F.GEOM_EPS)
    if risk.any():return _partition(A,B,clearance,shared,risk)
    return _batched_regular(A,B,clearance,shared)

def _batched_regular(A,B,clearance,shared):
    rawA=A;rawB=B
    shift=A[:,0].copy();A=A-shift[:,None];B=B-shift[:,None]
    la=norm(edge_vectors(A));lb=norm(edge_vectors(B))
    S=np.maximum(la.max(1),lb.max(1))
    risk=(~np.isfinite(S))|(S<=F.GEOM_EPS)
    if risk.any():return _partition(rawA,rawB,clearance,shared,risk)
    safe=S;A=A/safe[:,None,None];B=B/safe[:,None,None]
    eps=F.GEOM_EPS/safe;sa=la.max(1)/safe;sb=lb.max(1)/safe
    na=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]);nb=np.cross(B[:,1]-B[:,0],B[:,2]-B[:,0])
    n2a=dot(na,na);n2b=dot(nb,nb);ma=np.sqrt(n2a);mb=np.sqrt(n2b)
    # F's degeneracy threshold and a stricter *dispatch* conditioning
    # requirement for the regular path, protecting narrow triangles.
    risk|=(ma<=np.maximum(eps,MIN_SHAPE*sa)*sa)|(mb<=np.maximum(eps,MIN_SHAPE*sb)*sb)
    if risk.any():return _partition(rawA,rawB,clearance,shared,risk)
    an=np.divide(na,ma[:,None],out=np.zeros_like(na),where=ma[:,None]>0)
    bn=np.divide(nb,mb[:,None],out=np.zeros_like(nb),where=mb[:,None]>0)
    s1,r1=directed(A,B,bn,nb,n2b,eps);s2,r2=directed(B,A,an,na,n2a,eps)
    strict=s1+s2;risk|=r1|r2
    # Compute disjoint Euclidean distance from the exact same VF+EE
    # candidate families. Scalar fallback for ill-conditioned pairs
    # and every distance near a class boundary.
    d=np.full(len(A),np.inf);parallel=np.zeros(len(A),bool)
    for k in range(3):
        d=np.minimum(d,point_triangle2(A[:,k],B,nb,n2b))
        d=np.minimum(d,point_triangle2(B[:,k],A,na,n2a))
    for i,j in F.EDGES:
        for k,l in F.EDGES:
            z,r=segment_segment2(A[:,i],A[:,j],B[:,k],B[:,l]);d=np.minimum(d,z);parallel|=r
    gap=np.sqrt(np.maximum(0.,d))*safe
    dis=strict==0
    risk|=dis&(parallel|(~np.isfinite(gap))|(gap<=F.GEOM_EPS+DISPATCH_GAP)|
         (abs(gap-(clearance-F.DISTANCE_BAND))<=DISPATCH_GAP)|
         (abs(gap-(clearance+F.DISTANCE_BAND))<=DISPATCH_GAP))
    rows=[];fallback=0
    for i in range(len(A)):
        if risk[i]:
            rows.append(F.classify(rawA[i],rawB[i],clearance,int(shared[i])));fallback+=1
        elif strict[i]:
            rows.append(dict(contact="strict_interior_cross",distance_m=0.,
                clearance="deficit" if clearance>F.DISTANCE_BAND else "unresolved_contact",
                strict_witnesses=int(strict[i]),boundary_witnesses=0,shared=0,topology="unrelated"))
        else:
            g=float(gap[i]);status="deficit" if g<clearance-F.DISTANCE_BAND else ("threshold_band" if g<=clearance+F.DISTANCE_BAND else "diagnostic_separated")
            rows.append(dict(contact="separated",distance_m=g,clearance=status,strict_witnesses=0,boundary_witnesses=0,shared=0,topology="unrelated"))
    return rows,fallback

def audit(points,faces,other_points,other_faces,clearance,selected=None,same_mesh=False):
    clearance=_margin(clearance);same_mesh=_bool_mode(same_mesh)
    P,T=_mesh(points,faces);Q,U=_mesh(other_points,other_faces)
    if same_mesh and not (np.array_equal(P,Q) and np.array_equal(T,U)):raise ValueError("same_mesh means same index space")
    A=P[T];B=Q[U];radius=clearance+F.DISTANCE_BAND+F.GEOM_EPS
    start=time.perf_counter();keys=sweep(A,B,radius,selected,same_mesh);bp=time.perf_counter()-start
    t=time.perf_counter();rows={};fallback=0
    for j in range(0,len(keys),BATCH):
        pairs=keys[j:j+BATCH];I,J=np.asarray(pairs,dtype=np.int64).T
        shared=np.array([len(set(T[i].tolist())&set(U[k].tolist())) for i,k in pairs],dtype=int) if same_mesh else np.zeros(len(pairs),int)
        x,n=batched(A[I],B[J],clearance,shared);fallback+=n
        rows.update(zip(pairs,x))
    narrow=time.perf_counter()-t
    count=lambda key:dict(Counter(r[key] for r in rows.values()))
    return rows,dict(checked_pairs=len(rows),broadphase_s=bp,narrowphase_s=narrow,scalar_fallback=fallback,
        contact_counts=count("contact"),clearance_counts=count("clearance"),topology_counts=count("topology"),
        strict_primitive_witnesses=sum(r["strict_witnesses"] for r in rows.values()),boundary_primitive_witnesses=sum(r["boundary_witnesses"] for r in rows.values()),
        physical_pass=False)

def parity(old,new):
    # Verification must not silently pass NaN, or vanish under python -O.
    if set(old)!=set(new):raise AssertionError("pair identity mismatch")
    m=0.;bad=[]
    fields=("contact","clearance","strict_witnesses","boundary_witnesses","shared","topology")
    for key,r in old.items():
        s=new[key]
        if any(r[f]!=s[f] for f in fields):bad.append(key)
        a,b=r["distance_m"],s["distance_m"]
        if a is None or b is None:
            if not (a is None and b is None):raise AssertionError(("distance availability mismatch",key))
        else:
            try:a=_margin(a);b=_margin(b)
            except ValueError as exc:raise AssertionError(("invalid diagnostic distance",key)) from exc
            m=max(m,abs(a-b))
    if bad:raise AssertionError(("decision or primitive witness mismatch",bad[:10]))
    if m>1e-12:raise AssertionError(("float64 distance disagreement m",m))
    return dict(pair_identity=True,all_discrete_decisions_and_witness_counts_exact=True,max_abs_distance_delta_m=m,compared_pairs=len(old))

def controls():
    F.controls()
    rng=np.random.default_rng(20261225)
    A=rng.uniform(-.5,.5,(71,3,3));B=rng.uniform(-.5,.5,(64,3,3))
    A[0]=[[-2.,-.5,0.],[2.,-.5,0.],[0.,-.4999,0.]]
    B[0]=A[0]+[0.,0.,.00799];B[1]=A[0]+[0.,0.,.0081]
    s=np.array([0,1,3,5,7,19,30,70])
    radius=.008+F.DISTANCE_BAND+F.GEOM_EPS
    assert sweep(A,B,radius,s)==F.expanded_aabb(A,B,radius,s)==F.brute_aabb(A,B,radius,s)
    assert sweep(A,A,.008,s,True)==F.expanded_aabb(A,A,.008,s,True)==F.brute_aabb(A,A,.008,s,True)
    # Nonmonotonic A.max and overlap of two equal boundary endpoints.
    a=np.array([[[-.5,0.,0.],[3.,0.,0.],[0.,.01,0.]],[[0.,0.,0.],[.001,0.,0.],[0.,.01,0.]],[[1.,0.,0.],[1.001,0.,0.],[1.,.01,0.]]])
    assert sweep(a,B,.008)==F.expanded_aabb(a,B,.008)
    # Both actual legacy broadphase and scalar classification on independent controls.
    old,_=F.audit(A.reshape(-1,3),np.arange(A.size//3).reshape(-1,3),B.reshape(-1,3),np.arange(B.size//3).reshape(-1,3),.008,s)
    new,r=audit(A.reshape(-1,3),np.arange(A.size//3).reshape(-1,3),B.reshape(-1,3),np.arange(B.size//3).reshape(-1,3),.008,s)
    ex=parity(old,new)
    T=np.array([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.]])
    cases=np.array([[[.02,.02,-.03],[.02,.04,.03],[.04,.02,.03]],
      [[.02,.02,0.],[.03,.02,.02],[.02,.03,.02]],T.copy(),T+[0,0,.007],T+[0,0,.008],T+[0,0,.009],
      T+[0,0,F.GEOM_EPS*.4],[[0.,0.,0.],[.02,0.,0.],[.04,0.,0.]],[[0.,0.,0.],[.1,0.,0.],[0.,0.,.1]]])
    shared=np.array([0,0,3,0,0,0,0,0,2]);AA=np.broadcast_to(T,cases.shape)
    q,k=batched(AA,cases,.008,shared)
    ep=parity({(i,0):F.classify(AA[i],cases[i],.008,int(shared[i])) for i in range(len(cases))},{(i,0):v for i,v in enumerate(q)})
    print(json.dumps(dict(phase="fast_controls",random_full_pairs=ex,adverse_pairs=ep,random_fallback=r["scalar_fallback"],adverse_fallback=k,nonmonotonic_sweep=True)),flush=True)
def stress_controls():
    rng=np.random.default_rng(499);aa=[];bb=[]
    for k in range(1000):
        size=10**rng.uniform(-5,.2)
        x=rng.uniform(-1,1,(3,3))*size; t=rng.uniform(-.5,.5,3);x=x+t
        if k%4==0:
            y=x.copy();y[:,2]+=rng.choice([.008,.00799,.00801,.008-1e-12,1e-10,-1e-10])
        elif k%4==1:
            y=x.copy();y[2]=y[0]+(.6+1e-12)*(y[1]-y[0])
        elif k%4==2:y=rng.uniform(-1,1,(3,3))*size+t
        else:y=x[rng.permutation(3)]+rng.normal(0,1e-9,(3,3))
        aa.append(x);bb.append(y)
    A=np.array(aa);B=np.array(bb);sh=np.zeros(len(A),int)
    ref={(i,0):F.classify(x,y,.008) for i,(x,y) in enumerate(zip(A,B))}
    rows,n=batched(A,B,.008,sh)
    result=parity(ref,{(i,0):v for i,v in enumerate(rows)})
    print(json.dumps(dict(phase="stress_controls",pairs=result,scalar_fallback=n)),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--controls",action="store_true",required=True);a.add_argument("--stress",action="store_true");args=a.parse_args();controls()
    if args.stress:stress_controls()
