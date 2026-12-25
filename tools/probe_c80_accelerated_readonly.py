"""One outward-rounded, exact-fallback acceleration of prior C80 chord oracle.
No solver, geometry edit or rendering. Candidate directions may be rounded
to literal binary64 vectors: their strict separation is certified afresh
with outward arithmetic, so direction rounding never certifies anything
by itself. Original oracle handles every uncertain predicate.
"""
from __future__ import annotations
import hashlib, importlib.util, itertools, json, math, resource, sys,time,types
from pathlib import Path
import numpy as np
from fractions import Fraction as Q
ROOT=Path("loomcloth-tear-curtain-local/corrected/c80-fullness")
ORACLE=ROOT/"probe_c80_chord_readonly.py"
ORACLE_SHA="6dbe7cfddeeaef75c61fed0b226019381193b44cdcb9f55ffdbdce91bba692f4"
SHA="908a5a51db3aae463686eba8bda6d921e7ba7e11ae7215fa507e7f281677d204"
GAP=Q(47,500)
BLOCK=128
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def exact_load():
    assert sha(ORACLE)==ORACLE_SHA
    s=importlib.util.spec_from_file_location("c80_exact_reference",ORACLE);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=exact_load()
def dn(a):return np.nextafter(a,-np.inf)
def up(a):return np.nextafter(a,np.inf)
def I(a):return a,a
def sl(a,i):return a[0][i],a[1][i]
def ad(a,b):return dn(a[0]+b[0]),up(a[1]+b[1])
def sb(a,b):return dn(a[0]-b[1]),up(a[1]-b[0])
def neg(a):return -a[1],-a[0]
def ml(a,b):
    x=a[0]*b[0];y=a[0]*b[1];z=a[1]*b[0];w=a[1]*b[1]
    return dn(np.minimum(np.minimum(x,y),np.minimum(z,w))),up(np.maximum(np.maximum(x,y),np.maximum(z,w)))
def mp(a,b):
    x=a[0]*b;y=a[1]*b
    return dn(np.minimum(x,y)),up(np.maximum(x,y))
def isum(a):return ad(ad(sl(a,(...,0)),sl(a,(...,1))),sl(a,(...,2)))
def dot(a,b):return isum(ml(a,b))
def dp(a,b):return isum(mp(a,b))
def cr(a,b):
    def comp(i,j):return sb(ml(sl(a,(...,i)),sl(b,(...,j))),ml(sl(a,(...,j)),sl(b,(...,i))))
    c=[comp(1,2),comp(2,0),comp(0,1)]
    return tuple(np.stack([x[k] for x in c],axis=-1) for k in (0,1))
def nc(X,F):
    a=I(X[0,F]);b=I(X[1,F])
    u=sb(sl(a,(slice(None),1)),sl(a,(slice(None),0)));v=sb(sl(a,(slice(None),2)),sl(a,(slice(None),0)))
    U=sb(sl(b,(slice(None),1)),sl(b,(slice(None),0)));V=sb(sl(b,(slice(None),2)),sl(b,(slice(None),0)))
    c0=mp(cr(u,v),2.);c1=ad(cr(u,V),cr(U,v));c2=mp(cr(U,V),2.)
    return tuple(np.stack([c0[i],c1[i],c2[i]],axis=1) for i in (0,1))
def rank(C):
    return np.any(np.all(C[0]>0,axis=1)|np.all(C[1]<0,axis=1),axis=1)&np.isfinite(C[0]).all(axis=(1,2))&np.isfinite(C[1]).all(axis=(1,2))
def pair_hash(P):return hashlib.sha256(np.asarray(P,dtype="<i8").tobytes()).hexdigest()
def aabb(X,F,gap,V0,V1,S,budget):
    # X and gap in one common unit. Coordinates exact in that unit:
    # actual stored metres bounded32; synthetic small integer mm. For a
    # coordinate bound B, subtraction error <2^-47*max(1,B) conservative.
    # Delta chosen larger, used ONLY as classification uncertainty guard.
    n=len(F);B=float(np.max(abs(X)))
    if not np.isfinite(X).all():raise ValueError("invalid source floats")
    if B>1024:
        return np.array(sorted(old.sweep_boxes(V0,V1,tuple(map(tuple,F)),S,budget)),np.int64).reshape(-1,2),{"fallback":-1}
    delta=2.0**-40*max(1.,B)
    gf=float(gap);hi=up(up(gf)+delta);lo=dn(dn(gf)-delta)
    q=X[:,F,:];lower=q.min(axis=(0,2));upper=q.max(axis=(0,2))
    parts=[];ambiguous=0;coarse=0
    exact_boxes=None
    # Stable x-sweep range via outward upper bound, then vectorized exact-
    # equivalent 3-axis classification only over the conservative x range.
    order=np.argsort(lower[:,0],kind="stable");sx=lower[order,0]
    end=np.searchsorted(sx,up(upper[order,0]+hi),side="right")
    ranks=np.arange(n);counts=np.maximum(0,end-ranks-1)
    for k in range(0,n,BLOCK):
        if time.monotonic()-budget.start>=old.WALL:raise TimeoutError("AABB wall limit")
        m=min(n,k+BLOCK);c=counts[k:m];N=int(c.sum())
        if not N:continue
        ia=np.repeat(order[k:m],c)
        start_j=np.repeat(ranks[k:m]+1,c)
        bas=np.repeat(np.cumsum(c)-c,c)
        ja=order[np.arange(N)-bas+start_j];coarse+=N
        dg=np.maximum(lower[ia]-upper[ja],lower[ja]-upper[ia]).max(axis=1)
        mask=dg<=hi
        ii,jj=ia[mask],ja[mask];flag=dg[mask]>lo
        if flag.any():
            if exact_boxes is None:
                exact_boxes=tuple(tuple((min(a,c),max(b,d)) for a,b,c,d in x) for x in old.bounds(V0,V1,tuple(map(tuple,F))))
            keep=np.ones(len(ii),bool);g=old.GAP*S
            for l in np.flatnonzero(flag):
                a,b=exact_boxes[ii[l]],exact_boxes[jj[l]]
                keep[l]=all(max(a[t][0]-b[t][1],b[t][0]-a[t][1])<=g for t in range(3))
                ambiguous+=1
            ii,jj=ii[keep],jj[keep]
        parts.append(np.column_stack([np.minimum(ii,jj),np.maximum(ii,jj)]))
    pairs=np.concatenate(parts,axis=0).astype(np.int64,copy=False) if parts else np.zeros((0,2),np.int64)
    pairs=pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
    return pairs,dict(fallback=ambiguous,coarse_x_pairs=coarse)
def safe_fixed_axis(A,B,n,gap):
    # A,B shape [2, pairs, 3 vertices, 3 coords]. n is literal rounded vector,
    # interpreted exactly (any axis acceptable). Use outward dot against
    # exact input coordinates, not an approximate unverified projection.
    da=dp(I(A),n[None,:,None,:]);db=dp(I(B),n[None,:,None,:])
    g0=dn(db[0].min(axis=2)-da[1].max(axis=2))
    g1=dn(da[0].min(axis=2)-db[1].max(axis=2))
    gl=np.maximum(g0.min(axis=0),g1.min(axis=0))
    n2=up(up(up(n[:,0]*n[:,0])+up(n[:,1]*n[:,1]))+up(n[:,2]*n[:,2]))
    g=up(float(gap));rhs=up(up(g*g)*n2)
    return (gl>0)&(dn(gl*gl)>rhs)&np.isfinite(gl)&np.isfinite(rhs)
def nonadj_filter(X,F,P,gap,goodrank):
    ok=np.zeros(len(P),bool)
    if not len(P):return ok,0
    A=X[:,F[P[:,0]],:];B=X[:,F[P[:,1]],:]
    a,b=A[0],B[0];ea=a[:,[1,2,0]]-a;eb=b[:,[1,2,0]]-b
    na=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);nb=np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0])
    cand=[np.broadcast_to(np.array(n,float),(len(P),3)) for n in ((1,0,0),(0,1,0),(0,0,1))]
    cand.extend((na,nb));cand.extend(ea[:,i] for i in range(3));cand.extend(eb[:,i] for i in range(3))
    cand.extend(np.cross(na,ea[:,i]) for i in range(3));cand.extend(np.cross(nb,eb[:,i]) for i in range(3))
    cand.extend(np.cross(ea[:,i],eb[:,j]) for i in range(3) for j in range(3))
    pending=np.flatnonzero(goodrank[P[:,0]]&goodrank[P[:,1]]);attempts=0
    for n in cand:
        if not len(pending):break
        attempts+=len(pending)
        passed=safe_fixed_axis(A[:,pending],B[:,pending],n[pending],gap)
        ok[pending[passed]]=True;pending=pending[~passed]
    return ok,attempts
def edge_filter(F,P,C,goodrank):
    ok=np.zeros(len(P),bool)
    if not len(P):return ok
    f,g=F[P[:,0]],F[P[:,1]]
    valid=np.zeros(len(P),bool)
    for i in range(3):
        for j in range(3):
            valid|=(f[:,i]==g[:,(j+1)%3])&(f[:,(i+1)%3]==g[:,j])
    valid&=goodrank[P[:,0]]&goodrank[P[:,1]]
    # Sufficient stronger filter: all 9 pair control dot lower bounds >0.
    # This proves positive weighted quartic Bernstein coefficients.
    for i in range(3):
        for j in range(3):
            a=sl(C,(P[:,0],i));b=sl(C,(P[:,1],j))
            d=dot(a,b)[0];valid&=(d>0)&np.isfinite(d)
    return valid
def vertex_filter(X,F,P,goodrank):
    ok=np.zeros(len(P),bool)
    if not len(P):return ok,0
    f,g=F[P[:,0]],F[P[:,1]]
    common=f[:,:,None]==g[:,None,:]
    aidx=common.any(axis=2);bidx=common.any(axis=1)
    assert np.all(aidx.sum(1)==1) and np.all(bidx.sum(1)==1)
    a=f[~aidx].reshape(-1,2);b=g[~bidx].reshape(-1,2);c=f[aidx]
    # Actual signed ray differences with outward subtraction, candidate
    # normals can be approximate literals, but their dot signs are exact bounds.
    xa=X[:,a,:];xb=X[:,b,:];xc=X[:,c,None,:]
    ra=sb(I(xa),I(xc));rb=sb(I(xc),I(xb))
    R=tuple(np.concatenate([ra[k],rb[k]],axis=2) for k in (0,1))
    r=(xa-xc);rr=(xc-xb);mid=np.concatenate([r,rr],axis=2).sum(axis=0)
    p=np.flatnonzero(goodrank[P[:,0]]&goodrank[P[:,1]]);attempts=0
    cand=[mid.sum(axis=1)]
    cand.extend(mid[:,i] for i in range(4))
    for i,j in itertools.combinations(range(4),2):
        a,b=mid[:,i],mid[:,j];d=b-a;dd=(d*d).sum(axis=1);t=np.maximum(0,np.minimum(dd,-(a*d).sum(axis=1)))
        cand.append(a*dd[:,None]+d*t[:,None])
    for i,j,k in itertools.combinations(range(4),3):
        a,b,c=mid[:,i],mid[:,j],mid[:,k];n=np.cross(b-a,c-a);cand.append(n*(a*n).sum(axis=1)[:,None])
    for n in cand:
        if not len(p):break
        attempts+=len(p)
        d=dp(sl(R,(slice(None),p)),n[p][None,:,None,:])[0]
        flag=np.all((d>0)&np.isfinite(d),axis=(0,2))
        ok[p[flag]]=True;p=p[~flag]
    return ok,attempts
def filters(X,F,P,gap):
    st=time.monotonic();C=nc(X,F);rg=rank(C);t0=time.monotonic()
    a,b=F[P[:,0]],F[P[:,1]]
    shares=(a[:,:,None]==b[:,None,:]).sum(axis=(1,2))
    c0=np.flatnonzero(shares==0);c1=np.flatnonzero(shares==1);c2=np.flatnonzero(shares==2)
    ok=np.zeros(len(P),bool)
    r0,n0=nonadj_filter(X,F,P[c0],gap,rg);ok[c0]=r0;t1=time.monotonic()
    r1,n1=vertex_filter(X,F,P[c1],rg);ok[c1]=r1;t2=time.monotonic()
    r2=edge_filter(F,P[c2],C,rg);ok[c2]=r2;t3=time.monotonic()
    return rg,ok,dict(rank_filter_wall_s=t0-st,nonadj_filter_wall_s=t1-t0,vertex_filter_wall_s=t2-t1,edge_filter_wall_s=t3-t2,nonadj_attempts=n0,vertex_attempts=n1,nonadj_filtered=int(r0.sum()),vertex_filtered=int(r1.sum()),edge_filtered=int(r2.sum()),nonadj_pairs=len(c0),shared_vertex_pairs=len(c1),shared_edge_pairs=len(c2))
def arithmetic_controls():
    # Normal binary64 basic ops, exact result contained incl cancellation.
    assert np.finfo(np.float64).nmant==52 and np.finfo(np.float64).iexp==11
    assert 0<np.nextafter(0.,1.)<np.finfo(np.float64).tiny
    assert 0.<np.float64(np.finfo(np.float64).tiny)*.5<np.finfo(np.float64).tiny
    for a,b in ((1.,.1),(.1,-.3),(2.**-500,2.**-500),(float(np.nextafter(1.,2.)),-1.),(18.,-.1)):
        p,q=Q.from_float(a),Q.from_float(b)
        for (lo,hi),v in ((ad(I(a),I(b)),p+q),(sb(I(a),I(b)),p-q),(ml(I(a),I(b)),p*q)):
            assert Q.from_float(float(lo))<=v<=Q.from_float(float(hi))
def synthetic_controls():
    # Accelerate each exact old nonadjacent/adjacent fixture where sufficient
    # filter certifies; otherwise run exactly unchanged original classifier.
    stat={"clear":0,"fallback":0}
    def fast_pair(V0,V1,f,g,S,budget):
        X=np.array([V0,V1],np.float64)
        assert np.abs(X).max()<2**53 and np.array_equal(X.astype(object),np.array([V0,V1],dtype=object))
        F=np.array((f,g),np.int64);P=np.array([[0,1]],np.int64)
        _,ok,_=filters(X,F,P,old.GAP*S)
        if ok[0]:stat["clear"]+=1;budget.tick();return "CLEAR",None
        stat["fallback"]+=1;return old.pair(V0,V1,f,g,S,budget)
    def fast_nonadj(A0,A1,B0,B1,S,budget,depth=0):
        assert depth==0
        return fast_pair(A0+B0,A1+B1,(0,1,2),(3,4,5),S,budget)
    def fast_sweep(V0,V1,F,S,budget):
        p,_=aabb(np.array([V0,V1],np.float64),np.array(F,np.int64),old.GAP*S,V0,V1,S,budget)
        return (tuple(map(int,r)) for r in p)
    g=old.controls.__globals__.copy();g.update(pair=fast_pair,nonadj=fast_nonadj,sweep_boxes=fast_sweep)
    c=types.FunctionType(old.controls.__code__,g)
    budget=old.Budget();res=c(budget)
    ref=json.loads((ROOT/"actual-c80-chord-preflight.json").read_text())["synthetic"];assert res==ref
    return res,stat,budget.stats()
def one(k):
    budget=old.Budget();start=time.monotonic();cpu=time.process_time()
    p=ROOT/"actual-c80/C80-actual.npz";assert sha(p)==SHA
    with np.load(p,allow_pickle=False) as z:
        assert np.array_equal(z["ticks"][k:k+2],[k,k+1]);X=z["positions"][k:k+2].copy();F=z["faces"].copy()
    assert X.shape==(2,1891,3) and F.shape==(3600,3) and X.dtype==np.float64 and np.isfinite(X).all() and abs(X).max()<=32
    V0,V1,S=old.to_int(X)
    FF=tuple(tuple(map(int,r)) for r in F);assert all(len(set(f))==3 for f in FF) and len(set(tuple(sorted(f)) for f in FF))==len(FF)
    prep=time.monotonic()-start
    t=time.monotonic();P,broad=aabb(X,F,GAP,V0,V1,S,budget);tb=time.monotonic()-t
    t=time.monotonic();rg,ok,m=filters(X,F,P,GAP);tn=time.monotonic()-t
    clear_rank=int(rg.sum())
    # Exact fallback for uncertain rank. Original condition remains unchanged.
    for i in np.flatnonzero(~rg):
        if not old.nvalid(old.tr(V0,FF[i]),old.tr(V1,FF[i])):raise ValueError("rank HOLD")
    # Each filtered pair logically consumes the same one exact call budget.
    budget.calls+=int(ok.sum());assert budget.calls<=old.MAX_CALLS
    t=time.monotonic();fall=0;complete=True;witness=None
    for i in np.flatnonzero(~ok):
        a,b=map(int,P[i]);st,w=old.pair(V0,V1,FF[a],FF[b],S,budget);fall+=1
        if st!="CLEAR":complete=False;witness=dict(pair=[a,b],classification=st,witness=w);break
        ok[i]=True
    tf=time.monotonic()-t
    assert complete and bool(ok.all()),witness
    # Include prep, every accelerator filter, fallback, summary hash and all
    # verdict checks in fast time; exact candidate oracle is timed separately.
    phash=pair_hash(P);vhash=hashlib.sha256(np.column_stack((P,ok.astype(np.int64))).astype("<i8").tobytes()).hexdigest()
    prior=json.loads((ROOT/("actual-c80-chord-preflight.json" if k==0 else "actual-c80-chord-critical.json")).read_text())
    assert prior["status"].startswith("PASS") and prior["actual"]["ticks"]==[k,k+1]
    assert prior["actual"]["checked_candidates"]==len(P) and prior["actual"]["nonadjacent"]==m["nonadj_pairs"] and prior["actual"]["shared_edge"]==m["shared_edge_pairs"] and prior["actual"]["shared_vertex"]==m["shared_vertex_pairs"]
    fast_wall=time.monotonic()-start;fast_cpu=time.process_time()-cpu
    # Exact independent sweep comparison: sorted complete identity, not count.
    ot=time.monotonic();oc=time.process_time()
    QP=np.asarray(sorted(old.sweep_boxes(V0,V1,FF,S,budget)),np.int64).reshape(-1,2)
    assert np.array_equal(P,QP)
    oracle_s=time.monotonic()-ot;oracle_cpu=time.process_time()-oc
    # Old reference full result gave ALL pair clear, same exact candidate set.
    # Thus equal per-pair verdict, not merely matching totals.
    return dict(ticks=[k,k+1],source_sha256=SHA,candidate_count=len(P),candidate_sha256=phash,all_clear_verdict_sha256=vhash,
        exact_candidate_identity_equal=True,per_pair_verdict_equal_prior_all_clear=True,rank_filtered=clear_rank,rank_exact_fallback=len(F)-clear_rank,
        pair_exact_fallback=fall,pair_filtered=len(P)-fall,**broad,**m,prep_s=prep,broad_wall_s=tb,narrow_wall_s=tn,exact_fallback_wall_s=tf,fast_wall_s=fast_wall,fast_cpu_s=fast_cpu,
        exact_candidate_oracle_wall_s=oracle_s,exact_candidate_oracle_cpu_s=oracle_cpu,including_candidate_oracle_wall_s=time.monotonic()-start,
        prior_exact_wall_s=prior["wall_s"],speedup=prior["wall_s"]/fast_wall,speed_gate=fast_wall*5<=prior["wall_s"],actual_call_count=budget.calls,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def run():
    start=time.monotonic();cpu=time.process_time();out=ROOT/"actual-c80-chord-accelerated.json";assert not out.exists()
    report=dict(status="HOLD",synthetic=[],arms=[],failure=None,interpretation="same conditional nonadjacent 94mm represented chord + thin adjacent only, unknown thickness/local shell/solver history unchanged")
    try:
        arithmetic_controls()
        st=time.monotonic();controls,fs,bs=synthetic_controls();report.update(synthetic=controls,synthetic_filter_counts=fs,synthetic_budget=bs,synthetic_wall_s=time.monotonic()-st)
        print("CONTROL_EQUIVALENCE",len(controls),fs,flush=True)
        for k in (0,10):
            t=time.monotonic();r=one(k);report["arms"].append(r);print("ARM",json.dumps(r),flush=True)
            if time.monotonic()-t>=30.0:raise TimeoutError("arm elapsed cap")
        if all(r["speed_gate"] for r in report["arms"]):report["status"]="PASS exact equivalent and 5x target"
        else:report["failure"]="predeclared 5x wall target unmet; no further tuning"
    except (ValueError,AssertionError,TimeoutError,FloatingPointError) as e:report["failure"]=repr(e)
    report.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");print("RESULT",json.dumps({k:v for k,v in report.items() if k not in ("synthetic","arms")}),flush=True)
if __name__=="__main__":run()
