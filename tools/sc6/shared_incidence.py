"""Read-only exact shared-simplex thin-incidence adapter for the SC coupon.
Only C80 shared_edge/shared_vertex certificates and integer helpers are reused.
No C80 94-mm distance test, no solver, no render, no accepted-state edit.
"""
from pathlib import Path
from itertools import combinations
from collections import defaultdict, Counter
import argparse, hashlib, importlib.util, json, time, resource
import numpy as np

ROOT=Path("loomcloth-tear-curtain-local/corrected")
OLD=ROOT/"c80-fullness/probe_c80_chord_readonly.py"
OLD_SHA="6dbe7cfddeeaef75c61fed0b226019381193b44cdcb9f55ffdbdce91bba692f4"
RAW=ROOT/"sc5c-material-contact-actual/actual-sc5c"
NPZ_SHA="d6c04bdb23e3caede940d01edd8672cb5b2d67a05c389a9fd918538b8da0696a"
EVIDENCE_SHA="7956ffd3413a4d99b86a0a0377ca7a7dcc08a8a5118fa0afaea8a4240a67cef6"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(q,msg):
    if not q:raise ValueError(msg)
def old_module():
    require(sha(OLD)==OLD_SHA,"old source SHA")
    sp=importlib.util.spec_from_file_location("c80_shared_only",OLD)
    m=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m
def strict_positions(P,Q):
    require(type(P) is np.ndarray and type(Q) is np.ndarray,"plain arrays required")
    require(P.dtype==Q.dtype==np.dtype("float64"),"finite float64 representation only")
    require(P.ndim==2 and P.shape[1:]==(3,) and P.shape==Q.shape and 3<=len(P)<=128,"bounded shape")
    require(np.isfinite(P).all() and np.isfinite(Q).all() and max(np.abs(P).max(),np.abs(Q).max())<=32.,"bounded finite coordinates")
def connected(nodes,links):
    seen={next(iter(nodes))};front=list(seen)
    while front:
        k=front.pop()
        for j in links[k]:
            if j not in seen:seen.add(j);front.append(j)
    return seen==set(nodes)
def topology(F,n):
    require(type(F) is np.ndarray and F.dtype==np.dtype("int64") and F.ndim==2 and F.shape[1:]==(3,) and 1<=len(F)<=256,"bounded signed-int64 triangle array")
    FF=tuple(tuple(map(int,f)) for f in F)
    require(all(len(set(f))==3 and min(f)>=0 and max(f)<n for f in FF),"valid distinct triangle vertex IDs")
    require(len(set(tuple(sorted(f)) for f in FF))==len(FF),"duplicate unoriented triangle")
    require(set(i for f in FF for i in f)==set(range(n)),"unreferenced vertex")
    edges=defaultdict(list);adj=defaultdict(set);links=defaultdict(lambda:defaultdict(set))
    for k,f in enumerate(FF):
        for i,j in zip(f,(f[1],f[2],f[0])):
            edges[tuple(sorted((i,j)))].append((k,i,j))
        for i,j,l in ((f[0],f[1],f[2]),(f[1],f[2],f[0]),(f[2],f[0],f[1])):
            links[i][j].add(l);links[i][l].add(j)
    for v in edges.values():
        require(len(v)<=2,"non-manifold edge")
        if len(v)==2:
            (a,i,j),(b,k,l)=v
            require((i,j)==(l,k),"inconsistent shared-edge winding")
            adj[a].add(b);adj[b].add(a)
    require(connected(range(len(FF)),adj),"not a single edge-connected sheet")
    for i,graph in links.items():
        require(connected(graph.keys(),graph),"non-manifold vertex fan")
        deg=[len(v) for v in graph.values()]
        require(all(x in (1,2) for x in deg) and deg.count(1) in (0,2),"non-manifold vertex link")
    pairs=[];counts=Counter()
    for i,j in combinations(range(len(FF)),2):
        share=len(set(FF[i])&set(FF[j]));counts[share]+=1
        if share:require(share in (1,2),"duplicate triangle");pairs.append((i,j,share))
    return FF,pairs,dict(vertices=n,faces=len(FF),edges=len(edges),boundary_edges=sum(len(v)==1 for v in edges.values()),euler=n-len(edges)+len(FF),
                          nonincident=counts[0],shared_vertex=counts[1],shared_edge=counts[2],duplicate=counts[3])
def shared_call(m,V0,V1,S,f,g,share,budget):
    args=(m.tr(V0,f),m.tr(V1,f),m.tr(V0,g),m.tr(V1,g),f,g,S,budget)
    # Deliberately no generic pair dispatcher, no nonadj(), no GAP.
    if share==2:return m.shared_edge(*args)
    if share==1:return m.shared_vertex(*args)
    raise ValueError("not shared-simplex pair")
def pair_control(m,name,P,Q,f,g,expect):
    P=np.asarray(P,dtype=np.float64);Q=np.asarray(Q,dtype=np.float64)
    strict_positions(P,Q)
    V0,V1,S=m.to_int(np.stack([P,Q]))
    n=len(set(f)&set(g));budget=m.Budget()
    st,w=shared_call(m,V0,V1,S,f,g,n,budget)
    require((st=="CLEAR") if expect else (st!="CLEAR"),"control disagreed: "+name)
    return dict(name=name,classification=st,expected_clear=expect,witness=w,budget=budget.stats())
def controls(m):
    out=[]
    a=[[0,0,0],[1,0,0],[0,1,0],[0,-1,0]]
    out.append(pair_control(m,"shared_edge_planar_opposite",a,a,(0,1,2),(1,0,3),True))
    b=[[0,0,0],[1,0,0],[0,1,0],[0,.5,.5]]
    c=[[0,0,0],[1,0,0],[0,1,0],[0,.5,-.5]]
    out.append(pair_control(m,"shared_edge_midchord_overlap",b,c,(0,1,2),(1,0,3),False))
    # The opposite open cones share only the mesh vertex throughout.
    d=[[0,0,0],[1,0,0],[1,1,0],[-1,0,0],[-1,-1,0]]
    out.append(pair_control(m,"shared_vertex_opposite_cones",d,d,(0,1,2),(0,3,4),True))
    # At t=.5 second triangle lies inside first: deliberately invalid.
    e=[[0,0,0],[1,0,0],[1,1,0],[.5,.1,.4],[.5,.4,.4]]
    f=[[0,0,0],[1,0,0],[1,1,0],[.5,.1,-.4],[.5,.4,-.4]]
    out.append(pair_control(m,"shared_vertex_midchord_overlap",e,f,(0,1,2),(0,3,4),False))
    # Connected disk topology valid; wrong winding and no manifold fan fail.
    ff=np.asarray([[0,1,2],[1,0,3]],np.int64);topology(ff,4)
    for name,bad,n in (("wrong_winding",np.array([[0,1,2],[0,1,3]],np.int64),4),
                       ("duplicate_unoriented",np.array([[0,1,2],[2,1,0]],np.int64),3),
                       ("bowtie_vertex_fan",np.array([[0,1,2],[0,3,4]],np.int64),5),
                       ("negative_ID",np.array([[0,1,-1]],np.int64),3)):
        try:topology(bad,n)
        except ValueError as exc:out.append(dict(name=name,classification="REJECT",reason=str(exc),expected_clear=False))
        else:raise ValueError("invalid topology accepted:"+name)
    for name,x in (("float32_input",np.array(a,np.float32)),("nan_input",np.full((4,3),np.nan))):
        try:strict_positions(x,x)
        except ValueError as exc:out.append(dict(name=name,classification="REJECT",reason=str(exc),expected_clear=False))
        else:raise ValueError("invalid positions accepted:"+name)
    return out
def audit(m,name,P,Q,F,deadline):
    strict_positions(P,Q);FF,pairs,t=topology(F,len(P))
    V0,V1,S=m.to_int(np.stack([P,Q]))
    budget=m.Budget();statuses=Counter();witnesses=[];begin=time.monotonic()
    for i,j,share in pairs:
        if time.monotonic()>deadline:raise TimeoutError("adapter global wall cap")
        st,w=shared_call(m,V0,V1,S,FF[i],FF[j],share,budget);statuses[st]+=1
        if st!="CLEAR":witnesses.append(dict(pair=[i,j],incidence=share,classification=st,witness=w))
    return dict(name=name,passed=statuses["CLEAR"]==len(pairs),topology=t,checked=len(pairs),status_counts=dict(statuses),
                failures=witnesses,budget=budget.stats(),wall_s=time.monotonic()-begin)
def run(output=None):
    begin=time.monotonic();cpu=time.process_time();deadline=begin+30.
    m=old_module()
    require(sha(RAW/"actual.npz")==NPZ_SHA and sha(RAW/"evidence.json")==EVIDENCE_SHA,"SC5C fixed input")
    j=json.loads((RAW/"evidence.json").read_text())
    require(j["numeric_pass"] is False and j["accepted_prefix_segments"]==5,"preserve SC5C old HOLD")
    with np.load(RAW/"actual.npz",allow_pickle=False) as z:
        F=z["faces"].copy();P=z["positions"].copy();ss=z["segment_start"].copy();ee=z["segment_end"].copy()
        tx=z["segment_outer_tick"].tolist();tt=z["segment_fractions"].tolist()
    require(P.shape==(4,39,3) and ss.shape==ee.shape==(5,39,3) and F.shape==(48,3),"fixed fixture")
    r=j["records"][-1];qe=np.asarray(r["events"][-1]["positions_at_event"],dtype=np.float64)
    qstar=np.asarray(r["last_rejected_segment_candidate"],dtype=np.float64)
    require(np.array_equal(ee[-1].view(np.uint64),qe.view(np.uint64)),"rejected path start identity")
    report=dict(source_c80_sha256=OLD_SHA,input_npz_sha256=NPZ_SHA,input_evidence_sha256=EVIDENCE_SHA,
                old_SC5C_numeric_pass=False,controls=controls(m),results=[],scope="Thin shared-simplex incidence only on saved represented linear chords. No C80 clearance, no physical thick local shell, no solver or dynamic acceptance.")
    for k,(x,y) in enumerate(zip(ss,ee,strict=True)):
        report["results"].append(audit(m,f"accepted_subchord_{k}_t{tx[k]}_{tt[k]}",x,y,F,deadline))
    report["results"].append(audit(m,"accepted_outer_t12",P[-2],P[-1],F,deadline))
    report["results"].append(audit(m,"rejected_final_remainder",qe,qstar,F,deadline))
    report["results"].append(audit(m,"rejected_outer_t13",P[-1],qstar,F,deadline))
    report.update(passed=all(x["passed"] for x in report["results"]),wall_s=time.monotonic()-begin,cpu_s=time.process_time()-cpu,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result=json.dumps(report,indent=2,allow_nan=False)
    if output is not None:
        with Path(output).open("x") as f:f.write(result+"\n")
    print(result)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path);run(parser.parse_args().output)
