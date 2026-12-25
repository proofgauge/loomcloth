"""SC9 equivalent exact arithmetic comparator; old solver/trace untouched."""
import hashlib,json,time,inspect
from pathlib import Path
import numpy as np
import probe_sc8_cache as B
import dyadic_edges as D
C=B.C;U=C.U
SC8_SHA="0a326fa81e28fd60af9703c40dc673e028f5d7519cb6fe121d7281e10582607d"
SC8_DATA_SHA="bfab012e7c0a35d3db4dd742848af85d4a9eda3502fafe39e5e59ec9a6baabe0"
SC8_EVID_SHA="f69596825b173fcee9768af76149e5e1735ec569e6df652f75cb1d4601e9d0b2"
def check(x,msg):
 if not x:raise ValueError(msg)
def source():
 check(C.sha(B.__file__)==SC8_SHA and C.sha(U.__file__)==C.REFUNIT["probe_sc5c_units.py"],"fixed actual solver and scope")
 # The function bodies are literally the original source except the exact
 # proof-list expression. No float audit/energy/solver logic changed.
 material=inspect.getsource(U.material_actual)
 edge=inspect.getsource(C.exact_edge_chord)
 old='proofs=[exact_squared_edge(p,q,e,ell) for e,ell in zip(E,L)]'
 old2='proofs=[U.exact_squared_edge(p,q,e,l) for e,l in zip(E,L)]'
 check(material.count(old)==1 and edge.count(old2)==1,"single proof-list replacement")
 un=U.__dict__.copy();cn=C.__dict__.copy()
 un["_exact_edges_dispatch"]=D.dispatch;cn["_exact_edges_dispatch"]=D.dispatch
 exec(compile(material.replace(old,'proofs=_exact_edges_dispatch(p,q,E,L)'),"<SC9 exact material>",'exec'),un)
 exec(compile(edge.replace(old2,'proofs=_exact_edges_dispatch(p,q,E,L)'),"<SC9 exact chord>",'exec'),cn)
 return un["material_actual"],cn["exact_edge_chord"]
def fixed(root):
 p=root/"sc8-exact-cache/actual-sc8"
 check(C.sha(p/"actual.npz")==SC8_DATA_SHA and C.sha(p/"evidence.json")==SC8_EVID_SHA,"fixed SC8 actual")
 return p,C.load(p/"actual.npz"),json.loads((p/"evidence.json").read_text())
def pretest(root):
 p,z,d=fixed(root);material,edge=source();R,E=z["rest"],z["edges"];L=C.norm(R[E[:,1]]-R[E[:,0]])
 snapshots=[]
 for r in d["records"]:
  for e in r.get("events",[]):
   if "joint" not in e:continue
   p0=np.asarray(e["positions_at_event"],float)
   trace=p/e["joint"]["trace_file"];rows=trace.read_text().splitlines()
   for i in sorted({0,len(rows)//2,len(rows)-1}):
    x=json.loads(rows[i]);q=np.asarray(x["material_actual"]["endpoints"],float)
    w=np.asarray(x["velocity"],float);dd=dict(p=p0,E=E,L=L,tau=e["joint"]["horizon_s"])
    oldm=U.material_actual(dd,w);newm=material(dd,w)
    check(json.dumps(oldm,allow_nan=False)==json.dumps(newm,allow_nan=False) and oldm==x["material_actual"],"full material audit field/trace equality")
    snapshots.append((p0,q,x["material_actual"]["exact_edges"]))
 # Frozen represented exact chords (source already accepted or held as recorded).
 for a,b in zip(z["segment_start"],z["segment_end"],strict=True):
  snapshots.append((a,b,None))
 t=time.process_time();old=[C.exact_edge_chord(a,b,E,L) for a,b,_ in snapshots];base=time.process_time()-t
 t=time.process_time();new=[edge(a,b,E,L) for a,b,_ in snapshots];fast=time.process_time()-t
 for x,y,(_,_,e) in zip(old,new,snapshots,strict=True):
  check(json.dumps(x,allow_nan=False)==json.dumps(y,allow_nan=False),"all exact dictionary/string parity")
  if e is not None:check(y["edges"]==e,"stored raw exact rational rows parity")
 # Force genuinely failing bounds, and fallback nonstandard dtype.
 p0=np.asarray([[0.,0.,0.],[1.,0.,0.]]);q=p0.copy();q[1,0]=.8
 e=np.asarray([[0,1]],dtype=np.int64);l=np.asarray([1.])
 check(C.exact_edge_chord(p0,q,e,l)==edge(p0,q,e,l) and not edge(p0,q,e,l)["passed"],"negative genuine deformation")
 check(C.exact_edge_chord(p0.astype(np.float32),q.astype(np.float32),e,l)==edge(p0.astype(np.float32),q.astype(np.float32),e,l),"legacy fallback")
 return dict(passed=True,snapshots=len(snapshots),edge_count=len(snapshots)*len(E),old_exact_cpu_s=base,new_exact_cpu_s=fast,ratio=base/fast)
def run(root,out,pretest_path):
 p,z,prior=fixed(root);pre=json.loads(pretest_path.read_text());check(pre["passed"] is True and pre["snapshots"]>=29,"fixed pretest pass")
 m,e=source();oldm=U.material_actual;olde=C.exact_edge_chord
 U.material_actual=m;C.exact_edge_chord=e
 try:B.run(root,out,root/"sc8-exact-cache/pretest.json")
 finally:U.material_actual=oldm;C.exact_edge_chord=olde
 d=json.loads((out/"evidence.json").read_text());w=C.load(out/"actual.npz")
 def match(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
 n=len(z["positions"]);ns=len(z["segment_start"])
 prefix_ok=len(w["positions"])>=n and len(w["segment_start"])>=ns
 if prefix_ok:
  prefix_ok=all(match(w[k][:n],z[k]) for k in ("positions","velocities","ticks")) and all(match(w[k][:ns],z[k]) for k in ("segment_start","segment_end","segment_velocity","segment_outer_tick","segment_fractions"))
 trace={f.name: (out/f.name).exists() and C.sha(out/f.name)==C.sha(f) for f in p.glob("*.jsonl")}
 prefix_ok=bool(prefix_ok and all(trace.values()))
 r=dict(source_sha256=C.sha(__file__),dyadic_source_sha256=C.sha(D.__file__),sc8_known_prefix_exact=prefix_ok,trace_bytes=trace,
        original_SC8_HOLD=True,whole_comparison_pass=bool(d["comparison_pass"] and prefix_ok),
        physical_completed_outer=sum(x["passed"] for x in d["records"]),stop_reason=d["stop_reason"],wall_s=d["wall_s"],cpu_s=d["cpu_s"],no_production_adoption=True)
 (out/"dyadic-report.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
 print("DYADIC_REPORT",json.dumps(r,allow_nan=False))
