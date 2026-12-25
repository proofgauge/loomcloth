"""Isolated exact diagnostic reuse comparator. SC7 solver source untouched.
Run-local bounded cache on complete ordered binary64 bytes; no approximation,
no changed guard, no extra physical events, no changed solver or trace data.
"""
import copy,hashlib,json,time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import probe_sc7 as C
SHA_SC7="2c03a84e19d7245748a977159ec9836dd643ce63874678487410fcb8f34d3747"
SHA_DATA="c1968d9c1ebf9c4ad80ce222457e18a9176e2de9a63944b385d401b2616f213c"
SHA_EVID="93e8a81851cce2ae8fc143f18c8928842281e7d9d04c688dc7cf4b0c83b6b77e"
def check(b,msg):
 if not b:raise ValueError(msg)
def key(a):return a.dtype.str,a.shape,a.tobytes(order="C")
def exact(a,b):return set(a)==set(b) and all(a[k]==b[k] and (a[k]["distance_m"] is None or float(a[k]["distance_m"]).hex()==float(b[k]["distance_m"]).hex()) for k in a)
def nontime(d):return {k:v for k,v in d.items() if not k.endswith("_s")}
class Memo:
 def __init__(self,maxsize,copyfn=copy.deepcopy):
  self.copyfn=copyfn;self.maxsize=maxsize;self.cache=OrderedDict();self.hit=self.miss=self.evict=0
 def get(self,k,fn):
  if k in self.cache:
   self.hit+=1;self.cache.move_to_end(k);return self.copyfn(self.cache[k]),True
  self.miss+=1;v=fn();self.cache[k]=self.copyfn(v)
  if len(self.cache)>self.maxsize:self.cache.popitem(last=False);self.evict+=1
  return v,False
 def stats(self):return dict(hit=self.hit,miss=self.miss,eviction=self.evict,live=len(self.cache),maxsize=self.maxsize)
class Scope:
 def __enter__(self):
  S=C.S;self.fallback=S.finite.F.classify;self.static=S.finite_check
  for mod,name in ((S.finite,"diagnose_finite_triangle_fast"),(S.finite.F,"diagnose_finite_triangle_contact")):
   check(C.sha(mod.__file__)==C.RUNTIME_SHA[name],"fixed diagnostic source")
  check(C.sha(C.sys.modules["tear_quality_contract"].__file__)==C.RUNTIME_SHA["tear_quality_contract"],"fixed static wrapper")
  self.tag=(C.RUNTIME_SHA["diagnose_finite_triangle_fast"],C.RUNTIME_SHA["diagnose_finite_triangle_contact"],C.RUNTIME_SHA["tear_quality_contract"],float(S.finite.F.GEOM_EPS).hex(),float(S.finite.F.DISTANCE_BAND).hex(),tuple(S.finite.F.EDGES),np.__version__)
  self.pair=Memo(4096,dict);self.endpoint=Memo(32);self.endpoint_reuse=[]
  def scalar(a,b,clearance,shared=0):
   # All valid FAST calls are plain f64 finite ordered triangles.
   if type(a) is not np.ndarray or type(b) is not np.ndarray or a.dtype!=np.float64 or b.dtype!=np.float64 or a.shape!=(3,3) or b.shape!=(3,3):
    return self.fallback(a,b,clearance,shared)
   k=(self.tag,key(a),key(b),float(clearance).hex(),int(shared))
   def fresh():
    row=self.fallback(a,b,clearance,shared)
    check(type(row) is dict and all(x is None or isinstance(x,(str,int,float,bool,np.generic)) for x in row.values()),"scalar-only pure diagnostic row")
    return row
   return self.pair.get(k,fresh)[0]
  def static(p,f):
   if type(p) is not np.ndarray or type(f) is not np.ndarray or p.dtype!=np.float64 or p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or f.dtype.kind not in "iu" or f.ndim!=2 or f.shape[1]!=3:
    return self.static(p,f)
   k=(self.tag,key(p),key(f),0.0.hex(),True,())
   t=time.perf_counter();v,hit=self.endpoint.get(k,lambda:self.static(p,f))
   if hit:
    self.endpoint_reuse.append(dict(source_broadphase_s=v["broadphase_s"],source_narrowphase_s=v["narrowphase_s"],lookup_s=time.perf_counter()-t))
    # Keep all physical and classification fields. Timing is not reused as measured work.
    v["broadphase_s"]=0.;v["narrowphase_s"]=time.perf_counter()-t
   return v
  S.finite.F.classify=scalar;S.finite_check=static
  return self
 def __exit__(self,*a):C.S.finite.F.classify=self.fallback;C.S.finite_check=self.static
 def stats(self):return dict(pair=self.pair.stats(),endpoint=self.endpoint.stats(),endpoint_reuse=self.endpoint_reuse)
def fixed(root):
 s=root/"sc7-certificate-first";check(C.sha(s/"probe_sc7.py")==SHA_SC7 and C.sha(C.__file__)==SHA_SC7,"fixed SC7")
 data=s/"actual-sc7/actual.npz";e=s/"actual-sc7/evidence.json"
 check(C.sha(data)==SHA_DATA and C.sha(e)==SHA_EVID,"fixed frozen data")
 return C.load(data),json.loads(e.read_text())
def pretest(root):
 z,_=fixed(root);F=z["faces"];P=[z["positions"][np.flatnonzero(z["ticks"]==k)[0]] for k in (12,13,14,15)]+[z["segment_end"][-1]]
 check(len({p.tobytes() for p in P})==5,"distinct saved poses")
 S=C.S;t=time.process_time();base=[S.finite.audit(p,F,p,F,0.,same_mesh=True) for p in P];basecpu=time.process_time()-t
 t=time.process_time()
 with Scope() as cache:
  for p,(oldrows,oldsum) in zip(P,base,strict=True):
   rows,s=S.finite.audit(p,F,p,F,0.,same_mesh=True)
   check(exact(oldrows,rows) and nontime(oldsum)==nontime(s),"full row or count drift")
  elapsed=time.process_time()-t
  pair_speed=cache.pair.stats()
  a=S.finite_check(P[-1],F);b=S.finite_check(P[-1].copy(),F.copy())
  check(nontime(a)==nontime(b) and cache.endpoint.stats()["hit"]==1,"endpoint exact equality")
  # Changed geometry must not hit the full endpoint cache; eviction must miss.
  p=P[-1].copy();p[0,0]=np.nextafter(p[0,0],np.inf)
  S.finite_check(p,F);check(cache.endpoint.stats()["miss"]==2,"single-bit geometry change must miss")
  m=Memo(1);m.get(b"a",lambda:1);m.get(b"b",lambda:2);v,hit=m.get(b"a",lambda:3)
  check(not hit and v==3 and m.evict==2,"bounded eviction miss")
  stats=cache.stats()
 return dict(passed=True,base_cpu_s=basecpu,cache_cpu_s=elapsed,ratio=basecpu/elapsed,distinct_endpoints=5,pair_stats_distinct=pair_speed,stats=stats)
def run(root,out,pretest_path):
 z,prior=fixed(root);pre=json.loads(pretest_path.read_text());check(pre["passed"] is True and pre["distinct_endpoints"]==5,"pretest pass")
 start=time.monotonic();cpu=time.process_time()
 with Scope() as cache:
  C.run(root/"sc1-selfcontact",out)
  stats=cache.stats()
 ev=json.loads((out/"evidence.json").read_text());w=C.load(out/"actual.npz")
 def match(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
 # Require all known previous accepted outer and subsegment data identical if reached.
 n=len(z["positions"]);ns=len(z["segment_start"])
 prefix_ok=len(w["positions"])>=n and len(w["segment_start"])>=ns
 if prefix_ok:
  prefix_ok=all(match(w[k][:n],z[k]) for k in ("positions","velocities","ticks")) and all(match(w[k][:ns],z[k]) for k in ("segment_start","segment_end","segment_velocity","segment_outer_tick","segment_fractions"))
 traces={}
 for p in (root/"sc7-certificate-first/actual-sc7").glob("*.jsonl"):
  q=out/p.name;traces[p.name]=q.exists() and C.sha(q)==C.sha(p)
 prefix_ok=bool(prefix_ok and all(traces.values()))
 result=dict(source_sha256=C.sha(__file__),original_SC7_numeric_pass=False,original_SC7_comparison_pass=False,
  identical_recorded_prefix_and_traces=prefix_ok,prior_trace_bytes_equal=traces,
  cache=stats,comparison_pass=bool(ev["comparison_pass"] and prefix_ok),
  actual_outer_count=sum(r["passed"] for r in ev["records"]),actual_source_elapsed_s=ev["wall_s"],
  wrapper_wall_s=time.monotonic()-start,wrapper_cpu_s=time.process_time()-cpu,stop_reason=ev["stop_reason"],
  no_production_adoption=True)
 (out/"cache-report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
 print("CACHE_REPORT",json.dumps(result,allow_nan=False),flush=True)
