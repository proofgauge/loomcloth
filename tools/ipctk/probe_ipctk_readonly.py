"""Pinned IPC Toolkit native CCD comparison only; never alters old exact guard."""
from pathlib import Path
import hashlib,time,json
import numpy as np
import ipctk
import probe_sc1 as S
D=S.GUARD_NUM/S.GUARD_DEN
ROOT=Path("loomcloth-tear-curtain-local/corrected")
SC8=ROOT/"sc8-exact-cache/actual-sc8"
OFF=ROOT/"sc1-selfcontact/actual-sc1"
EXPECTED={"SC8":("bfab012e7c0a35d3db4dd742848af85d4a9eda3502fafe39e5e59ec9a6baabe0","f69596825b173fcee9768af76149e5e1735ec569e6df652f75cb1d4601e9d0b2"),
 "OFF":"cb1c471c468684f4b9c02f7f9edc36cf2b043c590e3eac7fbe2a8fa2fd97e3bf"}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check(b,msg):
 if not b:raise ValueError(msg)
def native(a,b,kind):
 check(type(a) is np.ndarray and type(b) is np.ndarray and a.shape==b.shape==(4,3) and a.dtype==b.dtype==np.float64 and np.isfinite(a).all() and np.isfinite(b).all(),"valid finite 4-point query")
 f=ipctk.tight_inclusion.point_triangle_ccd if kind==0 else ipctk.tight_inclusion.edge_edge_ccd
 hit,toi,prec=f(*a,*b,min_distance=D,tmax=1.,tolerance=1e-6,max_iterations=100000,no_zero_toi=False)
 check(np.isfinite(prec) and prec>=0 and (not hit or (np.isfinite(toi) and 0<=toi<=1)),"native returned uncertain")
 return bool(hit),None if not np.isfinite(toi) else float(toi),float(prec)
def unit():
 P=np.asarray([[0.,0.,.004],[-.01,-.01,0.],[.01,-.01,0.],[0.,.01,0.]])
 a=P.copy();b=a.copy()
 out=[]
 for name,x,y,kind,expect in [
 ("VF_safe",a,b,0,False),
 ("VF_mid_cross",a,np.vstack(([0.,0.,-.004],a[1:])),0,True),
 ("VF_endpoint_guard_deficit",a,np.vstack(([0.,0.,.0019],a[1:])),0,True),
 ("VF_initial_guard_deficit",np.vstack(([0.,0.,.0019],a[1:])),a,0,True),
 ("EE_safe",np.array([[-.01,0.,.004],[.01,0.,.004],[0.,-.01,0.],[0.,.01,0.]]),np.array([[-.01,0.,.004],[.01,0.,.004],[0.,-.01,0.],[0.,.01,0.]]),1,False),
 ("EE_mid_cross",np.array([[-.01,0.,.004],[.01,0.,.004],[0.,-.01,0.],[0.,.01,0.]]),np.array([[-.01,0.,-.004],[.01,0.,-.004],[0.,-.01,0.],[0.,.01,0.]]),1,True),
 ("EE_endpoint_guard_deficit",np.array([[-.01,0.,.004],[.01,0.,.004],[0.,-.01,0.],[0.,.01,0.]]),np.array([[-.01,0.,.0019],[.01,0.,.0019],[0.,-.01,0.],[0.,.01,0.]]),1,True)
 ]:
  hit,toi,prec=native(x,y,kind)
  check(hit==expect,"unit native mismatch "+name)
  out.append(dict(name=name,hit=hit,toi=toi,precision=prec))
 return out
def run(out):
 check(ipctk.__version__=="1.6.2","fixed verified version")
 check(sha(SC8/"actual.npz")==EXPECTED["SC8"][0] and sha(SC8/"evidence.json")==EXPECTED["SC8"][1] and sha(OFF/"OFF-actual.npz")==EXPECTED["OFF"],"fixed input hashes")
 start=time.monotonic();u=unit()
 z=np.load(SC8/"actual.npz",allow_pickle=False);off=np.load(OFF/"OFF-actual.npz",allow_pickle=False)
 F,E=z["faces"],z["edges"];P,pi=S.feature_pairs(F,E,len(z["rest"]))
 cases=[("OFF_11_to_12_known_deficit",off["positions"][11],off["positions"][12],False)]
 for i in range(len(z["segment_start"])):cases.append(("accepted_subchord_"+str(i),z["segment_start"][i],z["segment_end"][i],True))
 for k in range(12,17):
  i=int(np.flatnonzero(z["ticks"]==k)[0]);cases.append(("accepted_outer_"+str(k),z["positions"][i-1],z["positions"][i],True))
 rows=[]
 for name,a,b,safe in cases:
  check(time.monotonic()-start<25,"comparison wall cap")
  cand,total,_=S.broad(a,b,F,E,pi)
  t=time.process_time();oracle=S.cert(a,b,F,E,P,pi);exact_cpu=time.process_time()-t
  check(oracle["certified"]==safe,"frozen hard guard oracle mismatch")
  t=time.process_time();hits=[]
  for kind,ids in enumerate(cand):
   for k in ids:
    v=P[kind][k];hit,toi,precision=native(a[v],b[v],kind)
    if hit:hits.append(dict(kind=kind,id=int(k),vertices=v.tolist(),toi=toi,precision=precision))
  native_cpu=time.process_time()-t
  witness=S.cert(a,b,F,E,P,pi,negative=True)["endpoint_thickness_witness"] if not safe else None
  # No false-clear when there is exact endpoint deficit witness; a native
  # conservative alert on old-proven clear is diagnostic, not acceptance.
  match_witness=any(h["kind"]==witness["kind"] and h["id"]==witness["feature_pair"] for h in hits) if witness else None
  rows.append(dict(name=name,old_exact_certified=safe,candidate_count=total,native_alert_count=len(hits),native_alerts=hits,
                    exact_endpoint_witness=witness,native_alert_on_witness=match_witness if not safe else None,
                    old_exact_cpu_s=exact_cpu,native_cpu_s=native_cpu))
 report=dict(tool="ipctk1.6.2 pinned wheel; raw Tight-Inclusion comparison",units=u,records=rows,
             native_alerts_on_old_safe=sum(x["native_alert_count"] for x in rows if x["old_exact_certified"]),
             known_negative_witness_detected=all(x["native_alert_on_witness"] for x in rows if not x["old_exact_certified"]),
             source_sha256=sha(Path(__file__)),wall_s=time.monotonic()-start,no_physics_no_adoption=True)
 out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
 print({k:v for k,v in report.items() if k not in ("records","units")})
 print("pairs",sum(x["candidate_count"] for x in rows),"old CPU",sum(x["old_exact_cpu_s"] for x in rows),"native CPU",sum(x["native_cpu_s"] for x in rows))
if __name__=="__main__":run(ROOT/"ipctk-reference-only/readonly-evidence.json")
