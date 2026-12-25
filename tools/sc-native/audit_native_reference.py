"""Independent raw SC native audit using unchanged SC1 predicates.
No sim, no interpolation of absent samples, no gate weakening. Evidence only
for raw accepted float32 endpoint geometry and represented linear chords.
"""
import sys, json, hashlib, math, time, resource, traceback
from pathlib import Path
import numpy as np
SCRIPT=Path(__file__).resolve(); C=SCRIPT.parent.parent; ROOT=C.parent.parent
sys.path[:0]=[str(C/'sc1-selfcontact'),str(C/'b0-s2'),str(ROOT/'loomcloth-tear-independent-qa'),str(ROOT/'loomcloth-light-root-qa/src')]
import loomcloth
loomcloth.__path__.insert(0,str(C))
import probe_sc1 as s
OUT=Path(sys.argv[1]); start=time.monotonic()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def chk(ok,msg):
 if not bool(ok):raise ValueError(msg)
def save(report):
 path=OUT/'evidence.json';temp=OUT/'evidence.partial.json'
 report['audit_wall_s']=time.monotonic()-start
 report['audit_cpu_s']=time.process_time()
 report['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");temp.replace(path)
def main():
 rep=dict(status="HOLD until independently accepted all raw ON endpoints and chords and OFF negative",pass_all=False,source_sha256=sha(__file__),records={},stop=None)
 try:
  native=json.loads((OUT/'native-manifest.json').read_text());rep['native']=native
  chk(native.get('calibration') is True,'native calibration missing/failed: '+str(native.get('stop')))
  chk(s.blob(s.finite.__file__)==s.FA and s.blob(s.scalar.__file__)==s.FS,'unchanged finite provenance')
  chk(sha(s.__file__)=="a84bf52e4698e95912f06309116dee3845e907e315d15fcb1ace44dc25825941","unchanged SC1 source")
  rep['finite_fast_blob']=s.FA;rep['finite_scalar_blob']=s.FS;rep['sc1_sha256']=sha(s.__file__);rep['metric_sha256']=sha(sys.modules['probe_b0_loomcloth'].__file__)
  chk(s.D==.002 and s.RESPONSE==.00225 and s.GUARD_NUM/s.GUARD_DEN==.002001 and s.MAXSTEP==.0125 and s.MAXDISPLAY==.05 and s.PIN==.0001,"unchanged gate")
  rep['fixture_controls']=s.controls()
  ref=C/'sc1-selfcontact/actual-sc1/ON-actual.npz'
  chk(sha(ref)==native['source_npz_sha256'],'exact initial/material provenance')
  with np.load(ref,allow_pickle=False) as d:R,P,F,E,pins=(d[k].copy() for k in ('rest','initial','faces','edges','pins'))
  L=s.norm(R[E[:,1]]-R[E[:,0]]);A=s.tear._areas(R,F);pairs,pairidx=s.feature_pairs(F,E,len(R))
  raws={};metadata={}
  for arm in ('OFF','ON'):
   dfile=OUT/(arm+'-raw.npz');mfile=OUT/(arm+'-raw.json')
   if not dfile.is_file() or not mfile.is_file():continue
   m=json.loads(mfile.read_text());chk(m['raw_sha256']==sha(dfile),'raw file hash')
   with np.load(dfile,allow_pickle=False) as d:
    for k,val in (('rest',R),('initial',P),('faces',F),('edges',E),('pins',pins)):chk(np.array_equal(d[k],val),'source '+k)
    q=d['positions'].copy();t=d['ticks'].copy();tt=d['times'].copy();g=d['targets'].copy();mass=d['native_mass']
   chk(q.shape==(len(t),39,3) and 1<=len(t)<=73 and np.array_equal(t,np.arange(len(t))) and np.array_equal(tt,t/s.HZ) and np.isfinite(q).all(),'raw time/position')
   chk(np.allclose(mass,.0375/39,rtol=0,atol=1e-12),'native mass')
   chk(np.array_equal(g,np.stack([s.driver(P,int(k)) for k in t])),'same source driver')
   raws[arm]=q;metadata[arm]=m
  chk(set(raws)=={'OFF','ON'},'two raw native arms unavailable')
  cfg0=metadata['OFF']['settings'];cfg1=metadata['ON']['settings'];c0=metadata['OFF']['collision'].copy();c1=metadata['ON']['collision'].copy()
  chk(cfg0==cfg1 and c0.pop('use_self_collision') is False and c1.pop('use_self_collision') is True and c0==c1,'only self flag changed')
  chk(metadata['OFF']['preflight_passed'] and metadata['ON']['preflight_passed'],'both pin preflights pass')
  n=min(len(raws['OFF']),len(raws['ON']));delta=s.norm(raws['OFF'][:n]-raws['ON'][:n]);different=np.flatnonzero(np.any(delta!=0.,axis=1))
  rep['native_prefix_exact_until']=int(different[0]-1) if len(different) else n-1
  rep['first_different_tick']=int(different[0]) if len(different) else None
  rep['raw_tick_counts']={k:len(q) for k,q in raws.items()}
  rep['off_negative']=None;rep['on_accepted_prefix_count']=0
  for arm in ('OFF','ON'):
   q=raws[arm];records=[];rep['records'][arm]=records
   for k,p in enumerate(q):
    # One conservative bounded audit. External wall/CPU cap is stricter.
    if time.monotonic()-start>105:raise RuntimeError('audit time cap')
    old=q[max(k-1,0)];target=s.driver(P,k);pin=float(s.norm(p[pins]-target[pins]).max())
    mat=s.metric(old,p,F,E,L,A);step=float(s.norm(p-old).max())
    display=float(s.norm(p-q[k-6]).max()) if k>0 and k%6==0 else None
    sr=metadata[arm]['records'][k];clock=abs(sr['time_s']-k/s.HZ)
    nativegood=(k==0 or sr['native'].get('status')==['SUCCESS'])
    common=bool(mat['material_gate'] and pin<=s.PIN and clock<=1e-10 and step<=s.MAXSTEP and (display is None or display<=s.MAXDISPLAY) and nativegood)
    finite=s.finite_check(p,F)
    chord=s.cert(old,p,F,E,pairs,pairidx,negative=arm=='OFF' and k>0)
    passed=common if arm=='OFF' and k>0 else bool(common and finite['static_finite_pass'] and chord['certified'])
    record=dict(tick=k,source_pin_m=pin,clock_error_s=clock,nativegood=nativegood,material=mat,step_m=step,display_step_m=display,finite=finite,chord=chord,good=passed)
    records.append(record);save(rep)
    print("AUDIT",arm,k,"common",common,"finite",finite['static_finite_pass'],"chord",chord['certified'],"witness",chord['endpoint_thickness_witness'],flush=True)
    if not passed:break
    if arm=='OFF' and chord['endpoint_thickness_witness'] is not None:
     rep['off_negative']=dict(tick=k,witness=chord['endpoint_thickness_witness'],finite=finite)
     # Negative control witnessed, no additional OFF audit after its first breach.
     break
    if arm=='ON':rep['on_accepted_prefix_count']=k+1
  rep['pass_all']=bool(rep['off_negative'] is not None and rep['on_accepted_prefix_count']==73 and len(raws['ON'])==73 and rep['first_different_tick'] is not None and rep['native_prefix_exact_until']>=0)
  rep['status']='native-only sampled geometry + represented chord PASS; no physical/solver equivalence' if rep['pass_all'] else 'HOLD native finite/cloth/contact gates or negative control incomplete'
 except Exception as e:
  rep['stop']=str(e);rep['trace']=traceback.format_exc()
 save(rep);print("FINAL",json.dumps({k:v for k,v in rep.items() if k not in ('records','native','fixture_controls')}),flush=True)
if __name__=='__main__':main()
