"""Analytic saved-only comparator. No original source import/execution."""
from pathlib import Path
from fractions import Fraction as Q
import argparse,hashlib,json,math,time,resource,os
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'loomcloth-frozen-geometry-modal-private-20261225'
PLAN='8f83a5cc203234eb4bacda574eec53ff24ab692d58d6a48fd9d2eb1ee9ddcfc8'
PIN={HERE/'PLAN.md':PLAN,OLD/'PLAN.md':'248baa7a9db89c2c8a09787e8bdfc47725ed3321680c6e83b16b2895002ab22b',OLD/'audit.py':'7f352661d188e2313127bf0851e98a1e4b5e41db31d45577b57613d24c95c329',OLD/'RESULT.md':'119081b54e6110d072770cd5ff1e9490c92fa182135a2f69a7d0921e2b560b63',OLD/'actual/full-weak-raw.npz':'dd0ba1ed9c7274f1a019c805ca87af0059355c9e9550504bb3fac9d9d14ccf86',OLD/'actual/full-weak-raw-receipt.json':'6da11d8bc74768f8c6a91f8821a275e55c8cb81c12ae00e67ba51865f3dbe5a2',OLD/'actual/evidence.json':'de32430574a2fe2e501bca8d6525805b9410e788d0f3f7a4cdd94ef2943709c6',OLD/'actual/geometry-raw.npz':'3fb663e23964c2d085eaedcea5eb0d1d552c14b382ac7e748d2d8f78b9eb5ead',OLD/'actual/geometry-raw-receipt.json':'b25761be716e38adc2ae7ea4853536836e8f64db0076170255d9676926c02816',OLD/'actual/geometry-diagnostics.json':'130319836170c87b85e94171b421ad277f4a089be66c035fcf9d119935dae5ce',ROOT/'loomcloth-raw-extensible-strip-private-20261225/reference.py':'fa60a5bc296560357009cd732d65efaae649752b9da59603efd51a7a6a418ede',ROOT/'loomcloth-tear-curtain-local/corrected/material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba'}
SPACES=((8,2),(16,2),(8,4));ORDERS=(8,16,32)
W=.025*.1618*9.81*.005*.06
EXACT=Q(.025)*Q(.1618)*Q(9.81)*Q(.005)*Q(.06)
def ck(x,msg):
 if not bool(x):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ba(a):return hashlib.sha256(a.tobytes()).hexdigest()
def norm(a):return float(np.linalg.norm(a.ravel()))
def mx(a):return float(np.max(np.abs(a)))
def key(n,p,o):return f'n{n}_p{p}_q{o}'
def mask(n,p):
 f=np.ones((2*(n+1),p+1,3),bool);f[0,:,:]=False;f[1,:,2]=False
 return f.ravel()
def arr(a,shape,dtype,label):
 ck(type(a) is np.ndarray and a.shape==shape and a.dtype==dtype and np.isfinite(a).all(),label+' type/shape/finite');return a
def write_json(out,name,z):
 text=json.dumps(z,sort_keys=True,allow_nan=False,indent=2)
 p=out/name;tmp=out/(name+'.tmp');ck(not p.exists(),'no overwrite')
 with tmp.open('x') as f:f.write(text+'\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def raw_receipt(out,z,source):
 p=out/'raw.npz';tmp=out/'raw.tmp';ck(not p.exists(),'no overwrite')
 with tmp.open('xb') as f:np.savez(f,**z);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
 d=dict(state='RAW_BEFORE_SUMMARY',source_sha256=source,plan_sha256=PLAN,inputs={str(k.relative_to(ROOT)):v for k,v in PIN.items()},raw_sha256=sha(p),arrays={k:dict(dtype=v.dtype.str,shape=list(v.shape),sha256=ba(v)) for k,v in z.items()})
 write_json(out,'raw-receipt.json',d)
 with np.load(p,allow_pickle=False) as a:
  ck(set(a.files)==set(z),'new raw keys')
  for k,e in d['arrays'].items():
   w=a[k];ck(w.dtype.str==e['dtype'] and list(w.shape)==e['shape'] and ba(w)==e['sha256'],'new receipt '+k)
def polyadd(a,b):
 out=[Q(0)]*max(len(a),len(b))
 for i,x in enumerate(a):out[i]+=x
 for i,x in enumerate(b):out[i]+=x
 return out
def legendre(p):
 A=[Q(1)];B=[Q(0),Q(1)]
 if p==0:return A
 if p==1:return B
 for n in range(1,p):
  C=polyadd([Q(0)]+[x*Q(2*n+1,n+1) for x in B],[-x*Q(n,n+1) for x in A]);A,B=B,C
 return B
def width_integral(p):return sum((2*x/Q(i+1) for i,x in enumerate(legendre(p)) if i%2==0),Q(0))/2*Q(.005)
def correction(n,p):
 f=mask(n,p);a=np.zeros(len(f),dtype=np.float64)
 ck(len(f)==2*(n+1)*(p+1)*3 and not f[2],'fixed z0 index')
 # source width axis Legendre P0=1, rest measure w. Nonzero only clamped value, vertical axis.
 for j in range(p+1):
  x=width_integral(j)
  if j==0:ck(x==Q(.005),'constant width moment')
  else:ck(x==0,'Legendre zero integral')
  if x:a[j*3+2]=-W
 ck(np.count_nonzero(a)==1 and np.array_equal(a[f],np.zeros(f.sum())),'boundary constrained only')
 return a
def make(raw):
 z={'weight':np.array(W),'exact_weight':np.array(str(EXACT))}
 for n,p in SPACES:
  f=mask(n,p);nd=len(f);a=correction(n,p)
  for o in ORDERS:
   k=key(n,p,o);g=arr(raw[k+'_g'],(nd,),np.dtype('float64'),k+' g');r=arr(raw[k+'_g_reduced'],(nd,),np.dtype('float64'),k+' reduced')
   f0=arr(raw[k+'_free'],(nd,),np.dtype('bool'),k+' free');ck(np.array_equal(f,f0),'exact old clamp mask')
   c=r.copy();c[2]+=a[2];d0=g-r;d1=g-c
   ck(c[f].tobytes()==r[f].tobytes() and np.count_nonzero(c!=r)==1 and c[np.arange(nd)!=2].tobytes()==r[np.arange(nd)!=2].tobytes(),'only one fixed entry')
   for name,v in [('g',g),('reduced_original',r),('boundary',a),('reduced_complete',c),('diff_original',d0),('diff_complete',d1),('free',f)]:
    z[k+'_'+name]=v
 return z
SUB=('g','reduced_original','boundary','reduced_complete','diff_original','diff_complete','free')
def schema(z):
 want={'weight','exact_weight'}|{key(n,p,o)+'_'+a for n,p in SPACES for o in ORDERS for a in SUB}
 ck(type(z) is dict and set(z)==want,'full actual report raw keys')
 ck(type(z['weight']) is np.ndarray and z['weight'].shape==() and z['weight'].dtype==np.float64 and float(z['weight'])==W and z['weight'].item()>0,'source weight shape/value')
 ck(type(z['exact_weight']) is np.ndarray and z['exact_weight'].shape==() and z['exact_weight'].dtype.kind=='U' and Q(z['exact_weight'].item())==EXACT,'analytic exact source weight')
 for n,p in SPACES:
  nd=len(mask(n,p))
  for o in ORDERS:
   k=key(n,p,o)
   for a in SUB:arr(z[k+'_'+a],(nd,),np.dtype('bool' if a=='free' else 'float64'),k+a)
def summary(z):
 schema(z);rows={}
 for n,p in SPACES:
  for o in ORDERS:
   k=key(n,p,o);g=z[k+'_g'];r=z[k+'_reduced_original'];v=z[k+'_reduced_complete'];b=z[k+'_boundary'];d0=z[k+'_diff_original'];d=z[k+'_diff_complete'];f=z[k+'_free'];same=mask(n,p)
   ck(np.array_equal(f,same) and np.array_equal(b,correction(n,p)),'source mask and boundary')
   w=r.copy();w[2]+=b[2]
   ck(v.tobytes()==w.tobytes() and d0.tobytes()==(g-r).tobytes() and d.tobytes()==(g-v).tobytes(),'raw exact comparator identities')
   ck(v[f].tobytes()==r[f].tobytes() and d[f].tobytes()==d0[f].tobytes(),'free covector bytes unchanged')
   tol=max(1e-11,1e-6*mx(g));old=mx(d0);new=mx(d)
   wl2=norm(g[f])/W;wi=mx(g[f])/W
   rows[k]={'fixed_dof':[0,0,2],'fixed_is_free':bool(f[2]),'old_max_N':old,'new_max_N':new,'original_tolerance_N':float(tol),'original_comparator_pass':bool(old<=tol),'boundary_complete_pass':bool(new<=tol),'boundary_N':float(b[2]),'free_difference_original_N':mx(d0[f]),'free_difference_complete_N':mx(d[f]),'free_force_l2_W':wl2,'free_force_inf_W':wi,'free_force_pass':bool(wl2<=1e-4 and wi<=1e-5)}
 return rows
def test_shape():
 a={}
 for n,p in SPACES:
  f=mask(n,p);b=correction(n,p);g=b.copy();g[np.flatnonzero(f)[0]]=W*1e-7;r=g-b
  ck(float(b[2])==-W and np.count_nonzero(b)==1,'physical sign/nonhomogeneous')
  q=np.zeros_like(b);q[2]=1.;ck(float(b@q)==-W and mx(b[f])==0,'nonhomogeneous and free work')
  for o in ORDERS:
   k=key(n,p,o);a.update({k+'_g':g,k+'_g_reduced':r,k+'_free':f})
 z=make(a);s=summary(z);ck(all(not x['original_comparator_pass'] and x['boundary_complete_pass'] and x['free_force_pass'] for x in s.values()),'positive actual-shaped synthetic')
 # Wrong sign, omit, free entry, higher width gravity; checks actual old numeric compare and formula consistency.
 f=mask(8,2);b=correction(8,2);g=b.copy();r=np.zeros_like(b);tol=max(1e-11,1e-6*mx(g))
 wrong=[-b,np.zeros_like(b),np.eye(len(b))[np.flatnonzero(f)[0]]*(-W),np.eye(len(b))[5]*(-W)]
 ck(all(mx(g-(r+w))>tol for w in wrong),'wrong gravity/wrong mode fail')
 for bad in ({**z,'extra':1},{k:v for k,v in z.items() if k!='weight'}, {**z,'n8_p2_q8_g':np.zeros((2,2))},{**z,'n8_p2_q8_g':np.ones_like(b,dtype=bool)}, {**z,'n8_p2_q8_g':np.full_like(b,np.nan)}, {**z,'n8_p2_q8_free':np.ones_like(f)}, {**z,'n8_p2_q8_boundary':-b}, {**z,'weight':np.array(-W)},{**z,'exact_weight':np.array('0')},{**z,'n8_p2_q8_g':tuple(b)}):
  try:summary(bad)
  except (ValueError,TypeError):pass
  else:raise ValueError('malformed schema accepted')
 ck(json.loads(json.dumps(s,allow_nan=False))==s,'full synthetic report JSON')
 return {'synthetic_positive_arms':9,'wrong_boundary_controls':4,'negative_schema':10,'all_legendre_integrals_exact':True}
def read_manifest(p,rec):
 d=json.loads(rec.read_text());ck(d['raw_sha256']==sha(p),'input receipt NPZ hash')
 with np.load(p,allow_pickle=False) as f:z={k:f[k] for k in f.files}
 ck(set(z)==set(d['arrays']),'input receipt keys')
 for k,a in z.items():
  r=d['arrays'][k];ck(a.dtype.str==r['dtype'] and list(a.shape)==r['shape'] and ba(a)==r['sha256'],'input receipt array')
 return z
def load_saved():
 p=OLD/'actual';r=read_manifest(p/'full-weak-raw.npz',p/'full-weak-raw-receipt.json')
 for n,k in SPACES:
  for o in ORDERS:
   name=key(n,k,o);x=read_manifest(p/(name+'-raw.npz'),p/(name+'-raw-receipt.json'))
   ck(set(x)=={name+'_'+j for j in ('g','g_reduced','H','energy','free','eqerr')},'arm keys')
   for a,v in x.items():ck(v.dtype==r[a].dtype and v.shape==r[a].shape and ba(v)==ba(r[a]),'arm vs combined bytes')
 return r
def check_old(rows,ev):
 ck(ev['status']=='HOLD' and ev['geometry']['passed'] is True and all(v is True for v in ev['geometry']['checks'].values()),'unchanged old geometry status and raw HOLD')
 for n,p in SPACES:
  a=ev['modal'][f'n{n}_p{p}'];ck(a['quadrature_pass'] is True and a['stability_pass'] is True and a['weak_pass'] is False and ev['reaction'][f'n{n}_p{p}']['pass'] is True,'stored modal/reaction statuses')
  for j,o in enumerate(ORDERS):
   z=rows[key(n,p,o)];x=a['orders'][j]
   ck(x['weak_pass'] is False and not z['original_comparator_pass'],'original raw comparator failure retained')
   ck(abs(x['direct_IBP_error_N']-z['old_max_N'])<=1e-18 and abs(x['weak_l2_W']-z['free_force_l2_W'])<=1e-12 and abs(x['weak_inf_W']-z['free_force_inf_W'])<=1e-12,'stored original metrics exact')
   ck(max(x['actual_eqerr'])<=1e-7,'recorded strong sample')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-sha',required=True);args=ap.parse_args();source=sha(Path(__file__));ck(source==args.source_sha,'source SHA freeze')
 for p,h in PIN.items():ck(sha(p)==h,'immutable '+str(p))
 t=time.monotonic();cpu=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False);stage='PREFLIGHT'
 try:
  pre=test_shape();ck(abs(float(EXACT)-W)<=1e-19 and W>0,'represented source gravity coefficient')
  # Exact Hermite clamp scalar basis values H00=1, H10=H01=H11=0; former source pinned, no import.
  x=Q(0);h=[2*x**3-3*x*x+1,x**3-2*x*x+x,-2*x**3+3*x*x,x**3-x*x];ck(h==[1,0,0,0],'analytic longitudinal clamp basis')
  write_json(out,'preflight.json',{'passed':True,'source_sha256':source,'plan_sha256':PLAN,**pre,'source_weight_N':W,'source_weight_rational':str(EXACT)})
  ck(time.monotonic()-t<8,'budget before actual');stage='SAVED_INPUT'
  raw=load_saved();z=make(raw);raw_receipt(out,z,source);stage='RAW_PRESERVED'
  rows=summary(z);ev=json.loads((OLD/'actual/evidence.json').read_text());check_old(rows,ev);ck(time.monotonic()-t<8,'internal budget')
  passed=all(x['boundary_complete_pass'] and x['free_force_pass'] and not x['original_comparator_pass'] and not x['fixed_is_free'] for x in rows.values())
  outd={'status':'BOUNDARY_COMPLETE_SAVED_COMPARATOR_PASS__GENERAL_CLOTH_HOLD' if passed else 'HOLD','original_raw_status_unchanged':'HOLD','scope':'analytic saved-only boundary-complete comparator for small symmetric F4 static numerical reference; prior geometry, finite modal stability, free-force and reaction evidence read-only; general cloth/dynamics/measurement unproved','source_sha256':source,'plan_sha256':PLAN,'raw_receipt_sha256':sha(out/'raw-receipt.json'),'source_weight_N':W,'arms':rows,'max_corrected_difference_N':max(x['new_max_N'] for x in rows.values()),'prior_geometry_modal_reaction_verified':True,'wall_s':time.monotonic()-t,'cpu_s':time.process_time()-cpu,'RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
  write_json(out,'evidence.json',outd);print(outd['status'],outd['wall_s'])
 except Exception as e:
  write_json(out,'failure.json',{'status':'HOLD','stage':stage,'error':str(e),'plan_sha256':PLAN,'source_sha256':source,'original_HOLD_unchanged':True,'wall_s':time.monotonic()-t})
  raise
if __name__=='__main__':main()
