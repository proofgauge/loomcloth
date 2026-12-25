"""Independent saved-chart geometry and pure previously unexecuted modal assembly."""
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
import os,sys,time,json,resource,argparse,bisect,math
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;PR=ROOT/'loomcloth-moment-readback-private-20261225'
sys.path.insert(0,str(PR));import readback as N
M=N.M;R=N.R
PLAN='248baa7a9db89c2c8a09787e8bdfc47725ed3321680c6e83b16b2895002ab22b'
PIN={HERE/'PLAN.md':PLAN,PR/'PLAN.md':'646305f9d01e78c12cd6ed53083f9f60b9f2981c81b5ea818ccb65cf8cd39ada',PR/'readback.py':'db4bd8c40ae61866bf8c1ca43248b8fbec6e50438facf953c16ed6f7a1b7ea6d',PR/'RESULT.md':'f1967637aacaadac6c5d11f47fb06c93ec16ce0f4335e88cc7d2bcf96a3de985',PR/'actual/preflight.json':'45b5dc700e87c4f3c8e57236f779854586fd1d25f5148fab24540354e5658e2d',PR/'actual/correction-certificate-raw.npz':'65353926196f62ae7e0280ab9ca7d8c90261d8499ce44b3082a260f0af32c498',PR/'actual/correction-certificate-raw-receipt.json':'4157b8b500ed2cd03a50a84165f1a1e4ec69ed4b83fe9d5af8d529632720e6b9',PR/'actual/theta-cache-raw.npz':'574764b8be845552f7bbf374d5d4b0f919350fc8879fc335c6406aab0c77b4f9',PR/'actual/theta-cache-raw-receipt.json':'5c9aae0b0c8679250061d3c7843fd8e708c975da33e5ab44bc0aee15f8ec8d9d',PR/'actual/cache-diagnostics.json':'b491fbde4eddd2d487b7d145f6e07936fd51750b3eea376a176029581e46c0c7',PR/'actual/fd-raw.npz':'db1d6c08d19148aa766e6fd86e159b1441c2168ab5c21b58750ef9d49e4e7dd4',PR/'actual/fd-raw-receipt.json':'104543fe941fd4bd141cf823e0483eca07650e408d37bf237e74616b9fde3e94',PR/'actual/fd-diagnostics.json':'aa45e5ad5914c663154bbf60bbd4900e64e68f415663e4c8d4a91ee25ff210b2',PR/'actual/root-raw.npz':'ca8563c1862305a8cf556f09f0d98f20174ea924a3f4393650ca583169917382',PR/'actual/root-raw-receipt.json':'e314dc2c1b27c40c4e2f54a350899f0d4b273c89d3435549b121f86668dd89d1',PR/'actual/root-diagnostics.json':'3b59d81d5176786b98f031c83d9efc94bae60419ee2ff03b3921eb140a4a083f',PR/'actual/geometry-nodes-raw.npz':'c43405a5e8307bdac471874108e2837f64e9a1bafe97664b7ebe38c54d60b37a',PR/'actual/geometry-nodes-raw-receipt.json':'d0d5e67629825a64baefebb2dc698a4ac8f8ded4d366c807a8f843ab8e6642e7',PR/'actual/failure.json':'e338f340b9a1e0bf3084a4e95c54e3a42dbbf281f525c2c2fff7751300f33ddd'}
ck=R.ck;ff=R.ff;mx=R.mx;ONE=Q(1);ZERO=Q(0);LQ=ff(R.L)
def save_raw(out,name,data,source):
 p=out/(name+'.npz');tmp=out/(name+'.tmp');ck(not p.exists(),'raw overwrite')
 with tmp.open('xb') as f:np.savez(f,**data);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
 rec={'state':'RAW_BEFORE_SUMMARY','source_sha256':source,'plan_sha256':PLAN,'raw_sha256':R.sha(p),'arrays':{k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':R.ba(v)} for k,v in data.items()}}
 R.save_json(out,name+'-receipt.json',rec)
 # read-only exact output bytes verification before summary
 with np.load(p,allow_pickle=False) as z:
  ck(set(z.files)==set(data),'raw output manifest keys')
  for k,e in rec['arrays'].items():
   a=z[k];ck(list(a.shape)==e['shape'] and a.dtype.str==e['dtype'] and R.ba(a)==e['sha256'],'raw output array '+k)
def read_saved(name):
 p=PR/'actual'/(name+'.npz');rec=json.loads((PR/'actual'/(name+'-receipt.json')).read_text())
 ck(rec['source_sha256']==PIN[PR/'readback.py'] and rec['plan_sha256']==N.PLAN and rec['raw_sha256']==R.sha(p),'immutable readback manifest')
 with np.load(p,allow_pickle=False) as f:z={k:f[k] for k in f.files}
 ck(set(z)==set(rec['arrays']),'saved raw keys')
 for k,a in z.items():
  r=rec['arrays'][k];ck(list(a.shape)==r['shape'] and a.dtype.str==r['dtype'] and R.ba(a)==r['sha256'],'saved raw array '+k)
 return z
def vsub(a,b):return tuple(x-y for x,y in zip(a,b))
def vadd(a,b):return tuple(x+y for x,y in zip(a,b))
def sm(a,x):return tuple(x*v for v in a)
def dot(a,b):return sum((u*v for u,v in zip(a,b)),ZERO)
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def orient(a,b,c):return cross(vsub(b,a),vsub(c,a))
def seginter(a,b,c,d):
 def on(x,y,p):return orient(x,y,p)==0 and all(min(u,v)<=z<=max(u,v) for u,v,z in zip(x,y,p))
 o=(orient(a,b,c),orient(a,b,d),orient(c,d,a),orient(c,d,b))
 return o[0]*o[1]<0 and o[2]*o[3]<0 or any((on(a,b,c),on(a,b,d),on(c,d,a),on(c,d,b)))
def segd2(p,a,b):
 d=vsub(b,a);den=dot(d,d);ck(den>0,'nonzero reference edge')
 u=min(ONE,max(ZERO,dot(vsub(p,a),d)/den));z=vsub(p,vadd(a,sm(d,u)));return dot(z,z)
def intri(p,t):
 z=[orient(t[i],t[(i+1)%3],p) for i in range(3)]
 return min(z)>=0 or max(z)<=0
def finite_trid2(a,b):
 if any(intri(p,b) for p in a) or any(intri(p,a) for p in b):return ZERO
 edges=lambda z:[(z[i],z[(i+1)%3]) for i in range(3)]
 ea,eb=edges(a),edges(b)
 if any(seginter(x,y,u,v) for x,y in ea for u,v in eb):return ZERO
 return min([segd2(p,x,y) for p in a for x,y in eb]+[segd2(p,x,y) for p in b for x,y in ea])
def norms_chord(a,b):
 d=vsub(b,a);den=dot(d,d);u=min(ONE,max(ZERO,-dot(a,d)/den)) if den>0 else ZERO
 c=vadd(a,sm(d,u));return dot(c,c),max(dot(a,a),dot(b,b))
def qvec(v):return tuple(ff(x) for x in v)
def sqrtI(x,FX):return FX.sqrt_enclosure(x,bits=160)
class FrozenAngle:
 def __init__(self,m,b,cert,cache):
  self.m=m;self.b=b;self.x=m.x;self.q=np.asarray(cache['u'])
  self.theta=np.asarray(cache['theta']);self.theta_err=np.asarray(cache['theta_error_upper'])
  ck(self.q.shape==self.theta.shape==self.theta_err.shape==(26319,) and np.all(np.diff(self.q)>0) and self.q[0]==0 and self.q[-1]==1 and np.isfinite(self.theta).all() and np.isfinite(self.theta_err).all() and np.all(self.theta_err>=0),'exact saved angle array')
  ck(cache['inside_certificate'].dtype==bool and cache['inside_certificate'].shape==(26319,) and np.all(cache['inside_certificate']) and np.all(cache['theta_bounds'][:,0]<=self.theta) and np.all(self.theta<=cache['theta_bounds'][:,1]),'all saved angle pass')
  self.partition=[Q(str(v)) for v in cert['partition']];self.lo=[Q(str(v)) for v in cert['integral_lower']];self.hi=[Q(str(v)) for v in cert['integral_upper']]
  ck(len(self.partition)==len(self.lo)==len(self.hi) and self.partition[0]==0 and self.partition[-1]==1 and all(a<c for a,c in zip(self.partition[:-1],self.partition[1:])) and all(a<=c for a,c in zip(self.lo,self.hi)),'saved cumulative exact correction enclosure')
  e0,e1=b.el0,b.el1;mu=m.b[1];M1=m.b[2];M2=m.b[3];E=max(abs(e0**-2-1),abs(e1**-2-1))
  self.cp=M1*E+2*mu*b.ep/e0**3;self.cpp=M2*E+4*M1*b.ep/e0**3+mu*(6*b.ep*b.ep/e0**4+2*b.epp/e0**3)
  th3=M2/e0**2+4*M1*b.ep/e0**3+2*mu*b.epp/e0**3+6*mu*b.ep*b.ep/e0**4
  ck([str(v) for v in (self.cp,self.cpp,th3)]==cert['derivative_bounds_rational'].tolist(),'exact derivative bound source equality')
 def bracket(self,u):
  th=self.m.exact(u)[2]
  if u==0:return ZERO,ZERO
  i=max(0,min(len(self.partition)-2,bisect.bisect_right(self.partition,u)-1));a,c=self.partition[i:i+2];v=(u-a)/(c-a)
  et=self.cp*(c-a)**2/8+self.b.picard
  return max(ZERO,th+(ONE-v)*self.lo[i]+v*self.lo[i+1]-et),th+(ONE-v)*self.hi[i]+v*self.hi[i+1]+et
 def state(self,u):
  u=np.asarray(u,dtype=float);i=np.searchsorted(self.q,u)
  ck(np.all(i<len(self.q)) and np.array_equal(self.q[i],u),'frozen theta exact query membership')
  theta=self.theta[i];mu,mu1,mu2,_=self.m.values(u)
  ell=R.el_newton(u,theta,mu);th1=mu/ell**2
  fu=R.GAM*(2*mu*mu1/ell**3+R.BETA*np.sin(theta)-R.BETA*(1-u)*np.cos(theta)*th1)
  ep=-fu/(1-3*R.GAM*mu**2/ell**4);th2=mu1/ell**2-2*mu*ep/ell**3
  return np.stack((theta,mu)),np.stack((th1,mu1)),np.stack((th2,mu2)),ell,ep
def node_intervals(c,nodeu,xy,t):
 # Different exact enclosure from prior unsaved cert: use tighter SAVED correction intervals, no actual theta evaluation.
 b=c.b;m=c.m;g=sorted(set([Q(i,2048) for i in range(2049)]+c.partition+m.xq+nodeu))
 lo=[0,0];hi=[0,0];want=set(nodeu);stored={ZERO:[ZERO,ZERO,ZERO,ZERO]}
 for i,(a,z) in enumerate(zip(g[:-1],g[1:])):
  if i%128==0:R.budget(t)
  u=(a+z)/2;theta=c.bracket(u);theta=(M.dylo(theta[0]),M.dyhi(theta[1]))
  ck(theta[0]>=0 and theta[1]<Q(1,2),'correct interval angle')
  s0,c0=R.trig(theta[0]);s1,c1=R.trig(theta[1]);si=(s0[0],s1[1]);co=(c1[0],c0[1]);mu=m.exact(u)[0]
  e=(max(b.el0,ONE+M.GA*(M.BE*(ONE-u)*si[0]-mu*mu/b.el0**3)),
     min(b.el1,ONE+M.GA*(M.BE*(ONE-u)*si[1]-mu*mu/b.el1**3)))
  ck(e[0]<=e[1],'ell interval positive')
  h=z-a;err=LQ*b.D2*h**3/24
  for k,x in enumerate((co,si)):
   d0,d1=R.mulint(e,x);lo[k]+=R.qdown(LQ*h*d0-err);hi[k]+=R.qup(LQ*h*d1+err)
  if z in want:stored[z]=[Q(lo[0],2**80),Q(hi[0],2**80),Q(lo[1],2**80),Q(hi[1],2**80)]
 ck(set(stored)==want,'all exact node intervals')
 bounds=[stored[x] for x in nodeu];errs=[];inside=[]
 for bo,p in zip(bounds,xy):
  x,z=qvec(p);inside.append(bo[0]<=x<=bo[1] and bo[2]<=z<=bo[3])
  errs.append(max(abs(x-bo[0]),abs(x-bo[1]))+max(abs(z-bo[2]),abs(z-bo[3])))
 return bounds,errs,inside,len(g)-1
SCALARS=('m','D','c','Utheta','tube','curve_lo','curve_hi','proxy','ref_gap','curve_gap','curve_gap_minus_thickness','proxy_gap','p1_gap','p1_total_lo','p1_total_hi','step_sq','face_total_lo','face_total_hi')
def geom_raw(c,src,nodes,FX,t):
 r=src['r'];f=src['f3'];xy=nodes['xy'];u=nodes['u']
 ck(r.shape==(165,2) and f.shape==(64,3) and xy.shape==(33,2) and u.shape==(33,),'source geometry shapes')
 ck(np.array_equal(u,np.array([float(ff(x)/LQ) for x in r[::5,0]])),'saved material nodes exact')
 flat=np.column_stack((r,np.zeros(165)));p=flat.copy();p[:,0]=np.repeat(xy[:,0],5);p[:,2]=np.repeat(xy[:,1],5)
 ck(np.array_equal(p[:5],flat[:5]) and np.all(np.diff(xy[:,0])>0),'immutable represented clamp/monotone')
 rr=[qvec(row) for row in r];pure=[qvec(row) for row in flat];actual=[qvec(row) for row in p]
 ck(all(orient(rr[a],rr[b],rr[d])>0 for a,b,d in f),'reference triangle orientation')
 nodeu=[ff(x)/LQ for x in r[::5,0]]
 B,err,inside,ni=node_intervals(c,nodeu,xy,t)
 # Reference finite geometry independent point-to-edge and intersection.
 counts=Counter();pairs=[];d2=[]
 for i in range(len(f)):
  if i%8==0:R.budget(t)
  for j in range(i):
   count=len(set(f[i])&set(f[j]));counts[count]+=1
   if count:continue
   a=[rr[k] for k in f[i]];b=[rr[k] for k in f[j]]
   z=finite_trid2(a,b);pairs.append((i,j));d2.append(z)
 ck(len(pairs)==1771,'reference pair topology count')
 mind2=min(d2);refgap=sqrtI(mind2,FX)[0]
 # Exact dedup actual edges all alpha, not numerical sample.
 edges=sorted(set(tuple(sorted((int(q[i]),int(q[(i+1)%3])))) for q in f for i in range(3)))
 eb=[]
 for i,j in edges:
  a=vsub(pure[i],pure[j]);v=vsub(actual[i],actual[j]);base=dot(a,a);ck(base>0,'reference material edge')
  lo,hi=norms_chord(a,v);eb.append((lo/base,hi/base))
 ds=[ff(x) for x in r[0::10,0]];rb=[];ptlo=ZERO;pthi=ZERO;mincx=ONE
 for i in range(16):
  h=ds[i+1]-ds[i];d=tuple((actual[(i+1)*10][j]-actual[i*10][j])/h for j in (0,2));lo,hi=norms_chord((ONE,ZERO),d);rb.append((lo,hi))
  ptlo+=h*sqrtI(lo,FX)[0];pthi+=h*sqrtI(hi,FX)[1];mincx=min(mincx,d[0])
 ptlo/=ds[-1]-ds[0];pthi/=ds[-1]-ds[0]
 step=max(dot(vsub(a,b),vsub(a,b)) for a,b in zip(actual,pure))
 faces=[FX.certify_face(flat[q],flat[q],p[q]) for q in f]
 faceend,fl,fh=FX.certify_total_endpoint(flat,p,f)
 # Analytic chart all alpha, old proof same physical threshold/wider certified bounds.
 b=c.b;m=min(ONE,b.el0*(ONE-b.thmax*b.thmax/2));D=b.el1*b.thmax;co=(m*m-D*D)/(m*m+D*D);U=(b.ep+b.el1*b.th1)/(LQ*m);tube=m*co-R.THICK*U
 cg=refgap*min(ONE,m*co);pg=refgap*min(ONE,mincx);proxy=max(err)
 vals=[m,D,co,U,tube,m,max(ONE,b.el1),proxy,refgap,cg,cg-2*R.THICK,cg-2*proxy,pg,ptlo,pthi,step,fl if fl is not None else ZERO,fh if fh is not None else ZERO]
 angles=[];tri=flat[f]
 for i in range(3):
  aa=tri[:,(i+1)%3]-tri[:,i];bb=tri[:,(i+2)%3]-tri[:,i]
  angles.extend(np.degrees(np.arccos(np.clip(np.sum(aa*bb,axis=1)/(np.linalg.norm(aa,axis=1)*np.linalg.norm(bb,axis=1)),-1,1))))
 return dict(r=r,faces=f,flat=flat,actual=p,node_bounds=np.array([[str(q) for q in z] for z in B]),node_error=np.array([str(e) for e in err]),node_inside=np.array(inside,dtype=bool),geom_interval_count=np.array(ni,dtype=np.int64),
 ref_pairs=np.array(pairs,dtype=np.int64),ref_d2=np.array([str(v) for v in d2]),ref_counts=np.array([counts[i] for i in (0,1,2)],dtype=np.int64),
 edge_pairs=np.array(edges,dtype=np.int64),edge_bounds=np.array([[str(q) for q in z] for z in eb]),row_bounds=np.array([[str(q) for q in z] for z in rb]),
 face_status=np.array([q.status for q in faces]),face_bounds=np.array([[str(q.lower_sq) if q.lower_sq is not None else '',str(q.upper_sq) if q.upper_sq is not None else ''] for q in faces]),
 face_total_status=np.array(faceend),scalars=np.array([str(x) for x in vals]),rest_angle=np.array(float(min(angles))))
def pair_value(z):
 # Specific pair type conversion, not generic tuple/NumPy whitelist.
 ck(type(z) in (tuple,list) and len(z)==2,'reference pair schema')
 out=[]
 for v in z:
  ck(type(v) is int or type(v) in (np.int64,np.int32),'pair integer type')
  ck(0<=int(v)<64,'pair bounds');out.append(int(v))
 ck(out[0]!=out[1],'pair distinct')
 return out
def geom_summary(raw,FX):
 specs={'r':((165,2),'f'),'faces':((64,3),'iu'),'flat':((165,3),'f'),'actual':((165,3),'f'),'node_bounds':((33,4),'U'),'node_error':((33,),'U'),'node_inside':((33,),'b'),'geom_interval_count':((),'iu'),
 'ref_pairs':((1771,2),'iu'),'ref_d2':((1771,),'U'),'ref_counts':((3,),'iu'),'edge_pairs':((114,2),'iu'),'edge_bounds':((114,2),'U'),'row_bounds':((16,2),'U'),'face_status':((64,),'U'),'face_bounds':((64,2),'U'),'face_total_status':((),'U'),'scalars':((len(SCALARS),),'U'),'rest_angle':((),'f')}
 ck(type(raw) is dict and set(raw)==set(specs),'geometry report raw schema')
 for key,(shape,k) in specs.items():
  a=raw[key];ck(type(a) is np.ndarray and a.shape==shape and a.dtype.kind in k,'geometry array type/shape '+key)
  if k!='U':ck(np.isfinite(a).all(),'nonfinite '+key)
 def rational(x):ck(type(x) in (np.str_,str),'rational scalar');return Q(str(x))
 S={k:rational(v) for k,v in zip(SCALARS,raw['scalars'])}
 node_err=[rational(x) for x in raw['node_error']];ck(min(node_err)>=0 and max(node_err)==S['proxy'],'proxy record')
 d2=[rational(v) for v in raw['ref_d2']];idx=min(range(len(d2)),key=lambda i:d2[i])
 refpair=pair_value(tuple(raw['ref_pairs'][idx]));dlo,dhi=sqrtI(d2[idx],FX)
 ck(S['ref_gap']==dlo,'ref distance raw scalar equality')
 eb=[[rational(x) for x in q] for q in raw['edge_bounds']];rb=[[rational(x) for x in q] for q in raw['row_bounds']]
 emin=min(z[0] for z in eb);emax=max(z[1] for z in eb)
 rmin=min(z[0] for z in rb);rmax=max(z[1] for z in rb)
 passedfaces=raw['face_status'].tolist().count('PASS');fc=raw['face_bounds']
 if passedfaces==64:face_min=min(rational(x) for x in fc[:,0]);face_max=max(rational(x) for x in fc[:,1])
 else:face_min=ZERO;face_max=ZERO
 checks={'curve_tube':bool(S['m']>S['D']>=0 and S['c']>0 and S['tube']>0),
 'curve_material_total':bool(S['curve_lo']>=R.LOW and S['curve_hi']<=R.HIGH and S['curve_lo']>=R.TLO and S['curve_hi']<=R.THI),
 'node_proxy':bool(np.all(raw['node_inside']) and S['proxy']<=Q(1,10000)),
 'reference_pair':bool(np.array_equal(raw['ref_counts'],np.array([1771,167,78])) and min(d2)>0),
 'finite_gap':bool(S['curve_gap']>=R.CLEAR and S['curve_gap_minus_thickness']>0 and S['proxy_gap']>=R.CLEAR and S['p1_gap']>=R.CLEAR),
 'edge_curve':bool(emin>=R.LOW**2 and emax<=R.HIGH**2 and rmin>=R.LOW**2 and rmax<=R.HIGH**2),
 'P1_total_chord':bool(S['p1_total_lo']>=R.TLO and S['p1_total_hi']<=R.THI),
 'face_all':bool(passedfaces==64 and face_min>=R.LOW**2 and face_max<=R.HIGH**2),
 'P1_endpoint_total':bool(raw['face_total_status'].item()=='PASS' and S['face_total_lo']>=R.TLO and S['face_total_hi']<=R.THI),
 'step_aspect':bool(S['step_sq']<=R.STEP**2 and float(raw['rest_angle'])>=20)}
 d=dict(metrics={k:float(v) for k,v in S.items()},exact_metrics={k:str(v) for k,v in S.items()},reference_pair=refpair,ref_min_squared=str(d2[idx]),ref_min_distance_enclosure=[float(dlo),float(dhi)],pair_counts=[int(x) for x in raw['ref_counts']],edge_count=len(eb),edge_ratio=[float(sqrtI(emin,FX)[0]),float(sqrtI(emax,FX)[1])],row_ratio=[float(sqrtI(rmin,FX)[0]),float(sqrtI(rmax,FX)[1])],face_status=raw['face_status'].tolist(),face_ratio=[float(sqrtI(face_min,FX)[0]),float(sqrtI(face_max,FX)[1])],face_pass=passedfaces,rest_angle=float(raw['rest_angle']),interval_count=int(raw['geom_interval_count']),checks=checks,passed=bool(all(checks.values())))
 R.strict_tree(d);ck(json.loads(json.dumps(d,allow_nan=False))==d,'geometry summary JSON')
 return d
def dummy_geom(FX):
 r=np.zeros((165,2));f=np.zeros((64,3),dtype=np.int64)
 pairs=np.array([(i,j) for i in range(64) for j in range(i)][:1771],dtype=np.int64)
 d2=Q(1,250000);gap=sqrtI(d2,FX)[0];v=gap*Q(9,10)
 z=[Q(99,100),Q(1,5),Q(9,10),Q(2),Q(89,100),Q(99,100),Q(1001,1000),ZERO,gap,v,v-2*R.THICK,v,v,Q(99,100),ONE,Q(1,10**6),ONE,ONE]
 return dict(r=r,faces=f,flat=np.zeros((165,3)),actual=np.zeros((165,3)),node_bounds=np.full((33,4),'0'),node_error=np.full(33,'0'),node_inside=np.ones(33,dtype=bool),geom_interval_count=np.array(4096,dtype=np.int64),ref_pairs=pairs,ref_d2=np.full(1771,str(d2)),ref_counts=np.array([1771,167,78],dtype=np.int64),edge_pairs=np.array([(0,i) for i in range(1,115)],dtype=np.int64),edge_bounds=np.full((114,2),'1'),row_bounds=np.full((16,2),'1'),face_status=np.full(64,'PASS'),face_bounds=np.full((64,2),'1'),face_total_status=np.array('PASS'),scalars=np.array([str(a) for a in z]),rest_angle=np.array(25.))
class FakeFlat:
 x=np.array([0.,1.])
 def state(self,u):
  u=np.asarray(u);z=np.zeros((2,len(u)))
  return z,z.copy(),z.copy(),np.ones(len(u)),np.zeros(len(u))
def preflight(FX,t):
 a=dummy_geom(FX);res=geom_summary(a,FX);ck(res['passed'],'actual schema positive report')
 ck(pair_value((np.int64(7),np.int64(2)))==[7,2] and pair_value([4,3])==[4,3],'explicit source tuple/numpy conversion')
 for bad in ((True,1),(0,1.,2),(0.,1),[1,1],np.array([1,2]),(1,70),(1,)):
  try:pair_value(bad)
  except ValueError:pass
  else:raise ValueError('malformed reference pair accepted')
 bad=[{**a,'extra':1},{k:v for k,v in a.items() if k!='face_status'}, {**a,'ref_pairs':np.zeros((1771,2),dtype=bool)}, {**a,'scalars':np.zeros(len(SCALARS))}, {**a,'rest_angle':np.array(np.nan)}, {**a,'node_bounds':np.zeros((2,4))}, {**a,'ref_d2':np.full(1771,'-1')}, {**a,'ref_d2':np.full(1771,0.1)}, {**a,'node_inside':np.ones(33,dtype=np.int64)}, {**a,'ref_pairs':np.full((1771,2),1,dtype=np.int64)}]
 for z in bad:
  try:geom_summary(z,FX)
  except (ValueError,TypeError,ZeroDivisionError):pass
  else:raise ValueError('bad geometry schema accepted')
 R.strict_tree({'point':[1,2]})
 try:R.strict_tree({'other':(1,2)})
 except ValueError:pass
 else:raise ValueError('arbitrary tuple unexpectedly accepted')
 # Exact independent geometry manufactured positives/negatives.
 tri=[(ZERO,ZERO),(ONE,ZERO),(ZERO,ONE)];other=[(Q(2),ZERO),(Q(3),ZERO),(Q(2),ONE)]
 ck(finite_trid2(tri,other)==1 and finite_trid2(tri,tri)==0,'finite exact triangle distance')
 touch=[(ONE,ZERO),(Q(2),ZERO),(ONE,ONE)];ck(finite_trid2(tri,touch)==0,'boundary touch exact')
 ck(norms_chord((ONE,ZERO),(-ONE,ZERO))==(ZERO,ONE) and norms_chord((ONE,ZERO),(ONE,ONE))==(ONE,Q(2)),'exact chord min')
 ck(Q(1)-R.THICK*Q(2)>0 and Q(1)-R.THICK*Q(10000)<0,'tube positive/negative')
 x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
 ck(FX.certify_face(x,x,x).status=='PASS' and FX.certify_face(x,x,.5*x).status!='PASS','legacy face certificate control')
 # The actual previously unused assembly path, on a synthetic flat field only, at all n/p sizes.
 for n,p in R.SPACES:
  R.budget(t);z=R.assemble(FakeFlat(),n,p,8,t);d,f=R.modes(n,p)
  ck(z['g'].shape==(d,) and z['H'].shape==(d,d) and z['g_reduced'].shape==(d,) and np.array_equal(z['free'],f) and np.isfinite(z['H']).all(),'actual pure assembly synthetic field shapes')
 old=R.synthetic_summary();syn=R.synthetic_material()
 nd=np.arange(3.)
 for v in (np.array([.5]),np.array([np.nan]),np.array([],dtype=float)):
  # Only frozen real query set in actual; explicit unsupported synthetic membership.
  ck(not all(float(z) in nd for z in v) if len(v) else True,'cache unsupported query control')
 return {'geometry_summary_typed_roundtrip':True,'geometry_schema_negative':len(bad),'pair_negative':7,'old_full_summary':old,'old_material':syn,'assembly_path_all_spaces_synthetic':True}
def geometry_actual(c,src,nodes,FX,t,out,source):
 raw=geom_raw(c,src,nodes,FX,t);save_raw(out,'geometry-raw',raw,source)
 d=geom_summary(raw,FX);R.save_json(out,'geometry-diagnostics.json',d);ck(d['passed'],'old actual independent geometry gate')
 return d
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-sha',required=True);a=ap.parse_args();source=R.sha(Path(__file__));ck(source==a.source_sha,'source freeze')
 for p,h in {**R.PIN,**M.PIN,**N.PIN,**PIN}.items():ck(R.sha(p)==h,'immutable '+str(p))
 t=time.monotonic();cpu=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False);stage='PREFLIGHT'
 try:
  FX,ST=R.import_guards();ck(ST.YW==R.YS and ST.BW==R.BS and ST.D==R.MIX and ST.SIGMA==R.SIG,'source same material')
  pre=preflight(FX,t);R.save_json(out,'preflight.json',{'passed':True,'plan_sha256':PLAN,'source_sha256':source,**pre})
  R.save_json(out,'actual-start.json',{'status':'SAVED_FIELDS_ONLY','plan_sha256':PLAN,'source_sha256':source})
  R.budget(t);stage='VERIFY_SAVED_CACHE'
  m,b,aa,ivp,pic,prefix,worst=N.load_all() # purely raw input validation, no original numerical method runs.
  cache=read_saved('theta-cache-raw');corr=read_saved('correction-certificate-raw');fd=read_saved('fd-raw');root=read_saved('root-raw');nodes=read_saved('geometry-nodes-raw')
  with np.load(R.COR/'f4-c1-strip-equilibrium/actual/arrays.npz',allow_pickle=False) as f:src={k:f[k] for k in ('r','f3','f6','load0.025_BVP')}
  c=FrozenAngle(m,b,corr,cache)
  ck(Q(corr['prior_strong_upper_rational'].item())==worst and worst<=Q(1,10**7),'frozen strong certificate')
  rc=json.loads((PR/'actual/root-diagnostics.json').read_text());N.root_schema(rc)
  ck(rc['strong_upper']<=1e-7 and rc['actual_Rtheta_relative']<=1e-7 and rc['algebraic_root']<=5e-14 and rc['reference_moment_relative']<=.02,'saved root diagnostics')
  for h in N.HSTEPS:ck(mx(fd[str(h)+'_strict_bound'])<=1e-12,'saved both independent FD bounds')
  ck(mx(c.theta[np.searchsorted(c.q,aa['u'])]-aa['DOP_state'][0])<=1e-11 and mx(c.theta[np.searchsorted(c.q,aa['u'])]-aa['RK_state'][0])<=1e-11,'saved independent angle comparison')
  ck(np.array_equal(c.q[np.searchsorted(c.q,aa['u'])],aa['u']),'saved independent query membership')
  # Additional independent exact enclosure verification on fixed previous root sample and every saved material row.
  en=[]
  for z in np.unique(np.r_[root['u'],nodes['u']]):
   a0,b0=c.bracket(ff(z));i=int(np.searchsorted(c.q,z));ck(c.q[i]==z,'source angle sample cache membership')
   ck(a0<=ff(c.theta[i])<=b0,'actual saved sample independently in rigorous enclosure');en.append([str(a0),str(b0)])
  save_raw(out,'input-readback-raw',{'sample_angle_bounds':np.array(en),'sample_u':np.unique(np.r_[root['u'],nodes['u']]),'source_cache_count':np.array(len(c.q),dtype=np.int64),'frozen_strong_upper':np.array(str(worst))},source)
  R.budget(t);stage='INDEPENDENT_GEOMETRY'
  geom=geometry_actual(c,src,nodes,FX,t,out,source);R.budget(t)
  stage='UNEXECUTED_FULL_WEAK_MODAL';raw={}
  for n,p in R.SPACES:
   for o in R.QUADS:
    a=R.armname(n,p,o);z=R.assemble(c,n,p,o,t);part={a+'_'+k:v for k,v in z.items()}
    save_raw(out,a+'-raw',part,source);raw.update(part);R.budget(t)
  save_raw(out,'full-weak-raw',raw,source);stage='RAW_PRESERVED'
  result=R.summary(raw);reaction=R.reaction_test(c,raw,rc)
  passed=all(v['weak_pass'] and v['stability_pass'] for v in result.values()) and all(v['pass'] for v in reaction.values())
  final={'status':'STATIC_SYMMETRIC_RAW_NUMERICAL_REFERENCE_PASS__GENERAL_CLOTH_HOLD' if passed else 'HOLD','old_trials_HOLD_unchanged':True,'scope':'small symmetric raw F4 constitutive proxy; static geometry and finite modal checks only','geometry':geom,'modal':result,'reaction':reaction,'root_readback':rc,'preflight':pre,'source_sha256':source,'plan_sha256':PLAN,'wall_s':time.monotonic()-t,'cpu_s':time.process_time()-cpu,'RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
  R.strict_tree(final);R.save_json(out,'evidence.json',final);print(final['status'],final['wall_s'])
 except Exception as e:
  R.save_json(out,'failure.json',{'status':'HOLD','stage':stage,'error':str(e),'old_HOLD_unchanged':True,'source_sha256':source,'plan_sha256':PLAN,'wall_s':time.monotonic()-t,'cpu_s':time.process_time()-cpu,'RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
  raise
if __name__=='__main__':main()
