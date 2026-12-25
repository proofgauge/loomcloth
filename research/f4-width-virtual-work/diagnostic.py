"""Frozen saved-gradient width-mean diagnostic. No shape/physics evaluation."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,math,os,time,resource,sys,argparse
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
PLAN='11f74f7d6e33a7c357ac47b9cd27f3ff0da71749346a870ee431eddd9543b7b6'
RDIR=ROOT/'loomcloth-free-boundary-independent-root-20261225'
GDIR=ROOT/'loomcloth-tear-curtain-local/corrected/f4-g1-split-radial'
PIN={HERE/'PLAN.md':PLAN,RDIR/'actual/raw.npz':'d5ecdb16d2e0d233af9c4c5ca9491e574122ba5b030a264fb69fab0ffa550196',RDIR/'actual/evidence.json':'9b11a0e63449629c3bfc7d2706602ddc2f5652b0cdf4282c4f0911348c28bea7',RDIR/'actual/raw-receipt.json':'5fa9dc1f409f2db1fe29346a60b9f82ac0be2b14f42d8db70e2d31d0474047b4',RDIR/'boundary-independent.py':'e507d905022c098c2a0822a129fd0b5f84e909eef103645d4801b00921226982',GDIR/'actual/arrays.npz':'670dcdc4b48369f517165fe6024770fea5cd73fd73196b917c2415e7ef335c52'}
N=165;D=495;W=1.1904435e-5; ED=((0,1),(1,2),(2,0)); ZERO=F(0)
COMP=('mem','volume','edge','gravity','bending','total')
ARMS=('old','new')
Q=(F(1,5),F(2,5),F(3,5),F(4,5))
PERM=np.arange(N).reshape(33,5)[:,::-1].ravel()
SIGN=np.array([1.,-1.,1.])
NMOD=60; NSMOOTH=8
def ck(test,msg):
 if not bool(test):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ba(x):return hashlib.sha256(x.tobytes()).hexdigest()
def safe_json(out,name,z):
 s=json.dumps(z,allow_nan=False,sort_keys=True,indent=2);tmp=out/(name+'.tmp')
 ck(not (out/name).exists(),'overwrite '+name)
 with tmp.open('x') as f:f.write(s+'\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,out/name)
def norm(a):return float(np.linalg.norm(np.asarray(a).ravel()))
def maxi(a):return float(np.max(np.abs(a))) if np.size(a) else 0.
def arr(a,shape,label,kind='f'):
 ck(type(a) is np.ndarray and a.shape==shape and a.dtype.kind in kind and np.isfinite(a).all(),label+' dtype/shape/finite')
 return a
def near(a,b,abs_tol=1e-18,rel=1e-10):
 return maxi(a-b)<=max(abs_tol,rel*maxi(b))
def permrow(a):return {int(PERM[k]):v for k,v in a.items()}
def dotq(a,b):return sum((v*b.get(k,ZERO) for k,v in a.items()),ZERO)
def rowadd(a,b,w):
 for k,v in b.items():
  t=a.get(k,ZERO)+v*w
  if t:a[k]=t
  else:a.pop(k,None)
def dense(rows):
 a=np.zeros((len(rows),N))
 for i,r in enumerate(rows):
  for j,v in r.items():a[i,j]=float(v)
 return a
def matrixstr(rows):
 u=np.full((len(rows),N),'0',dtype='U96')
 for i,r in enumerate(rows):
  for j,v in r.items():
   s=str(v);ck(len(s)<=96,'rational string cap');u[i,j]=s
 return u
def topology():
 f=[];f6=[]
 for i in range(0,32,2):
  for j in range(0,4,2):
   for tri in (((i,j),(i+2,j),(i+2,j+2)),((i,j),(i+2,j+2),(i,j+2))):
    c=[5*a+b for a,b in tri];mid=[5*((tri[a][0]+tri[b][0])//2)+(tri[a][1]+tri[b][1])//2 for a,b in ED]
    f.append(c);f6.append(c+mid)
 return np.array(f),np.array(f6)
TRI,FACE=topology()
def uv(i,k):return (F(k//5-2*i,2),F(k%5,4))
def bary(verts,x,y):
 (a,b),(c,d),(e,f)=verts;det=(c-a)*(f-b)-(e-a)*(d-b);ck(det>0,'canonical CCW')
 u=((x-a)*(f-b)-(e-a)*(y-b))/det;v=((c-a)*(y-b)-(x-a)*(d-b))/det
 return (1-u-v,u,v)
def basis(l):
 return tuple([v*(2*v-1) for v in l]+[4*l[a]*l[b] for a,b in ED])
def basis_dx(verts,x,y):
 l=bary(verts,x,y);a=bary(verts,x+1,y);d=tuple(v-w for v,w in zip(a,l))
 return tuple([(4*v-1)*w for v,w in zip(l,d)]+[4*(d[k]*l[j]+l[k]*d[j]) for k,j in ED])
def xirow(i,x):
 terms={};ranges=[]
 for face in FACE[4*i:4*i+4]:
  vs=[uv(i,int(k)) for k in face[:3]];ys=[]
  for a,b in ED:
   sx,sy=vs[a];ex,ey=vs[b]
   if min(sx,ex)<=x<=max(sx,ex):
    if sx==ex:
     if x==sx:ys.extend([sy,ey])
    else:ys.append(sy+(ey-sy)*(x-sx)/(ex-sx))
  if not ys:continue
  a,b=min(ys),max(ys)
  if a==b:continue
  ranges.append((a,b))
  p0,p1,p2=[basis(bary(vs,x,y)) for y in (a,(a+b)/2,b)]
  for j,k in enumerate(face):
   w=(b-a)*(p0[j]+4*p1[j]+p2[j])/6
   if w:rowadd(terms,{int(k):w},F(1))
 ranges.sort();ck(ranges and ranges[0][0]==0 and ranges[-1][1]==1 and all(ranges[j][1]==ranges[j+1][0] for j in range(len(ranges)-1)),'width partition')
 ck(sum(terms.values(),ZERO)==1,'partition unity')
 return terms
def integral():
 A=[xirow(i,x) for i in range(16) for x in Q]
 fifth=[xirow(i,F(1,2)) for i in range(16)]
 for i in range(15):ck(xirow(i,F(1))==xirow(i+1,ZERO),'cell mean continuity')
 # independently reconstruct width row with cubic Lagrange interpolation at fifth xi
 for i,row in enumerate(fifth):
  test={}
  for j,x in enumerate(Q):
   l=F(1)
   for z in Q:
    if z!=x:l*= (F(1,2)-z)/(x-z)
   rowadd(test,A[4*i+j],l)
  ck(test==row,'independent fifth row interpolation')
 # axial polynomial coefficients known; exact independent one-dimensional P2 integral
 vals={k:F((k//5)**2+2*(k//5)-7) for k in range(N)}
 for i in range(16):
  u=[vals[5*(2*i+j)] for j in (0,1,2)]
  for j,x in enumerate(Q):ck(dotq(A[4*i+j],vals)==(1-x)*(1-2*x)*u[0]+4*x*(1-x)*u[1]+x*(2*x-1)*u[2],'axial P2 width mean')
 return A,fifth
def clamps():
 Cx=[{k:F(1)} for k in range(5)];add=[]
 for f in FACE[:4]:
  vs=[uv(0,int(k)) for k in f[:3]];loc=[v for v in vs if v[0]==0]
  if len(loc)==2:
   for x,y in loc:
    d=basis_dx(vs,x,y);add.append({int(k):v for k,v in zip(f,d) if v})
 ck(len(add)==4,'clamp derivative rows')
 return Cx,Cx+add
def rref(rows):
 # Exact sparse, row-echelon then backwards elimination, never float.
 piv={};keys=[]
 for r in rows:
  a=dict(r)
  while a:
   k=min(a)
   if k in piv:rowadd(a,piv[k],-a[k])
   else:
    v=a[k];piv[k]={j:z/v for j,z in a.items()};keys.append(k);break
 keys.sort()
 for i in reversed(keys):
  for j in keys:
   if j>=i:break
   if i in piv[j]:rowadd(piv[j],piv[i],-piv[j][i])
 free=[k for k in range(N) if k not in piv];ns=[]
 for k in free:
  v={k:F(1)}
  for j in keys:
   if k in piv[j]:v[j]=-piv[j][k]
  ns.append(v)
 ck(all(dotq(a,b)==0 for a in rows for b in ns),'exact null products')
 ck(len(ns)+len(keys)==N and len(set(keys))==len(keys),'rref dimensions')
 return keys,ns
def qrcheck(rows,piv,ns):
 a=dense(rows);B=dense(ns).T
 s=np.linalg.svd(a,compute_uv=False);rank=int(np.sum(s>s[0]*1e-10));ck(rank==len(piv),'independent SVD rank')
 Qr,R=np.linalg.qr(B,mode='reduced')
 ck(np.min(np.abs(np.diag(R)))>1e-12 and maxi(Qr.T@Qr-np.eye(len(ns)))<=1e-10,'null QR rank/ortho')
 ck(maxi(a@Qr)<=1e-10,'floating null residual')
 return Qr,s
def hats(A,B,CX,CZ):
 cols=[];meta=[]
 for k in range(2,17):
  for pindex in range(2):
   v={}
   for a in range(N):
    u=F(a//5,2);eta=F(a%5,2)-1
    au=max(ZERO,1-abs(u-k))
    p=eta if pindex==0 else abs(eta)-F(1,2)
    if au*p:v[a]=au*p
   ck(v and all(dotq(r,v)==0 for r in A+B+CX+CZ),'hat exact null')
   cols.append(v);meta.append((k,pindex))
 H=dense(cols).T
 out=np.zeros((N,3,NMOD))
 for j,v in enumerate(H.T):out[:,0,2*j]=v;out[:,2,2*j+1]=v
 out=out.reshape(D,NMOD);ck(np.linalg.matrix_rank(out,tol=1e-10)==NMOD,'hat rank')
 # Scalar perfect zero mean, odd/even reflection and actual-width load positive control.
 for j,v in enumerate(H.T):
  k,p=meta[j];ck(np.array_equal(v[PERM],(-1 if p==0 else 1)*v),'hat parity')
 ck(all(dotq(r,{j:F(1) for j in range(N)})==1 for r in A),'nonzero width control')
 # exact integral p^2 for eta uniform [-1,1] (odd=1/3, even=1/12)
 for which,expected in ((0,F(1,3)),(1,F(1,12))):
  total=ZERO
  for a,b in ((F(-1),ZERO),(ZERO,F(1))):
   fun=lambda z:(z if which==0 else abs(z)-F(1,2))**2
   total+=(b-a)*(fun(a)+4*fun((a+b)/2)+fun(b))/12
  ck(total==expected and total>0,'nonuniform material load control')
 # slope-negative with vanishing clamp positions, derivative must reject
 v={k:F(k//5,2) for k in range(N) if k//5};ck(any(dotq(r,v) for r in CZ),'clamp slope control')
 wrong=out[:,0].reshape(N,3)[PERM]*SIGN
 ck(np.array_equal(wrong,-out[:,0].reshape(N,3)),'odd reflect control')
 ck(not np.array_equal(wrong,out[:,0].reshape(N,3)),'wrong reflect sign negative')
 return out/np.linalg.norm(out,axis=0)
def apply(Q,v):return Q@(Q.T@v)
def refl(v):return v[PERM]*SIGN
def bases():
 A,fifth=integral();AR=[permrow(r) for r in A];B5=[permrow(r) for r in fifth]
 cx,cz=clamps();cxr=[permrow(r) for r in cx];czr=[permrow(r) for r in cz]
 rowsets={'clamp_x':cx,'clamp_z':cz,'common_x':cx+cxr,'common_z':cz+czr,
 'zero_x':A+cx,'zero_z':A+cz,'both_x':A+AR+cx+cxr,'both_z':A+AR+cz+czr}
 data={};q={}
 for name,rows in rowsets.items():
  p,n=rref(rows);Qn,s=qrcheck(rows,p,n)
  if name.startswith(('zero','both')):
   rr=fifth+(B5 if name.startswith('both') else [])
   ck(all(dotq(r,v)==0 for r in rr for v in n),'exact fifth null '+name)
  data[name+'_rref_piv']=np.asarray(p,dtype=np.int64)
  data[name+'_rational_null']=matrixstr(n)
  data[name+'_svd']=s
  data[name+'_Q']=Qn;q[name]=Qn
 # Exact scalar constraints; no float reconstruction as authoritative.
 data.update(A_rational=matrixstr(A),A_ref_rational=matrixstr(AR),A_fifth_rational=matrixstr(fifth),
             Cx_rational=matrixstr(cx),Cz_rational=matrixstr(cz),A=dense(A),Aref=dense(AR),Cx=dense(cx),Cz=dense(cz))
 H=hats(A,AR,cx+cxr,cz+czr);data['hats']=H
 # Full actual C in exact unnormalized chart coordinates
 C=[]
 for j in range(5):
  for a in range(3):
   v=np.zeros((N,3));v[j,a]=1;C.append(v.ravel())
 for r in cz[5:]:
  v=np.zeros((N,3))
  for k,z in r.items():v[k,2]=float(z)
  C.append(v.ravel())
 data['C_expected']=np.array(C)
 return data,q
def byaxis(qx,qz,v,with_y=False):
 out=np.zeros_like(v)
 out[:,0]=apply(qx,v[:,0]);out[:,2]=apply(qz,v[:,2])
 if with_y:out[:,1]=apply(qx,v[:,1])
 return out
def calc_forces(data,q,p,parts):
 # No geometry changes: vectors of virtual coordinates only.
 xx=p[::5,0];ck(np.all(np.diff(xx)>0),'monotone saved physical x')
 X=np.maximum(0.,(p[:,0]-xx[2])/(xx[-1]-xx[2]))
 eta=np.tile(np.linspace(-1.,1.,5),33)
 ss=[]
 for f in (X**2,X**2*(1-X)**2):
  for t in (eta,eta*eta-1/3):
   for axis in (0,2):
    y=np.zeros((N,3));y[:,axis]=f*t;ss.append(y)
 sm=np.array(ss).reshape(NSMOOTH,N,3)
 ck(maxi(sm[:,:15])==0,'smooth virtual clamp first cell')
 sm/=np.linalg.norm(sm.reshape(NSMOOTH,D),axis=1)[:,None,None]
 sms=np.array([byaxis(q['both_x'],q['both_z'],s) for s in sm])
 data['smooth']=sm;data['smooth_projected']=sms
 data['smooth_mean']=np.einsum('ij,kja->kia',data['A'],sm)
 data['smooth_mean_ref']=np.einsum('ij,kja->kia',data['Aref'],sm)
 data['smooth_change']=sm-sms
 for tag in ARMS:
  gs=parts[tag]
  for k in COMP:
   g=gs[k];arr(g,(N,3),tag+k)
   old=byaxis(q['clamp_x'],q['clamp_z'],g,True)
   common=byaxis(q['common_x'],q['common_z'],g,True)
   z=byaxis(q['zero_x'],q['zero_z'],g)
   both=byaxis(q['both_x'],q['both_z'],g)
   eo=.5*(both+refl(both));oo=.5*(both-refl(both))
   h= data['hats'].T@g.ravel()
   vsm=sm.reshape(NSMOOTH,D)@g.ravel();vps=sms.reshape(NSMOOTH,D)@g.ravel()
   ck(near(both,eo+oo,1e-18) and abs(float(eo.ravel()@oo.ravel()))<=1e-12*max(1e-24,norm(both)**2),'mirror orthogonal')
   ck(near(byaxis(q['both_x'],q['both_z'],refl(g)),refl(both),1e-13),'common reflected null equivariance')
   ck(near(byaxis(q['common_x'],q['common_z'],refl(g),True),refl(common),1e-13),'common clamp equivariance')
   ck(abs(norm(common)**2-norm(both)**2-norm(common-both)**2)<=1e-9*max(1e-24,norm(common)**2),'common decomposition')
   for key,val in [('actual_free',old),('common_free',common),('zero_actual',z),('zero_common',both),('common_residual',common-both),('even',eo),('odd',oo),('hats_work',h),('smooth_work',vsm),('smooth_projected_work',vps)]:
    data[f'{tag}_{k}_{key}']=val
 return data
MET=('actual_free','common_free','zero_actual','zero_common','common_residual','even','odd','hats_work','smooth_work','smooth_projected_work')
def mm(v,W):
 return {'l2_N':norm(v),'l2_W':norm(v)/W,'maxabs_N':maxi(v),'maxabs_W':maxi(v)/W}
def scalar(x):
 ck(type(x) in (int,float) and math.isfinite(x),'scalar')
 return float(x)
def tree(z):
 if type(z) is dict:
  ck(all(type(k) is str for k in z),'json key')
  for v in z.values():tree(v)
 elif type(z) is list:
  for v in z:tree(v)
 elif type(z) in (float,int):ck(math.isfinite(z),'json finite')
 else:ck(type(z) is bool or type(z) is str,'json leaf')
def expected_summarykeys():
 return {f'{a}_{k}_{m}' for a in ARMS for k in COMP for m in MET}|{'smooth_change','smooth_mean','smooth_mean_ref'}
def summarize(raw,W):
 ck(type(raw) is dict and set(raw)==expected_summarykeys(),'summary keys')
 W=scalar(W);ck(W>0,'positive weight')
 z={}
 for a in ARMS:
  out={}
  for k in COMP:
   entry={}
   for key in MET:
    sh=(NMOD,) if key=='hats_work' else (NSMOOTH,) if key in ('smooth_work','smooth_projected_work') else (N,3)
    x=arr(raw[f'{a}_{k}_{key}'],sh,'summary '+a+k+key)
    entry[key]=mm(x,W)
    if key in ('hats_work','smooth_work','smooth_projected_work'):entry[key]['signed_N']=x.tolist()
    if key in ('zero_actual','zero_common','even','odd'):entry[key]['axis_l2_N']=np.linalg.norm(x,axis=0).tolist()
   out[k]=entry
  full=out['total'];num=full['zero_common']['l2_N'];den=full['actual_free']['l2_N'];dc=full['common_free']['l2_N']
  ck(den>0 and dc>0,'nonzero denominators')
  out['screen']={'full_squared_fraction':(num/den)**2,'common_squared_fraction':(num/dc)**2,
  'over_old_residual_tolerance':bool(num/W>1e-4),
  'majority_full_diagnostic':bool((num/den)**2>=.5),'majority_common_diagnostic':bool((num/dc)**2>=.5)}
  z[a]=out
 for k,sh in [('smooth_change',(NSMOOTH,N,3)),('smooth_mean',(NSMOOTH,64,3)),('smooth_mean_ref',(NSMOOTH,64,3))]:
  x=arr(raw[k],sh,k);z[k+'_maxabs']=maxi(x);z[k+'_per_mode_l2']=[norm(v) for v in x]
 tree(z);ck(json.loads(json.dumps(z,allow_nan=False))==z,'summary JSON roundtrip')
 return z
def synthetic_preflight(data,q):
 # All report fields actual shapes; whole report preflight, not just scalar.
 x={}
 for a in ARMS:
  for k in COMP:
   for m in MET:
    sh=(NMOD,) if m=='hats_work' else (NSMOOTH,) if m in ('smooth_work','smooth_projected_work') else (N,3)
    x[f'{a}_{k}_{m}']=np.ones(sh,dtype=float)
 x['smooth_change']=np.zeros((NSMOOTH,N,3));x['smooth_mean']=np.zeros((NSMOOTH,64,3));x['smooth_mean_ref']=x['smooth_mean'].copy()
 orig=summarize(x,W)
 bad=[{**x,'extra':1},{k:v for k,v in x.items() if k!='old_total_actual_free'},
      {**x,'old_mem_actual_free':np.ones((3,N))},{**x,'old_mem_actual_free':np.full((N,3),np.nan)},
      {**x,'old_mem_actual_free':np.ones((N,3),bool)},{**x,'old_mem_hats_work':np.ones((NMOD,1))},
      {**x,'old_total_actual_free':np.zeros((N,3))},{**x,'smooth_mean':[0]}]
 rejects=0
 for y in bad:
  try:summarize(y,W)
  except (ValueError,TypeError):rejects+=1
  else:raise ValueError('summary malformed accepted')
 for badw in (-1.,float('nan'),True,[W]):
  try:summarize(x,badw)
  except (ValueError,TypeError):rejects+=1
  else:raise ValueError('weight malformed accepted')
 # Controlled reflection in actual common null (hat material amplitudes).
 h=data['hats'][:,0].reshape(N,3);v=byaxis(q['both_x'],q['both_z'],h)
 ck(near(v,h,1e-10),'hat null projection');ck(near(refl(v),-v,1e-10),'odd exact control')
 even=data['hats'][:,2].reshape(N,3);u=byaxis(q['both_x'],q['both_z'],even)
 ck(near(u,even,1e-10) and near(refl(u),u,1e-10),'even control')
 return {'summary_negatives_rejected':rejects,'hat_columns':NMOD,'null_ranks':{k:int(v.shape[1]) for k,v in q.items()},'width_integral_fifth_exact':True,'manufactured_nonuniform_load':True}
def loadactual(data,q):
 with np.load(RDIR/'actual/raw.npz',allow_pickle=False) as h:A={k:h[k] for k in h.files}
 rec=json.loads((RDIR/'actual/raw-receipt.json').read_text())
 ck(set(A)==set(rec['arrays']),'raw receipt key match')
 for k,v in A.items():
  e=rec['arrays'][k];ck(list(v.shape)==e['shape'] and v.dtype.str==e['dtype'] and ba(v)==e['sha256'],'receipt array '+k)
 with np.load(GDIR/'actual/arrays.npz',allow_pickle=False) as Z:
  ck(np.array_equal(Z['last_P'],A['P']) and np.array_equal(Z['last_rho'],A['rho']) and np.array_equal(Z['old_d'],A['old_d']),'G1 exact source identity')
  ck(np.array_equal(Z['r'],A['r']) and np.array_equal(Z['f3'],A['f']) and np.array_equal(Z['f6'],A['f6']),'G1 exact material identity')
 p=arr(A['P'],(N,3),'P');r=arr(A['r'],(N,2),'r')
 ck(np.array_equal(A['f'],TRI) and np.array_equal(A['f6'],FACE),'exact topology')
 rr=r.reshape(33,5,2);pp=p.reshape(33,5,3)
 ck(np.array_equal(rr[:,:,0],np.broadcast_to(rr[:,0:1,0],(33,5))) and np.all(np.diff(rr[:,0,0])>0),'saved axis')
 ck(np.array_equal(rr[:,:,1],np.broadcast_to(rr[0:1,:,1],(33,5))) and rr[0,0,1]==-rr[0,4,1] and rr[0,2,1]==0,'exact coarse width symmetry')
 ck(np.array_equal(pp[:,:,0],np.broadcast_to(pp[:,0:1,0],(33,5))) and np.array_equal(pp[:,:,2],np.broadcast_to(pp[:,0:1,2],(33,5))) and np.array_equal(p[:,1],r[:,1]),'G1 product representation')
 # Rounded integer half-grid nodes are not authoritative affine corner maps.
 corners=FACE[:,:3];mm=[]
 for e,(j,k) in enumerate(ED):mm.append(maxi(r[FACE[:,3+e]]-.5*(r[FACE[:,j]]+r[FACE[:,k]])))
 ck(max(mm)<=1e-15,'rounded material midpoint proxy')
 cs=arr(A['clamp'],(19,D),'clamp');ce=data['C_expected'];ce=ce/np.linalg.norm(ce,axis=1)[:,None]
 qa=np.linalg.qr(cs.T)[0];qb=np.linalg.qr(ce.T)[0]
 ck(np.linalg.matrix_rank(cs,tol=1e-10)==19 and np.linalg.matrix_rank(ce,tol=1e-10)==19 and maxi(qa@qa.T-qb@qb.T)<=1e-10,'actual clamp row-space equivalence')
 gdata={}
 for a in ARMS:
  src={k:arr(A[a+'_g_'+k],(N,3),'source '+a+k) for k in COMP[:4]}
  src['bending']=src['volume']+src['edge'];src['total']=sum([src[k] for k in COMP[:4]])
  ck(near(src['total'],A[a+'_g'],1e-18),'stored component sum')
  gs=src['total'].ravel();projected=gs-qa@(qa.T@gs);free=byaxis(q['clamp_x'],q['clamp_z'],src['total'],True)
  ev=json.loads((RDIR/'actual/evidence.json').read_text())['summary'][a]['full']
  ck(near(projected,free.ravel(),1e-13) and abs(norm(projected)/W-ev['l2_W'])<=1e-10,'baseline readback')
  gdata[a]=src
  for tag,mat in [('volume','Jv16'),('edge','Jj16')]:
   J=arr(A[mat],(420,D),mat);m=arr(A['m_old' if a=='old' else 'm_new'],(420,),a+'moment')
   work=m@(J@data['hats']);expected=data['hats'].T@src[tag].ravel()
   ck(near(work,expected,1e-14,1e-8),'saved J directional work '+a+tag)
   data[f'{a}_{tag}_J_work']=work
 data['P']=p;data['r']=r;data['f3']=TRI;data['f6']=FACE;data['mirror_perm']=PERM
 data['rounded_midpoint_error']=np.array(mm);data['reflection_error']=np.array([maxi(p-refl(p))])
 ck(data['reflection_error'][0]<=1e-15,'rounded shape mirror bound')
 return p,gdata
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-sha',required=True);args=ap.parse_args()
 for p,h in PIN.items():ck(sha(p)==h,'frozen '+str(p))
 source=sha(Path(__file__));ck(source==args.source_sha,'source SHA')
 start=time.monotonic();cpu=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False)
 state='PREFLIGHT'
 def budget():ck(time.monotonic()-start<27,'internal wall budget')
 try:
  data,q=bases();pre=synthetic_preflight(data,q);budget()
  safe_json(out,'preflight.json',{'passed':True,'source_sha256':source,'plan_sha256':PLAN,**pre})
  state='ACTUAL_READBACK'
  safe_json(out,'actual-start.json',{'status':state,'source_sha256':source,'plan_sha256':PLAN,'prior_HOLD_preserved':True})
  p,parts=loadactual(data,q);budget()
  for a in ARMS:
   for k in COMP:data[f'{a}_{k}_input']=parts[a][k]
  calc_forces(data,q,p,parts);budget()
  # Atomic raw receipt BEFORE aggregate/selection; no prior dataset writes.
  path=out/'raw.npz';tmp=out/'raw.npz.tmp'
  with tmp.open('xb') as f:np.savez(f,**data);f.flush();os.fsync(f.fileno())
  os.replace(tmp,path)
  manifest={k:{'shape':list(v.shape),'dtype':v.dtype.str,'sha256':ba(v)} for k,v in data.items()}
  safe_json(out,'raw-receipt.json',{'state':'RAW_PRESERVED_BEFORE_SUMMARY','source_sha256':source,'plan_sha256':PLAN,'raw_file_sha256':sha(path),'inputs':{str(p.relative_to(ROOT)):h for p,h in PIN.items()},'arrays':manifest})
  state='RAW_PRESERVED';budget()
  # Reload exactly once saved data; no recomputation.
  with np.load(path,allow_pickle=False) as a:
   for k,v in manifest.items():ck(list(a[k].shape)==v['shape'] and a[k].dtype.str==v['dtype'] and ba(a[k])==v['sha256'],'output receipt '+k)
   sl={k:a[k] for k in expected_summarykeys()}
  result=summarize(sl,W);budget()
  safe_json(out,'evidence.json',{'status':'READONLY_DIAGNOSTIC_COMPLETE__FULL_EQUILIBRIUM_HOLD','summary':result,'preflight':pre,'source_sha256':source,'plan_sha256':PLAN,'raw_receipt_sha256':sha(out/'raw-receipt.json'),'scope':'virtual work of saved gradients only; true smooth G1 width-zero first variation analytical zero in this surrogate; C0 P2 discrete tests are not physical deformations','prior_HOLD_preserved':True,'wall_s':time.monotonic()-start,'cpu_s':time.process_time()-cpu,'RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
  print('COMPLETE',time.monotonic()-start)
 except Exception as e:
  safe_json(out,'failure.json',{'status':'HOLD','stage':state,'error':str(e),'source_sha256':source,'plan_sha256':PLAN,'raw_preserved':(out/'raw.npz').exists(),'elapsed_s':time.monotonic()-start})
  raise
if __name__=='__main__':main()
