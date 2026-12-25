"""Independent saved-state V2a mathematical readback. No producer import, time integration, simulation or source writes."""
import json,hashlib,math,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, cholesky
from numpy.polynomial.legendre import leggauss
st=time.monotonic()
P=Path('loomcloth-vertical-finite-amplitude-private-20261225')
V=Path('loomcloth-vertical-gravity-mode-private-20261225')
X1=Path('loomcloth-vertical-exact-stiff-block-private-20261225')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ck(ok,msg):assert bool(ok),msg
def mx(x):return float(np.max(np.abs(x)))
def norm(x):return float(np.linalg.norm(x))
def arrsha(a):return hashlib.sha256(a.tobytes()).hexdigest()
ck(sha(X1/'PLAN.md')=='53e2fdd7f35f2656b56171f0bbc9db0b5af1e243589f755ce1bd0b85cdf45478','X1 plan')
ck(sha(P/'MANIFEST.sha256')=='d6afeb6d3d9d127e0c4cc703043260f7b72359ea88783f204773a39953be161d','V2 manifest')
for l in (P/'MANIFEST.sha256').read_text().splitlines():
 h,p=l.split('  ',1);ck(sha(P/p)==h,p)
ck(sha(V/'actual/V0-raw.npz')=='c934ee8dc1bf867796293d9dc71420db62040e7ed351699fea7c22b2de7252dd','V1 exact input')
L=.6;w=.05;sig=.1618;g=9.81;Y=98.07/.014;B=7.6e-6;Q=sig*g;W=Q*L*w;N=16;H=L/N;A=60e-6
ids=2*np.arange(N)[:,None]+np.arange(4)
def basis(t):
 t=np.asarray(t);return np.stack([(1+2*t)*(1-t)**2,t*(1-t)**2,t*t*(3-2*t),t*t*(t-1)],axis=-1)
def quadrature(ord):
 t,gq=leggauss(ord);t=(t+1)/2
 d=np.stack([6*t*(t-1),(1-t)*(1-3*t),6*t*(1-t),t*(3*t-2)],axis=-1)/H
 dd=np.stack([12*t-6,6*t-4,6-12*t,6*t-2],axis=-1)/H**2
 return basis(t),d,dd,gq*H*w/2
p,d,dd,q=quadrature(32)
# Derive forces from physical a,b: dl=unit(a) dot da; signed n=(-a_z,a_x)/ell.
def force_batch(X):
 x=X.reshape(-1,34,2)[:,ids]
 aa=np.einsum('qi,tnia->tnqa',d,x);bb=np.einsum('qi,tnia->tnqa',dd,x)
 el=np.linalg.norm(aa,axis=-1);ta=aa/el[...,None];nn=np.stack([-ta[...,1],ta[...,0]],axis=-1)
 k=(nn*bb).sum(-1)
 ga=Y*(el-1)[...,None]*ta-B*(k*(ta*bb).sum(-1)/el)[...,None]*nn
 gb=B*k[...,None]*nn
 f=np.einsum('qi,tnqa,q->tnia',d,ga,q)+np.einsum('qi,tnqa,q->tnia',dd,gb,q)
 f[...,1]-=Q*(q@p)[None,None,:]
 out=np.zeros((len(X),34,2))
 for j,row in enumerate(ids):
  out[:,row]+=f[:,j]
 return out.reshape(-1,68)

ck(sha(X1/'exact.py')=='72774a7744b73731953a821b24bd87e63c6f56b1c52815edde3e7fe5461567a4','actual X1 source')
ck(sha(X1/'actual/failure.json')=='e4031122542493ab208d4eb0586a4ba57b4734c96b56cdcac0e2b5786d90dc00','actual HOLD')
ck(sha(X1/'actual/temporal.json')=='38a85e9f7e560c39c8499050d67e9a1f76d6a1145eefaa68cf0a2cc5df50c687','actual temporal')
ts=np.arange(65)/64;els=np.minimum((ts*N).astype(int),N-1);frac=ts*N-els
probe=np.zeros((65,34));probe[np.arange(65)[:,None],ids[els]]=basis(frac)
data={};rows={};hashes={};total=0;arrays=0
for hz,ar in [(384,0),(384,60),(768,60),(1536,60)]:
 tag=f'hz{hz}_A{ar}um';a=X1/'actual';fn=a/(tag+'.npz');r=json.loads((a/(tag+'-receipt.json')).read_text())
 z=np.load(fn,allow_pickle=False);arrays+=len(z.files);hashes[tag]=sha(fn);ck(r['sha256']==hashes[tag] and r['source_sha256']==sha(X1/'exact.py') and r['plan_sha256']==sha(X1/'PLAN.md'),'receipt exact pins')
 ck(set(r['arrays'])==set(z.files) and all(list(z[k].shape)==m['shape'] and z[k].dtype.str==m['dtype'] and arrsha(z[k])==m['sha256'] and np.isfinite(z[k]).all() for k,m in r['arrays'].items()),'receipt array')
 nt=hz//2;total+=nt;X=z['X'];v=z['V'];y=z['Y'];u=z['U'];F=z['F'];ym=z['Ymid'];T=z['Phi'];w0=z['omega'];M=z['M'];K=z['K0'];b=z['base'];ff=z['free']
 ck(X.shape==(nt+1,68) and y.shape==(nt+1,65) and F.shape==(nt,65),'shape')
 ck(np.array_equal(X[:,~ff],np.broadcast_to(b[~ff],(nt+1,(~ff).sum()))) and not np.any(v[:,~ff]) and np.max(abs(T[~ff]))==0,'fixed')
 if ar:
  old=np.load(P/'actual'/f'n16_hz{hz}_A60um.npz',allow_pickle=False)
  Pp=np.einsum('pi,tia->tpa',probe,(X-b).reshape(-1,34,2));Vp=np.einsum('pi,tia->tpa',probe,v.reshape(-1,34,2));data[hz]=(Pp,Vp)
 else:old=np.load(P/'actual'/f'n16_hz{hz}_A0um.npz',allow_pickle=False)
 th=w0/hz;C=np.cos(th);S=np.sin(th)/w0;P0=2*(np.sin(th/2)/w0)**2
 ym2=y[:-1]*np.cos(th/2)+u[:-1]*np.sin(th/2)/w0-F*2*(np.sin(th/4)/w0)**2
 y2=y[:-1]*C+u[:-1]*S-F*P0
 u2=-w0*np.sin(th)*y[:-1]+C*u[:-1]-S*F
 recon=mx(b+y@T.T-X);vrecon=mx(u@T.T-v)
 rows[tag]=dict(steps=nt,initial_vs_old_V2_max_m=mx(X[0]-old['X'][0]),modal_position_error=mx(y2-y[1:]),modal_velocity_error=mx(u2-u[1:]),modal_half_error=mx(ym2-ym),position_recon_m=recon,velocity_recon_mps=vrecon,mid_root_max_N=float(np.linalg.norm(((F-(z['Gmid']-ym@(K@T).T)@T)@(M@T).T)[:,ff],axis=1).max()),old_energy_relative_drift=float(mx(z['E'].sum(1)-z['E'][0].sum())/z['E'][0].sum()) if ar else 0.,geom_bounds=[float(z['geometry'][:,i].max()) for i in range(4)]+[float(z['geometry'][:,4].min())],raw_start_end_true_G_saved=any(k in z.files for k in ('Gstart','Gend')))
scale=np.array([A,A*A/L,A*2*np.pi*.7771067741482,A*A/L*(np.pi/(2*L))*np.sqrt(Y/sig)])
def dif(a,b,h):
 x0,v0=data[a];x1,v1=data[b];d=x0[::a//h]-x1[::b//h];dv=v0[::a//h]-v1[::b//h]
 return np.r_[np.max(abs(d),axis=(0,1)),np.max(abs(dv),axis=(0,1))]/scale
f0=dif(384,768,384);f1=dif(768,1536,384);f2=dif(768,1536,768);r0=f0/f1
ref=json.loads((X1/'actual/temporal.json').read_text())
for val,key in [(f0,'coarse_mid'),(f1,'mid_fine'),(f2,'fine_pair_all_768Hz_shared'),(r0,'ratios')]:ck(mx(val-np.array(ref[key]))<1e-10,key)
ck(np.all(f1<=ref['limit']) and np.all(f2<=ref['limit']) and not np.all((r0>=2.5)&(r0<=5.5)),'unchanged order HOLD')
print(json.dumps(dict(steps=total,arrays=arrays,sha256=hashes,coarse_mid=f0.tolist(),fine_old=f1.tolist(),fine_all=f2.tolist(),ratios=r0.tolist(),arms=rows,actual_HOLD=True,scope='readback only, no simulation',wall_s=time.monotonic()-st),sort_keys=True,indent=2,allow_nan=False))
