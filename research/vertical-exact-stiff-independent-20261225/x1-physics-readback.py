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

ck(sha(X1/'exact.py')=='72774a7744b73731953a821b24bd87e63c6f56b1c52815edde3e7fe5461567a4','X1 source')
def cross(a,b):
 a=a.reshape(*a.shape[:-1],34,2);b=b.reshape(*b.shape[:-1],34,2);return (a[...,0]*b[...,1]-a[...,1]*b[...,0]).sum(-1)
def terms(x):
 x=x.reshape(-1,34,2)[:,ids]
 a=np.einsum('qi,bnia->bnqa',d,x);b=np.einsum('qi,bnia->bnqa',dd,x);ell=np.linalg.norm(a,axis=-1);n=np.stack([-a[...,1],a[...,0]],axis=-1)/ell[...,None]
 return a,b,ell,(n*b).sum(-1)
def du(X0,X1):
 aa,bb,e0,k0=terms(X0);a1,b1,e1,k1=terms(X1)
 dx=(X1-X0).reshape(-1,34,2)[:,ids]
 da=np.einsum('qi,bnia->bnqa',d,dx);dv=np.einsum('qi,bnia->bnqa',p,dx)
 dl=((a1+aa)*da).sum(-1)/(e1+e0)
 return np.stack([.5*Y*np.einsum('bnq,q->b',dl*(e1+e0-2),q),.5*B*np.einsum('bnq,q->b',(k1-k0)*(k1+k0),q),-Q*np.einsum('bnq,q->b',dv[...,1],q)],axis=-1)
def bez(x):
 x=np.asarray(x).reshape(*np.shape(x)[:-1],34,2);z=x[...,ids,:]
 p0,m0,p1,m1=[z[...,j,:] for j in range(4)]
 ac=np.stack([m0/H,(3*(p1-p0)-m0-m1)/H,m1/H],axis=-2)
 bc=2*np.diff(ac,axis=-2)/H
 pc=np.stack([p0,p0+m0/3,p1-m1/3,p1],axis=-2)
 return ac,bc,pc
def rowmax(a):return np.max(np.abs(a).sum(axis=-1),axis=(1,2))
def norm2max(a):return np.max(np.sqrt(np.sum(a*a,axis=-1)),axis=(1,2))
G=np.zeros((34,2))
for rr in ids:G[rr,1]-=Q*(q@p)
G=G.ravel()
tr=np.zeros((34,2,2));tr[::2]=np.eye(2);tr=tr.reshape(68,2)
V1=np.load(V/'actual/V0-raw.npz',allow_pickle=False);ix=np.arange(306).reshape(34,3,3)[:,0,:][:,[0,2]].ravel()
Kref=V1['n16_q32_H'][np.ix_(ix,ix)];Mref=V1['n16_q32_M'][np.ix_(ix,ix)]
rows={};hashes={};basisref=None
def intsin(z):
 a=np.zeros_like(z);np.divide(2*np.sin(z/2)**2,z,out=a,where=z!=0);return a
for hz,ar in [(384,0),(384,60),(768,60),(1536,60)]:
 tag=f'hz{hz}_A{ar}um';fn=X1/'actual'/(tag+'.npz');z=np.load(fn,allow_pickle=False);hashes[tag]=sha(fn)
 r=json.loads((X1/'actual'/(tag+'-receipt.json')).read_text())
 ck(r['sha256']==hashes[tag] and r['source_sha256']==sha(X1/'exact.py'),'raw pin')
 ck(all(arrsha(z[k])==m['sha256'] for k,m in r['arrays'].items()),'raw arrays')
 nt=hz//2;X=z['X'];v=z['V'];y=z['Y'];u=z['U'];fm=z['F'];ym=z['Ymid'];gm=z['Gmid'];sup=z['support_avg'];E=z['E'];led=z['ledger'];T=z['Phi'];w0=z['omega'];M=z['M'];K=z['K0'];b=z['base'];ff=z['free']
 if basisref is None:basisref=(T,w0,M,K,b,ff)
 else:ck(all(np.array_equal(q0,q1) for q0,q1 in zip(basisref,(T,w0,M,K,b,ff))),'common basis')
 MT=M@T;KT=K@T;w2=w0*w0;theta=w0/hz;qmid=b+ym@T.T
 gf=np.concatenate([force_batch(X[i:i+48]) for i in range(0,len(X),48)])
 gm2=np.concatenate([force_batch(qmid[i:i+48]) for i in range(0,len(qmid),48)])
 ed=np.concatenate([du(X[i:min(i+48,nt)],X[i+1:min(i+48,nt)+1]) for i in range(0,nt,48)])
 ft=(gm-ym@KT.T)@T;ftq=(gm2-ym@KT.T)@T
 residual=(fm-ft)@MT.T;residq=(fm-ftq)@MT.T
 raw_res=np.linalg.norm(residual[:,ff],axis=1)
 raw_scale=np.maximum(W,np.linalg.norm(gm[:,ff],axis=1));raw_scale=np.maximum(raw_scale,np.linalg.norm(((ym*w2+fm)@MT.T)[:,ff],axis=1))
 ck(np.max(raw_res/raw_scale)<=1.00001e-8,'mid force')
 fstart=(gf[:-1]-(y[:-1]@KT.T))@T;fend=(gf[1:]-(y[1:]@KT.T))@T
 # Exact trigonometric integrals for first/second moments from immutable modal paths.
 sinc=np.sinc(theta/np.pi);ms=intsin(theta);eq=-fm/w2;Ac=y[:-1]-eq;Bc=u[:-1]/w0
 mean=eq+Ac*sinc+Bc*ms
 diff=theta[:,None]-theta[None,:];summ=theta[:,None]+theta[None,:]
 ICC=.5*(np.sinc(diff/np.pi)+np.sinc(summ/np.pi))
 ISS=.5*(np.sinc(diff/np.pi)-np.sinc(summ/np.pi));ICS=.5*(intsin(summ)-intsin(diff))
 gc=gm-ym@KT.T;AL=KT-MT*w2[None,:];rc=gc-fm@MT.T
 rr=mean@AL.T+rc;new_sup=rr.copy();new_sup[:,ff]=0
 gbar=mean@KT.T+gc;lin=(u[1:]-u[:-1])@MT.T*hz+gbar-new_sup
 JR=np.kron(np.eye(34),np.array([[0.,1.],[-1.,0.]]));ar0=AL.copy();ar0[ff]=0
 rc0=rc.copy();rc0[:,ff]=0;mn0=b+mean@T.T
 def avgtorque(A0,c0):
  coef=T.T@JR@A0;cmean=Ac*sinc+Bc*ms
  return cross(mn0,mean@A0.T+c0)+np.einsum('ti,ij,tj->t',Ac,coef*ICC,Ac)+np.einsum('ti,ij,tj->t',Bc,coef*ISS,Bc)+np.einsum('ti,ij,tj->t',Ac,(coef+coef.T)*ICS,Bc)-np.einsum('ti,ij,tj->t',cmean,coef,cmean)
 gt=avgtorque(KT,gc);rt=avgtorque(ar0,rc0);gt0=cross(mn0,np.broadcast_to(G,mn0.shape))
 ang=np.diff(cross(X,v@M.T))*hz+gt-rt
 dY=np.diff(y,axis=0);dK=.5*np.einsum('ti,ti->t',np.diff(u,axis=0),u[1:]+u[:-1]);pt=.5*(y[:-1]+y[1:])*w2
 defc=z['deltaU'].sum(1)-np.sum((pt+ft)*dY,axis=1);reswork=np.sum((ft-fm)*dY,axis=1)
 closure=dK+z['deltaU'].sum(1)-defc-reswork
 phyK=.5*np.einsum('ti,ij,tj->t',v,M,v)
 # Long-double independent numerical bounds, not a separate formal outward proof.
 ad,bd,pd=bez(T.T.astype(np.longdouble));ad0,bd0,pd0=bez(b[None,:].astype(np.longdouble))
 da=rowmax(ad);db=rowmax(bd);dp=rowmax(pd)
 center=-fm.astype(np.longdouble)/(w0.astype(np.longdouble)**2)
 rad=np.sqrt((y[:-1].astype(np.longdouble)-center)**2+(u[:-1].astype(np.longdouble)/w0.astype(np.longdouble))**2)
 env=np.abs(center)+rad
 delta=norm2max(ad0-np.array([0,1],dtype=np.longdouble))[0]+env@da
 curv=norm2max(bd0)[0]+env@db
 jac=delta+2*delta/(1-delta)+np.longdouble(.0002195)*curv/(1-delta)
 move=2*rad@dp;gap=(1-jac)*np.longdouble(min(.6/32,.05/2)/2)
 indep=np.stack([delta,curv,jac,move,gap],axis=1).astype(float);stored=z['geometry']
 margin=np.min(stored[:,:4]-indep[:,:4]);margin2=np.min(indep[:,4]-stored[:,4])
 ck(np.all(stored[:,:4]+1e-12>=indep[:,:4]) and np.all(stored[:,4]-1e-12<=indep[:,4]),'outward envelope compare')
 aa,bb,pp=bez(X);ddelt=float(norm2max(aa-np.array([0,1])).max());bbmax=float(norm2max(bb).max())
 jj=ddelt+2*ddelt/(1-ddelt)+.0002195*bbmax/(1-ddelt);ppstep=float(np.linalg.norm(np.diff(pp,axis=0),axis=-1).max());frame=np.arange(13)*hz//24
 ppframe=float(np.linalg.norm(np.diff(pp[frame],axis=0),axis=-1).max())
 ck(delta.max()<=.014 and jac.max()<1 and move.max()<.0125 and gap.min()>.000440 and ddelt<.014 and jj<1 and ppstep<.0125 and ppframe<.0125,'independent conservative numerical geometry')
 # independently integrate actual analytic path at all fixed time checkpoints (numerical quadrature, not new dynamics).
 tp,tw=leggauss(24);checkrows=[];checks=z['checkpoint_steps']
 for j in checks:
  ns=max(1,math.ceil(2*w0.max()/(2*math.pi)/hz))
  t=((np.arange(ns)[:,None]+(tp+1)/2)/ns/hz).ravel();wt=np.tile(tw/(2*ns),ns)
  tx=t[:,None]*w0
  yy=y[j]*np.cos(tx)+u[j]*np.sin(tx)/w0-fm[j]*2*(np.sin(tx/2)/w0)**2
  qx=b+yy@T.T;gfq=force_batch(qx);gq=wt@gfq
  tq=wt@cross(qx,gfq)
  imp=(u[j+1]-u[j])@MT.T*hz+gq-sup[j]
  tau=float((cross(X[j+1],M@v[j+1])-cross(X[j],M@v[j]))*hz+tq-rt[j])
  checkrows.append([mx(imp@tr),abs(tau),norm(imp[ff])])
 temporal=np.max(checkrows,axis=0)
 ck(temporal[0]<=1e-7*W and temporal[1]<=1e-7*W*L,'independent GL24 physical checkpoint balance')
 rows[tag]=dict(steps=nt,matrix_K0_V1_relative=norm(K-Kref)/norm(Kref),matrix_M_V1_max=mx(M-Mref),mass_orthonormal_max=mx(T.T@M@T-np.eye(len(w0))),
 modewise_relative_eigen_max=max(norm(KT[ff,i]-MT[ff,i]*w2[i])/max(norm(KT[ff,i]),norm(MT[ff,i]*w2[i])) for i in range(len(w0))),
 actual_mid_raw_force_N=mx(gm-gm2),force_root_relative_max=float(np.max(raw_res/raw_scale)),force_root_independent_Q32_N=float(np.linalg.norm(residq[:,ff],axis=1).max()),
 start_end_nonlinear_F_residual_N_numeric_max=max(float(np.linalg.norm(((fstart-fm)@MT.T)[:,ff],axis=1).max()),float(np.linalg.norm(((fend-fm)@MT.T)[:,ff],axis=1).max())),
 support_reconstruct_max_N=mx(new_sup-sup),analytic_free_force_max_N=float(np.linalg.norm(lin[:,ff],axis=1).max()),analytic_support_resultant_max_N=mx(lin@tr),analytic_angular_balance_max_Nm=mx(ang),
 internal_torque_max_Nm=mx(gt-gt0),ledger_torque_difference_Nm=mx(ang-led[:,5]),ledger_internal_torque_difference_Nm=mx(gt-gt0-led[:,7]),
 kinetic_phys_modal_max_diff_J=mx(E[:,3]-phyK),Q32_material_deltaU_max_error_J=mx(ed-z['deltaU']),ledger_closure_max_J=mx(closure),ledger_defect_max_diff_J=mx(defc-led[:,1]),
 geometry_independent_max=[float(indep[:,i].max()) for i in range(4)]+[float(indep[:,4].min())],geometry_enclosure_margin=[float(margin),float(margin2)],
 independent_endpoint_chord_delta_bound=ddelt,independent_endpoint_chord_jac_bound=jj,endpoint_step_m=ppstep,frame_chord_move_m=ppframe,
 independent_GL24_Q32_checkpoint_max_N_Nm_N=temporal.tolist(),independent_checkpoint_count=len(checks),
 stored_start_end_gradient=False)
print(json.dumps(dict(arms=rows,sha256=hashes,scope='All stored states read back; longdouble numerical geometry bound and GL24 Q32 checkpoint, not formal independent interval certification; no solver',wall_s=time.monotonic()-st,original_HOLD=True),sort_keys=True,indent=2,allow_nan=False))
