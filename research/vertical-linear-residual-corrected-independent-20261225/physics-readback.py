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


C=Path("loomcloth-vertical-linear-residual-corrected-private-20261225")
ck(sha(C/'x2c.py')=='3e4bea994d6e6151f02b2cd1ca8985658c24b6bbc0d10338c0c52c1e28638b1f','source')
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

# Source binary Hermite coefficients reconstructed, full independent LD local force projection from saved modal coordinates.
t16,v16=leggauss(16);t16=(t16+1)/2;v16=v16*H*w/2
p16=np.stack((2*t16**3-3*t16*t16+1,t16**3-2*t16*t16+t16,-2*t16**3+3*t16*t16,t16**3-t16*t16),axis=1)
d16=np.stack((6*t16*t16-6*t16,3*t16*t16-4*t16+1,-6*t16*t16+6*t16,3*t16*t16-2*t16),axis=1)/H
dd16=np.stack((12*t16-6,6*t16-4,-12*t16+6,6*t16-2),axis=1)/H**2
g16=np.zeros((34,2))
np.add.at(g16[:,1],ids,np.broadcast_to(-Q*(v16@p16),(N,4)));g16=g16.ravel()
def stable_force(y,T,K,b):
 ld=np.longdouble;D=d16.astype(ld);DD=dd16.astype(ld);ww=v16.astype(ld);TT=T.astype(ld);KK=K.astype(ld)
 a0=D@b.astype(ld).reshape(34,2)[ids];b0=DD@b.astype(ld).reshape(34,2)[ids];yy=y.astype(ld)
 xx=(yy@TT.T).reshape(-1,34,2)[:,ids];aa=a0+np.einsum('qi,bnia->bnqa',D,xx);bb=b0+np.einsum('qi,bnia->bnqa',DD,xx)
 ll=np.sqrt((aa*aa).sum(-1));tt=aa/ll[...,None];nn=np.stack([-tt[...,1],tt[...,0]],axis=-1);cur=(nn*bb).sum(-1);tb=(tt*bb).sum(-1)
 ga=ld(Y)*(ll-1)[...,None]*tt-ld(B)*(cur*tb/ll)[...,None]*nn;gb=ld(B)*cur[...,None]*nn
 loc=np.einsum('qi,bnqa,q->bnia',D,ga,ww)+np.einsum('qi,bnqa,q->bnia',DD,gb,ww)
 G=np.broadcast_to(g16.astype(ld),(len(y),68)).copy().reshape(-1,34,2)
 for j,row in enumerate(ids):G[:,row]+=loc[:,j]
 G=G.reshape(-1,68);F=(G-yy@(KK@TT).T)@TT
 return np.asarray(F,float),np.asarray(G,float)
def qker(w,t,h):
 x=w*t;z=x*x
 ser=sum(((-1)**i)*z**i/math.factorial(2*i+3) for i in range(7))
 return np.where(abs(x)<=.1,t**3/h*ser,(t/h)*(1-np.sinc(x/np.pi))/(w*w))
def cmean(x):return np.sinc(x/np.pi)
def taumeans(theta):
 a=np.abs(theta)<=.1;z=theta**2
 tc=np.where(a,sum(((-1)**k)*z**k/(math.factorial(2*k)*(2*k+2)) for k in range(7)),np.sinc(theta/np.pi)-2*(np.sin(theta/2)/theta)**2)
 ts=np.where(a,theta*sum(((-1)**k)*z**k/(math.factorial(2*k+1)*(2*k+3)) for k in range(7)),(np.sinc(theta/np.pi)-np.cos(theta))/theta)
 return tc,ts
def path_y(w,t,h,y,u,f0,df):
 theta=t*w;return y*np.cos(theta)+u*t*np.sinc(theta/np.pi)-f0*(2*np.sin(theta/2)**2/(w*w))-df*qker(w,t,h)
data={};allF={};rows={};hashes={}
for hz,ar in [(384,0),(384,60),(768,60),(1536,60)]:
 tag=f'hz{hz}_A{ar}um';fn=C/'actual'/(tag+'.npz');z=np.load(fn,allow_pickle=False);hashes[tag]=sha(fn)
 r=json.loads((C/'actual'/(tag+'-receipt.json')).read_text());ck(r['sha256']==hashes[tag] and r['source_sha256']==sha(C/'x2c.py'),'raw pin');ck(all(arrsha(z[k])==m['sha256'] for k,m in r['arrays'].items()),'raw array')
 nt=hz//2;h=1/hz;X=z['X'];v=z['V'];y=z['Y'];u=z['U'];ft=z['Ftrue'];fm=z['F1approx'];g=z['Gendpoint'];sup=z['support_avg'];E=z['E'];led=z['ledger'];T=z['Phi'];w0=z['omega'];M=z['M'];K=z['K0'];b=z['base'];ff=z['free']
 MT=M@T;KT=K@T;w2=w0*w0;theta=w0*h;df=fm-ft[:-1]
 gf=np.concatenate([force_batch(X[i:i+48]) for i in range(0,len(X),48)])
 F16=[];G16=[]
 for i in range(0,len(y),48):
  fraw,graw=stable_force(y[i:i+48],T,K,b);F16.append(fraw);G16.append(graw)
 F16=np.concatenate(F16);G16=np.concatenate(G16)
 ed=np.concatenate([du(X[i:min(i+48,nt)],X[i+1:min(i+48,nt)+1]) for i in range(0,nt,48)])
 # Independently reconstruct true nonlinear F at each saved forced-path midpoint, not a new time integration.
 ym=path_y(w0,h/2,h,y[:-1],u[:-1],ft[:-1],df)
 mf=[]
 for i in range(0,len(ym),48):mf.append(stable_force(ym[i:i+48],T,K,b)[0])
 mf=np.concatenate(mf);mid_error=mf-(ft[:-1]+df/2)
 mphys=mid_error@MT.T
 # Exact analytic moments using alternate covariance representation rather than producer's outer sum.
 sinc=np.sinc(theta/np.pi);ms=intsin(theta);tc,ts=taumeans(theta)
 eq=-ft[:-1]/w2;trend=-df/w2;Ac=y[:-1]-eq;Bc=u[:-1]/w0+df/(h*w0**3)
 osc=Ac*sinc+Bc*ms;tosc=Ac*tc+Bc*ts
 mean=eq+trend/2+osc;tm=eq/2+trend/3+tosc
 diff=theta[:,None]-theta[None,:];summ=theta[:,None]+theta[None,:]
 ICC=.5*(np.sinc(diff/np.pi)+np.sinc(summ/np.pi));ISS=.5*(np.sinc(diff/np.pi)-np.sinc(summ/np.pi));ICS=.5*(intsin(summ)-intsin(diff))
 gc=g[:-1]-y[:-1]@KT.T;dg=g[1:]-y[1:]@KT.T-gc;AL=KT-MT*w2[None,:];rc=gc-ft[:-1]@MT.T;dr=dg-df@MT.T
 rr=mean@AL.T+rc+dr/2;new_sup=rr.copy();new_sup[:,ff]=0
 gbar=mean@KT.T+gc+dg/2;lin=(u[1:]-u[:-1])@MT.T*hz+gbar-new_sup
 JR=np.kron(np.eye(34),np.array([[0.,1.],[-1.,0.]]));ar0=AL.copy();ar0[ff]=0
 rc0=rc.copy();rc0[:,ff]=0;dr0=dr.copy();dr0[:,ff]=0;mn0=b+mean@T.T
 def covquad(coef):
  con=lambda a,C,b:np.einsum('ti,ij,tj->t',a,C,b)
  tosc0=tosc-osc/2
  return con(trend,coef,trend)/12+con(trend,coef+coef.T,tosc0)+con(Ac,coef*ICC,Ac)+con(Bc,coef*ISS,Bc)+con(Ac,(coef+coef.T)*ICS,Bc)-con(osc,coef,osc)
 def avgtorque(A0,c0,d0):
  coef=T.T@JR@A0
  return cross(mn0,mean@A0.T+c0+.5*d0)+cross((tm-mean/2)@T.T,d0)+covquad(coef)
 gt=avgtorque(KT,gc,dg);rt=avgtorque(ar0,rc0,dr0);gt0=cross(mn0,np.broadcast_to(G,mn0.shape))
 ang=np.diff(cross(X,v@M.T))*hz+gt-rt
 dy=np.diff(y,axis=0);dK=.5*np.einsum('ti,ti->t',np.diff(u,axis=0),u[1:]+u[:-1]);pt=.5*(y[:-1]+y[1:])*w2
 defc=z['deltaU'].sum(1)-np.sum((pt+ft[:-1])*dy,axis=1)-np.sum((ft[1:]-ft[:-1])*(y[1:]-mean),axis=1)
 reswork=np.sum((ft[1:]-fm)*(y[1:]-mean),axis=1)
 closure=dK+z['deltaU'].sum(1)-defc-reswork;phyK=.5*np.einsum('ti,ij,tj->t',v,M,v)
 # both valid analytic amplitude alternatives independently recompute in longdouble, stored proof outward.
 ad,bd,pd=bez(T.T.astype(np.longdouble));ad0,bd0,pd0=bez(b[None,:].astype(np.longdouble))
 da=rowmax(ad);db=rowmax(bd);dp=rowmax(pd);ld=np.longdouble
 wl=w0.astype(ld);f0=ft[:-1].astype(ld);dfL=fm.astype(ld)-f0;yl=y[:-1].astype(ld);ul=u[:-1].astype(ld);hl=ld(h)
 cL=-f0/wl**2;dL=-dfL/wl**2;aa=yl-cL;bs=ul/wl+dfL/(hl*wl**3);rad=np.sqrt(aa*aa+bs*bs)
 zA=np.maximum(abs(cL),abs(cL+dL))+rad;exA=abs(dL)+2*rad
 fc=np.minimum(hl**2/2,2/wl**2)*abs(f0)+np.minimum(hl**2/6,2/wl**2)*abs(dfL)
 zB=np.sqrt(yl*yl+(ul/wl)**2)+fc;exB=2*(np.minimum((wl*hl)**2/2,2)*abs(yl)+np.minimum(abs(hl),1/wl)*abs(ul)+fc)
 env=np.minimum(zA,zB);exc=np.minimum(exA,exB)
 delta=norm2max(ad0-np.array([0,1],dtype=ld))[0]+env@da;curv=norm2max(bd0)[0]+env@db
 jac=delta+2*delta/(1-delta)+ld(.0002195)*curv/(1-delta);move=exc@dp;gap=(1-jac)*ld(min(.6/32,.05/2)/2)
 indep=np.stack([delta,curv,jac,move,gap],axis=1).astype(float);stored=z['geometry']
 margin=np.min(stored[:,:4]-indep[:,:4]);margin2=np.min(indep[:,4]-stored[:,4])
 ck(np.all(stored[:,:4]+1e-12>=indep[:,:4]) and np.all(stored[:,4]-1e-12<=indep[:,4]),'outward envelope compare')
 ck(float(np.max(abs(ym)-env))<=1e-15 and float(np.max(abs(y[:-1])-env))<=1e-15 and float(np.max(abs(y[1:])-env))<=1e-15,'endpoint/mid membership')
 aa,bb,pp=bez(X);ddelt=float(norm2max(aa-np.array([0,1])).max());bbmax=float(norm2max(bb).max());jj=ddelt+2*ddelt/(1-ddelt)+.0002195*bbmax/(1-ddelt)
 ppstep=float(np.linalg.norm(np.diff(pp,axis=0),axis=-1).max());frame=np.arange(13)*hz//24;ppframe=float(np.linalg.norm(np.diff(pp[frame],axis=0),axis=-1).max())
 ck(delta.max()<=.014 and jac.max()<1 and move.max()<.0125 and gap.min()>.000440 and ddelt<.014 and jj<1 and ppstep<.0125 and ppframe<.0125,'independent conservative numerical geometry')
 # independently integrate actual trajectory true raw force at fixed checkpoints, same partition but GL24.
 tp,tw=leggauss(24);checkrows=[]
 for j in z['checkpoint_steps']:
  ns=max(1,math.ceil(2*w0.max()/(2*math.pi)/hz));tt=((np.arange(ns)[:,None]+(tp+1)/2)/ns/hz).ravel();wt2=np.tile(tw/(2*ns),ns)
  yy=path_y(w0,tt[:,None],h,y[j],u[j],ft[j],df[j]);qx=b+yy@T.T;gfq=force_batch(qx);gq=wt2@gfq
  tq=wt2@cross(qx,gfq);imp=(u[j+1]-u[j])@MT.T*hz+gq-sup[j];tau=float((cross(X[j+1],M@v[j+1])-cross(X[j],M@v[j]))*hz+tq-rt[j])
  checkrows.append([mx(imp@tr),abs(tau),norm(imp[ff])])
 temporal=np.max(checkrows,axis=0);ck(temporal[0]<=1e-7*W and temporal[1]<=1e-7*W*L,'independent GL24 temporal balance')
 phys_ferr=(F16-ft)@MT.T
 root=(fm-ft[1:])@MT.T
 scale=np.maximum(W,np.linalg.norm(g[1:,ff],axis=1));scale=np.maximum(scale,np.linalg.norm(((y[1:]*w2+fm)@MT.T)[:,ff],axis=1))
 rootrel=float(np.max(np.linalg.norm(root[:,ff],axis=1)/scale));ck(rootrel<=1e-10,'actual tightened root')
 # Endpoint forcing time-spectrum diagnostic on actual high-frequency mode histories, not a solver.
 if ar:
  data[hz]=(y,u,ft,mf,w0,T)
 rows[tag]=dict(steps=nt,Q32_endpoint_force_max_N=mx(g-gf),LD16_split_endpoint_force_max_N=mx(g-G16),LD16_projected_residual_physical_N=float(np.linalg.norm(phys_ferr[:,ff],axis=1).max()),
 root_relative=rootrel,actual_midpoint_residual_interpolation_max_physical_N=float(np.linalg.norm(mphys[:,ff],axis=1).max()),
 actual_midpoint_residual_interpolation_RMS_physical_N=float(np.sqrt(np.mean(np.sum(mphys[:,ff]**2,axis=1)))),
 meanY_reconstruct=mx(mean-z['meanY']),tauY_reconstruct=mx(tm-z['tauY']),support_reconstruct_max_N=mx(new_sup-sup),analytic_free_force_max_N=float(np.linalg.norm(lin[:,ff],axis=1).max()),analytic_support_resultant_max_N=mx(lin@tr),
 analytic_angular_balance_max_Nm=mx(ang),internal_torque_max_Nm=mx(gt-gt0),ledger_torque_difference_Nm=mx(ang-led[:,5]),ledger_internal_torque_difference_Nm=mx(gt-gt0-led[:,7]),
 kinetic_phys_modal_max_diff_J=mx(E[:,3]-phyK),Q32_material_deltaU_max_error_J=mx(ed-z['deltaU']),ledger_closure_max_J=mx(closure),ledger_defect_max_diff_J=mx(defc-led[:,1]),root_work_ledger_diff_J=mx(reswork-led[:,2]),
 geometry_independent_max=[float(indep[:,i].max()) for i in range(4)]+[float(indep[:,4].min())],geometry_enclosure_margin=[float(margin),float(margin2)],
 independent_endpoint_chord_delta_bound=ddelt,independent_endpoint_chord_jac_bound=jj,endpoint_step_m=ppstep,frame_chord_move_m=ppframe,
 independent_GL24_Q32_checkpoint_max_N_Nm_N=temporal.tolist(),independent_checkpoint_count=len(checkrows))
print(json.dumps(dict(arms=rows,sha256=hashes,scope='Saved only continuous analytical path, independent force/moment and numerical enclosure arithmetic; original HOLD',wall_s=time.monotonic()-st,original_HOLD=True),sort_keys=True,indent=2,allow_nan=False))
