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


R=Path('loomcloth-vertical-linear-residual-corrected-readback-private-20261225')
for ln in (R/'MANIFEST.sha256').read_text().splitlines():
 ha,f=ln.split('  ',1);ck(sha(R/f)==ha,'dense manifest')
ck(sha(R/'dense-force-raw.npz')=='63aa1a760c737d06afa16728deacf1f0a56a2ce5c63b48adb30eac79500a376f','dense exact')
r=np.load(R/'dense-force-raw.npz',allow_pickle=False);meta=json.loads((R/'READBACK.json').read_text())
A0=np.load(C/'actual/hz1536_A60um.npz',allow_pickle=False)
y=r['actual_dense_path_Y'];F=r['actual_dense_path_modal_force'];omega_stored=r['frequency'];f=omega_stored/(2*np.pi);h=1/1536;dense=24576;T=A0['Phi'];K=A0['K0'];b=A0['base'];w0=A0['omega'];n=len(A0['F1approx'])
ck(y.shape==F.shape==(12289,65) and np.all(np.isfinite(F)) and np.array_equal(omega_stored,w0),'dense actual schema')
jj=np.arange(len(y));ii=np.minimum(jj//16,n-1);tt=(jj-ii*16)/dense
yr=path_y(w0,tt[:,None],h,A0['Y'][ii],A0['U'][ii],A0['Ftrue'][ii],A0['F1approx'][ii]-A0['Ftrue'][ii])
ep=mx(y-yr);ck(ep<1e-11,'exact dense h formula')
# Fixed stored-state readback of selected 20 source checkpoints and nearest high-rate internal samples, not solver.
checks=np.unique(np.r_[0,1,8,15,16,17,16*A0['checkpoint_steps'],16*A0['checkpoint_steps']+1,16*A0['checkpoint_steps']+8,12287,12288])
fst,gst=stable_force(y[checks],T,K,b)
epF=mx(fst-F[checks]);ck(epF<1e-10,'selected dense force')
assert np.array_equal(r['endpoint_readback_difference'],F[::16]-A0['Ftrue'])
# Independently compute spectra via quadratic least-squares detrend and Hann window, preserve exact FFT bin grid.
def spec(x,hz):
 tt=np.linspace(-1,1,len(x));Q0=np.stack([np.ones(len(x)),tt,tt*tt],axis=1);approx=Q0@np.linalg.lstsq(Q0,x,rcond=None)[0]
 yx=(x-approx)*np.hanning(len(x));v=np.fft.rfft(yx);ff=np.fft.rfftfreq(len(x),1/hz);return ff,v
result={};product=y[:,64]*y[:,0];f0,zp=spec(product,dense);_,za=spec(y[:,64],dense)
band=abs(f0-f[64])<6
for k in [11,12,13,26,27,64]:
 ff,v=spec(F[:,k],dense);pow=abs(v)**2;ids0=np.argsort(pow[1:])[-5:][::-1]+1;fraction=float(pow[band].sum()/pow.sum())
 # selected critical reference includes 27 but not 26
 if str(k) in meta['critical_mode_spectra']:
  sc=meta['critical_mode_spectra'][str(k)];ck(abs(fraction-sc['dense_power_around_8432pm6Hz'])<1e-10,'dense spectrum')
  ck(abs(float(ff[ids0[0]])-sc['dense_peak'][0]['hz'])<1e-12,'dense peak')
 def corr(a,b):return float(abs(np.vdot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b)))
 dec={}
 for rate in [384,768,1536]:
  fb,vb=spec(F[::dense//rate,k],rate);i=1+np.argmax(abs(vb[1:])**2)
  dec[str(rate)]=float(fb[i])
  if str(k) in meta['critical_mode_spectra']:ck(abs(dec[str(rate)]-meta['critical_mode_spectra'][str(k)][f'decimated_{rate}'][0]['hz'])<1e-12,'decimated peak')
 result[str(k)]=dict(frequency_Hz=float(f[k]),dense_top_Hz=ff[ids0].tolist(),dense_band8432pm6_power_fraction=fraction,
  coherent_band_correlation_product_y64_times_y0=corr(v[band],zp[band]),coherent_band_correlation_y64=corr(v[band],za[band]),decimated_peak_Hz=dec)
fprod=float(f0[np.flatnonzero(band)[np.argmax(abs(zp[band]))]])
print(json.dumps(dict(dense_SHA=sha(R/'dense-force-raw.npz'),manifest=sha(R/'MANIFEST.sha256'),source=sha(R/'readback.py'),dense_y_formula_error=ep,selected_independent_force_error=epF,selected_force_sample_count=len(checks),endpoint_dense_modal_difference=mx(r['endpoint_readback_difference']),dense_product_modulation_peak_Hz=fprod,
 result=result,scope='Saved path and force samples only. Nyquist for sampled dense path 12288Hz, not universal true nonlinear spectrum; correlation not causation or time-converged mechanical dynamics.',wall_s=time.monotonic()-st),sort_keys=True,indent=2))
