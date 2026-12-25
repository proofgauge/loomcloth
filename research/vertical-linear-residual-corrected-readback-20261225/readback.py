"""Saved X2-C analytic-path force sampling, no original solver or preflight import."""
from pathlib import Path
import numpy as np,json,hashlib
from numpy.polynomial.legendre import leggauss
H=Path(__file__).resolve().parent;S=H.parent/'loomcloth-vertical-linear-residual-corrected-private-20261225';P=S/'actual'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ck(v,m):
 if not v:raise ValueError(m)
ck(sha(S/'MANIFEST.sha256')=='ff46eba260b1d1ecafd33782985758bb733c94e3c1a788e6ea253278c1523d4a','frozen revision')
for line in (S/'MANIFEST.sha256').read_text().splitlines():
 hh,path=line.split('  ',1);ck(sha(S/path)==hh,'immutable '+path)
LD=np.longdouble;L=.6;W=.05;h0=L/16;sig=.1618;Q=sig*9.81;Y=98.07/.014;B=7.6e-6;A=60e-6
def kernel(w,t,h):
 x=w*t;z=x*x
 ser=1/6+z*(-1/120+z*(1/5040+z*(-1/362880+z*(1/39916800+z*(-1/6227020800+z/1307674368000)))))
 return np.where(abs(x)<=.1,t**3/h*ser,t/h*(1-np.sinc(x/np.pi))/w**2)
def flow(w,y,u,f0,f1,t,h):
 x=t*w;C=np.cos(x);S=t*np.sinc(x/np.pi);P=.5*t*t*np.sinc(x/(2*np.pi))**2;Q=kernel(w,t,h);D=-w*np.sin(x)
 df=f1-f0
 return C*y+S*u-P*f0-Q*df,D*y+C*u-S*f0-P/h*df
ids=2*np.arange(16)[:,None]+np.arange(4)
def force(y,T,K,base,order):
 x,w=leggauss(order);u=(x+1)/2;w=(w*W*h0/2).astype(LD)
 H=np.stack([2*u**3-3*u*u+1,u**3-2*u*u+u,-2*u**3+3*u*u,u**3-u*u],1).astype(LD)
 D=(np.stack([6*u*u-6*u,3*u*u-4*u+1,-6*u*u+6*u,3*u*u-2*u],1)/h0).astype(LD)
 DD=(np.stack([12*u-6,6*u-4,-12*u+6,6*u-2],1)/h0**2).astype(LD)
 Tl=T.astype(LD);Kt=K.astype(LD)@Tl
 ref=base.astype(LD).reshape(-1,2)[ids];a0=D@ref;b0=DD@ref
 gg0=np.zeros((34,2),dtype=LD);np.add.at(gg0[:,1],ids,np.broadcast_to(-LD(Q)*(w@H),(16,4)))
 out=[];gs=[]
 for i in range(0,len(y),64):
  yi=y[i:i+64].astype(LD);dq=yi@Tl.T;z=dq.reshape(-1,34,2)[:,ids]
  a=a0[None]+np.einsum('qi,bnia->bnqa',D,z);b=b0[None]+np.einsum('qi,bnia->bnqa',DD,z)
  l=np.sqrt(np.sum(a*a,axis=-1));ta=a/l[...,None];nn=np.stack([-ta[...,1],ta[...,0]],axis=-1)
  k=np.sum(nn*b,axis=-1);tb=np.sum(ta*b,axis=-1)
  ga=LD(Y)*(l-1)[...,None]*ta-LD(B)*(k*tb/l)[...,None]*nn;gb=LD(B)*k[...,None]*nn
  g1=np.einsum('qi,bnqa,q->bnia',D,ga,w)+np.einsum('qi,bnqa,q->bnia',DD,gb,w)
  gg=np.broadcast_to(gg0.reshape(1,34,2),(len(yi),34,2)).copy()
  for j in range(16):gg[:,ids[j]]+=g1[:,j]
  gg=gg.reshape(len(yi),-1)
  out.append(np.asarray((gg-yi@Kt.T)@Tl,float));gs.append(np.asarray(gg,float))
 return np.concatenate(out),np.concatenate(gs)
def spectrum(x,hz):
 t=np.linspace(-1,1,len(x));v=(x-np.polyval(np.polyfit(t,x,2),t))*np.hanning(len(x))
 f=np.fft.rfftfreq(len(v),1/hz);p=np.abs(np.fft.rfft(v))**2
 index=np.argsort(p[1:])[-5:][::-1]+1
 return f,p,[dict(hz=float(f[i]),power_share=float(p[i]/p.sum())) for i in index]
d={}
for hz in (384,768,1536):
 r=np.load(P/f'hz{hz}_A60um.npz',allow_pickle=False);d[hz]=r
r=d[1536];T=r['Phi'];M=r['M'];K=r['K0'];base=r['base'];omega=r['omega'];f=omega/(2*np.pi);axis=np.einsum('ki,kl,li->i',T[1::2],M[1::2,1::2],T[1::2])>.5
# Evaluate the immutable accepted analytic piecewise-linear-residual path from saved start states
# and stored approximate endpoint forces at additional times. Do NOT integrate or update any state.
factor=16;hz=1536;dense=hz*factor;steps=len(r['F1approx']);j=np.arange(steps*factor+1);i=np.minimum(j//factor,steps-1);t=(j-i*factor)/dense
yy,uu=flow(omega,r['Y'][i],r['U'][i],r['Ftrue'][i],r['F1approx'][i],t[:,None],1/hz)
end_error=float(np.max(abs(yy[::factor]-r['Y'])));vel_error=float(np.max(abs(uu[::factor]-r['U'])))
ck(end_error<1e-11 and vel_error<1e-9,'saved analytic path endpoint reconstruction')
F,G=force(yy,T,K,base,16)
# Independent 32-point raw force endpoint quadrature, not time-step simulation.
F32,G32=force(r['Y'],T,K,base,32)
delta=F[::factor]-r['Ftrue'];dg=G[::factor]-r['Gendpoint']
qa=F32-F[::factor]
critical=[9,10,11,12,13,14,27,36,47,64]
xx={}
for k in critical:
 ff,pp,rk=spectrum(F[:,k],dense);xx[str(k)]={'frequency_Hz':float(f[k]),'axial':bool(axis[k]),
 'dense_peak':rk,'dense_power_around_8432pm6Hz':float(pp[abs(ff-f[64])<6].sum()/pp.sum()),
 'dense_power_around_780pm6Hz':float(pp[abs(ff-f[36])<6].sum()/pp.sum()),
 'actual_F_max':float(np.max(abs(F[:,k]))),'endpoint_F16_32_delta':float(np.max(abs(qa[:,k]))),
 'endpoint_readback_delta':float(np.max(abs(delta[:,k])))}
 for h in (384,768,1536):
  _,_,m=spectrum(F[::dense//h,k],h);_,_,n=spectrum(d[h]['Ftrue'][:,k],h)
  xx[str(k)][f'decimated_{h}']=m;xx[str(k)][f'actual_{h}']=n
# root error exact ramp-only convolution projected at material probes; not a corrected trajectory.
ss=np.linspace(0,L,65);idx=np.minimum((ss*16/L).astype(int),15);u=ss*16/L-idx
N=np.stack([2*u**3-3*u*u+1,u**3-2*u*u+u,-2*u**3+3*u*u,u**3-u*u],1)
def probe(z):return np.einsum('pi,tpia->tpa',N,z.reshape(-1,34,2)[:,2*idx[:,None]+np.arange(4)])
root={}
for rate,z in d.items():
 w=z['omega'];e=z['F1approx']-z['Ftrue'][1:];q=np.zeros(len(w));v=q.copy();Qp=[q.copy()];Vp=[v.copy()]
 for er in e:
  q,v=flow(w,q,v,np.zeros_like(w),er,1/rate,1/rate);Qp.append(q);Vp.append(v)
 rq=probe(np.asarray(Qp)@T.T);rv=probe(np.asarray(Vp)@T.T);root[rate]=(rq,rv)
comparisons={}
for ha,hb in [(384,768),(768,1536)]:
 a,b=d[ha],d[hb]
 for common in sorted(set([384,ha])):
  ia=ha//common;ib=hb//common
  dy=a['Y'][::ia]-b['Y'][::ib];du=a['U'][::ia]-b['U'][::ib]
  E=np.sum(omega[None,:]**2*dy*dy+du*du,axis=0);m={}
  for ax in (0,1):
   jj=np.flatnonzero(axis==bool(ax));z=E[jj];ix=np.argsort(z)[::-1][:10]
   m[str(ax)]=[dict(mode=int(jj[k]),hz=float(f[jj[k]]),share=float(z[k]/z.sum())) for k in ix]
  dp=probe(a['X'][::ia]-b['X'][::ib]);dv=probe(a['V'][::ia]-b['V'][::ib]);rp=root[ha][0][::ia]-root[hb][0][::ib];rv=root[ha][1][::ia]-root[hb][1][::ib]
  mx=lambda a,b:[float(np.max(abs(a[...,0]))),float(np.max(abs(a[...,1]))),float(np.max(abs(b[...,0]))),float(np.max(abs(b[...,1])))]
  comparisons[f'{ha}_{hb}_{common}']={'modal_difference':m,'absolute_probe':mx(dp,dv),'root_defect_only_diagnostic':mx(rp,rv)}
np.savez(H/'dense-force-raw.npz',frequency=omega,actual_dense_path_Y=yy,actual_dense_path_modal_force=F,endpoint_independent_F32=F32,endpoint_readback_difference=delta,endpoint_G32=G32)
out={'scope':'evaluate saved piecewise linearly forced analytic substeps without any nonlinear solve/updates, independent true raw force at additional times; spectral decimation probes alias but does not itself establish unsampled true ODE convergence','dense_Hz':dense,'samples':len(yy),'endpoint_reconstruction_modal_error':end_error,'velocity_reconstruction_modal_error':vel_error,
 'endpoint_modal_F_difference':float(np.max(abs(delta))),'endpoint_physical_G_difference_N':float(np.max(abs(dg))),'F16_vs32_max':float(np.max(abs(qa))),'G16_vs32_max':float(np.max(abs(G32-G[::factor]))),
 'critical_mode_spectra':xx,'comparisons':comparisons,'dense_raw_SHA':sha(H/'dense-force-raw.npz')}
(H/'READBACK.json').write_text(json.dumps(out,indent=2,allow_nan=False,sort_keys=True)+'\n')
print('dense',dense,len(yy),'endpoint modal G',out['endpoint_modal_F_difference'],out['endpoint_physical_G_difference_N'],'F/G16vs32',out['F16_vs32_max'],out['G16_vs32_max'])
for k in ('11','12','13','36','64'):
 z=xx[k];print(k,z['dense_peak'][:3],z['dense_power_around_8432pm6Hz'],z['decimated_384'][:3],z['decimated_768'][:3],z['decimated_1536'][:3],z['endpoint_F16_32_delta'])
for k,c in comparisons.items():print(k,c['absolute_probe'],c['root_defect_only_diagnostic'])
