"""Independent saved-only X1 endpoint force and modal phase diagnosis. No solver/source replay."""
from pathlib import Path
import numpy as np,json,hashlib,math
from numpy.polynomial.legendre import leggauss
H=Path(__file__).resolve().parent;X1=H.parent/'loomcloth-vertical-exact-stiff-block-private-20261225';P=X1/'actual'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ck(v,m):
 if not v:raise ValueError(m)
ck(sha(X1/'MANIFEST.sha256')=='8e3aed8b56ec52d32354804ab219ff5387b8dcef05e57f482d3d7e049eba082b','X1 pinned')
for line in (X1/'MANIFEST.sha256').read_text().splitlines():
 hh,path=line.split('  ',1);ck(sha(X1/path)==hh,'X1 frozen '+path)
L=.6;W=.05;SIG=.1618;Y=98.07/.014;B=7.6e-6;Q=SIG*9.81;A=60e-6;Z=A*A/L;wm=2*np.pi*.7771067741482;wz=np.pi/(2*L)*np.sqrt(Y/SIG);h=L/16
x,wt=leggauss(32);u=(x+1)/2;wt*=W*h/2
N=np.stack([2*u**3-3*u*u+1,u**3-2*u*u+u,-2*u**3+3*u*u,u**3-u*u],1)
D=np.stack([6*u*u-6*u,3*u*u-4*u+1,-6*u*u+6*u,3*u*u-2*u],1)/h
DD=np.stack([12*u-6,6*u-4,-12*u+6,6*u-2],1)/h**2
ids=2*np.arange(16)[:,None]+np.arange(4)
def truegrad(X):
 # Independent raw Cartesian norm, normal, curvature and first derivative, 32-Gauss.
 out=[]
 for start in range(0,len(X),64):
  q=X[start:start+64].reshape(-1,34,2);loc=q[:,ids]
  a=np.einsum('qi,bnia->bnqa',D,loc);b=np.einsum('qi,bnia->bnqa',DD,loc)
  ell=np.sqrt(np.sum(a*a,axis=-1));tau=a/ell[...,None];nn=np.stack([-tau[...,1],tau[...,0]],axis=-1)
  k=np.sum(nn*b,axis=-1);taub=np.sum(tau*b,axis=-1)
  ga=Y*(ell-1)[...,None]*tau+B*(-k*taub/ell)[...,None]*nn;gb=B*k[...,None]*nn
  g=np.einsum('qi,bnqa,q->bnia',D,ga,wt)+np.einsum('qi,bnqa,q->bnia',DD,gb,wt)
  g[:,:,:,1]-=Q*(wt@N)[None,None,:]
  ret=np.zeros((len(q),34,2))
  for i in range(16):ret[:,ids[i],:]+=g[:,i]
  out.append(ret.reshape(len(q),-1))
 return np.concatenate(out)
sv=np.linspace(0,L,65);ii=np.minimum((sv*16/L).astype(int),15);t=sv*16/L-ii
basis=np.stack([2*t**3-3*t*t+1,t**3-2*t*t+t,-2*t**3+3*t*t,t**3-t*t],1)
def probe(a):return np.einsum('pi,rpia->rpa',basis,a.reshape(-1,34,2)[:,2*ii[:,None]+np.arange(4)])
def maxcomp(p,v):return [float(np.max(abs(p[...,0]))),float(np.max(abs(p[...,1]))),float(np.max(abs(v[...,0]))),float(np.max(abs(v[...,1])))]
def spec(f,hz):
 t=np.linspace(-1,1,len(f));coeff=np.polyfit(t,f,2);v=(f-np.polyval(coeff,t))*np.hanning(len(f))
 p=np.abs(np.fft.rfft(v))**2;freq=np.fft.rfftfreq(len(v),1/hz)
 if p.sum()==0:return dict(peak_Hz=0.,share_above_hz8=0.,detrended_windowed_rms=0.)
 i=int(np.argmax(p[1:])+1)
 return dict(peak_Hz=float(freq[i]),share_above_hz8=float(p[freq>8].sum()/p.sum()),detrended_windowed_rms=float(np.sqrt(np.mean(v*v))))
d={};rows={}
for hz,amp in [(384,0),(384,60),(768,60),(1536,60)]:
 name=f'hz{hz}_A{amp}um';z=np.load(P/(name+'.npz'),allow_pickle=False)
 T=z['Phi'];M=z['M'];K=z['K0'];om=z['omega'];MP=M@T;KP=K@T;free=z['free']
 endg=truegrad(z['X']);midg=truegrad(z['base'][None,:]+z['Ymid']@T.T)
 trueF=(endg-z['Y']@KP.T)@T;midF=(midg-z['Ymid']@KP.T)@T
 ef=z['F']-midF
 # Exact linear convolution of *stored* residual defect only (not re-solving nonlinear dynamics).
 C=np.cos(om/hz);S=np.sin(om/hz)/om;P0=2*(np.sin(om/(2*hz))/om)**2;D0=-om*np.sin(om/hz)
 yp=np.zeros_like(om);up=np.zeros_like(om);yy=[yp.copy()];uu=[up.copy()]
 for f in ef:
  yp,up=C*yp+S*up-P0*f,D0*yp+C*up-S*f
  yy.append(yp);uu.append(up)
 errP=probe(np.asarray(yy)@T.T);errV=probe(np.asarray(uu)@T.T)
 pp=probe(z['X']-z['base']);vv=probe(z['V'])
 np.savez(H/(name+'-endpoint-force.npz'),Gendpoint=endg,Gmid_independent=midg,Fendpoint=trueF,Fmid_independent=midF,Froot_defect=ef,root_defect_linear_position_probe=errP,root_defect_linear_velocity_probe=errV)
 freq=om/(2*np.pi);axes=np.einsum('ki,kl,li->i',T[1::2],M[1::2,1::2],T[1::2])>.5
 critical={}
 for i in [12,32,33,34,36,47,64]:
  f=float(freq[i]);critical[str(i)]={'freq_Hz':f,'axial':bool(axes[i]),'alias_distance_Hz':abs(f-round(f/hz)*hz),
   'endpoint_F_max':float(np.max(abs(trueF[:,i]))),'mid_F_max':float(np.max(abs(midF[:,i]))),
   'spectrum_endpoint':spec(trueF[:,i],hz),'spectrum_mid':spec(midF[:,i],hz),'root_defect_modal_max':float(np.max(abs(ef[:,i])))}
 rows[name]={'raw_sha':sha(P/(name+'.npz')),'raw_endpoint_force_readback_sha':sha(H/(name+'-endpoint-force.npz')),
    'independent_midpoint_gradient_max_delta_N':float(np.max(abs(midg-z['Gmid']))),
    'root_residual_free_physical_max_N':float(np.max(np.linalg.norm((ef@MP.T)[:,free],axis=1))),
    'root_defect_probe_component_max':maxcomp(errP,errV),'critical_modes':critical}
 if amp:d[hz]=(z,pp,vv,errP,errV,freq,axes)
pairs={}
for a,b in [(384,768),(768,1536)]:
 za,pa,va,ea,wa,freq,axes=d[a];zb,pb,vb,eb,wb,*_=d[b];i=a//384;j=b//384
 dy=za['Y'][::i]-zb['Y'][::j];du=za['U'][::i]-zb['U'][::j]
 E=np.sum(freq[None,:]**2*(2*np.pi)**2*dy*dy+du*du,axis=0)
 diag={}
 for axis in [0,1]:
  ix=np.flatnonzero(axes==bool(axis));ss=E[ix];f=ss/ss.sum();rk=np.argsort(ss)[::-1][:8]
  diag[str(axis)]={'power_above_common_Nyquist':float(f[freq[ix]>192].sum()),'dominant_modes':[dict(id=int(ix[k]),Hz=float(freq[ix[k]]),share=float(f[k]),
    alias_a_Hz=float(abs(freq[ix[k]]-round(freq[ix[k]]/a)*a)),alias_b_Hz=float(abs(freq[ix[k]]-round(freq[ix[k]]/b)*b))) for k in rk]}
 dp=pa[::i]-pb[::j];dv=va[::i]-vb[::j];dr=ea[::i]-eb[::j];wr=wa[::i]-wb[::j]
 pairs[f'{a}_{b}']={'actual_abs_components':maxcomp(dp,dv),'root_defect_only_abs_components':maxcomp(dr,wr),
 'diagnostic_subtracted_abs_components_NOT_new_solution':maxcomp(dp-dr,dv-wr),'modal_squared_difference':diag}
if True:
 # Additional all shared 768 output, same stored trajectories. No resampling into fictitious data.
 za,pa,va,*_=d[768];zb,pb,vb,*_=d[1536]
 extra=maxcomp(pa-pb[::2],va-vb[::2])
else:extra=[]
out={'scope':'independent endpoint 32-Gauss raw first-force evaluation, no original solver replay or altered results; convolution of root residual only diagnoses an approximate linear error component, not corrected solution. DFT of saved samples windowed/detrended, cannot prove absence of aliased bands above Nyquist.',
 'rows':rows,'pairs':pairs,'additional_common_768_absolute':extra}
(H/'READBACK.json').write_text(json.dumps(out,indent=2,allow_nan=False,sort_keys=True)+'\n')
