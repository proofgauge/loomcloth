"""Read-only V2a failure diagnosis. No time stepping, no original solver import or retry."""
from pathlib import Path
import numpy as np,json,math,hashlib
from scipy.linalg import eigh
from numpy.polynomial.legendre import leggauss
H=Path(__file__).resolve().parent;P=H/'actual';V=H.parent/'loomcloth-vertical-gravity-mode-private-20261225'/'actual'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ck(v,m):
 if not v:raise ValueError(m)
r=np.load(V/'V0-raw.npz',allow_pickle=False)
ck(sha(V/'V0-raw.npz')=='c934ee8dc1bf867796293d9dc71420db62040e7ed351699fea7c22b2de7252dd','frozen V1')
idx=np.arange(len(r['n16_q32_g'])).reshape(34,3,3)[:,0,2]
idx=idx[r['n16_q32_free'][idx]]
K=r['n16_q32_H'][np.ix_(idx,idx)];M=r['n16_q32_M'][np.ix_(idx,idx)]
lam,ph=eigh(K,M);om=np.sqrt(lam);freq=om/(2*np.pi)
ck(lam.min()>0 and np.max(np.abs(ph.T@M@ph-np.eye(len(lam))))<1e-9,'positive mass orthonormal eigen')
ARMS={384:'39adbc966587de8ba31567f391c4afe04e022db5e3b52203c9bc131769b87aed',
768:'8a88bd5e426be7a6022f317e28249f81218b7004f96fe59b1ae82abe1c668142',1536:'ca580b9ef187cdc599810e3fe92aaba377cc53ca67d44a08493bfcca8d2e9688'}
L=.6; W=.05;SIG=.1618;Y=98.07/.014;B=7.6e-6;Q=SIG*9.81;A=60e-6;Z=A*A/L;exc=5.578473999445968e-11;h=L/16
u,w=leggauss(32);s=(u+1)/2;w*=W*h/2
N=np.stack([2*s**3-3*s*s+1,s**3-2*s*s+s,-2*s**3+3*s*s,s**3-s*s],1)
D=np.stack([6*s*s-6*s,3*s*s-4*s+1,-6*s*s+6*s,3*s*s-2*s],1)/h
DD=np.stack([12*s-6,6*s-4,-12*s+6,6*s-2],1)/h**2
ids=2*np.arange(16)[:,None]+np.arange(4)
modal=[];rows={};first=None
for hz,digest in ARMS.items():
 path=P/f'n16_hz{hz}_A60um.npz';ck(sha(path)==digest,'V2 raw pin')
 z=np.load(path,allow_pickle=False);f=z['free'].reshape(34,2)[:,1].astype(bool)
 X=(z['X']-z['base']).reshape(-1,34,2)[:,f,1];U=z['V'].reshape(-1,34,2)[:,f,1]
 cc=X@M@ph;vv=U@M@ph;En=.5*(vv*vv+lam*cc*cc)
 gg=z['midG'].reshape(-1,34,2)[:,f,1]@ph;force=gg-.5*(cc[:-1]+cc[1:])*lam
 resid=hz*np.diff(vv,axis=0)+.5*(cc[:-1]+cc[1:])*lam+force
 phase=.5*(om-2*hz*np.arctan(om/(2*hz)))
 modal.append((cc[::hz//384],vv[::hz//384]))
 rows[str(hz)]={'axial_linearized_energy-max_fraction_of_initial_excitation':float(np.max(En.sum(axis=1))/exc),
                 'mode_energy_peak_J':En.max(axis=0).tolist(),'modal_midpoint_force_residual_absolute':float(np.max(abs(resid))),
                 'nonlinear_modal_residual_first':force[0].tolist(),'nonlinear_modal_residual_last':force[-1].tolist(),'phase_lag_rad_halfsec':phase.tolist()}
 if first is None:first=(z['X'][0].reshape(34,2),f)
x0,f=first
a=D@x0[ids];b=DD@x0[ids];ell=np.linalg.norm(a,axis=-1);t=a/ell[...,None];n=np.stack([-t[...,1],t[...,0]],axis=-1);cur=np.sum(n*b,axis=-1);tb=np.sum(t*b,axis=-1)
ga=Y*(ell-1)[...,None]*t+B*(-cur*tb/ell)[...,None]*n;gb=B*cur[...,None]*n
gr=np.zeros((34,2));local=np.einsum('qi,nqa,q->nia',D,ga,w)+np.einsum('qi,nqa,q->nia',DD,gb,w);local[:,:,1]-=Q*(w@N)[None,:]
np.add.at(gr,ids,local)
F=gr[:,1][f];Fm=ph.T@F
diffs={}
for j in (0,1):
 c0,v0=modal[j];c1,v1=modal[j+1];dc=c0-c1;dv=v0-v1
 # summed across matched output times only, shares define a squared error proxy, not measured wave energy.
 eq=np.sum(dc*dc*lam+dv*dv,axis=0);frac=eq/eq.sum()
 diffs[f'{j}_to_{j+1}']={'modal_squared_error_fraction':frac.tolist(),'modal_disp_peak':np.max(abs(dc),axis=0).tolist(),'modal_velocity_peak':np.max(abs(dv),axis=0).tolist()}
vscale=Z*(math.pi/(2*L))*math.sqrt(Y/SIG)
out={'scope':'read-only eigenspace projection and force readback, no solver replay; modal energies diagnostic linearized axial only',
     'source_hashes':ARMS,'V1_static_SHA':sha(V/'V0-raw.npz'),'axial_freq_Hz':freq.tolist(),
     'energy_and_force':rows,'initial_axial_true_nonlinear_residual_N':float(np.linalg.norm(F)),
     'initial_axial_true_nonlinear_residual_over_W':float(np.linalg.norm(F)/(Q*L*W)),
     'initial_axial_modal_force':Fm.tolist(),'constant_residual_step_initial_modal_energy_upper_J':(2*Fm**2/lam).tolist(),
     'common_time_modal_difference':diffs,
     'actual_V2a_temporal_gate_abs_from_failure':{'dx_m':4.597585696879931e-06*A,'dz_m':.8129423913371947*Z,'dvx_mps':5.749680893286192e-06*A*(2*math.pi*.7771067741482),'dvz_mps':2.393492080347723*vscale},
     'old_failure_untouched':True}
q=H/'AXIAL-READBACK.json';ck(not q.exists(),'no diagnostic overwrite');q.write_text(json.dumps(out,indent=2,allow_nan=False,sort_keys=True)+'\n')
