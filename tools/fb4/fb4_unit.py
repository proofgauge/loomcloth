"""Measured FB4 load-response interpolation and unit/static calibration."""
from pathlib import Path
from fractions import Fraction as Q
import math,json
import numpy as np
from f4_gradient import prepare
from f4_unit import mesh,chk
rho=.33996
N=np.array([0.,4.91,19.62,98.07])
KNOTS=(np.array([0.,.0013,.0040,.0160]),np.array([0.,.0003,.0030,.0073]))
B=(111.29e-6,134.16e-6);G=60.49
SLOPES=tuple(np.diff(N)/np.diff(x) for x in KNOTS)
W0=tuple(np.concatenate(([0.],np.cumsum(.5*(N[:-1]+N[1:])*np.diff(x)))) for x in KNOTS)
def curve(e,axis):
 e=np.asarray(e,float);kn=KNOTS[axis]
 chk(np.isfinite(e).all() and np.all(e>=-1e-12) and np.all(e<=kn[-1]+1e-12),"outside measured tensile model (HOLD)")
 x=np.clip(e,0,kn[-1]);i=np.minimum(np.searchsorted(kn,x,side="right")-1,len(kn)-2)
 t=x-kn[i];s=SLOPES[axis][i];f=N[i]+s*t
 w=W0[axis][i]+N[i]*t+.5*s*t*t
 return f,w,s
def eval_mem(p,f,a,c,ret=False):
 x=p[f];F=np.einsum("tid,tij->tdj",x,c);u=F[:,:,0];v=F[:,:,1]
 lu=np.linalg.norm(u,axis=1);lv=np.linalg.norm(v,axis=1)
 chk(np.all(lu>0) and np.all(lv>0),"nondegenerate")
 nu=u/lu[:,None];nv=v/lv[:,None];d=np.einsum("ti,ti->t",nu,nv)
 chk(np.all(abs(d)<.98),"near-orthogonal limited shear")
 ang=np.arcsin(d);fw,Ww,_=curve(lu-1,0);ff,Wf,_=curve(lv-1,1)
 den=np.sqrt(1-d*d);gu=(nv-d[:,None]*nu)/(lu*den)[:,None];gv=(nu-d[:,None]*nv)/(lv*den)[:,None]
 jw=c[:,:,0,None]*nu[:,None,:];jf=c[:,:,1,None]*nv[:,None,:];jg=c[:,:,0,None]*gu[:,None,:]+c[:,:,1,None]*gv[:,None,:]
 local=a[:,None,None]*(fw[:,None,None]*jw+ff[:,None,None]*jf+G*ang[:,None,None]*jg)
 grad=np.zeros_like(p)
 for k in range(3):np.add.at(grad,f[:,k],local[:,k])
 energy=float(np.sum(a*(Ww+Wf+.5*G*ang*ang)))
 return (energy,grad,(jw,jf,jg)) if ret else (energy,grad)
def controls():
 rows=[]
 for axis,kn in enumerate(KNOTS):
  f,w,s=curve(kn,axis);chk(np.max(abs(f-N))<1e-10,"source knot resultant")
  eps=(kn[:-1]+kn[1:])*.5;f,w,s=curve(eps,axis);A=.01;Kref=SLOPES[axis][0];C=np.sqrt(2*w/Kref);alpha=1/(A*Kref)
  energy=C*C/(2*alpha);dc=f/(Kref*C)
  chk(np.max(abs(energy-A*w))<1e-12 and np.max(abs(C*dc/alpha-A*f))<1e-10,"energy-equivalent XPBD compliance")
  q=1e-8;fd=(curve(eps+q,axis)[1]-curve(eps-q,axis)[1])/(2*q)
  chk(np.max(abs(fd-f))<1e-6,"force is energy derivative")
  rows.append(dict(axis=axis,knots=kn.tolist(),resultants_N_m=N.tolist(),segment_slopes_N_m=SLOPES[axis].tolist(),kref_N_m=Kref,midpoint_equivalent_C=C.tolist(),alpha_per_J=alpha))
  for invalid in (-.001,kn[-1]+1e-4):
   try:curve(np.array([invalid]),axis)
   except ValueError:pass
   else:raise ValueError("outside curve accepted")
 # bending pure uniform curvature, actual B principal only.
 for n in (2,4,8):
  L=.2;w=.05;h=L/n;kap=2.;th=kap*h
  for axis,b in enumerate(B):
   ep=n*.5*(b*w/h)*th*th;chk(abs(ep-.5*b*L*w*kap*kap)<1e-20,"bend mesh invariant")
   rows.append(dict(axis=axis,subdivisions=n,bending_energy_J=ep))
 return rows
def equilibrium():
 out=[]
 for n in (2,4,8):
  for axis in (0,1):
   lengths=(.2,.05) if axis==0 else (.05,.2);r,f=mesh(n,*lengths);a,c=prepare(r,f);P=r.copy();L=.2;W=.05
   fixed=np.zeros_like(r,dtype=bool);fixed[np.isclose(r[:,axis],0),axis]=True;fixed[0,1-axis]=True;free=~fixed
   ids=np.flatnonzero(np.isclose(r[:,axis],L));ii=ids[np.argsort(r[ids,1-axis])];weights=np.full(len(ii),W/n);weights[[0,-1]]*=.5
   prev=np.zeros_like(r)
   for stage,load in enumerate(N[1:]):
    _,_,J=eval_mem(P,f,a,c,True);H=np.zeros((r.size,r.size))
    coeff=[SLOPES[0][0],SLOPES[1][0],G];coeff[axis]=SLOPES[axis][stage]
    for t,tri in enumerate(f):
     dof=np.array([2*i+j for i in tri for j in (0,1)]);block=np.zeros((6,6))
     for k,jac in zip(coeff,J,strict=True):
      v=jac[t].ravel();block+=a[t]*k*np.outer(v,v)
     H[np.ix_(dof,dof)]+=block
    force=np.zeros_like(r);force[ii,axis]=load*weights;ff=free.ravel();K=H[np.ix_(ff,ff)];np.linalg.cholesky(K)
    P[free]+=np.linalg.solve(K,(force-prev).ravel()[ff]);prev=force
    en,grad=eval_mem(P,f,a,c);strain=float(np.mean(P[ii,axis])/L-1.);expected=KNOTS[axis][stage+1]
    err=float(np.max(abs((grad-force)[free])))
    chk(abs(strain-expected)<1e-10 and err<1e-7,"measured load equilibrium")
    out.append(dict(n=n,axis=axis,load_N_m=float(load),applied_force_N=float(force[:,axis].sum()),strain=strain,source_strain=float(expected),force_residual_N=err,energy_J=en))
 return out
if __name__=="__main__":
 x=dict(passed=True,source="Rudolf et al.2026 Table1–2 doi.org/10.35530/IT.077.02.202556",license="CC BY4.0 university reference",rho_kg_m2=rho,source_thickness_m=.00144,source_dc=.87,controls=controls(),equilibria=equilibrium(),scope="modern FB4 low-load tangent interpolation/static units; no drape, old curtain uncalibrated")
 Path(__file__).with_name("unit-evidence.json").write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");print("PASS",len(x["controls"]),len(x["equilibria"]),"max force residual",max(v["force_residual_N"] for v in x["equilibria"]))
