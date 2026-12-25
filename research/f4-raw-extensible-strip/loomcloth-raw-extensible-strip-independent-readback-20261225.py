"""Independent readback of immutable raw extensible F4 strip. No BVP/IVP/producer import."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,time,math
import numpy as np
from numpy.polynomial.legendre import leggauss
t0=time.monotonic()
b=Path("loomcloth-raw-extensible-strip-private-20261225")
cor=Path("loomcloth-tear-curtain-local/corrected")
files={"PLAN.md":"2ec0a8ad4ed374572648e5442f1fb522ed3d2e2504e8b355a2adb29e0c0d6c79","reference.py":"fa60a5bc296560357009cd732d65efaae649752b9da59603efd51a7a6a418ede","actual/bvp-raw-receipt.json":"2f068d7aae884bbcf682be337a78d6126006bc9d2494822f3c25bdb10c3e3b53","actual/shoot-raw-receipt.json":"b787b5bec29a1404f5d1406aa5f39e08e4fdb93623b7e4828ac639eb9384548f","actual/root-raw-receipt.json":"46800643454ce2723cd3083bc8f0d080f25b34e3e249dd8f90861e8b9f92d8fc","actual/failure.json":"744e324a9d8fddcbfca3e4866ee030ed69ad30696ff946d8601d28751a2aa643","actual/preflight.json":"4b16404abd4ba4646d047b19dda4023bb6e6504e63a05b8e8a60b18dbe26e689"}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in files.items():assert sha(b/n)==h
def raw(name):
 r=json.loads((b/"actual"/(name+"-receipt.json")).read_text());p=b/"actual"/(name+".npz")
 assert r["plan_sha256"]==files["PLAN.md"] and r["source_sha256"]==files["reference.py"] and sha(p)==r["raw_sha256"] and r["state"]=="RAW_PRESERVED_BEFORE_SUMMARY"
 with np.load(p,allow_pickle=False) as d:a={k:d[k] for k in d.files}
 assert a.keys()==r["arrays"].keys()
 for k,x in a.items():
  z=r["arrays"][k];assert x.dtype.str==z["dtype"] and list(x.shape)==z["shape"] and hashlib.sha256(x.tobytes()).hexdigest()==z["sha256"]
  if x.dtype.kind=="f":assert np.isfinite(x).all()
 return a,r["raw_sha256"]
bv,hbv=raw("bvp-raw");sh,hsh=raw("shoot-raw");r,hr=raw("root-raw")
assert hr=="848e71726eb7e53365f5cec5148f4c5d79baf2ca9d4c5c8e0072c1ff502a0484"
fail=json.loads((b/"actual/failure.json").read_text());assert (fail["status"],fail["stage"],fail["error"],fail["old_HOLD_unchanged"])==("HOLD","ROOT_READBACK","actual raw moment derivative residual",True)
assert not (b/"actual/root-diagnostics.json").exists() and not (b/"actual/geometry-raw.npz").exists()
old=cor/"f4-c1-strip-equilibrium/actual/arrays.npz";assert sha(old)=="2eab5523af9d0d7559c3f0889ca867e4cf65e2843769d158f2cedea01d28797b"
with np.load(old,allow_pickle=False) as o:assert r["old_reference"].tobytes()==o["load0.025_BVP"].tobytes()
L=.06;w=.005;Y=98.07/.014;B=7.6e-6;q=.025*.1618*9.81;weight=q*L*w
beta=q*L**3/B;gamma=B/(Y*L**2)
x=r["curve_x"];y=r["curve_y"];yp=r["curve_yp"]
assert x.shape==(327,) and x[0]==0 and x[-1]==1 and (np.diff(x)>0).all()
assert x.tobytes()==bv["x"].tobytes() and r["original_y"].tobytes()==bv["y"].tobytes() and yp.tobytes()==bv["yp"].tobytes()
assert np.array_equal(y,bv["y"]) and y[0,0]==0 and y[1,-1]==0
# Hermite coefficients independently reconstruct exactly using the Bernstein end-value/control definition.
def f(v):return F(float(v))
Qx=list(map(f,x));Yq=[[f(v) for v in z] for z in y];Dq=[[f(v) for v in z] for z in yp]
coef=np.empty(r["coeff"].shape,dtype=object)
for k in range(2):
 for i,(a,b1) in enumerate(zip(Qx[:-1],Qx[1:])):
  h=b1-a;B0=Yq[k][i];B3=Yq[k][i+1];B1=B0+h*Dq[k][i]/3;B2=B3-h*Dq[k][i+1]/3
  c=[B0,3*(B1-B0),3*(B2-2*B1+B0),B3-3*B2+3*B1-B0]
  for j,v in enumerate(c):assert F(r["coeff_fraction"][k,i,j])==v;coef[k,i,j]=v
assert np.array_equal(coef.astype(float),r["coeff"])
u=r["u"];assert np.array_equal(u,np.arange(257)/256)
ix=np.minimum(np.searchsorted(x,u,side="right")-1,325)
# Direct exact polynomial and first + second derivative evaluation at immutable sample times.
vals=np.zeros((3,2,len(u)))
for j,(uu,i) in enumerate(zip(u,ix)):
 h=Qx[i+1]-Qx[i];z=(f(uu)-Qx[i])/h
 for k in range(2):
  c=coef[k,i]
  vals[0,k,j]=float(sum(c[p]*z**p for p in range(4)))
  vals[1,k,j]=float(sum(p*c[p]*z**(p-1) for p in range(1,4))/h)
  vals[2,k,j]=float(sum(p*(p-1)*c[p]*z**(p-2) for p in range(2,4))/h**2)
v,d,dd=vals
maxabs=lambda a:float(np.max(np.abs(a)))
verify=[maxabs(v-r["state"]),maxabs(d-r["state_d"]),maxabs(dd-r["state_dd"])]
assert max(verify)<1e-12
ell=r["ell"];theta,mu=v;theta1,mu1=d;theta2,mu2=dd
assert np.all((ell>.999)&(ell<1.001))
Fres=ell-1+gamma*(mu**2/ell**3-beta*(1-u)*np.sin(theta))
# No numerical root solver: exact implicit derivative of frozen algebraic branch, using saved ell.
ell1=gamma*(beta*((1-u)*np.cos(theta)*theta1-np.sin(theta))-2*mu*mu1/ell**3)/(1-3*gamma*mu**2/ell**4)
assert maxabs(ell1-r["ell_u"])<1e-19
r1=theta1-mu/ell**2;r2=mu1+beta*(1-u)*ell*np.cos(theta)
ce=Y*(ell-1)+B*ell*(theta1/L)**2-q*L*(1-u)*np.sin(theta)
m=B/L*ell**2*theta1
ms=B/L**2*(2*ell*ell1*theta1+ell**2*theta2)
rt=-ms-q*L*(1-u)*ell*np.cos(theta)
assert maxabs(ce-r["root_Ce"])<1e-12 and maxabs(m-r["root_m"])<1e-18 and maxabs(ms-r["root_m_s"])<1e-14 and maxabs(rt-r["root_Rtheta"])<1e-14
R=maxabs(rt)/(q*L);i=int(np.argmax(abs(rt)));assert R>1e-7 and maxabs(np.stack([r1,r2]))<=1e-7 and maxabs(Fres)<=5e-14 and maxabs(ce)/Y<=1e-7
# Exact identity: theta derivative compatibility defect contributes the differentiated moment error.
r1prime=theta2-mu1/ell**2+2*mu*ell1/ell**3
compatprime=2*ell*ell1*r1+ell**2*r1prime
split=-(r2+compatprime)/beta
assert maxabs(split-rt/(q*L))<1e-14
# Evaluate both one-sided second derivatives at all already stored BVP knots (readback, no different geometry).
# A single fixed-point ell evaluation and one explicit Newton correction merely evaluate the previously pinned algebraic law;
# they do not solve or change any BVP/IVP state. Residual bounds are checked.
def ell_eval(u,theta,mu):
 e=1-gamma*(mu**2-beta*(1-u)*np.sin(theta))
 fe=e-1+gamma*(mu**2/e**3-beta*(1-u)*np.sin(theta))
 e=e-fe/(1-3*gamma*mu**2/e**4)
 assert maxabs(e-1+gamma*(mu**2/e**3-beta*(1-u)*np.sin(theta)))<1e-14
 return e
eK=ell_eval(x,*y)
node_r1=yp[0]-y[1]/eK**2;node_r2=yp[1]+beta*(1-x)*eK*np.cos(y[0])
def knot_strong(direction):
 sel=slice(None,-1) if direction=="right" else slice(1,None)
 dd2=np.array([float((2*c[2]+(0 if direction=="right" else 6*c[3]))/(Qx[i+1]-Qx[i])**2) for i,c in enumerate(coef[0])])
 eu=eK[sel];th=y[0,sel];m0=y[1,sel];du=yp[0,sel];dm=yp[1,sel];uu=x[sel]
 ep=gamma*(beta*((1-uu)*np.cos(th)*du-np.sin(th))-2*m0*dm/eu**3)/(1-3*gamma*m0**2/eu**4)
 return -(B/L**2*(2*eu*ep*du+eu**2*dd2)+q*L*(1-uu)*eu*np.cos(th))/(q*L)
kr=knot_strong("right");kl=knot_strong("left")
# Independently integrate frozen polynomial once with 24-point Gauss quadrature, not the original 8/16/32.
# Independent formulas use endpoint Bernstein basis for value, with exact stored cubic coefficients converted to double.
seq=np.unique(np.r_[x,u]);g,gw=leggauss(24);dq=np.diff(seq)
uq=(seq[:-1,None]+dq[:,None]*(g+1)/2).ravel();ww=(dq[:,None]*gw/2).ravel()*L
idx=np.minimum(np.searchsorted(x,uq,side="right")-1,325);lu=(uq-x[idx])/(x[idx+1]-x[idx]);h=x[idx+1]-x[idx]
# Reconstruct Bernstein controls exactly from saved end samples, evaluate value & derivative.
A=y[:,idx];D=y[:,idx+1];Bb=A+h*yp[:,idx]/3;C=D-h*yp[:,idx+1]/3
thm=A*(1-lu)**3+3*Bb*lu*(1-lu)**2+3*C*lu**2*(1-lu)+D*lu**3
thmd=3*((Bb-A)*(1-lu)**2+2*(C-Bb)*lu*(1-lu)+(D-C)*lu**2)/h
eq=ell_eval(uq,*thm);thq=thm[0]
dx=eq*np.cos(thq);dz=eq*np.sin(thq)
arr=np.stack([dx,dz,eq,.5*Y*(eq-1)**2,.5*B*(eq*thmd[0]/L)**2,q*L*(1-uq)*dz,q*L*(1-uq)*dx],axis=1)
cum=np.vstack([np.zeros(7),np.cumsum(np.sum((ww[:,None]*arr).reshape(-1,24,7),axis=1),axis=0)])[np.searchsorted(seq,u)]
integ_error=[maxabs(cum-r["integrals_q"+str(k)]) for k in (8,16,32)]
assert max(integ_error)<1e-13 and maxabs(cum[:,:2]-r["actual_positions"])<1e-13
# Independent BVP result vs saved dense shooting samples and separately saved native IVP terminal positions.
ss=r["shoot_state"];sx=r["shoot_positions"]
assert np.array_equal(ss[:,0],sh["states"][:,-1]) and np.array_equal(ss[:,-1],sh["states"][:,0])
assert sh["times"][0]==1 and sh["times"][-1]==0 and np.all(np.diff(sh["times"])<0)
assert maxabs(sx-(ss[2:]-ss[2:,0,None]).T*L)<1e-16
shoot_e=r["shoot_ell"];shoot_F=shoot_e-1+gamma*(ss[1]**2/shoot_e**3-beta*(1-u)*np.sin(ss[0]))
shoot_pos=maxabs(sx-r["actual_positions"]);shoot_state=maxabs(ss[:2]-r["state"]);shoot_stretch=maxabs(shoot_e-ell)
assert maxabs(shoot_F)<=5e-14 and shoot_pos<=1e-8 and max(shoot_state,shoot_stretch)<=1e-7
mom=w*m[0];momsh=w*B/L*ss[1,0];torque=w*cum[-1,6];oldmom=w*B/L*r["old_reference"][1,0]
tipmom=abs(w*m[-1]);assert abs(mom-torque)<=1e-4*weight*L and abs(momsh-mom)<=1e-6*abs(mom) and tipmom<=1e-8*weight*L
out={"scope":"saved ROOT_READBACK only, unchanged HOLD, no geometry/full weak/modal stage nor BVP/IVP ever run by this check","raw_sha256":{"bvp":hbv,"shoot":hsh,"root":hr},"n_arrays":len(bv)+len(sh)+len(r),"nodes":len(x),"BVP_rms_residual_max":maxabs(bv["rms_residuals"]),"minmax_knot_width": [float(np.diff(x).min()),float(np.diff(x).max())],"beta":beta,"gamma":gamma,"source_weight_N":weight,"hermite_exact_rational_coefficients":int(coef.size),"state_derivatives_reconstructed_diff":verify,"ell_minmax":[float(ell.min()),float(ell.max())],"ell_F_max":maxabs(Fres),"axial_relative_max":maxabs(ce)/Y,"ODE_max_eq":max(maxabs(r1),maxabs(r2)),"strong_theta_max_relative":R,"strong_theta_max_abs_N_per_m":maxabs(rt),"strong_gate":1e-7,"worst_saved_sample":{"index":i,"u":float(u[i]),"knot_interval_index":int(ix[i]),"knot_interval":[float(x[ix[i]]),float(x[ix[i]+1])],"r2_over_beta":float(-r2[i]/beta),"d_actual_moment_compatibility_over_beta":float(-compatprime[i]/beta),"normalized_signed_Rtheta":float(rt[i]/(q*L)),"theta_u":float(theta1[i]),"theta_uu":float(theta2[i]),"theta_derivative_defect":float(r1[i])},"max_node_ODE_defect":max(maxabs(node_r1),maxabs(node_r2)),"one_sided_knot_strong_relative_max":[maxabs(kr),maxabs(kl)],"strong_jump_max_relative":maxabs(kr[1:]-kl[:-1]),"shoot_native_nodes":int(sh["times"].size),"shoot_state_max":shoot_state,"shoot_ell_max":shoot_stretch,"shoot_position_component_max_m":shoot_pos,"independent_q24_all_integrals_error":integ_error,"actual_tip_m":r["actual_positions"][-1].tolist(),"actual_arc_m":float(cum[-1,2]),"energy_mem_bend_gravity_J":(cum[-1,3:6]*w*np.array([1.,1.,-1.])).tolist(),"clamp_moment_Nm":mom,"shoot_clamp_moment_Nm":momsh,"gravity_moment_Nm":torque,"moment_relative_force_scale":float(abs(mom-torque)/(weight*L)),"tip_moment_Nm":tipmom,"old_reference_curve_max_distance_m":float(np.linalg.norm(r["actual_positions"]-r["old_reference"][2:].T,axis=1).max()),"old_reference_moment_relative":float(abs(mom-oldmom)/abs(oldmom)),"wall_s":time.monotonic()-t0}
print(json.dumps(out,indent=2,allow_nan=False))
