import numpy as np,math,json,hashlib,time
from pathlib import Path
p=Path('loomcloth-tear-curtain-local/corrected/f4-elastica-strip');start=time.monotonic();E=json.load(open(p/'actual/evidence.json'));z=np.load(p/'actual/curves.npz',allow_pickle=False)
sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest()
assert sha(p/'PLAN.md')==E['plan_sha'] and sha(p/'elastica.py')==E['source_sha'] and sha(p/'actual/curves.npz')==E['curves_sha']
for f,s in E['frozen'].items():assert sha(p.parent/f)==s
t=z['t'];curves=z['curves'];names=z['names'].tolist();assert t.shape==(257,) and curves.shape==(6,4,257) and np.array_equal(t,np.linspace(0,1,257)) and np.isfinite(curves).all()
L=E['physical']['L_m'];width=E['physical']['b_m'];sig=E['physical']['sigma'];grav=E['physical']['gravity_m_s2']
assert (L,width,sig,grav)==(.06,.005,.1618,9.81)
h=np.diff(t)
def reconstruct(th,k,n):
 a,b=np.polynomial.legendre.leggauss(n);u=(a+1)/2;w=b/2
 # per saved interval cubic Hermite theta and its exact first/second polynomial derivatives
 th0=th[:-1,None];th1=th[1:,None];k0=k[:-1,None];k1=k[1:,None];H=h[:,None]
 aa=2*(th0-th1)+H*(k0+k1);bb=3*(th1-th0)-H*(2*k0+k1);cc=H*k0
 U=th0+cc*u+bb*u*u+aa*u*u*u
 V=(cc+2*bb*u+3*aa*u*u)/H;A=(2*bb+6*aa*u)/(H*H);T=t[:-1,None]+H*u;wt=H*w
 # exact extrema of derivative of *saved sample Hermite*, not original solver's dense output
 amin=float(min(k));amax=float(max(k))
 for i in range(len(h)):
  if aa[i,0]!=0:
   r=-bb[i,0]/(3*aa[i,0])
   if 0<r<1:
    z0=float((cc[i,0]+2*bb[i,0]*r+3*aa[i,0]*r*r)/h[i]);amin=min(amin,z0);amax=max(amax,z0)
 X=L*np.sum(np.cos(U)*wt,axis=1);Y=L*np.sum(np.sin(U)*wt,axis=1);arc=L*np.sum(np.hypot(np.cos(U),np.sin(U))*wt)
 return dict(U=U,V=V,A=A,T=T,wt=wt,x=np.r_[0,np.cumsum(X)],y=np.r_[0,np.cumsum(Y)],arc=float(arc),kmin=amin,kmax=amax)
for i,row in enumerate(E['cases']):
 name=row['name'];B=E['physical']['Bwarp_Nm'] if i<2 else E['physical']['Bweft_Nm'];EI=B*width;w=row['line_weight_N_m'];beta=w*L**3/EI
 assert abs(EI-row['EI_Nm2'])<1e-20 and abs(beta-row['beta'])<1e-12
 W=w*L;Y=E['physical']['Ywarp_N_m'] if i<2 else E['physical']['Yweft_N_m'];assert abs(row['ideal_tension_only_extension_upper']-W/(Y*width))<1e-15
 a,b=curves[2*i:2*i+2];diff=np.max(abs(a-b),axis=1);print(name,"beta",beta,"saved BVP/shoot max theta/k/x/y",diff.tolist(),flush=True)
 assert diff[0]<=1e-7 and max(diff[2:])<=1e-8 and abs(diff[0]-row['independent_difference']['theta_rad'])<1e-15
 cm=[]
 for method,P in [('collocation',a),('shooting',b)]:
  th,k,x,y=P;R=reconstruct(th,k,16);Q=reconstruct(th,k,8)
  assert abs(th[0])<=1e-9 and abs(k[-1])<=1e-9 and min(th)>=-1e-10 and max(th)<math.pi/2-1e-10 and R['kmin']>=-1e-10
  U,V,A,T,wt=[R[j] for j in ('U','V','A','T','wt')];M=np.sum((1-T)*np.cos(U)*wt,axis=1);ki=np.r_[beta*np.cumsum(M[::-1])[::-1],0.]
  mr=float(np.max(abs(ki-k)));assert mr<=1e-7*max(1,beta)
  eq_dense=float(np.max(abs(A+beta*(1-T)*np.cos(U)))) # sampled Hermite ODE, distinct from native dense solution
  arc=R['arc'];assert abs(arc-L)<=1e-12
  coorderr=max(abs(R['x']-x).max(),abs(R['y']-y).max());assert coorderr<=1e-8
  assert np.all(np.diff(x)>0)
  chords=np.hypot(np.diff(x),np.diff(y));assert np.all(chords<=L*h+1e-12)
  en=float(EI/L*np.sum((.5*V*V-beta*(1-T)*np.sin(U))*wt))
  clamp=EI/L*k[0];moment=float(w*L*L*np.sum((1-T)*np.cos(U)*wt));mrel=abs(clamp-moment)/moment
  qdiff=float(max(abs(R['x']-Q['x']).max(),abs(R['y']-Q['y']).max()))
  m=row[method+'_metrics'];assert mrel<=1e-6 and abs(clamp-m['clamp_moment_Nm'])<1e-15 and abs(en-m['energy_J'])/abs(m['energy_J'])<1e-6 and abs(W-m['vertical_weight_N'])<1e-15 and abs(m['reconstructed_upward_reaction_N']-W)<1e-15
  print(name,method,"BC theta/ktip",[float(th[0]),float(k[-1])],"theta range",float(min(th)),float(max(th)),"hermite min derivative",R['kmin'],"moment node residual",mr,"Hermite ODE sample residual (not native)",eq_dense,"coordinate max diff",float(coorderr),"quadrature coord 8/16",qdiff,"arc",arc,"chord sum",float(chords.sum()),"load N",W,"clamp vs int moment Nm",clamp,moment,"relative",mrel,"energy",en,"tip mm",[float(x[-1]*1000),float(y[-1]*1000)],flush=True)
  cm.append((clamp,en))
 if i==0:
  theta_lin=beta*(1-(1-t)**3)/6;err=np.max(abs(a[0]-theta_lin))/(beta/6);yerr=abs(a[3,-1]/L-beta/8)/(beta/8);assert err<=beta**2/72+1e-8 and yerr<=beta**2/54+1e-8
  print("small independent analytic rel",float(err),float(yerr),"bounds",beta**2/72,beta**2/54)
# Negative controls expected exact analytic BC/residuals.
c=E['analytic_controls'];assert c['flat_zero_load']==dict(bc_error=0.,integral_residual=0.,passed=True)
assert c['flat_under_gravity_bad']==dict(bc_error=0.,integral_residual=.01,passed=False) # beta*.5
assert c['wrong_clamp']==dict(bc_error=.01,integral_residual=0.,passed=False)
assert c['nonzero_tip_moment']==dict(bc_error=.01,integral_residual=.01,passed=False)
print("all saved-array independent checks complete",time.monotonic()-start,flush=True)
