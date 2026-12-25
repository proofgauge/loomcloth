"""Analytic local quadratic material curvature energy gradient, research only."""
from pathlib import Path
import json,math
import numpy as np
from compare import mesh,areas,cylinder,ck
def prep(r,f,n,h):
 ar=areas(r,f);av=np.zeros(len(r))
 for t in range(3):np.add.at(av,f[:,t],ar/3)
 st=[];conds=[]
 for j in range(n+1):
  for i in range(n+1):
   ix=j*(n+1)+i
   ids=np.array([q*(n+1)+s for q in range(max(0,j-2),min(n,j+2)+1) for s in range(max(0,i-2),min(n,i+2)+1) if q*(n+1)+s!=ix],int)
   uv=(r[ids]-r[ix])/h;u,v=uv.T;M=np.column_stack((u,v,.5*u*u,u*v,.5*v*v))
   ck(np.linalg.matrix_rank(M)==5,"rest stencil rank")
   condition=float(np.linalg.cond(M));ck(condition<100,"rest stencil conditioning")
   H=np.linalg.pinv(M);st.append((ix,ids,H,av[ix]));conds.append(condition)
 return st,max(conds)
def Egrad(p,st,h,Bu,Bv,Buv,D):
 ck(Bu>0 and Bv>0 and Buv*Buv<Bu*Bv and D>0,"synthetic full bending tensor positive")
 e=0.;grad=np.zeros_like(p);curv=[]
 for i,ids,H,area in st:
  C=H@(p[ids]-p[i]);a=C[0]/h;b=C[1]/h;d=C[2:]/h**2
  s=np.cross(a,b);r=float(np.linalg.norm(s));ck(r>1e-10,"surface rank")
  n=s/r;k=d@n;ku,kuv,kv=k
  e+=.5*area*(Bu*ku*ku+Bv*kv*kv+2*Buv*ku*kv+4*D*kuv*kuv)
  m=np.array([area*(Bu*ku+Buv*kv),4*area*D*kuv,area*(Bv*kv+Buv*ku)])
  gn=m@d;gs=(gn-n*(n@gn))/r;ga=np.cross(b,gs);gb=np.cross(gs,a)
  G=np.vstack((ga/h,gb/h,m[:,None]*n[None,:]/h**2));g=H.T@G
  np.add.at(grad,ids,g);grad[i]-=g.sum(0);curv.append(k)
 return float(e),grad,np.array(curv)
def fd(p,fn):
 out=np.empty_like(p);h=1e-7
 for i in range(len(p)):
  for j in range(3):
   x=p.copy();x[i,j]+=h;a=fn(x);x[i,j]-=2*h;b=fn(x);out[i,j]=(a-b)/(2*h)
 return out
def units():
 B=.01;D=B/2;R=.1;rows=[]
 r,f,h=mesh(4,"alternating");st,cond=prep(r,f,4,h)
 # Synthetic mixed smooth curvature, not measured fabric.
 p=np.column_stack((r,2*r[:,0]*r[:,1]+.8*r[:,0]**2+.3*r[:,1]**2));p[:,0]+=.005*r[:,1]
 e,g,k=Egrad(p,st,h,B,B,0,D);fg=fd(p,lambda x:Egrad(x,st,h,B,B,0,D)[0])
 rel=float(np.max(abs(g-fg))/max(np.max(abs(g)),1e-12));ck(rel<1e-6,"analytic curvature energy gradient")
 fnet=float(np.linalg.norm(g.sum(0)));torque=float(np.linalg.norm(np.cross(p,g).sum(0)))
 ck(fnet<1e-10 and torque<1e-10,"internal resultant/torque")
 t=.7;Q=np.array([[math.cos(t),0,math.sin(t)],[0,1,0],[-math.sin(t),0,math.cos(t)]])
 er,gr,kr=Egrad(p@Q.T+[1,-.7,2],st,h,B,B,0,D)
 ck(abs(er-e)<1e-10 and np.max(abs(gr-g@Q.T))<1e-8,"rigid gradient covariance")
 flat=np.column_stack((1.01*r[:,0]+.02*r[:,1],1.02*r[:,1],.1*r[:,0]))
 ef,gf,_=Egrad(flat,st,h,B,B,0,D);ck(ef<1e-20 and np.max(abs(gf))<1e-9,"flat affine zero curvature")
 for n in (8,16,32):
  r,f,h=mesh(n,"alternating")
  # Fixed deterministic perturbation in material coordinates; boundaries unchanged.
  rr=r.copy()
  for j in range(1,n):
   for i in range(1,n):
    ix=j*(n+1)+i;rr[ix]+=h*.15*np.array([math.sin(i*7.13+j*4.1),math.cos(j*5.2-i*3.4)])
  st,co=prep(rr,f,n,h)
  p=cylinder(rr,np.array([2**-.5,2**-.5]),4.)
  ec,gg,kk=Egrad(p,st,h,B,B,0,D);expected=.5*B*16*areas(rr,f).sum()
  rows.append(dict(n=n,irregular_relative_error=abs(ec/expected-1),max_condition=co))
  # Strong idealized crease along material midline; undeformed rest stays
  # regular; no finite physical radius or material fracture asserted.
  st2,c2=prep(r,f,n,h);u=r[:,0]-.05;theta=.6
  q=np.column_stack((u*np.cos(theta),r[:,1],abs(u)*np.sin(theta)))
  ec,gc,kc=Egrad(q,st2,h,B,B,0,D);rows[-1]["ideal_sharp_fold_energy_J"]=ec
 ck(rows[-1]["irregular_relative_error"]<.02 and rows[-1]["irregular_relative_error"]<rows[0]["irregular_relative_error"],"irregular cylinder refinement")
 ck(all(b["ideal_sharp_fold_energy_J"]>a["ideal_sharp_fold_energy_J"] for a,b in zip(rows,rows[1:])),"ideal sharp fold divergence check")
 return dict(passed=True,fd_relative_error=rel,net_force_N=fnet,net_torque_Nm=torque,rigid_energy_difference_J=abs(er-e),rigid_gradient_error=float(np.max(abs(gr-g@Q.T))),flat_energy_J=ef,records=rows,
     scope="synthetic tensor math gradient and structured irregular rest only; not measured mixed cloth or dynamics")
if __name__=="__main__":
 x=units();Path(__file__).with_name("gradient-evidence.json").write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");print(json.dumps(x))
