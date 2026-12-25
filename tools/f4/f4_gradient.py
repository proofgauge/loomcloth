"""Independent modern F4 energy gradient and static load calibration only."""
import math,json
from pathlib import Path
import numpy as np
from f4_unit import YW,YF,GS,BW,BF,mesh,chk
def prepare(r,f):
 U=r[f];D=np.stack((U[:,1]-U[:,0],U[:,2]-U[:,0]),axis=-1)
 inv=np.linalg.inv(D);a=np.linalg.det(D)/2
 c=np.concatenate((-inv.sum(1,keepdims=True),inv),axis=1)
 chk(np.all(a>0),"positive rest area")
 return a,c
def membrane(p,f,a,c,return_constraints=False):
 x=p[f];F=np.einsum("tid,tij->tdj",x,c);w=F[:,:,0];q=F[:,:,1]
 lw=np.linalg.norm(w,axis=1);lq=np.linalg.norm(q,axis=1);chk(np.all(lw>0) and np.all(lq>0),"nonzero stretch")
 nw=w/lw[:,None];nq=q/lq[:,None]
 d=np.einsum("ti,ti->t",nw,nq);chk(np.all(abs(d)<.98),"nondegenerate small-strain shear contract")
 ang=np.arcsin(d);ew=lw-1;ef=lq-1;den=np.sqrt(1-d*d)
 gw=(nq-d[:,None]*nw)/(lw*den)[:,None];gq=(nw-d[:,None]*nq)/(lq*den)[:,None]
 # Three dimensionless strain constraint derivatives, per triangle vertex
 dw=c[:,:,0,None]*nw[:,None,:];dq=c[:,:,1,None]*nq[:,None,:]
 da=c[:,:,0,None]*gw[:,None,:]+c[:,:,1,None]*gq[:,None,:]
 energy=np.sum(.5*a*(YW*ew*ew+YF*ef*ef+GS*ang*ang))
 local=a[:,None,None]*(YW*ew[:,None,None]*dw+YF*ef[:,None,None]*dq+GS*ang[:,None,None]*da)
 grad=np.zeros_like(p)
 for k in range(3):np.add.at(grad,f[:,k],local[:,k])
 return (float(energy),grad,(ew,ef,ang),(dw,dq,da)) if return_constraints else (float(energy),grad)
def hinge(x):
 # Ordered four vertices: edge i,j ; triangles i,j,k ; j,i,l.
 u=x[1]-x[0];v=x[2]-x[0];w=x[0]-x[1];z=x[3]-x[1]
 A=np.cross(u,v);B=np.cross(w,z)
 le=np.linalg.norm(u);la=np.linalg.norm(A);lb=np.linalg.norm(B)
 chk(min(le,la,lb)>1e-12,"nondegenerate hinge")
 e=u/le;n=A/la;m=B/lb
 co=float(n@m);si=float(e@np.cross(n,m));th=math.atan2(si,co)
 chk(abs(th)<math.pi*.95,"hinge angle not near branch cut")
 out=np.empty((4,3))
 for i in range(4):
  for j in range(3):
   dx=np.zeros_like(x);dx[i,j]=1.
   du=dx[1]-dx[0];dv=dx[2]-dx[0];dw=dx[0]-dx[1];dz=dx[3]-dx[1]
   dA=np.cross(du,v)+np.cross(u,dv);dB=np.cross(dw,z)+np.cross(w,dz)
   de=(du-e*(e@du))/le;dn=(dA-n*(n@dA))/la;dm=(dB-m*(m@dB))/lb
   dco=float(dn@m+n@dm);dsi=float(de@np.cross(n,m)+e@(np.cross(dn,m)+np.cross(n,dm)))
   out[i,j]=(co*dsi-si*dco)/(co*co+si*si)
 return th,out

def finite_diff(x,fn,h=1e-7):
 g=np.empty_like(x)
 for i in range(len(x)):
  for j in range(x.shape[1]):
   y=x.copy();y[i,j]+=h;a=fn(y);y[i,j]-=2*h;b=fn(y);g[i,j]=(a-b)/(2*h)
 return g
def checks():
 r,f=mesh(2);a,c=prepare(r,f);p=np.column_stack((r,np.zeros(len(r))))
 q=p.copy();q[:,0]*=1.006;q[:,1]*=1.017;q[:,0]+=.03*q[:,1];q[:,2]=.003*np.sin(30*q[:,0])*np.sin(20*q[:,1])
 val,g=membrane(q,f,a,c);fd=finite_diff(q,lambda x:membrane(x,f,a,c)[0])
 err=float(np.max(abs(g-fd)));rel=err/max(1e-12,float(np.max(abs(g))))
 chk(rel<1e-6 and np.linalg.norm(g.sum(0))<1e-10 and np.linalg.norm(np.cross(q,g).sum(0))<1e-10,"membrane analytic derivative/force/torque")
 nodes=np.array([[0,0,0],[.03,0,0],[.01,.02,.002],[.02,-.02,.004]],float)
 th,d=hinge(nodes);fdd=finite_diff(nodes,lambda x:hinge(x)[0],h=1e-8)
 e2=float(np.max(abs(d-fdd)));r2=e2/max(1e-12,float(np.max(abs(d))))
 chk(r2<1e-7 and np.linalg.norm(d.sum(0))<1e-9 and np.linalg.norm(np.cross(nodes,d).sum(0))<1e-9,"hinge analytic derivative/force/torque")
 return dict(membrane_gradient_max_abs_error=err,membrane_gradient_rel_error=rel,hinge_gradient_rel_error=r2,
             membrane_net_force_N=float(np.linalg.norm(g.sum(0))),membrane_net_torque_Nm=float(np.linalg.norm(np.cross(q,g).sum(0))))
def equilibria():
 out=[]
 # Planar loaded reference: no geometric sag; left edge fixed normal motion,
 # one tangent DOF pinned to remove translation. Uniform resultant loading
 # on other edge; constant-strain element and no Poisson coupling assumption.
 for n in (2,4,8):
  r,f=mesh(n);a,c=prepare(r,f)
  for axis,target in ((0,.014),(1,.049)):
   L=.1;W=.1;fixed=np.zeros_like(r,dtype=bool)
   fixed[np.isclose(r[:,axis],0),axis]=True;fixed[0,1-axis]=True
   free=~fixed
   force=np.zeros_like(r)
   ids=np.flatnonzero(np.isclose(r[:,axis],L))
   ii=ids[np.argsort(r[ids,1-axis])];weights=np.full(len(ii),W/n);weights[[0,-1]]*=.5
   force[ii,axis]=98.07*weights
   # The source-range homogeneous traction fixture has an affine linear
   # equilibrium. Assemble the exact zero-strain tangent from the three
   # material Jacobians and solve once; verify the full nonlinear energy
   # gradient at that computed solution. No out-of-range line-search trials.
   _,_,_,J=membrane(r,f,a,c,return_constraints=True)
   H=np.zeros((r.size,r.size))
   for t,tri in enumerate(f):
    dof=np.array([2*i+j for i in tri for j in (0,1)])
    block=np.zeros((6,6))
    for stiffness,jac in zip((YW,YF,GS),J,strict=True):
     v=jac[t].ravel();block+=a[t]*stiffness*np.outer(v,v)
    H[np.ix_(dof,dof)]+=block
   ff=free.ravel();K=H[np.ix_(ff,ff)];np.linalg.cholesky(K)
   d=np.linalg.solve(K,force.ravel()[ff])
   P=r.copy();P[free]+=d
   strain=float(np.mean(P[ii,axis])/L-1.)
   energy,g=membrane(P,f,a,c);residual=float(np.max(abs((g-force)[free])))
   analytic=r.copy();analytic[:,axis]*=1+target;delta=float(np.max(abs(P-analytic)))
   chk(residual<1e-8 and abs(strain-target)<1e-8 and delta<1e-9,"static traction solve")
   out.append(dict(n=n,axis=axis,expected_strain=target,measured_strain=strain,max_displacement_error_m=delta,force_residual_N=residual,iterations=1,objective=energy-float(np.sum(force*(P-r)))))
 return out
if __name__=="__main__":
 x=dict(passed=True,gradient=checks(),equilibria=equilibria(),scope="modern F4 FAST low-load secant geometry/static calibration, no drape/ancient cloth")
 Path(__file__).with_name("gradient-evidence.json").write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
 print(json.dumps(x))
