"""Constitutive geometry/unit controls for a measured modern wool surrogate."""
import math,json
from pathlib import Path
import numpy as np
SIGMA=.1618
YW=98.07/.014
YF=98.07/.049
GS=33.
BW=7.6e-6
BF=3.9e-6
def chk(x,m):
 if not x:raise ValueError(m)
def mesh(n,L=.1,W=.1):
 r=np.asarray([(L*i/n,W*j/n) for j in range(n+1) for i in range(n+1)],float)
 f=[]
 for j in range(n):
  for i in range(n):
   a=j*(n+1)+i;b=a+1;c=a+n+1;d=c+1
   f.extend(((a,b,d),(a,d,c)))
 return r,np.asarray(f,int)
def evaluate(r,f,p):
 U=r[f];X=p[f];Dm=np.stack((U[:,1]-U[:,0],U[:,2]-U[:,0]),axis=-1)
 Dx=np.stack((X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=-1)
 F=Dx@np.linalg.inv(Dm);a=np.linalg.det(Dm)/2
 Xw=F[:,:,0];Xf=F[:,:,1];lw=np.linalg.norm(Xw,axis=1);lf=np.linalg.norm(Xf,axis=1)
 chk(np.all(a>0) and np.all(lw>0) and np.all(lf>0),"nondegenerate material coordinates")
 ew=lw-1;ef=lf-1;cos=np.einsum("ij,ij->i",Xw,Xf)/(lw*lf);ang=np.arcsin(np.clip(cos,-1,1))
 return dict(area=float(a.sum()),mass=float(np.sum(a*SIGMA)),
   energy=float(np.sum(.5*a*(YW*ew*ew+YF*ef*ef+GS*ang*ang))),
   warp_energy=float(np.sum(.5*a*YW*ew*ew)),weft_energy=float(np.sum(.5*a*YF*ef*ef)),shear_energy=float(np.sum(.5*a*GS*ang*ang)),
   warp_resultant=float(np.sum(a*YW*ew)/np.sum(a)),weft_resultant=float(np.sum(a*YF*ef)/np.sum(a)),
   shear_resultant=float(np.sum(a*GS*ang)/np.sum(a)),
   sample_warp_alpha=float(1/(a[0]*YW)),sample_weft_alpha=float(1/(a[0]*YF)),sample_shear_alpha=float(1/(a[0]*GS)))
def rotate(p):
 t=.67;c=math.cos(t);s=math.sin(t);R=np.array([[c,0,s],[0,1,0],[-s,0,c]])
 return p@R.T+np.array([1.,-2.,.7])
def units():
 rows=[]
 for n in (2,4,8):
  r,f=mesh(n);p=np.column_stack((r,np.zeros(len(r))))
  a=evaluate(r,f,p);b=evaluate(r,f,rotate(p))
  chk(a["energy"]<1e-25 and b["energy"]<1e-20,"rigid zero energy")
  for axis,e,Y,key in ((0,.014,YW,"warp"),(1,.049,YF,"weft")):
   p1=p.copy();p1[:,axis]*=1+e;q=evaluate(r,f,p1);qr=evaluate(r,f,rotate(p1))
   expected=.5*.01*Y*e*e
   chk(abs(q["energy"]-expected)<1e-12 and abs(q[key+"_resultant"]-98.07)<1e-10,"test load resultant/energy")
   chk(abs(qr["energy"]-q["energy"])<1e-11,"deformation frame invariance")
   rows.append(dict(n=n,test=key,**q))
  t=math.radians(4.0);p2=np.column_stack((r[:,0]+r[:,1]*math.sin(t),r[:,1]*math.cos(t),np.zeros(len(r))))
  q=evaluate(r,f,p2);chk(abs(q["energy"]-.5*.01*GS*t*t)<1e-12 and abs(q["shear_resultant"]-GS*t)<1e-12,"shear energy/resultant")
  rows.append(dict(n=n,test="pure yarn angle",**q))
  # Uniform strip principal curvature. Analytical hinge stencil in
  # a strip; no claim general anisotropic curved shell discretization.
  length=.3;width=.04;dh=length/n;curvature=2.0;theta=curvature*dh
  for name,B in (("warp bend",BW),("weft bend",BF)):
   k=B*width/dh;total=n*.5*k*theta**2;expect=.5*B*length*width*curvature**2
   chk(abs(total-expect)<1e-20,"mesh-independent strip bending")
   rows.append(dict(n=n,test=name,energy=total,alpha_radians=1/k,curvature=curvature))
 return dict(passed=True,model="F4 FAST uncoupled secant surrogate",rho_kg_m2=SIGMA,warp_N_m=YW,weft_N_m=YF,shear_N_m_rad=GS,bend_warp_Nm=BW,bend_weft_Nm=BF,
             source="https://www.mdpi.com/1996-1944/14/21/6259 Tables1–3, 2026-12-25",records=rows,
             no_trajectory=True,no_actual_drape=True,no_curtain_calibration=True)
if __name__=="__main__":
 x=units();Path(__file__).with_name("unit-evidence.json").write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
 print("PASS rows",len(x["records"]),"Yw",YW,"Yf",YF,"G",GS,"sigma",SIGMA)
