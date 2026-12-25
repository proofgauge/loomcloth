"""Measured-material static principal bending strip, no cloth simulation."""
import json,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
SOURCES={"F4 wool":(.1618,(7.6e-6,3.9e-6)),"FB4 cotton-linen":(.33996,(111.29e-6,134.16e-6))}
G=9.81;WIDTH=.04
def chk(x,m):
 if not x:raise ValueError(m)
def objective(t,L,rho,B):
 n=len(t);ds=L/n;k=B*WIDTH/ds
 diff=np.diff(t);U=.5*k*(2*t[0]**2+float(diff@diff))
 grad=np.zeros(n);grad[0]=2*k*t[0];grad[:-1]-=k*diff;grad[1:]+=k*diff
 mass=rho*WIDTH*ds;weight=(n-np.arange(n)-.5)
 V=-mass*G*ds*float(weight@np.sin(t))
 grad-=mass*G*ds*weight*np.cos(t)
 return U+V,grad,U,V
def run_one(L,n,rho,B):
 s=B*WIDTH/L
 def fun(t):
  e,g,_,_=objective(t,L,rho,B);return e/s,g/s
 res=minimize(fun,np.zeros(n),method="L-BFGS-B",jac=True,bounds=[(0,math.pi/2)]*n,
              options=dict(maxiter=1200,gtol=1e-10,ftol=1e-15,maxls=40,maxcor=20))
 t=res.x;e,g,U,V=objective(t,L,rho,B);ds=L/n
 x=np.r_[0,np.cumsum(ds*np.cos(t))];y=np.r_[0,np.cumsum(ds*np.sin(t))]
 length_err=float(np.max(abs(np.hypot(np.diff(x),np.diff(y))-ds)))
 # If a bound is active, use the proper projected gradient; otherwise
 # stationary force/torque is directly audited.
 pg=g.copy();pg[(t<=1e-12)&(g>0)]=0.;pg[(t>=math.pi/2-1e-12)&(g<0)]=0.
 resid=float(np.max(abs(pg))/s)
 chk(res.success and resid<=2e-6 and np.all(np.diff(x)>0.) and length_err<1e-12,"static equilibrium or geometric validity")
 return dict(N=n,length_m=L,rho_kg_m2=rho,B_Nm=B,x_m=x.tolist(),down_y_m=y.tolist(),theta_rad=t.tolist(),
   tip_x_m=float(x[-1]),tip_down_m=float(y[-1]),bending_J=U,gravity_J=V,scaled_stationarity=resid,
   max_length_error_m=length_err,iterations=int(res.nit),max_theta_rad=float(np.max(t)))
def main():
 t=np.linspace(.02,.2,12);e,g,*_=objective(t,.06,.1618,7.6e-6);fd=[]
 for i in range(len(t)):
  q=t.copy();q[i]+=1e-7;a=objective(q,.06,.1618,7.6e-6)[0];q[i]-=2e-7;b=objective(q,.06,.1618,7.6e-6)[0];fd.append((a-b)/2e-7)
 rel=float(np.max(abs(g-fd))/max(np.max(abs(g)),1e-12));chk(rel<1e-7,"analytic gradient")
 out=[]
 for name,(rho,Bs) in SOURCES.items():
  for axis,B in zip(("warp","weft"),Bs):
   short=run_one(.005,64,rho,B);analytic=rho*G*.005**4/(8*B);error=abs(short["tip_down_m"]-analytic)/analytic
   chk(error<.05,"small-deflection analytic control")
   profiles=[run_one(.06,n,rho,B) for n in (16,32,64)]
   d=math.hypot(profiles[-1]["tip_x_m"]-profiles[-2]["tip_x_m"],profiles[-1]["tip_down_m"]-profiles[-2]["tip_down_m"])/.06
   out.append(dict(material=name,axis=axis,small_deflection_relative_error=error,short_tip=short["tip_down_m"],small_analytic_tip=analytic,
       convergence_tip_difference_over_L=d,convergence_pass=d<=.01,profiles=profiles))
 x=dict(passed=all(v["convergence_pass"] for v in out),gradient_relative_error=rel,records=out,scope="static monotonic inextensible principal direction strip only; not actual drape/temple")
 Path(__file__).with_name("evidence.json").write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
 for v in out:print(v["material"],v["axis"],"tip x/down mm",v["profiles"][-1]["tip_x_m"]*1000,v["profiles"][-1]["tip_down_m"]*1000,"refine",v["convergence_tip_difference_over_L"],"short err",v["small_deflection_relative_error"])
 print("pass",x["passed"])
if __name__=="__main__":main()
