"""Original two curvature geometry diagnostics, no simulated cloth."""
from pathlib import Path
from collections import defaultdict
import math,json
import numpy as np
def ck(x,m):
 if not x:raise ValueError(m)
def mesh(n,mode):
 h=.1/n;r=np.array([(i*h,j*h) for j in range(n+1) for i in range(n+1)])
 f=[]
 for j in range(n):
  for i in range(n):
   a=j*(n+1)+i;b=a+1;c=a+n+1;d=c+1
   f.extend(((a,b,d),(a,d,c)) if (mode=="forward" or (i+j)%2==0) else ((a,b,c),(b,d,c)))
 return r,np.asarray(f,int),h
def cylinder(r,m,k):
 other=np.array([-m[1],m[0]]);u=r@m;v=r@other
 return np.column_stack((np.sin(k*u)/k,v,(1-np.cos(k*u))/k))
def areas(r,f):
 x=r[f];return .5*abs(np.linalg.det(np.stack((x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=-1)))
def energy_tensor(T,B,D):
 a,b,c=T[:,0,0],T[:,1,1],T[:,0,1]
 return .5*(B[0]*a*a+B[1]*b*b+4*D*c*c)
def vertex_tensor(r,p,n,h):
 out=[]
 for j in range(n+1):
  for i in range(n+1):
   idx=j*(n+1)+i
   js=[q*(n+1)+s for q in range(max(0,j-2),min(n,j+2)+1) for s in range(max(0,i-2),min(n,i+2)+1) if q*(n+1)+s!=idx]
   z=(r[js]-r[idx])/h;u,v=z.T
   M=np.column_stack((u,v,.5*u*u,u*v,.5*v*v));ck(np.linalg.matrix_rank(M)==5,"quadratic stencil rank")
   C=np.linalg.lstsq(M,p[js]-p[idx],rcond=None)[0]
   a,b=C[0]/h,C[1]/h;normal=np.cross(a,b);normal/=np.linalg.norm(normal)
   out.append(np.array([[normal@C[2]/h**2,normal@C[3]/h**2],[normal@C[3]/h**2,normal@C[4]/h**2]]))
 return np.asarray(out)
def hinge_energy(r,f,p,B,D):
 tri=p[f];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.linalg.norm(normal,axis=1)[:,None]
 ar=areas(r,f);adj=defaultdict(list)
 for i,face in enumerate(f):
  for a,b in zip(face,np.roll(face,-1)):adj[tuple(sorted((int(a),int(b))))].append(i)
 result=0.
 for (i,j),ids in adj.items():
  if len(ids)!=2:continue
  d=r[j]-r[i];l=np.linalg.norm(d);m=np.array([-d[1],d[0]])/l
  Be=B[0]*m[0]**4+B[1]*m[1]**4+4*D*m[0]**2*m[1]**2
  a,b=ids;co=float(np.clip(normal[a]@normal[b],-1,1));theta=math.atan2(np.linalg.norm(np.cross(normal[a],normal[b])),co)
  dist=2*(ar[a]+ar[b])/(3*l)
  result+=.5*Be*l/dist*theta**2
 return result
def run():
 k=4.;rows=[]
 cases=[("F4 warp",np.array([1.,0.]),(7.6e-6,3.9e-6),0.),("F4 weft",np.array([0.,1.]),(7.6e-6,3.9e-6),0.),
        ("synthetic isotropic diagonal",np.array([2**-.5,2**-.5]),(1e-5,1e-5),.5e-5)]
 for n in (4,8,16,32):
  for mode in ("forward","alternating"):
   r,f,h=mesh(n,mode);a=areas(r,f);av=np.zeros(len(r))
   for t in range(3):np.add.at(av,f[:,t],a/3)
   for name,m,B,D in cases:
    p=cylinder(r,m,k);T=vertex_tensor(r,p,n,h);expected_T=k*np.outer(m,m)
    known=float(energy_tensor(expected_T[None],B,D)[0]*av.sum())
    eA=hinge_energy(r,f,p,B,D);eB=float(np.sum(av*energy_tensor(T,B,D)))
    t=.7;R=np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
    Tr=vertex_tensor(r,p@R.T+np.array([1.,-.7,2.]),n,h)
    rerr=float(np.max(abs(T-Tr)));ck(rerr<1e-8,"curvature rigid frame")
    rows.append(dict(n=n,mesh_mode=mode,case=name,expected_J=known,A_energy_J=eA,A_relative_error=abs(eA/known-1),B_energy_J=eB,B_relative_error=abs(eB/known-1),
       tensor_rms_m_inv=float(np.sqrt(np.mean((T-expected_T)**2))),rigid_tensor_error_m_inv=rerr))
 finest=[r for r in rows if r["n"]==32]
 out=dict(scope="geometry-only curvature comparison, no forces, drape or solver",
    A_finest_pass=all(x["A_relative_error"]<=.02 for x in finest),B_finest_pass=all(x["B_relative_error"]<=.02 for x in finest),rows=rows)
 Path(__file__).with_name("evidence.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
 for key in ("A","B"):
  for n in (4,8,16,32):
   rs=[x for x in rows if x["n"]==n];print(key,n,"max relative error",max(x[key+"_relative_error"] for x in rs))
 print("finest",out["A_finest_pass"],out["B_finest_pass"])
if __name__=="__main__":run()
