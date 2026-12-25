import json,numpy as np,math
from pathlib import Path as P
d=P("loomcloth-tear-curtain-local/corrected/cusick-ptc/actual-n5");z=np.load(d/"actual.npz");ev=json.load(open(d/"evidence.json"));R=z["rest"];r=R[:,:2];F=z["faces"];E=z["edges"];pins=z["pins"];mass=z["mass"];free=np.setdiff1d(np.arange(len(R)),pins);ps=z["positions"]
YW=98.07/.014;YF=98.07/.049;GS=33.;BW=7.6e-6;BF=3.9e-6;D=.5*math.sqrt(BW*BF);W=np.array([BW,4*D,BF]);K=np.array([YW,YF,GS])
U=r[F];dm=np.stack((U[:,1]-U[:,0],U[:,2]-U[:,0]),axis=-1);inv=np.linalg.inv(dm);A=np.linalg.det(dm)/2
C=np.concatenate((-inv.sum(1,keepdims=True),inv),axis=1);adj=[set() for _ in r]
for i,j in E:adj[i].add(int(j));adj[j].add(int(i))
av=np.zeros(len(r))
for k in range(3):np.add.at(av,F[:,k],A/3)
st=[]
for i in range(len(r)):
 ids=np.array(sorted((adj[i]|{v for j in adj[i] for v in adj[j]})-{i}));v=r[ids]-r[i];h=np.sqrt(np.mean((v*v).sum(1)));u,z0=(v/h).T;M=np.c_[u,z0,u*u/2,u*z0,z0*z0/2];L=np.linalg.lstsq(M,np.eye(len(ids)),rcond=None)[0];L[:2]/=h;L[2:]/=h*h;st.append((ids,L))
def eval(p,lam):
 x=p[F];DF=(x[:,1:]-x[:,:1]).transpose(0,2,1)@inv;u=DF[:,:,0];v=DF[:,:,1];lw=np.linalg.norm(u,axis=1);lv=np.linalg.norm(v,axis=1);nu=u/lw[:,None];nv=v/lv[:,None];dot=(nu*nv).sum(1);theta=np.arcsin(dot);q=np.c_[lw-1,lv-1,theta]
 den=np.sqrt(1-dot*dot);gu=(nv-dot[:,None]*nu)/(lw*den)[:,None];gv=(nu-dot[:,None]*nv)/(lv*den)[:,None]
 j0=C[:,:,0,None]*nu[:,None,:];j1=C[:,:,1,None]*nv[:,None,:];j2=C[:,:,0,None]*gu[:,None,:]+C[:,:,1,None]*gv[:,None,:]
 J=np.stack((j0,j1,j2),axis=1);gm=np.zeros_like(p);local=np.einsum("ti,tijk->tjk",A[:,None]*K*q,J)
 for k in range(3):np.add.at(gm,F[:,k],local[:,k])
 eb=0.;gb=np.zeros_like(p);cr=[];Nfit=[]
 for i,(ids,L) in enumerate(st):
  d=L@(p[ids]-p[i]);c0,c1=d[:2];cur=d[2:];cross=np.cross(c0,c1);N=cross/np.linalg.norm(cross);Nfit.append(N);k=cur@N;m=av[i]*W*k;eb+=.5*np.dot(m,k);gn=m@cur;gs=(gn-N*(N@gn))/np.linalg.norm(cross);gg=np.vstack((np.cross(c1,gs),np.cross(gs,c0),m[:,None]*N));G=L.T@gg
  for ix,val in zip(ids,G):gb[ix]+=val
  gb[i]-=G.sum(0);cr.append(k)
 em=.5*np.sum(A[:,None]*K*q*q)
 grav=np.zeros_like(p);grav[:,2]=lam*9.81*mass;eg=np.sum(grav[:,2]*p[:,2])
 gn=np.zeros_like(p);fn=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0])
 for k in range(3):np.add.at(gn,F[:,k],fn)
 gn/=np.linalg.norm(gn,axis=1)[:,None]
 return em,eb,eg,gm,gb,grav,q,J,np.array(cr),np.array(Nfit),gn


import hashlib
assert hashlib.sha256((d/"actual.npz").read_bytes()).hexdigest()==ev["actual_sha256"]
assert hashlib.sha256((d.parent/"ptc.py").read_bytes()).hexdigest()==ev["source_sha"]
assert hashlib.sha256((d.parent/"PLAN.md").read_bytes()).hexdigest()==ev["plan_sha"]
for k,h0 in ev["frozen_hashes"].items():assert hashlib.sha256((d.parent.parent/k).read_bytes()).hexdigest()==h0
old=np.load(d.parent.parent/"cusick-arclength/actual-n5/actual.npz",allow_pickle=False)
assert all(np.array_equal(old[k].view(np.uint64),z[k].view(np.uint64)) for k in ("rest","faces","edges","pins","mass"))
assert np.array_equal(old["positions"][5].view(np.uint64),ps[0].view(np.uint64)) and hashlib.sha256(ps[0].tobytes()).hexdigest()==ev["start_zero_root_sha"]
assert all(np.array_equal(p[pins].view(np.uint64),R[pins].view(np.uint64)) for p in ps)
lam=float(z["lam"]);assert lam==.025;mu=mass[free];M=mu.sum();qw=np.tile(np.sqrt(mu/M)/.03,3);gw=np.tile(1/(9.81*np.sqrt(mu*M)),3)
flat=lambda p:p[free].T.ravel()
def grad(p):
 a=eval(p,lam);return sum(a[3:6])
def rvec(p):return flat(grad(p))*gw

# Independent ideal flat Hessian limit from rest analytic linearization (not a byte claim for actual q0 D).
# At flat q,w,curvature strains zero analytically so J^T K J is true continuum derivative at rest.
af=eval(R,0);Jm=af[7];mat=np.zeros((len(F)*3,len(R),3))
for t,face in enumerate(F):
 for k in range(3):
  for j,i in enumerate(face):mat[3*t+k,i]+=Jm[t,k,j]
JF=mat[:,free,:].transpose(0,2,1).reshape(len(F)*3,-1)
weights=(A[:,None]*K).ravel()
Hm=JF.T@(weights[:,None]*JF);Jc=np.zeros((len(R)*3,len(R),3))
for i,(ids,L) in enumerate(st):
 for j in range(3):
  Jc[3*i+j,ids,2]=L[2+j];Jc[3*i+j,i,2]=-L[2+j].sum()
JC=Jc[:,free,:].transpose(0,2,1).reshape(len(R)*3,-1)
wb=(av[:,None]*W).ravel();Hb=JC.T@(wb[:,None]*JC);HH=Hm+Hb
Dflat=HH*gw[:,None]/qw[None,:];s=np.linalg.eigvalsh(.5*(Dflat+Dflat.T));print("independent ideal flat D eig min/max/cond",s[0],s[-1],s[-1]/s[0],"source",ev["D"]["min_eigen"],ev["D"]["max_eigen"],ev["D"]["condition"],"q0 max from rest",float(np.max(abs(ps[0]-R))),flush=True)
