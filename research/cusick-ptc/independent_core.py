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
rs=[rvec(p) for p in ps];rn=[float(np.linalg.norm(r)) for r in rs]
eps=ev["initial_tau"]["epsilon"];direction=(ps[1]-ps[2])/(2*eps);mx=float(np.max(np.linalg.norm(direction,axis=1)));lmin=float(np.min(np.linalg.norm(R[E[:,1]]-R[E[:,0]],axis=1)))
epscalc=min(1/1024,.001*lmin/mx);bcalc=float(np.linalg.norm(rs[1]+rs[2]-2*rs[0])/(eps**2));alpha=min(.5,.1*lmin/mx,.5*rn[0]/bcalc);tau=alpha/(1-alpha)
print("independent symmetric probe midpoint m",float(abs((ps[1]+ps[2])*0.5-ps[0]).max()),"Newton max node m",mx,"eps",epscalc,"r0",rn[0],"b",bcalc,"alpha",alpha,"tau",tau,"defect ratio",.5*alpha*alpha*bcalc/rn[0],flush=True)
print("actual first step vs alpha*probe direction max m",float(np.max(abs((ps[3]-ps[0])-alpha*direction))),flush=True)
assert abs(mx-ev["initial_tau"]["Newton_max_node_m"])<1e-12 and abs(epscalc-eps)<1e-13 and abs(bcalc-ev["initial_tau"]["probe_quadratic_norm"])<1e-2
errs=[];serr=[];tcurr=ev["initial_tau"]["tau"];ids=z["accepted"].tolist();assert ids==[0]+list(range(3,34))
for k,(a,b) in enumerate(zip(ids,ids[1:])):
 r=ev["pseudosteps"][k];assert r["accepted"] and r["state_index"]==b and r["proof"]["passed"]
 errs.extend([abs(rn[a]-r["current_scaled_residual"]),abs(rn[b]-r["trial_scaled_residual"])])
 tt=min(tcurr,r["tau_cap"]);assert abs(tt-r["tau"])<1e-15 and abs(r["shifted_generalized_min"]-(r["nu_min"]+1/tt))<1e-6
 nn=min(1e6,tt*rn[a]/rn[b]);serr.append(abs(nn-r["next_SER_tau"]));tcurr=nn
assert max(errs)<1e-10 and max(serr)<1e-13
p=ps[ids[-1]];em,eb,eg,gm,gb,gg,q,J,k,nn,ng=eval(p,lam);g=gm+gb+gg
pin=g[pins].sum(0);Fext=-gg;W=lam*9.81*mass.sum();net=pin+Fext.sum(0);moment=np.cross(p[pins],g[pins]).sum(0)+np.cross(p,Fext).sum(0)
print("SER max residual abs diff",max(errs),"max tau abs diff",max(serr),"first/final tau",ev["initial_tau"]["tau"],tcurr,"reduction fraction",1-rn[-1]/rn[0],"cumulative actual max node m",float(np.max(np.linalg.norm(p-ps[0],axis=1))),flush=True)
print("final independent",json.dumps(dict(old=rn[-1]/lam,freeL2OverGravity=float(np.linalg.norm(g[free])/np.linalg.norm(gg[free])),freeInf=float(abs(g[free]).max()),weight=float(W),pin=pin.tolist(),net=net.tolist(),netrel=float(np.linalg.norm(net)/W),moment=moment.tolist(),momentrel=float(np.linalg.norm(moment)/(W*.15)),mem=em,bend=eb,gravity=eg,E=em+eb+eg,scaled_mem=float(np.linalg.norm(flat(gm)*gw)),scaled_bend=float(np.linalg.norm(flat(gb)*gw)),sag_m=float(-p[:,2].min()))),flush=True)
