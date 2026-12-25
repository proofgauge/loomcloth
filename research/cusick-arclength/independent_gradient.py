import json,numpy as np,math
from pathlib import Path as P
d=P("loomcloth-tear-curtain-local/corrected/cusick-arclength/actual-n5");z=np.load(d/"actual.npz");ev=json.load(open(d/"evidence.json"));R=z["rest"];r=R[:,:2];F=z["faces"];E=z["edges"];pins=z["pins"];mass=z["mass"];free=np.setdiff1d(np.arange(len(R)),pins);ps=z["positions"]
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
old=np.load(d.parent.parent/"cusick-trust/actual-n5/actual.npz",allow_pickle=False)
assert all(np.array_equal(old[k].view(np.uint64),z[k].view(np.uint64)) for k in ("rest","faces","edges","pins","mass"))
assert np.array_equal(old["positions"][1].view(np.uint64),ps[1].view(np.uint64)) and np.array_equal(ps[4].view(np.uint64),ps[5].view(np.uint64))
assert all(np.array_equal(p[pins].view(np.uint64),R[pins].view(np.uint64)) for p in ps)
lam=z["lambdas"];mu=mass[free];M=mu.sum();wz=np.tile(np.sqrt(mu/M)/.03,3);wg=np.tile(1/(9.81*np.sqrt(mu*M)),3)
flat=lambda p:p[free].T.ravel()
zz=[np.r_[flat(p-R)*wz,l] for p,l in zip(ps,lam)]
T=(zz[6]-zz[5])/ev["fixed_initial_stride"];norm=float(np.linalg.norm(T));assert abs(norm-1)<1e-10
up=(T[:-1]/wz).reshape(3,-1).T;imax=np.max(np.linalg.norm(up,axis=1))
lmin=np.min(np.linalg.norm(R[E[:,1]]-R[E[:,0]],axis=1));stride_pred=min((.25/8)/T[-1],.1*lmin/imax)
print("tangent norm/L lambda/max nodal derivative/stride expected observed",norm,float(T[-1]),float(imax),stride_pred,ev["fixed_initial_stride"],"stride maxstep",(lmin*.1),flush=True)
rows=[]
for i,(p,l) in enumerate(zip(ps,lam)):
 em,eb,eg,gm,gb,gg,q,J,k,nn,ng=eval(p,l);g=gm+gb+gg
 pin=g[pins].sum(0);fext=np.zeros_like(p);fext[:,2]=-l*9.81*mass;net=pin+fext.sum(0);moment=np.cross(p[pins],g[pins]).sum(0)+np.cross(p,fext).sum(0)
 rscaled=float(np.linalg.norm(flat(g)*wg));arc=float(T@(zz[i]-zz[6])) if i>=6 else 0.;merit=math.hypot(rscaled,arc);l2=float(np.linalg.norm(g[free]));inf=float(np.max(abs(g[free])))
 r=dict(i=i,kind=str(z["kind"][i]),lam=float(l),E=em+eb+eg,Em=em,Eb=eb,Eg=eg,scaled=rscaled,old=rscaled/l if l else None,arc=arc,merit=merit,freeInf=inf,freeL2=l2,pin=pin.tolist(),net=net.tolist(),moment=moment.tolist(),sag_mm=-float(p[:,2].min())*1000,max_disp_um=float(np.max(np.linalg.norm(p-R,axis=1)))*1e6)
 if l: r["pin_weightN"]=float(l*9.81*mass.sum());r["freeL2overgravity"]=float(l2/(l*9.81*np.linalg.norm(mu)));r["netrel"]=float(np.linalg.norm(net)/r["pin_weightN"]);r["momentrel"]=float(np.linalg.norm(moment)/(r["pin_weightN"]*.15))
 rows.append(r);print(json.dumps(r),flush=True)
assert abs(rows[5]["freeInf"]-ev["accepted_nodes"][0]["absolute_inf_N"])<1e-12
assert abs(rows[6]["merit"]-ev["stage_gates"][0]["residual_norm"])<1e-8 and abs(rows[7]["merit"]-ev["stage_gates"][1]["residual_norm"])<1e-8
assert all(rows[i]["merit"]>=rows[7]["merit"] for i in (8,9,10))
print("rejected trial merits",[(i,rows[i]["merit"]) for i in (8,9,10)],"all greater than accepted search state's merit",rows[7]["merit"])
for i,factor in [(9,.5),(10,.25)]:print("half reconstruction",i,float(np.max(abs(zz[i]-zz[7]-factor*(zz[8]-zz[7])))))
# Independent direction derivative via separate analytic energy gradient evaluated only on stored root tangent, no solves.
u=np.zeros_like(R);u[free]=up
gravdir=np.zeros_like(R);gravdir[:,2]=9.81*mass*T[-1]
for dp in [1e-8,5e-9]:
 e=dp/imax;a=eval(ps[5]+e*u,0);b=eval(ps[5]-e*u,0)
 Hup=((a[3]+a[4])-(b[3]+b[4]))/(2*e);rv=(Hup+gravdir)[free]
 print("independent tangent HVP screen max physical perturb",dp,"relative residual vs λ derivative",float(np.linalg.norm(rv)/np.linalg.norm(gravdir[free])),"scaled residual abs",float(np.linalg.norm(flat(Hup+gravdir)*wg)),flush=True)
