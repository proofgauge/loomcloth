import pathlib,hashlib,json,math,time
import numpy as np
from collections import Counter,defaultdict
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-hhj-curvature");root=p.parent;e=json.loads((p/"actual/evidence.json").read_text());Z=np.load(p/"actual/geometry.npz",allow_pickle=False)
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert sha(p/"PLAN.md")==e["plan_sha"] and sha(p/"hhj.py")==e["source_sha"] and sha(p/"actual/geometry.npz")==e["geometry_sha"]
for f,h in e["frozen"].items():assert sha(root/f)==h
assert e["common_comparator_sha"]==sha(root.parents[1]/"research-common-preflight-private-20261225/research_preflight.py")
assert e["numerical_complete"] and e["selection_pass"] and "physical HOLD" in e["status"]
m=e["F4"];D=m["D_ours"];L=.06;b=.005;A0=L*b
law={"warp":np.array([m["BW"],m["BF"],D]),"weft":np.array([m["BF"],m["BW"],D])}
assert np.array_equal(law["warp"],[7.6e-6,3.9e-6,.5*math.sqrt(7.6e-6*3.9e-6)])
V=np.array([[0.,0.],[1.,0.],[0.,1.]]);edges=[(0,1),(1,2),(2,0)]
uv6=np.concatenate([V,np.array([(V[i]+V[j])/2 for i,j in edges])])
momentGram=np.array([[1,1/3,1/3],[1/3,1/6,1/12],[1/3,1/12,1/6]])
x,w=np.polynomial.legendre.leggauss(16);x=(x+1)/2;w=w/2
uv=np.array([(u,(1-u)*v) for u in x for v in x]);qw=np.array([2*(1-u)*a*b for u,a in zip(x,w) for b in w])
dot=lambda a,b:np.sum(a*b,axis=-1)
def grad(uv,B):
 if uv.ndim==2:uv=np.broadcast_to(uv,(len(B),*uv.shape))
 l=np.concatenate([1-uv.sum(2)[:,:,None],uv],axis=2)
 return np.concatenate([B[:,None,:,:]*(4*l[:,:,:,None]-1),np.stack([4*(l[:,:,a,None]*B[:,None,b,:]+l[:,:,b,None]*B[:,None,a,:]) for a,b in edges],axis=2)],axis=2)
def second(B):return np.concatenate([4*np.einsum("tai,taj->taij",B,B),np.stack([4*(np.einsum("ti,tj->tij",B[:,a],B[:,b])+np.einsum("ti,tj->tij",B[:,b],B[:,a])) for a,b in edges],axis=1)],axis=1)
def vec(K):return np.stack([K[...,0,0],K[...,1,1],2*K[...,0,1]],axis=-1)
def F_field(P,f,g,hh=None):
 a=P[f];F=np.einsum("tai,tqaj->tqij",a,g)
 if hh is None:return F
 return F,np.einsum("tai,tajk->tijk",a,hh)
def normal(F,dF=None):
 cross=np.cross(F[...,0],F[...,1]);jac=np.linalg.norm(cross,axis=-1);assert np.min(jac)>1e-12
 n=cross/jac[...,None]
 if dF is None:return n,jac
 dc=np.cross(dF[...,0],F[...,1])+np.cross(F[...,0],dF[...,1]);dn=(dc-(dot(dc,n))[...,None]*n)/jac[...,None]
 return n,jac,dn
def normed(v,dv):
 l=np.linalg.norm(v,axis=-1);n=v/l[...,None];return n,(dv-dot(dv,n)[...,None]*n)/l[...,None]
def poly(uv):return np.concatenate([np.ones((*uv.shape[:-1],1)),uv],axis=-1)
def close(a,b,absolute=1e-14,relative=2e-8):return abs(a-b)<=max(absolute,relative*abs(b))
count=Counter();maxmass=maxM=maxJ=maxv=maxj=maxB=maxEn=maxD=maxmom=maxgrad=0.;paramerrors=[];results={}
for g in e["groups"]:
 n=g["n"];alt=g["alt"];key=f"n{n}_alt{int(alt)}";pf=e["preflight"][key]
 load=lambda s:Z[key+"_"+s]
 r=load("r");fs=load("f3");f=load("f6");ey=load("ey");adj=load("adj");maps=load("maps");ori=load("orient");ar=load("ar")
 N=2*len(ey)+3*len(fs);assert len(r)==(2*n+1)*5 and len(fs)==4*n and N==26*n+4
 R=r[fs];Jr=np.stack([R[:,1]-R[:,0],R[:,2]-R[:,0]],axis=-1);inv=np.linalg.inv(Jr);B=np.concatenate([-inv.sum(1)[:,None,:],inv],axis=1)
 assert np.allclose(np.linalg.det(Jr)/2,ar,atol=1e-20)
 hh=second(B);assert np.max(abs(hh-load("HH")))/max(1,abs(hh).max())<1e-12
 # topology independently reconstruct canonical edge IDs and left/right designation.
 d={};raw=defaultdict(list)
 for t,F in enumerate(fs):
  for k,(a,b0) in enumerate(edges):
   i,j=sorted([int(F[a]),int(F[b0])]);a1,b1=(a,b0) if F[a]<F[b0] else (b0,a);assert np.array_equal(ori[t,k],[a1,b1])
   raw[(i,j)].append((t,a1,b1,int(f[t,3+k]),a==a1))
 assert sorted(raw)==list(map(tuple,ey));edge_ids={v:i for i,v in enumerate(sorted(raw))}
 for (i,j),ls in raw.items():
  assert 1<=len(ls)<=2
  if len(ls)==2:assert ls[0][3]==ls[1][3] and ls[0][4]!=ls[1][4]
 assert len(adj)==sum(len(ls)==2 for ls in raw.values())
 for h,(ei,l,rr,a0,a1,b0,b1) in enumerate(adj):
  i,j=ey[ei];ls=raw[(i,j)];assert [l,a0,a1]==list(next(x[:3] for x in ls if x[4])) and [rr,b0,b1]==list(next(x[:3] for x in ls if not x[4]))
 # independent polynomial moments and exact-normalized cell monomial mass.
 M0=np.zeros((len(fs),9,9));tau=r[ey[:,1]]-r[ey[:,0]];el=np.linalg.norm(tau,axis=1);tau/=el[:,None];mu=np.column_stack([-tau[:,1],tau[:,0]])
 assert np.allclose(el,load("el"),rtol=1e-12) and np.allclose(mu,load("mu"),atol=1e-14)
 for t,F in enumerate(fs):
  for k,(a,b0) in enumerate(edges):
   a,b0=ori[t,k];i,j=F[a],F[b0];ei=edge_ids[(int(i),int(j))];assert maps[t,2*k]==2*ei and maps[t,2*k+1]==2*ei+1
   z=np.array([mu[ei,0]**2,mu[ei,1]**2,2*mu[ei,0]*mu[ei,1]])
   M0[t,2*k]=np.outer(np.r_[1.,(V[a]+V[b0])/2],z).ravel()
   M0[t,2*k+1]=np.outer(np.r_[.5,V[a]/6+V[b0]/3],z).ravel()
  assert np.array_equal(maps[t,6:],2*len(ey)+3*t+np.arange(3))
  for k in range(3):M0[t,6+k]=np.outer([1,1/3,1/3],np.eye(3)[k]).ravel()
 ci=np.linalg.inv(M0);maxM=max(maxM,np.max(abs(M0-load("ma"))),np.max(abs(ci-load("ci"))));assert np.max(abs(ci-load("ci")))<1e-10
 mass={}
 for ax,C in law.items():
  loc=ci.transpose(0,2,1)@np.kron(momentGram,np.diag(1/C))@ci*ar[:,None,None]
  E=np.zeros((N,N));np.add.at(E,(maps[:,:,None],maps[:,None,:]),loc);saved=load("mass_"+ax);err=np.max(abs(E-saved))/np.max(abs(saved));maxmass=max(maxmass,err);assert err<1e-11
  diag=np.sqrt(E.diagonal());evs=np.linalg.eigvalsh(E/diag[:,None]/diag[None,:]);assert evs[0]>evs[-1]*1e-10 and np.allclose(evs[[0,-1]],pf["mass"][ax]["scaled_eigen_range"],rtol=1e-9,atol=1e-12)
  mass[ax]=E
 # Independent linear distributional map from mean moment basis (constant Hessian), integrated signed linear slope jumps.
 meanphi=np.einsum("i,ticj->tcj",[1,1/3,1/3],ci.reshape(-1,3,3,9));kl=vec(hh)
 JV=np.zeros((N,len(r)));ll=np.einsum("t,tci,tac->tia",ar,meanphi,kl);np.add.at(JV,(maps[:,:,None],f[:,None,:]),ll)
 J=JV.copy();ei,l,rr,la,lb,ra,rb=adj.T;dual=np.column_stack([4-6*x,-6+12*x]);eg={}
 for side,ids,a,c,sign in [("L",l,la,lb,-1),("R",rr,ra,rb,1)]:
  u=(1-x[None,:,None])*V[a,None,:]+x[None,:,None]*V[c,None,:];gd=grad(u,B[ids]);eg[side]=(ids,gd)
  slope=np.einsum("eqai,ei->eqa",gd,-mu[ei])*sign;loc=np.einsum("e,q,qi,eqa->eia",el[ei],w,dual,slope);np.add.at(J,((2*ei[:,None]+np.arange(2))[:,:,None],f[ids,None,:]),loc)
 err=np.max(abs(J-load("J_linear")))/max(1,np.max(abs(J)));maxJ=max(maxJ,err);assert err<1e-10
 sv=np.linalg.svd(J,compute_uv=False);rank=(sv>sv[0]*1e-10).sum();sv0=np.linalg.svd(JV,compute_uv=False);rank0=(sv0>sv0[0]*1e-10).sum();assert rank==len(r)-3==pf["linearized"]["rank"] and rank0==pf["linearized"]["volume_rank"]
 assert np.max(np.linalg.norm(J@np.column_stack([np.ones(len(r)),r]),axis=0))<=1e-10*sv[0]*max(np.linalg.norm(r[:,0]),np.sqrt(len(r)))
 for row in pf["linearized"]["constant_curvature"]:
  ax=row["axis"];C=law[ax];a,b_,cc=np.array(row["k"]);z=.5*(a*r[:,0]**2+b_*r[:,1]**2+cc*r[:,0]*r[:,1]);mref=C*np.array([a,b_,cc])
  expected=np.zeros(N);h=mu[:,0]**2*mref[0]+mu[:,1]**2*mref[1]+2*mu[:,0]*mu[:,1]*mref[2];expected[:2*len(ey):2]=h;expected[1:2*len(ey):2]=h/2;expected[2*len(ey):]=np.tile(mref,len(fs))
  assert np.linalg.norm(mass[ax]@expected-J@z)<=1e-10*max(np.linalg.norm(J@z),1)
  val=.5*A0*np.dot(C,np.array(row["k"])**2);assert close(val,row["energy"],1e-16,1e-9)
 print("preflight",key,"rank",rank,"volume-only",rank0,"mass rank",N)
 # Independent volume/edge lift and derivative on actual saved nodal coordinates, no displaced geometry.
 Gq=grad(uv,B);phi=np.einsum("qp,tpcj->tqcj",poly(uv),ci.reshape(-1,3,3,9));wei=ar[:,None]*qw
 def lift_volume(K):
  ret=np.zeros(N);v=np.einsum("tq,tqcj,tqc->tj",wei,phi,K);np.add.at(ret,maps.ravel(),v.ravel());return ret
 def lift_edge(angle):
  ret=np.zeros(N);ret[(2*ei[:,None]+np.arange(2)).ravel()]=np.einsum("e,q,eq,qi->ei",el[ei],w,angle,dual).ravel();return ret
 def fields(P,Q=None):
  F,H=F_field(P,f,Gq,hh)
  if Q is None:n,jac=normal(F);dn=dH=None
  else:
   dF,dH=F_field(Q,f,Gq,hh);n,jac,dn=normal(F,dF)
  K=vec(np.einsum("tqi,tijk->tqjk",n,H));v=lift_volume(K)
  if Q is not None:dK=vec(np.einsum("tqi,tijk->tqjk",dn,H)+np.einsum("tqi,tijk->tqjk",n,dH));dv=lift_volume(dK)
  rows=[]
  for ids,gd in eg.values():
   Fi=F_field(P,f[ids],gd);T=np.einsum("eqij,ej->eqi",Fi,tau[ei])
   if Q is None:nn,_=normal(Fi);dnx=dtx=None;tt=T/np.linalg.norm(T,axis=-1)[...,None]
   else:
    dFi=F_field(Q,f[ids],gd);nn,_,dnx=normal(Fi,dFi);tt,dtx=normed(T,np.einsum("eqij,ej->eqi",dFi,tau[ei]))
   rows.append([nn,tt,dnx,dtx,T])
  ll,rr=rows;assert np.max(abs(ll[-1]-rr[-1]))<1e-10
  n1,t1,dn1,dt1,_=ll;n2,t2,dn2,dt2,_=rr
  s=dot(t1,np.cross(n1,n2));c=dot(n1,n2);ang=-np.arctan2(s,c);assert max(abs(ang).ravel())<math.radians(170)
  j=lift_edge(ang)
  area=np.sum(wei*jac)
  if Q is None:return K,v,j,ang,area
  ds=dot(dt1,np.cross(n1,n2))+dot(t1,np.cross(dn1,n2)+np.cross(n1,dn2));dc=dot(dn1,n2)+dot(n1,dn2);da=-(c*ds-s*dc)/(c*c+s*s);dj=lift_edge(da)
  return K,v,j,ang,area,dK,dv,dj,da
 lookup={};batch={ax:[] for ax in law};pder={}
 # Analytic material parameter derivatives on stored actual nodes, no displaced geometry or optimizer.
 RX=np.array([[1.,0.,0.],[0.,math.cos(.42),-math.sin(.42)],[0.,math.sin(.42),math.cos(.42)]]);RZ=np.array([[math.cos(.61),-math.sin(.61),0.],[math.sin(.61),math.cos(.61),0.],[0.,0.,1.]]);ROT=RZ@RX
 def param_direction(rec):
  kind=rec["kind"];arg=rec["arg"];s,t=r.T
  if kind in ("cyl","rigid_cyl"):
   k,alpha=arg;p=np.array([math.cos(alpha),math.sin(alpha)]);u=r@p;h=k*u;a=(k*u*np.cos(h)-np.sin(h))/(k*k);zz=(k*u*np.sin(h)-(1-np.cos(h)))/(k*k);q=np.column_stack([a[:,None]*p,zz]);return q@ROT.T if kind=="rigid_cyl" else q
  if kind=="sharp":
   th=arg[0];u=np.maximum(s-.03,0);return np.column_stack([-u*np.sin(th),np.zeros(len(r)),u*np.cos(th)])
  if kind=="finite":
   th=arg[0];width=.015;u=np.clip(s-.015,0,width);z=u[:,None]*x/width;after=np.maximum(s-.03,0);a=u*((-z*np.sin(th*z))@w)-after*np.sin(th);zz=u*((z*np.cos(th*z))@w)+after*np.cos(th);return np.column_stack([a,np.zeros(len(r)),zz])
  if kind=="ruled" and arg[3]!=0:
   l,m0,g,k=arg;h=k*s;A=m0*np.sin(g);a=l*(k*s*np.cos(h)-np.sin(h))/(k*k)-t*A*s*np.sin(h);zz=l*(k*s*np.sin(h)-(1-np.cos(h)))/(k*k)+t*A*s*np.cos(h);return np.column_stack([a,np.zeros(len(r)),zz])
  return None
 for rec in g["fixtures"]:
  name=rec["name"];prefix=key+"_"+name;P=Z[prefix+"_P"];assert hashlib.sha256(P.tobytes()).hexdigest()==rec["geometry_sha"]
  xx=np.arange(P.size,dtype=float).reshape(P.shape)+.5;Q= np.sin(xx*1.37)+.27*np.cos(xx*.71);Q/=np.linalg.norm(Q)
  vals=fields(P,Q);K,v,j,ang,area,dK,dv,dj,da=vals
  v0=Z[prefix+"_v16"];j0=Z[prefix+"_j16"];errv=np.max(abs(v-v0));errj=np.max(abs(j-j0));maxv=max(maxv,errv);maxj=max(maxj,errj);assert errv<=1e-11 and errj<=1e-11
  assert abs(area/A0-rec["geometry"]["raw_curved_total_area_ratio"])<1e-10
  assert close(float(np.max(abs(ang))),rec["angle_max_abs_rad"],1e-10,1e-8)
  if rec["kind"]=="sharp":
   mask=(abs(r[ey[ei],0]-.03)<=1e-14).all(1);assert mask.sum()==2 and np.max(abs(ang[mask]-rec["arg"][0]))<1e-10 and np.max(abs(ang[~mask]))<1e-10 and abs(K).max()<1e-8
  lookup[name]=(rec,vals)
  pd=param_direction(rec)
  if pd is not None:pder[name]=fields(P,pd)[5:]
  for ax in rec["axes"]:batch[ax].append((name,v,j))
 # Independent linear mass inverse of stored volume/edge duals, not nonlinear run or geometry solve.
 for ax,C in law.items():
  if not batch[ax]:continue
  mat=mass[ax];BB=np.column_stack([a for _,v,j in batch[ax] for a in (v,j)]);sol=np.linalg.solve(mat,BB)
  for i,(name,v,j) in enumerate(batch[ax]):
   rec,vals=lookup[name];K,_,_,ang,area,dK,dv,dj,da=vals;a=rec["axes"][ax];en=a["energy"];m0=Z[key+"_"+name+"_"+ax+"_moment"];mv,mj=sol[:,2*i],sol[:,2*i+1];M=mv+mj
   assert np.linalg.norm(mat@m0-v-j)/max(np.linalg.norm(v+j),1e-20)<=1e-7 or np.linalg.norm(mat@m0-v-j)<=1e-12
   assert np.max(abs(M-m0))<2e-11
   raw=.5*np.sum(wei[:,:,None]*K*K*C);mu_=mu[ei];span=(ar[l]+ar[rr])/(3*el[ei]);Bmu=C[0]*mu_[:,0]**4+C[1]*mu_[:,1]**4+4*C[2]*(mu_[:,0]*mu_[:,1])**2
   ew=(Bmu*el[ei]/span)[:,None]*w;de=.5*np.sum(ew*ang*ang)
   vv=.5*v@mv;jj=.5*j@mj;cross=v@mj;hh=.5*(v+j)@M;dualEn=.5*M@mat@M
   ddict=dict(raw=raw,ddg_edge=de,ddg_plus=raw+de,hhj=hh,hhj_v=vv,hhj_j=jj,hhj_cross=cross,hhj_dual=dualEn)
   for k,vv0 in ddict.items():assert close(vv0,en[k]);maxEn=max(maxEn,abs(vv0-en[k]))
   assert close(hh,vv+jj+cross) and close(hh,dualEn)
   rawD=np.sum(wei[:,:,None]*K*dK*C);ddD=rawD+np.sum(ew*ang*da);hhD=M@(dv+dj)
   for k,der in [("raw",rawD),("ddg_plus",ddD),("hhj",hhD)]:
    q=a["work_derivative"][k];assert abs(der-q["analytic"])<=max(2e-9,1e-5*abs(der)) and abs(der-q["fd"])<=max(2e-9,1e-5*abs(der));maxD=max(maxD,abs(der-q["analytic"]));maxgrad=max(maxgrad,abs(der-q["fd"]))
   if name in pder:
    dk0,dv0,dj0,da0=pder[name];paramRaw=np.sum(wei[:,:,None]*K*dk0*C);paramDDG=paramRaw+np.sum(ew*ang*da0);paramHHJ=M@(dv0+dj0)
    for k,guess in [("raw",paramRaw),("ddg_plus",paramDDG),("hhj",paramHHJ)]:
     wanted=a["conjugate_moment"][k];err=abs(guess-wanted);assert err<=max(2e-9,1e-5*abs(guess));maxmom=max(maxmom,err)
    paramerrors.append((n,alt,name,ax,paramHHJ,a["conjugate_moment"]["hhj"]))
   results[(n,alt,name,ax)]={"energy":ddict,"ref":a["ref"],"moment":a["conjugate_moment"]}
   count["arms"]+=1
 for rec,vals in lookup.values():
  count["geometry"]+=1
  q=rec["geometry"];assert "curved finite shell thickness/contact/CCD unproved" in q["physical_holds"]
  assert q["raw_p2_metric"]["physical_domain_bound_pass"] and q["regge1_metric"]["physical_domain_bound_pass"]
  for h in q["physical_holds"][1:]:count[h]+=1
for row in e["selection"]:
 assert row["passed"];ax=row["axis"];name=row["fixture"]
 if row.get("check")=="diagonal comparison":
  q=results[(16,False,name,ax)]["energy"]["hhj"];r=results[(16,True,name,ax)]["energy"]["hhj"];assert abs(r/q-1)<=row["limit"]
 elif row.get("check")=="sharp crease no finite continuum":
  q=results[(4,False,name,ax)]["energy"]["hhj"];r=results[(16,False,name,ax)]["energy"]["hhj"];assert r>q>0
 elif row.get("check")=="signed or rigid symmetry":
  n=row["n"];a,b=name;q=results[(n,False,a,ax)]["energy"]["hhj"];r=results[(n,False,b,ax)]["energy"]["hhj"];assert abs(q-r)<=row["limit"]
 else:
  q=results[(16,False,name,ax)];assert abs(q["energy"]["hhj"]/q["ref"]["energy_J"]-1)<=row["limit"] and abs(q["moment"]["hhj"]/q["ref"]["moment"]-1)<=row["limit"]
 count["selection"]+=1
for ax in law:
 for name in ("cylinder_plus","diagonal_cylinder","finite_fold_plus","sharp_fold_plus"):
  print(ax,name,[(n,results[(n,False,name,ax)]["energy"]["raw"],results[(n,False,name,ax)]["energy"]["hhj"],results[(n,False,name,ax)]["energy"]["hhj_cross"]) for n in (4,8,16)],"ref",results[(16,False,name,ax)]["ref"]["energy_J"])
print("readback",count,"max err M",maxM,"mass rel",maxmass,"J rel",maxJ,"volume/edge",maxv,maxj,"energy",maxEn,"dir analytic/FD",maxD,maxgrad)
assert count["geometry"]==65 and count["arms"]==112 and count["selection"]==58

print("independent analytic parameter moments",len(paramerrors),"max FD abs discrepancy",maxmom)
for n,alt,name,ax,a,b0 in paramerrors:
 if n==16 and not alt and name in ("cylinder_plus","diagonal_cylinder","finite_fold_plus"):
  ref=results[(n,alt,name,ax)]["ref"]["moment"];print("param",ax,name,"analytical",a,"saved FD",b0,"ref",ref,"relative_error",abs(a/ref-1))
