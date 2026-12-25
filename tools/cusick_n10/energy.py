"""Vectorized research F4 material energy on fixed rest graph stencil."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from f4_gradient import prepare,membrane
from f4_unit import YW,YF,GS,BW,BF,SIGMA
from geometry import ck
D=.5*np.sqrt(BW*BF) # explicit unmeasured positive mixed surrogate
def setup(r,F,E,pins):
 N=len(r);adj=[set() for _ in r]
 for i,j in E:adj[i].add(int(j));adj[j].add(int(i))
 a,c=prepare(r,F);av=np.zeros(N)
 for t in range(3):np.add.at(av,F[:,t],a/3)
 rows=[[] for _ in range(5)];cols=[[] for _ in range(5)];data=[[] for _ in range(5)];conds=[];sizes=[]
 for i in range(N):
  two=set(adj[i]);two.update(v for j in adj[i] for v in adj[j]);two.discard(i);ids=np.array(sorted(two),int)
  ck(len(ids)>=5,"stencil insufficient")
  z=r[ids]-r[i];h=float(np.sqrt(np.mean(np.sum(z*z,axis=1))));ck(h>0,"rest scale")
  u,v=(z/h).T;M=np.column_stack((u,v,.5*u*u,u*v,.5*v*v));ck(np.linalg.matrix_rank(M)==5,"stencil rank")
  co=float(np.linalg.cond(M));ck(co<100,"stencil condition")
  fit=np.linalg.pinv(M);conds.append(co);sizes.append(len(ids))
  for k in range(5):
   w=fit[k]/h**(1 if k<2 else 2)
   rows[k].extend([i]*(len(ids)+1));cols[k].extend([*ids.tolist(),i]);data[k].extend([*w.tolist(),-float(np.sum(w))])
 Ds=[sparse.csr_matrix((data[k],(rows[k],cols[k])),shape=(N,N)) for k in range(5)]
 return dict(N=N,F=F,E=E,pins=pins,a=a,c=c,av=av,m=av*SIGMA,Ds=Ds,cond_max=max(conds),stencil_min=min(sizes),stencil_max=max(sizes))
def curvature(p,d,with_jac=False):
 M=d["Ds"];a,b=M[0]@p,M[1]@p;second=np.stack([M[i]@p for i in (2,3,4)],axis=1)
 s=np.cross(a,b);r=np.linalg.norm(s,axis=1);ck(np.all(np.isfinite(r)) and np.all(r>1e-8),"fitted normal rank")
 n=s/r[:,None];k=np.einsum("nki,ni->nk",second,n);w=np.array([BW,4*D,BF])
 E=.5*np.sum(d["av"][:,None]*w[None]*k*k)
 mult=d["av"][:,None]*w[None]*k;gn=np.einsum("nk,nki->ni",mult,second)
 gs=(gn-n*np.einsum("ni,ni->n",gn,n)[:,None])/r[:,None]
 ga=np.cross(b,gs);gb=np.cross(gs,a)
 grad=M[0].T@ga+M[1].T@gb
 for i in range(3):grad+=M[i+2].T@(mult[:,i,None]*n)
 if not with_jac:return float(E),grad,k
 Js=[]
 for i in range(3):
  gn=second[:,i];gs=(gn-n*np.einsum("ni,ni->n",gn,n)[:,None])/r[:,None]
  ga=np.cross(b,gs);gb=np.cross(gs,a)
  j=sparse.hstack([sparse.diags(ga[:,v])@M[0]+sparse.diags(gb[:,v])@M[1]+sparse.diags(n[:,v])@M[i+2] for v in range(3)],format="csr")
  Js.append(j)
 return float(E),grad,k,Js
def full(p,d,lam,with_P=False,domain=True):
 ck(np.isfinite(p).all(),"finite state")
 e,gm,cons,jacs=membrane(p,d["F"],d["a"],d["c"],return_constraints=True)
 ew,ef,sh=cons
 if domain:
  ck(np.max(abs(ew))<=.08 and np.max(abs(ef))<=.08 and np.max(abs(sh))<=np.deg2rad(8),"surrogate domain")
 bend=curvature(p,d,with_jac=with_P);eb,gb,k=bend[:3]
 grav=float(lam*9.81*(d["m"]@p[:,2]));g=gm+gb;g[:,2]+=lam*9.81*d["m"]
 r=dict(mem_J=e,bend_J=eb,gravity_J=grav,energy_J=e+eb+grav,gradient=g,
        max_warp_tensile=float(np.max(ew)),max_weft_tensile=float(np.max(ef)),max_compression=float(max(0.,-np.min(ew),-np.min(ef))),
        max_shear_rad=float(np.max(abs(sh))),max_curvature_m_inv=float(np.max(abs(k))))
 if not with_P:return r
 N=d["N"];F=d["F"];nr=len(F)
 P=sparse.csr_matrix((3*N,3*N),dtype=float)
 local_rows=np.repeat(np.arange(nr),9)
 local_cols=np.concatenate([F+v*N for v in range(3)],axis=1).ravel()
 for k,j in zip((YW,YF,GS),jacs,strict=True):
  vals=j.transpose(0,2,1).reshape(-1)
  J=sparse.csr_matrix((vals,(local_rows,local_cols)),shape=(nr,3*N))
  P+=J.T@sparse.diags(d["a"]*k)@J
 for k,J in zip((BW,4*D,BF),bend[3],strict=True):
  P+=J.T@sparse.diags(d["av"]*k)@J
 free=np.flatnonzero(~d["pins"]);ids=np.concatenate([free+i*N for i in range(3)])
 K=P[ids][:,ids].tocsc();shift=float(1e-9*np.mean(K.diagonal()));ck(shift>0,"positive numeric preconditioner")
 K=K+sparse.eye(len(ids),format="csc")*shift
 lu=splu(K)
 gv=g.T.ravel()[ids];step=-lu.solve(gv)
 ck(np.isfinite(step).all(),"finite descent")
 direction=np.zeros((3,N));direction.ravel()[ids]=step;direction=direction.T.copy()
 r.update(direction=direction,preconditioner_shift=shift,descent=float(gv@step),preconditioner_nnz=K.nnz)
 return r
