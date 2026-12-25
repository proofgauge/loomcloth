"""Deterministic small Cusick support-disk mesh and contact-free graph proof."""
from pathlib import Path
import json,time,math
import numpy as np
import probe_sc1 as S
from probe_b0_loomcloth import ExactGraphGuard
GNUM,GDEN=440,1000000
GAP=GNUM/GDEN
def ck(q,m):
 if not q:raise ValueError(m)
def mesh(N=10):
 ck(N%5==0 and N>=5,"support r=.09 exactly a ring")
 r=[[0.,0.]];rings=[[0]]
 for j in range(1,N+1):
  R=.15*j/N;ids=[]
  for k in range(6*j):
   t=2*math.pi*k/(6*j);ids.append(len(r));r.append([R*math.cos(t),R*math.sin(t)])
  rings.append(ids)
 F=[]
 a=rings[1]
 for k in range(6):F.append((0,a[k],a[(k+1)%6]))
 for j in range(1,N):
  I,O=rings[j],rings[j+1];m,n=len(I),len(O);i=o=0
  while i<m or o<n:
   if i<m and (o==n or (i+1)*n<=(o+1)*m):
    F.append((I[i%m],O[o%n],I[(i+1)%m]));i+=1
   else:
    F.append((I[i%m],O[o%n],O[(o+1)%n]));o+=1
 r=np.asarray(r,float);F=np.asarray(F,np.int64);pins=np.zeros(len(r),bool)
 pins[np.concatenate(rings[:3*N//5+1])]=True
 p=np.column_stack((r,np.zeros(len(r))))
 return r,p,F,pins
def topology(r,F):
 x=r[F];u=x[:,1]-x[:,0];v=x[:,2]-x[:,0];a=(u[:,0]*v[:,1]-u[:,1]*v[:,0])/2
 ck(np.all(a>0),"rest orientation")
 allE=np.concatenate((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]))
 E,inv,counts=np.unique(np.sort(allE,axis=1),axis=0,return_inverse=True,return_counts=True)
 w=np.bincount(inv,weights=np.where(allE[:,0]<allE[:,1],1,-1))
 ck(np.all(counts<=2) and np.all(w[counts==2]==0),"edge manifold winding")
 ck(len(r)-len(E)+len(F)==1,"disk Euler")
 B=E[counts==1];ids,c=np.unique(B,return_counts=True)
 ck(np.all(c==2),"single unbranched boundary")
 links={int(i):[] for i in ids}
 for i,j in B:links[int(i)].append(int(j));links[int(j)].append(int(i))
 seen={int(ids[0])};stack=list(seen)
 while stack:
  for j in links[stack.pop()]:
   if j not in seen:seen.add(j);stack.append(j)
 ck(len(seen)==len(ids),"one boundary loop")
 angles=[]
 for i in range(3):
  q=x[:,(i+1)%3]-x[:,i];t=x[:,(i+2)%3]-x[:,i]
  cos=np.einsum("ij,ij->i",q,t)/(np.linalg.norm(q,axis=1)*np.linalg.norm(t,axis=1))
  angles.append(np.arccos(np.clip(cos,-1,1)))
 m=float(np.min(np.stack(angles))*180/math.pi)
 ck(m>=20,"rest triangle quality")
 return E,dict(vertices=len(r),faces=len(F),edges=len(E),boundary_edges=len(B),area_m2=float(a.sum()),min_angle_deg=m,
   max_area_error_relative=abs(float(a.sum())-math.pi*.15**2)/(math.pi*.15**2))
def boxes(p,q,I,margin):
 return S.boxes(p,q,I,margin)
def broad(p,q,F,E,tile=64):
 I=np.arange(len(p),dtype=np.int64)[:,None]
 V0,V1=boxes(p,q,I,GAP);F0,F1=boxes(p,q,F,0.)
 EA0,EA1=boxes(p,q,E,GAP);EB0,EB1=boxes(p,q,E,0.)
 vf=[];ee=[]
 for j in range(0,len(p),tile):
  ids=np.arange(j,min(len(p),j+tile));over=((V0[ids,None]<=F1[None])&(F0[None]<=V1[ids,None])).all(-1)
  over&=~np.any(ids[:,None,None]==F[None],axis=2);i,k=np.where(over)
  vf.extend(zip(ids[i].tolist(),k.tolist()))
 for j in range(0,len(E),tile):
  ids=np.arange(j,min(len(E),j+tile));over=((EA0[ids,None]<=EB1[None])&(EB0[None]<=EA1[ids,None])).all(-1)
  over&=ids[:,None]<np.arange(len(E))[None]
  over&=~np.any(E[ids,None,:,None]==E[None,:,None,:],axis=(2,3));i,k=np.where(over)
  ee.extend(zip(ids[i].tolist(),k.tolist()))
 return vf,ee
def independent_broad(p,q,F,E):
 # Separate full vectorization for N10 only. Closed outward independently
 # reconstructed intervals, no hash candidate sharing.
 def raw(I):
  a=p[I];b=q[I]
  return np.minimum(a.min(1),b.min(1)),np.maximum(a.max(1),b.max(1))
 def overlap(x,y):
  a,b=raw(x);c,d=raw(y)
  lo=np.nextafter(a-GAP,-np.inf);hi=np.nextafter(b+GAP,np.inf)
  c=np.nextafter(c,-np.inf);d=np.nextafter(d,np.inf)
  return ((lo[:,None]<=d[None])&(c[None]<=hi[:,None])).all(-1)
 v=overlap(np.arange(len(p))[:,None],F);v&=~np.any(np.arange(len(p))[:,None,None]==F[None],axis=2)
 e=overlap(E,E);e&=np.triu(np.ones_like(e,bool),1);e&=~np.any(E[:,None,:,None]==E[None,:,None,:],axis=(2,3))
 return [tuple(x) for x in np.argwhere(v)],[tuple(x) for x in np.argwhere(e)]
def guard(p,q,F,E,G,deadline):
 if not (np.isfinite(p).all() and np.isfinite(q).all()):return {"passed":False,"reason":"nonfinite"}
 start=time.perf_counter()
 gg=G.verify(p,q)
 if not gg["certified"]:return {"passed":False,"reason":gg["reason"],"graph":gg}
 t=time.perf_counter();ids=broad(p,q,F,E);bt=time.perf_counter()-t
 Pi,Qi,scale=S.integer_points(p,q);low=float("inf");n=0
 for kind,rows in enumerate(ids):
  for i,j in rows:
   if time.monotonic()>deadline:return {"passed":False,"reason":"guard time cap"}
   v=np.asarray([i,*F[j]] if kind==0 else [*E[i],*E[j]],int)
   ok,lb,c,when=S.exact_pair_certificate(p[v],q[v],Pi[v],Qi[v],scale,kind,threshold=(GNUM,GDEN))
   if not ok:return {"passed":False,"reason":"gap uncertain","kind":kind,"pair":[i,j],"interval":when}
   low=min(low,lb);n+=c
 return dict(passed=True,graph=gg,vf=len(ids[0]),ee=len(ids[1]),lower_m=None if math.isinf(low) else low,
             proof_leaves=n,broad_s=bt,wall_s=time.perf_counter()-start)
def run():
 r,p,F,pins=mesh();E,meta=topology(r,F);G=ExactGraphGuard(F)
 ck(len(r)==331 and len(F)==600 and int(pins.sum())==127,"N10 expected counts")
 start=time.monotonic();rows=[]
 for name,q in (("rest",p.copy()),("small_graph_sag",p.copy())):
  if name!="rest":
   rad=np.linalg.norm(r,axis=1);q[:,2]=-.001*np.maximum((rad-.09)/.06,0.)**2;q[pins]=p[pins]
  ids=broad(p,q,F,E);ref=independent_broad(p,q,F,E);ck(ids==ref,"independent broad candidate exact IDs")
  a=guard(p,q,F,E,G,start+20);ck(a["passed"],"contact-free pretest "+name);rows.append(dict(name=name,**a))
 # A true inverted projected triangle must be rejected.
 q=p.copy();ix=int(np.flatnonzero(~pins)[0]);q[ix,:2]=q[F[0,0],:2]
 a=guard(p,q,F,E,G,start+20);ck(not a["passed"],"negative projected fold")
 rows.append(dict(name="inverted_projection_negative",**a))
 out=dict(passed=True,meta=meta,pins=int(pins.sum()),guard_m=GAP,controls=rows,wall_s=time.monotonic()-start,
    scope="geometry-only contact-free graph proof on N10; no static solve, disc material/physical adjacent thickness unproven")
 Path(__file__).with_name("geometry-evidence.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
 print(out)
if __name__=="__main__":run()
