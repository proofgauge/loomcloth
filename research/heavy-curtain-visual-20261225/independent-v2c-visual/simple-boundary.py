"""Visual-first saved-only projection and pose sanity; no general contact proof."""
from pathlib import Path
import numpy as np,hashlib,json,time
t=time.monotonic();p=Path('loomcloth-heavy-tear-visual-20261225/actual-v2c/poses.npz')
sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha=='8be98b17e7999ba00f867669cce06cf72c6fe2c932a3125034351d2f6a608d0e'
z=np.load(p,allow_pickle=False);X=z['positions'];F=z['faces'];UV=z['uv'];SL=z['seam_left'];SR=z['seam_right'];R=z['released']
assert X.shape==(144,6202,3) and F.shape==(12000,3) and np.array_equal(z['frame_indices'],np.arange(144)) and np.isfinite(X).all()
assert F.min()>=0 and F.max()<X.shape[1] and len(np.unique(np.sort(F,axis=1),axis=0))==len(F)
E=np.sort(F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
E,C=np.unique(E,axis=0,return_counts=True)
assert np.all((C==1)|(C==2));B=E[C==1];adj={}
for a,b in B:
 adj.setdefault(int(a),[]).append(int(b));adj.setdefault(int(b),[]).append(int(a))
assert all(len(v)==2 for v in adj.values())
cycles=[];unseen=set(adj)
while unseen:
 a=min(unseen);r=[a];pr=-1;j=a
 while True:
  k=next(x for x in adj[j] if x!=pr)
  if k==a:break
  assert k in unseen and k not in r;r.append(k);pr,j=j,k
 cycles.append(np.array(r));unseen.difference_update(r)
assert len(cycles)==2
A,Bb=cycles;E=np.vstack([np.column_stack((c,np.roll(c,-1))) for c in cycles]);side=np.r_[np.zeros(len(A),int),np.ones(len(Bb),int)]
i,j=np.triu_indices(len(E),1);Ei,Ej=E[i],E[j]
# Map geometrically coincident unreleased seam vertices to the matching material
# row. Any other nonshared endpoint-on-segment is flagged for visual review.
canon=np.arange(X.shape[1]);canon[SR]=SL
def cross(a,b): return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def inside(pt,poly):
 a=poly;b=np.roll(poly,-1,axis=0);m=(a[:,1]>pt[1])!=(b[:,1]>pt[1]);aa=a[m];bb=b[m]
 return bool(np.count_nonzero(pt[0]<aa[:,0]+(pt[1]-aa[:,1])*(bb[:,0]-aa[:,0])/(bb[:,1]-aa[:,1]))%2)
# One triangle centroid in each panel, use far-left/far-right material triangle.
fc=UV[F].mean(1);fl=F[fc[:,0].argmin()];fr=F[fc[:,0].argmax()]
def test(Ps):
 tol=1e-9;proper=touch=contain=0;max_boundary_pairs=0;sample=[]
 for frame,P in enumerate(Ps):
  a=P[Ei[:,0],:2];b=P[Ei[:,1],:2];c=P[Ej[:,0],:2];d=P[Ej[:,1],:2]
  broad=np.all(np.minimum(a,b)<=np.maximum(c,d)+tol,axis=1)&np.all(np.minimum(c,d)<=np.maximum(a,b)+tol,axis=1)
  ids=np.flatnonzero(broad); max_boundary_pairs=max(max_boundary_pairs,len(ids))
  a,b,c,d=(q[ids] for q in (a,b,c,d));q=Ei[ids];r=Ej[ids]
  o1,o2,o3,o4=cross(b-a,c-a),cross(b-a,d-a),cross(d-c,a-c),cross(d-c,b-c)
  hit=((o1>tol)&(o2<-tol)|(o2>tol)&(o1<-tol))&((o3>tol)&(o4<-tol)|(o4>tol)&(o3<-tol))
  proper+=int(hit.sum())
  if hit.any() and len(sample)<5:sample.append([frame,'proper',ids[hit][:5].tolist()])
  for p,s,t_,o,vi,vs,vt in [(c,a,b,o1,r[:,0],q[:,0],q[:,1]),(d,a,b,o2,r[:,1],q[:,0],q[:,1]),(a,c,d,o3,q[:,0],r[:,0],r[:,1]),(b,c,d,o4,q[:,1],r[:,0],r[:,1])]:
   on=(abs(o)<=tol)&np.all(p>=np.minimum(s,t_)-tol,axis=1)&np.all(p<=np.maximum(s,t_)+tol,axis=1)
   legit=((canon[vi]==canon[vs])&(np.max(abs(p-s),axis=1)<=tol))|((canon[vi]==canon[vt])&(np.max(abs(p-t_),axis=1)<=tol))
   bad=on&~legit;touch+=int(bad.sum())
   if bad.any() and len(sample)<5:sample.append([frame,'touch',ids[bad][:5].tolist()])
  # Both selected far-side centroids must be inside own patch and outside other.
  L=P[A,:2];RR=P[Bb,:2];l=P[fl,:2].mean(0);r=P[fr,:2].mean(0)
  # Cycles can be reversed; identify which owns the far-left centroid by x.
  if L[:,0].mean()>RR[:,0].mean():L,RR=RR,L
  contain+=int(not inside(l,L) or not inside(r,RR) or inside(l,RR) or inside(r,L))
 return dict(proper_boundary_crossings=proper,unexpected_boundary_touches=touch,far_side_containment_flags=contain,max_broad_pairs_per_frame=max_boundary_pairs,suspect_examples=sample)
q=X[:,F,:2];ar=cross(q[:,:,1]-q[:,:,0],q[:,:,2]-q[:,:,0]);d=np.linalg.norm(np.diff(X,axis=0),axis=2)
gap=X[:,SR,0]-X[:,SL,0];same=np.array_equal(X[:,SR][~R],X[:,SL][~R]);mono=bool(np.all(R[1:]|~R[:-1]));prefix=bool(np.all((~R[:,1:])|R[:,:-1]));loc=np.unravel_index(d.argmax(),d.shape)
out=dict(sha=sha,frames=len(X),vertices=X.shape[1],faces=len(F),boundary_length_per_panel=[len(c) for c in cycles],signed_projected_min_m2=float(ar.min()),float64=test(X),float32=test(X.astype(np.float32).astype(float)),unreleased_seam_bit_equal=same,monotone_release=mono,prefix=prefix,min_gap_m=float(gap.min()),max_step_m=float(d.max()),max_step_frame=int(loc[0]+1),median_frame_max_step_m=float(np.median(d.max(1))),p95_frame_max_step_m=float(np.quantile(d.max(1),.95)),scope='practical per-display projected boundary and area sanity; no general thick-shell, yarn or continuous collision proof',elapsed_s=time.monotonic()-t)
print(json.dumps(out,indent=2))
