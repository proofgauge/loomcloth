# Run with exact, separately versioned user-owned finite diagnostic tools.
# This reproduces the previously injected reference inspection algorithm.
import argparse,hashlib
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument("--native-dir",type=Path,required=True)
ap.add_argument("--finite-helper-dir",type=Path,required=True)
args=ap.parse_args()
def read_verified(name,expected):
    raw=(args.finite_helper_dir/(name+".py")).read_bytes()
    got=hashlib.sha1(("blob %d"%len(raw)).encode()+bytes(1)+raw).hexdigest()
    if got!=expected:raise ValueError("finite diagnostic Git blob mismatch")
    return raw.decode("utf8")
EXACT_CONTACT=read_verified("diagnose_finite_triangle_contact","472ebf799e23ee16650483d12b50cc8cc5303e50")
FAST_CONTACT=read_verified("diagnose_finite_triangle_fast","3998b46655407e38d7e5130b9909cee6e20d7c04")
NATIVE_DIR=str(args.native_dir)
"""One native gathered midsurface visual/finite reference (not a thick production shell)."""
import json,sys,time,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from PIL import Image
from loomcloth import tear
from loomcloth.render import vertex_normals
import types
FBASE=types.ModuleType("diagnose_finite_triangle_contact");sys.modules[FBASE.__name__]=FBASE;exec(compile(EXACT_CONTACT,"diagnose_finite_triangle_contact.py","exec"),FBASE.__dict__)
FAST=types.ModuleType("diagnose_finite_triangle_fast");sys.modules[FAST.__name__]=FAST;exec(compile(FAST_CONTACT,"diagnose_finite_triangle_fast.py","exec"),FAST.__dict__)
def norms(x):return np.linalg.norm(x,axis=-1)
def prepare_shared(F):
 # All topology pairs independent of the broad phase.
 by=defaultdict(list)
 for k,t in enumerate(F):
  for v in t:by[int(v)].append(k)
 seen=set()
 for c in by.values():
  for i0,i in enumerate(c):
   for j in c[i0+1:]:seen.add((min(i,j),max(i,j)))
 A=[];B=[];C=[];AO=[];BO=[]
 for i,j in sorted(seen):
  a,b=set(F[i]),set(F[j]);s=sorted(a&b)
  assert len(s) in (1,2)
  A.append(i);B.append(j);C.append(len(s))
  # For shared-vertex pairs retain the unordered other endpoints.
  AO.append([s[0]]+sorted(a-{s[0]}));BO.append([s[0]]+sorted(b-{s[0]}))
 return np.asarray(A,int),np.asarray(B,int),np.asarray(C,int),np.asarray(AO,int),np.asarray(BO,int)
def shared_screen(points,faces,shared):
 # Sufficient exclusion, not a relaxation of reference topology.
 # Nonparallel planes for shared edge; shared vertex tested by cone
 # membership in the planes' common line. Ambiguous rows use scalar.
 I,J,C,AO,BO=shared;A=points[AO];B=points[BO]
 ea=A[:,1:]-A[:,:1];eb=B[:,1:]-B[:,:1]
 n1=np.cross(ea[:,0],ea[:,1]);n2=np.cross(eb[:,0],eb[:,1])
 l1=norms(n1);l2=norms(n2)
 n1/=l1[:,None];n2/=l2[:,None]
 D=np.cross(n1,n2);ld=norms(D)
 good=(l1>1e-9)&(l2>1e-9)&(ld>1e-6)&np.isfinite(ld)
 U=np.divide(D,ld[:,None],out=np.zeros_like(D),where=ld[:,None]>0)
 def cone(e,n):
  # Numerator sign only. Margins are dispatch to original reference,
  # never permission to count near-boundary contact as safe.
  c=np.column_stack([np.einsum("ij,ij->i",np.cross(U,e[:,1]),n),np.einsum("ij,ij->i",np.cross(e[:,0],U),n)])
  tol=1e-7*np.max(norms(e),axis=1)
  return (np.min(c,axis=1)<-tol),(np.max(c,axis=1)>tol)
 p1,m1=cone(ea,n1);p2,m2=cone(eb,n2)
 skip=good&((C==2)|((p1|p2)&(m1|m2)))
 bad=0;unresolved=0
 for i,j,c in zip(I[~skip],J[~skip],C[~skip]):
  r=FBASE.classify(points[faces[i]],points[faces[j]],0,int(c))
  bad+=r["contact"] in ("strict_interior_cross","coplanar_overlap_or_near","degenerate_unresolved","coordinate_precision_unresolved") or r["topology"] in ("shared_edge_extra_overlap","shared_vertex_extra_overlap","duplicate","unresolved")
  unresolved+=r["topology"] in ("shared_edge_unresolved","shared_vertex_unresolved")
 return dict(shared_pairs=len(I),sufficient_extra_overlap_exclusions=int(skip.sum()),reference_fallback=int((~skip).sum()),shared_extra_or_degenerate_bad=int(bad),reference_shared_unresolved=int(unresolved),continuous_adjacent_self_not_certified=True)


p=Path(NATIVE_DIR)
with np.load(p/"native-reference.npz",allow_pickle=False) as z:
 F=z["faces"];rest=z["rest_xyz"][:,[0,2,1]];ps=z["positions_xyz"][:,:,[0,2,1]]
x=ps[-1];A=x[F];t=time.monotonic()
keys=FAST.sweep(A,A,.02+FBASE.DISTANCE_BAND+FBASE.GEOM_EPS,None,True)
keys=[(i,j) for i,j in keys if not len(set(F[i])&set(F[j]))]
if keys:
 ij=np.asarray(keys,int);I,J=ij.T;rows,_=FAST.batched(A[I],A[J],.02,np.zeros(len(I),int))
else:rows=[]
strict=sum(r["contact"]=="strict_interior_cross" for r in rows)
cop=sum(r["contact"]=="coplanar_overlap_or_near" for r in rows)
unresolved=sum(r["contact"]!="separated" and r["contact"] not in ("strict_interior_cross","coplanar_overlap_or_near") for r in rows)
shared=shared_screen(x,F,prepare_shared(F))
print("FINITE",json.dumps(dict(unrelated_pairs=len(keys),strict=strict,coplanar=cop,other_contact_or_unresolved=unresolved,
       gap_20mm_deficit=sum(r["clearance"]=="deficit" for r in rows),min_distance_m=min((r["distance_m"] for r in rows if r["distance_m"] is not None),default=None),
       shared=shared,elapsed_s=time.monotonic()-t)),flush=True)
# Linear chord metrics of represented 24fps samples only; no claim
# about the internal solver trajectories. Distinct from native metrics.
E=tear._edges(F);L=norms(rest[E[:,1]]-rest[E[:,0]]);R=tear._areas(rest,F)
es=[];fs=[];area=[]
for old,new in zip(ps[:-1],ps[1:]):
 a=old[F];b=new[F];v0=a[:,1:]-a[:,:1];v1=b[:,1:]-b[:,:1]
 n0=np.cross(v0[:,0],v0[:,1]);n1=np.cross(v1[:,0],v1[:,1]);v=(v0+v1)*.5
 nb=2*np.cross(v[:,0],v[:,1])-.5*(n0+n1);nn=n0/norms(n0)[:,None]
 lo=np.minimum.reduce([norms(n0),np.sum(nb*nn,axis=1),np.sum(n1*nn,axis=1)])*.5/R
 hi=np.maximum.reduce([norms(n0),norms(nb),norms(n1)])*.5/R
 e0=old[E[:,1]]-old[E[:,0]];e1=new[E[:,1]]-new[E[:,0]];de=e1-e0;den=np.sum(de*de,axis=1)
 u=np.clip(np.divide(-np.sum(e0*de,axis=1),den,out=np.zeros_like(den),where=den>0),0,1)
 el=norms(e0+u[:,None]*de)/L;eh=np.maximum(norms(e0),norms(e1))/L
 es.append((float(el.min()),float(eh.max())));fs.append((float(lo.min()),float(hi.max())))
 area.append(float(tear._areas(new,F).sum()/R.sum()))
uv=np.column_stack([rest[:,0]/10.8+.5,-rest[:,1]/18.])
m=tear.MeshFrame(x,F,vertex_normals(x,F),uv,np.arange(len(x)),np.arange(len(F)),np.zeros(len(F),bool))
t0=time.monotonic();im=tear.render_frame(m);Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(p/"native-thin-reference.png")
report=dict(final_unrelated_finite_pairs=len(keys),final_strict_cross=strict,final_coplanar_overlap=cop,final_other_contact_or_unresolved=unresolved,
 final_native_20mm_deficit=sum(r["clearance"]=="deficit" for r in rows),final_min_distance_m=min((r["distance_m"] for r in rows if r["distance_m"] is not None),default=None),
 shared=shared,max_chord_edge_min_bound=min(a for a,b in es),max_chord_edge_max_bound=max(b for a,b in es),
 max_chord_area_min_bound=min(a for a,b in fs),max_chord_area_max_bound=max(b for a,b in fs),
 total_area_min=min(area),total_area_max=max(area),represented_linear_chord_metrics_only=True,
 final_projected_nonpositive_triangle_count=int(np.sum(np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0])[:,2]<=0)),
 thickness_not_rendered=True,not_production_material_mesh=True,native_internal_ccd_unproven=True,
 image_sha256=hashlib.sha256((p/"native-thin-reference.png").read_bytes()).hexdigest(),image_s=time.monotonic()-t0,
 exact_tool_source_git_blobs=["472ebf799e23ee16650483d12b50cc8cc5303e50","3998b46655407e38d7e5130b9909cee6e20d7c04"])
(p/"reference-visual-evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
print("RESULT",json.dumps(report,allow_nan=False),flush=True)
