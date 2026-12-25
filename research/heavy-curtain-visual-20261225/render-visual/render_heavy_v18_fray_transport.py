"""V18 only: attach each unchanged stable V4 fibre rigidly to its new side's material row.
The original V16 renderer and fray helper remain unchanged. No fibre count,
material, face, UV, or cloth changes. This is a preview-only attachment adapter.
"""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import render_heavy_v16_undyed as renderer
from fray_stable import build_fray as original,FrayMesh
ROOT=Path(__file__).resolve().parents[1]
V4='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32'
V16='d78cd35fa4b34963e2d979205ef170bbcc072d023ebe8fcdc1d33a95fede7dee'
FRAY='a6185d20de03eaf7e0dba4288b0b2ec13a6d31f27c20fdb42a9dfd783f907274'
CAND='b0e3e2cf03ce415a16fe0a7958b3c652de60c913214d97a0fce04f28c10950e6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(Path(renderer.__file__))==V16 and sha(ROOT/'fray_stable.py')==FRAY
basepath=ROOT/'actual-v4-full'/'poses.npz';assert sha(basepath)==V4
base=np.load(basepath,allow_pickle=False);baseX=base['positions'];sl=base['seam_left'];sr=base['seam_right']
arg=sys.argv[sys.argv.index('--')+1:];out=Path(arg[arg.index('--output')+1]);assert sha(Path(arg[arg.index('--input')+1]))==CAND
rows=[]
def receipt():
 (out/'fray-transport-receipt.json').write_text(json.dumps(dict(scope='Rigid translation of original V4 stable fibre strands to their same-side V18 material rows; old helper and renderer unmodified; sample geometry only',source_sha=sha(__file__),base_pose_sha=V4,old_renderer_sha=V16,old_fray_sha=FRAY,candidate_pose_sha=CAND,rows=rows),indent=2,allow_nan=False)+'\n')
def transported(left,right,released,t,row_age=None,**kw):
 k=int(round(t*24));assert k in (113,124,143)
 old=[baseX[k,sl],baseX[k,sr]];new=[np.asarray(left),np.asarray(right)];assert np.array_equal(released,base['released'][k]) and all(np.array_equal(a[:,0],b[:,0]) for a,b in zip(old,new))
 f=original(*old,released,t,row_age=row_age,**kw);V=f.positions.astype(float).copy();maxroot=0.;minown=np.inf;maxfrac=0.;maxother=-np.inf;covered=np.zeros(len(V),bool);records=[]
 for record in f.records:
  s=int(record['side']);i=int(record['row']);sid=int(record['strand_id']);q=old[s];n=new[s];r=np.asarray(record['root'],float)
  p=float((q[i,1]-r[1])/(q[i,1]-q[i+1,1]));assert 0<=p<=1
  d=(1-p)*(n[i]-q[i])+p*(n[i+1]-q[i+1]);assert d[0]==0.
  ids=np.unique(f.faces[f.strand_ids==sid]);assert not covered[ids].any();covered[ids]=True
  assert np.all(f.side_ids[f.strand_ids==sid]==s);V[ids]+=d
  rr=r+d;near=ids[np.argmin(np.linalg.norm(f.positions[ids].astype(float)-r,axis=1))];maxroot=max(maxroot,float(np.linalg.norm(V[near].astype(np.float32).astype(float)-rr)))
  # Actual same-side seam X at the moved strand vertex's physical Y.
  a=V[ids].astype(np.float32).astype(float);y=a[:,1]
  own=np.interp(y,n[:,1][::-1],n[:,0][::-1]);o=new[1-s];other=np.interp(y,o[:,1][::-1],o[:,0][::-1]);sgn=1. if s==0 else -1.
  dist=sgn*(a[:,0]-own);gap=sgn*(other-own);minown=min(minown,float(dist.min()));maxother=max(maxother,float(np.max(sgn*(a[:,0]-other))));maxfrac=max(maxfrac,float(np.max(dist/np.maximum(gap,1e-9))))
  rec=dict(record);rec['root']=list(rr);rec['tip']=list(np.asarray(record['tip'])+d);records.append(rec)
 assert covered.all();V=V.astype(np.float32);E=np.unique(np.sort(f.faces[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0);j,l=E.T
 oldlen=np.linalg.norm(f.positions[j].astype(float)-f.positions[l].astype(float),axis=1);newlen=np.linalg.norm(V[j].astype(float)-V[l].astype(float),axis=1);edge_error=float(np.max(abs(newlen-oldlen)))
 # This is an approximate f32 sampled screen (four micrometre allowance for
 # vertex quantization/interpolation only); no full or continuous collision claim.
 ok=bool(np.isfinite(V).all() and maxroot<=4e-6 and edge_error<=4e-6 and minown>=-4e-6 and maxother<=4e-6 and maxfrac<=.385+4e-6 and np.min(newlen)>0)
 rows.append(dict(frame=k,count_strands=len(f.records),fibre_vertices=len(V),fibre_faces=len(f.faces),rigid_translation_per_strand=True,root_max_rounding_error_m=maxroot,max_edge_length_rounding_error_m=edge_error,min_own_seam_projected_gap_m=minown,max_opposite_seam_projected_penetration_m=maxother,max_physical_gap_fraction=maxfrac,screen=ok));receipt();print('FRAY_ADAPTER',rows[-1],flush=True);assert ok,'sampled fibre attachment/corridor screen failed'
 return FrayMesh(V,f.faces,f.uv,f.side_ids,f.strand_ids,tuple(records))
renderer.build_fray=transported
if __name__=='__main__':renderer.main()
