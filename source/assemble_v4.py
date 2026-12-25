"""Reassemble full V4 authored sequence without regenerating unchanged V3 data."""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
V3='04ea49a178a637f8e29b9b590529fa22422a2022bfb0f2a50f0eedb1530681c9'
V4='dcadce440e2e0885cc91a70e20c6cfe64cff5df61689b0058231e77d88cdcc71'
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--v3',type=Path,required=True);p.add_argument('--late',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 assert sha(a.v3)==V3 and sha(a.late)==V4
 st=time.monotonic();q=np.load(a.v3,allow_pickle=False);r=np.load(a.late,allow_pickle=False)
 assert np.array_equal(q['frame_indices'],np.arange(144)) and np.array_equal(r['frame_indices'],np.arange(96,144))
 keys=['faces','uv','seam_left','seam_right','boundary','seam_id']
 assert all(np.array_equal(q[k],r[k]) for k in keys)
 assert np.array_equal(q['released'][96:],r['released']) and np.array_equal(q['row_age'][96:],r['row_age'])
 X=np.concatenate((q['positions'][:96],r['positions']),axis=0)
 assert X[:96].tobytes()==q['positions'][:96].tobytes() and X[96:].tobytes()==r['positions'].tobytes()
 assert X.shape==(144,6202,3) and np.isfinite(X).all()
 a.output.mkdir(parents=True,exist_ok=False)
 path=a.output/'poses.npz'
 np.savez(path,positions=X,frame_indices=np.arange(144),released=q['released'],row_age=q['row_age'],**{k:q[k] for k in keys})
 # Reopen finished NPZ to verify unchanged actual frame data.
 w=np.load(path,allow_pickle=False)
 assert w['positions'][:96].tobytes()==q['positions'][:96].tobytes() and w['positions'][96:].tobytes()==r['positions'].tobytes()
 records=[dict(frame=k,time_s=k/24,actual_source='V3 raw actual' if k<96 else 'V4 raw actual late',source_pose_sha256=arrsha(X[k]),released_rows=int(w['released'][k].sum())) for k in range(144)]
 report=dict(scope='exact byte composition of previously generated actual authored display poses; no interpolation, no repeated pose fabrication, no physics rerun',fps=24,frames=144,duration_s=6.,source_v3_sha256=V3,source_late_sha256=V4,poses_sha256=sha(path),first96_byte_exact=True,last48_byte_exact=True,same_topology=True,records=records,elapsed_s=time.monotonic()-st)
 (a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
 print('V4 FULL',report['poses_sha256'],report['elapsed_s'],flush=True)
if __name__=='__main__':main()
