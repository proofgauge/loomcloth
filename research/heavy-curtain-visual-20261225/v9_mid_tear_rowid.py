"""Sparse t=3s integration test: a new V9 sculpt and actual V4 boundary motion.
Transfers only endpoint trajectories in material-row coordinates; the old
V4 detailed Z fold field is NOT copied. Reuses local authored V3 tip ridge
and same release rows/ages, stable fray shell renderer. Selected pose only.
Not measured cloth/fracture or physical integration.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
from local_tension_v3 import fold
NEW='bcb2fc02bd802aede877e7e2e4fd9902e22c563d4eade71bbcd08740704d0334'
MOTION='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32'
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def xy(P,F):
    a,b,c=P[F,:2].transpose(1,0,2);s=b-a;q=c-a
    return s[:,0]*q[:,1]-s[:,1]*q[:,0]
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--static',type=Path,required=True);pa.add_argument('--motion',type=Path,required=True);pa.add_argument('--output',type=Path,required=True);a=pa.parse_args()
    assert sha(a.static)==NEW and sha(a.motion)==MOTION
    st=time.monotonic();n=np.load(a.static,allow_pickle=False);m=np.load(a.motion,allow_pickle=False);k=72
    assert np.array_equal(n['frame_indices'],[0]) and np.array_equal(m['frame_indices'],np.arange(144))
    base=n['positions'][0];F=n['faces'];UV=n['uv'].copy();sl=n['seam_left'];sr=n['seam_right'];u,v=UV.T
    mo=m['positions'];mu,mv=m['uv'].T;ml=m['seam_left'];mr=m['seam_right'];mask=m['released'][k];age=m['row_age'][k]
    row=np.rint(v*60).astype(int);old_rows=np.rint(mv[ml]*60).astype(int)
    assert len(sl)==len(sr)==len(ml)==len(mr)==61 and np.array_equal(row[sl],np.arange(61)) and np.array_equal(old_rows,np.arange(61))
    def edges(u,v,side):
        ids=np.flatnonzero(u==side);ids=ids[np.argsort(v[ids])]
        assert len(ids)==61
        return ids
    oldL=edges(mu,mv,0);oldR=edges(mu,mv,1);old_delta=mo[k]-mo[0]
    # Keep the original paired complementary material cut irregularity,
    # using only the original seam material offset, not old Z geometry.
    jag=(mu[ml]-.5)*9.
    assert np.array_equal(mu[ml],mu[mr])
    def interp(c):
        return c[row].copy()
    outer_l=interp(old_delta[oldL]);outer_r=interp(old_delta[oldR]);seam_l=interp(old_delta[ml]);seam_r=interp(old_delta[mr])
    jv=jag[row]
    seam_l[:,0]+=jv;seam_r[:,0]+=jv
    left=u<.5;left[sl]=True;left[sr]=False
    mix=np.where(left,2*u,2*(1-u));mix[sl]=mix[sr]=1.
    outer=np.where(left[:,None],outer_l,outer_r);inner=np.where(left[:,None],seam_l,seam_r)
    P=base+(1-mix[:,None])*outer+mix[:,None]*inner
    # Preserve complementary material seam UV, moving tip wrinkle is a
    # new geometry contribution on top of the new sculpted local Z.
    UV[sl,0]=mu[ml];UV[sr,0]=mu[mr]
    tip=fold(UV,sl,sr,k/24);P[:,2]+=tip
    assert np.isfinite(P).all() and np.min(xy(P,F))>0 and np.min(xy(P.astype(np.float32).astype(float),F))>0,'positive graph'
    gap=P[sr,0]-P[sl,0]
    assert np.min(gap)>=0 and np.all(P[sr,0].astype(np.float32)>=P[sl,0].astype(np.float32))
    assert np.array_equal(P[sl[~mask]],P[sr[~mask]]),'intact complementary seam'
    assert np.array_equal(P[sl,1],P[sr,1]),'shared tear seam height'
    # Same nominal fixed extruded thickness shell and stable yarn source.
    # New fold cross-section retained, only edge-row displacement and
    # local tear ridge layer applied.
    edges=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0);i,j=edges.T
    rat=np.linalg.norm(P[i]-P[j],axis=1)/np.linalg.norm(base[i]-base[j],axis=1)
    a.output.mkdir(parents=True,exist_ok=False);path=a.output/'preview-poses.npz'
    np.savez(path,positions=P[None],frame_indices=np.array([k]),faces=F,uv=UV,seam_left=sl,seam_right=sr,released=mask[None],row_age=age[None],boundary=n['boundary'],seam_id=n['seam_id'])
    report=dict(scope='one actual selected midpoint: new V9 hand-sculpted rest, transferred V4 actual endpoint differences and tear clock, authored local V3 tip fold; no full motion or measured physics',
        static_sha256=NEW,motion_sha256=MOTION,preview_sha256=sha(path),frame=k,time_s=k/24,released_rows=int(mask.sum()),top_gap_m=float(gap[0]),min_gap_m=float(gap.min()),
        positive_projected_f64_f32=True,unreleased_seam_exact=True,depth_tip_max_m=float(abs(tip).max()),edge_ratio_min=float(rat.min()),edge_ratio_max=float(rat.max()),
        edge_abs_ratio_change_p95=float(np.percentile(abs(rat-1),95)),elapsed_s=time.monotonic()-st)
    (a.output/'preview-evidence.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
