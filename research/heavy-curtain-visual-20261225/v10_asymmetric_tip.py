"""One selected V9 midpoint with a broader asymmetric local pull crease.
Only replaces the existing authored V3 tip depth field on the same pose.
No old folded-shape overwrite, extra motion, force law, painted shadow, or
material/lighting change. V9 XY, tear boundaries and stable fibres unchanged.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
from local_tension_v3 import fold,smooth
SOURCE='ae95e3d9e3cac27ea8ccf8ade1b4630a5be87bac43f3342a77f8986b55497bab'
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def new_depth(uv,sl,sr,t):
    u,v=uv.T;center=np.interp(v,uv[sl,1],uv[sl,0]);xi=(u-center)*10.8;d=abs(xi)
    left=xi<0.;front=(t-.48)/(3.88-.48);up=(front-v)*18.
    # One broad, rounded left-hand pull curve. Shorter and weaker
    # opposing ridge ends earlier; unlike the old symmetric sharp Y.
    ql=up-.62*d-.08*d*d
    qr=up-1.03*d+.055
    main_l=.335*np.exp(-.5*(ql/.36)**2)-.145*np.exp(-.5*((ql-.49)/.31)**2)
    main_r=.15*np.exp(-.5*(qr/.205)**2)-.075*np.exp(-.5*((qr-.31)/.24)**2)
    el=smooth(d/.225)*np.exp(-(d/1.53)**4)
    er=smooth(d/.19)*np.exp(-(d/.87)**4)
    z=np.where(left,main_l*el,main_r*er)
    z[sl]=z[sr]=0.
    return z
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mid',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert sha(a.mid)==SOURCE
    st=time.monotonic();d=np.load(a.mid,allow_pickle=False);assert np.array_equal(d['frame_indices'],[72])
    X=d['positions'][0];uv=d['uv'];sl=d['seam_left'];sr=d['seam_right'];P=X.copy()
    old=fold(uv,sl,sr,3.);new=new_depth(uv,sl,sr,3.)
    dz=new-old;P[:,2]+=dz;P[sl]=X[sl];P[sr]=X[sr]
    assert np.array_equal(P[:,:2],X[:,:2]) and np.array_equal(P[sl],X[sl]) and np.array_equal(P[sr],X[sr]) and np.isfinite(P).all()
    F=d['faces'];E=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0);i,j=E.T;rat=np.linalg.norm(P[i]-P[j],axis=1)/np.linalg.norm(X[i]-X[j],axis=1)
    a.output.mkdir(parents=True,exist_ok=False);path=a.output/'preview-poses.npz'
    np.savez(path,positions=P[None],**{k:d[k] for k in d.files if k!='positions'})
    report=dict(scope='one actual V10 midpoint, replace old local tension depth only, asymmetric broad left and short right, no full motion/physics',source_sha256=SOURCE,preview_sha256=sha(path),frame=72,time_s=3.,max_new_tip_depth_m=float(abs(new).max()),max_delta_from_v9_m=float(abs(dz).max()),xy_seams_exact=True,edge_ratio_min=float(rat.min()),edge_ratio_max=float(rat.max()),edge_abs_ratio_change_p95=float(np.percentile(abs(rat-1),95)),elapsed_s=time.monotonic()-st)
    (a.output/'preview-evidence.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
