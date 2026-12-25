"""V3 visual-only local tear-tip fold. Uses the actual V2c authored shape.
A short diagonal ridge/valley field follows the top-down tear, fading at
birth/termination. No spring, fabric-law, friction, or fracture-force claim.
The XY graph partition and both tear boundaries remain byte-exact.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
FPS=24
SOURCE='8be98b17e7999ba00f867669cce06cf72c6fe2c932a3125034351d2f6a608d0e'
def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10.+x*(-15.+6.*x))
def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def fold(uv,left,right,t):
    # A material-coordinate short, imperfect fan emerging from the
    # advancing tear, with separately shaped and timed sides.
    u,v=np.asarray(uv,float).T
    center=np.interp(v,uv[left,1],uv[left,0])
    transverse=(u-center)*10.8
    d=abs(transverse);side=transverse<0.
    eta=np.clip((t-.48)/(3.88-.48),0.,1.)
    up=(eta-v)*18.
    life=smooth((t-.48)/.38)*(1.-smooth((t-3.48)/.40))
    slope=np.where(side,.74,1.05)
    drift=np.where(side,.075*np.sin(3.1*t+.3),.055*np.sin(2.2*t+1.9))
    ridge=up-slope*d-drift*d
    # Broad ridge next to a narrower valley reads as an actual
    # diagonal cloth buckle, not a painted shadow or sawtooth edge.
    a=.29*np.where(side,1.,.76)*(np.where(side,.92,.90)+.08*np.sin(t*np.where(side,2.1,1.7)+np.where(side,.2,1.4)))
    q=ridge/.24
    main=a*(np.exp(-.5*q*q)-.62*np.exp(-.5*((q-1.03)/.78)**2))
    branch=.105*np.where(side,1.,.67)*np.exp(-.5*((up-(slope-.40)*d+.31)/.20)**2)
    envelope=smooth(d/.23)*np.exp(-(d/1.24)**4)
    dz=life*envelope*(main-branch)
    dz[left]=0.;dz[right]=0.
    return dz
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--poses',type=Path,required=True);pa.add_argument('--output',type=Path,required=True);pa.add_argument('--frames',default='72');args=pa.parse_args()
    assert sha(args.poses)==SOURCE,'fixed V2c source'
    args.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    d=np.load(args.poses,allow_pickle=False);indices=np.array([int(k) for k in args.frames.split(',')])
    assert len(indices) and len(np.unique(indices))==len(indices) and np.all((indices>=0)&(indices<144))
    assert np.array_equal(d['frame_indices'],np.arange(144))
    F=d['faces'];uv=d['uv'];sl=d['seam_left'];sr=d['seam_right']
    x0=d['positions'][indices];P=x0.copy();rows=[]
    edges=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0)
    ei,ej=edges.T
    for i,k in enumerate(indices):
        dz=fold(uv,sl,sr,k/FPS);P[i,:,2]+=dz
        assert np.array_equal(P[i,:,:2],x0[i,:,:2])
        assert np.array_equal(P[i,sl],x0[i,sl]) and np.array_equal(P[i,sr],x0[i,sr])
        assert np.isfinite(P[i]).all()
        old=np.linalg.norm(x0[i,ei]-x0[i,ej],axis=1);new=np.linalg.norm(P[i,ei]-P[i,ej],axis=1)
        rat=new/old
        rows.append(dict(frame=int(k),time_s=float(k/FPS),changed=int(np.count_nonzero(dz)),peak_depth_m=float(np.max(abs(dz))),edge_ratio_min=float(rat.min()),edge_ratio_max=float(rat.max()),edge_ratio_p95=float(np.percentile(abs(rat-1),95))))
    out=args.output/'preview-poses.npz';np.savez(out,positions=P,faces=F,uv=uv,frame_indices=indices,seam_left=sl,seam_right=sr,released=d['released'][indices],row_age=d['row_age'][indices],boundary=d['boundary'],seam_id=d['seam_id'])
    report=dict(scope='selected actual authored display poses only; no full V3 sequence or solver run, no physical force/fracture claim',source_sha256=SOURCE,preview_sha256=sha(out),frames=rows,unchanged_projected_partition=True,unchanged_seam=True,elapsed_s=time.monotonic()-started)
    (args.output/'preview-evidence.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
