"""V6: preserve actual fold depth and reshape existing cross-sections.
Use a strictly increasing non-periodic width map within each material row
and panel. Deep existing mountain/valley Z positions, Y, torn seam and
outer/support trajectories are preserved. Authored geometry, not material
law, physical strain, or historical simulation. Selected visual poses only.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
SOURCE='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32'
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def ease(u):
    u=np.clip(u,0.,1.);return u*u*u*(10.+u*(-15.+6.*u))
def gaussian(d,c,w):
    return np.exp(-.5*((d-c)/w)**2)
def width_map(eta,side):
    d=np.linspace(0,1,257);g=ease((eta-.04)/.85);e=ease(eta/.12)
    # Unequal locally narrowed and widened regions. The band's center
    # drifts by height, smaller groups fade partway into the parent.
    # No repetitive sine wave, no depth flattening.
    if side==0:
        w=1.+e*(.72*gaussian(d,.16+.23*g,.13+.02*g)
            -.49*gaussian(d,.54-.17*g,.095+.02*g)
            +.38*(1.-ease((eta-.35)/.38))*gaussian(d,.88-.18*g,.085))
    else:
        w=1.+e*(-.47*gaussian(d,.23+.17*g,.105)
            +.66*gaussian(d,.49+.20*g,.15-.035*g)
            +.35*(1.-ease((eta-.30)/.47))*gaussian(d,.88-.12*g,.095))
    assert np.min(w)>0.
    f=np.r_[0.,np.cumsum(.5*(w[:-1]+w[1:]))];f/=f[-1]
    assert f[0]==0 and f[-1]==1 and np.all(np.diff(f)>0)
    return d,f
def signed_xy(P,F):
    a,b,c=P[F,:2].transpose(1,0,2);s=b-a;q=c-a
    return s[:,0]*q[:,1]-s[:,1]*q[:,0]
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--poses',type=Path,required=True);pa.add_argument('--output',type=Path,required=True);pa.add_argument('--frames',default='0,72,143');a=pa.parse_args()
    assert sha(a.poses)==SOURCE;st=time.monotonic();q=np.load(a.poses,allow_pickle=False)
    ii=np.array([int(x) for x in a.frames.split(',')]);assert len(ii) and np.all((ii>=0)&(ii<144)) and np.all(np.diff(ii)>0)
    F=q['faces'];UV=q['uv'];sl=q['seam_left'];sr=q['seam_right'];u,v=UV.T;middle=np.interp(v,UV[sl,1],UV[sl,0])
    left=u<middle;left[sl]=True;left[sr]=False
    outleft=np.flatnonzero(u==0);outright=np.flatnonzero(u==1)
    def endpoint(P,ids):
        j=ids[np.argsort(v[ids])];return np.interp(v,v[j],P[j,0])
    groups=[]
    for eta in np.unique(v):
        for side in [0,1]:
            ix=np.flatnonzero((v==eta)&(left if side==0 else ~left))
            if len(ix):groups.append((ix,*width_map(float(eta),side)))
    X=q['positions'][ii];P=X.copy();rows=[]
    E=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0);j,k=E.T
    for n,i in enumerate(ii):
        x=X[n];inner=np.where(left,endpoint(x,sl),endpoint(x,sr));outer=np.where(left,endpoint(x,outleft),endpoint(x,outright))
        assert np.all(abs(outer-inner)>1e-5),'nonzero panel width'
        d=(x[:,0]-inner)/(outer-inner)
        assert d.min()>-1e-7 and d.max()<1.+1e-7,'inside own projected row'
        new=d.copy()
        for ids,src,dst in groups:new[ids]=np.interp(d[ids],src,dst)
        P[n,:,0]=inner+(outer-inner)*new
        # Preserve every boundary and actual dynamic support exactly.
        keep=(v==0)|(u==0)|(u==1);keep[sl]=True;keep[sr]=True
        P[n,keep]=x[keep]
        assert np.array_equal(P[n,:,1:],x[:,1:]) and np.array_equal(P[n,sl],x[sl]) and np.array_equal(P[n,sr],x[sr])
        assert np.isfinite(P[n]).all() and np.min(signed_xy(P[n],F))>0 and np.min(signed_xy(P[n].astype(np.float32).astype(float),F))>0,'positive projected chart'
        rat=np.linalg.norm(P[n,j]-P[n,k],axis=1)/np.linalg.norm(x[j]-x[k],axis=1)
        rows.append(dict(frame=int(i),time_s=float(i/24),max_x_change_m=float(abs(P[n,:,0]-x[:,0]).max()),edge_ratio_min=float(rat.min()),edge_ratio_max=float(rat.max()),edge_abs_ratio_change_p95=float(np.percentile(abs(rat-1),95))))
    a.output.mkdir(parents=True,exist_ok=False);path=a.output/'preview-poses.npz'
    np.savez(path,positions=P,frame_indices=ii,faces=F,uv=UV,seam_left=sl,seam_right=sr,released=q['released'][ii],row_age=q['row_age'][ii],boundary=q['boundary'],seam_id=q['seam_id'])
    report=dict(scope='selected V6 actual visual poses only; preserve original depth and boundaries via nonperiodic width reshaping',source_sha256=SOURCE,preview_sha256=sha(path),depth_y_bit_exact=True,outer_seam_support_exact=True,positive_f64_f32=True,frames=rows,elapsed_s=time.monotonic()-st)
    (a.output/'preview-evidence.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
