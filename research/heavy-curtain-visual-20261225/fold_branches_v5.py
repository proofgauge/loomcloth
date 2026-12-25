"""V5 single visual change: unequal primary folds and short subsidiary folds.
The added field is fixed in material coordinates; same V4 animation, seams,
upper support, XY graph, shell thickness and yarn. No periodic full-width
wave, painted highlights, physical constitutive or historical claim.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
V4='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32'
BASE='8be98b17e7999ba00f867669cce06cf72c6fe2c932a3125034351d2f6a608d0e'
def sha(x):return sha256(Path(x).read_bytes()).hexdigest()
def ease(u):
    u=np.clip(u,0.,1.);return u*u*u*(10.+u*(-15.+6.*u))
def ridge(d,c,w):
    q=(d-c)/w
    return np.exp(-.5*q*q)-.52*np.exp(-.5*((q-.88)/.79)**2)
def field(P,uv,sl,sr):
    u,v=uv.T;center=np.interp(v,uv[sl,1],uv[sl,0]);left=u<center;left[sl]=True;left[sr]=False
    d=np.clip(np.where(left,(center-u)/center,(u-center)/(1-center)),0,1)
    envelope=ease(v/.085)*ease(d/.10)*ease((1-d)/.10)
    result=np.zeros(len(P));weight=np.zeros(len(P))
    # Irregular primary locations and unequal width/depth, no identical
    # repeating spacing. Each short subfold travels into a parent fold
    # before disappearing. The visible creases are actual geometry.
    families=(
        ((.27,.40,.085,.13,.24,.16),(.77,.63,.11,.09,.185,.16),
         (.47,.40,.062,.085,.14,.33,.65),(.91,.63,.050,.082,.12,.40,.72)),
        ((.24,.33,.11,.16,.205,.18),(.72,.67,.085,.14,.19,.15),
         (.09,.33,.048,.073,.13,.18,.46),(.49,.67,.067,.083,.14,.45,.80))
    )
    for side,s in enumerate(families):
        mask=left if side==0 else ~left
        for c0,c1,w0,w1,a0,a1 in s[:2]:
            g=ease((v-.08)/.85);c=c0+(c1-c0)*g;w=w0+(w1-w0)*g;a=a0+(a1-a0)*g
            result[mask]+=(a*ridge(d,c,w))[mask]
            weight[mask]=np.maximum(weight[mask],np.exp(-.5*((d-c)/(w*1.55))**2)[mask])
        for c0,c1,w0,w1,a0,beg,end in s[2:]:
            g=ease((v-.08)/(end-.08));c=c0+(c1-c0)*g;w=w0+(w1-w0)*g
            a=a0*(1.-ease((v-beg)/(end-beg)))
            result[mask]+=(a*ridge(d,c,w))[mask]
    # Selectively relieve the old uniform full-height depth component
    # near the new principal families, not merely stack more waves.
    # Use ONLY V2c t0 baseline, so exact V3 transient tip and V4 late
    # movement remain the same differences underneath this static field.
    ol=np.flatnonzero(u==0.);orr=np.flatnonzero(u==1.)
    def zedge(ids):
        order=np.argsort(v[ids]);j=ids[order]
        return np.interp(v,v[j],P[j,2])
    inner=np.where(left,zedge(sl),zedge(sr));outer=np.where(left,zedge(ol),zedge(orr))
    linear=(1.-d)*inner+d*outer
    delta=envelope*(result-.32*weight*(P[:,2]-linear))
    delta[(v==0)|(u==0)|(u==1)]=0.;delta[sl]=0.;delta[sr]=0.
    return delta
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--v4',type=Path,required=True);pa.add_argument('--base-v2c',type=Path,required=True);pa.add_argument('--output',type=Path,required=True);pa.add_argument('--frames',default='0,72,143');a=pa.parse_args()
    assert sha(a.v4)==V4 and sha(a.base_v2c)==BASE
    st=time.monotonic();q=np.load(a.v4,allow_pickle=False);b=np.load(a.base_v2c,allow_pickle=False)
    ii=np.asarray([int(x) for x in a.frames.split(',')]);assert len(ii) and np.all((ii>=0)&(ii<144)) and np.all(np.diff(ii)>0)
    F=q['faces'];UV=q['uv'];sl=q['seam_left'];sr=q['seam_right']
    assert np.array_equal(b['uv'],UV) and np.array_equal(b['faces'],F)
    dz=field(b['positions'][0],UV,sl,sr);X=q['positions'][ii];P=X.copy();P[:,:,2]+=dz
    assert np.array_equal(P[:,:,:2],X[:,:,:2]) and np.array_equal(P[:,sl],X[:,sl]) and np.array_equal(P[:,sr],X[:,sr]) and np.array_equal(P[:,UV[:,1]==0],X[:,UV[:,1]==0])
    assert np.isfinite(P).all()
    edges=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0);j,k=edges.T;rows=[]
    for n,i in enumerate(ii):
        rat=np.linalg.norm(P[n,j]-P[n,k],axis=1)/np.linalg.norm(X[n,j]-X[n,k],axis=1)
        rows.append(dict(frame=int(i),time_s=float(i/24),edge_ratio_min=float(rat.min()),edge_ratio_max=float(rat.max()),edge_abs_ratio_change_p95=float(np.percentile(abs(rat-1),95))))
    a.output.mkdir(parents=True,exist_ok=False);path=a.output/'preview-poses.npz'
    np.savez(path,positions=P,frame_indices=ii,faces=F,uv=UV,seam_left=sl,seam_right=sr,released=q['released'][ii],row_age=q['row_age'][ii],boundary=q['boundary'],seam_id=q['seam_id'])
    report=dict(scope='V5 selected three actual authored display poses, depth-only material-space fold families, no video/full solver claim',source_v4_sha256=V4,source_v2c_static_sha256=BASE,preview_sha256=sha(path),max_depth_change_m=float(abs(dz).max()),p95_depth_change_m=float(np.percentile(abs(dz),95)),fixed_heading=True,unchanged_seams_and_xy=True,material_field_time_independent=True,frames=rows,elapsed_s=time.monotonic()-st)
    (a.output/'preview-evidence.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
