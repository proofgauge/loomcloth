"""V4: one authored asymmetric settling/rebound beat after complete rupture.
Frozen V3 positions before complete separation are untouched. No measured
cloth physics, force or true elasticity is claimed. Upper support coordinates
are preserved; the finite world-Z shell and material IDs are unchanged.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
SOURCE='04ea49a178a637f8e29b9b590529fa22422a2022bfb0f2a50f0eedb1530681c9'
FPS=24
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def ease(u):
    u=np.clip(u,0.,1.);return u*u*u*(10.+u*(-15.+6.*u))
def lobe(t,start,end):
    u=np.clip((t-start)/(end-start),0.,1.)
    # One outward beat, one weaker return. Both endpoint velocities
    # are zero; no sustained oscillation or rigid simultaneous release.
    return np.sin(2*np.pi*u)*np.sin(np.pi*u)**2*(1.-.63*ease((u-.43)/.25))
def delta(uv,sl,sr,t,fully_released):
    if not fully_released:return np.zeros((len(uv),3))
    u,v=uv.T;middle=np.interp(v,uv[sl,1],uv[sl,0])
    left=u<middle;left[sl]=True;left[sr]=False
    sgn=np.where(left,-1.,1.)
    inner=1.-np.minimum(abs(u-middle)/.5,1.)
    # The outside also hangs freely beneath the fixed heading. The
    # newly free seam side leads a small independent hem swing.
    profile=v**1.72*(.72+.28*inner)
    onset=np.where(left,4.02+.16*v,4.18+.20*v)
    x=sgn*np.where(left,.46,.34)*profile*lobe(t,onset,np.where(left,5.82,5.91))
    # A delayed depth reaction, offset from the lateral peak, lets
    # the heavy panel turn rather than translate as a rigid board.
    z=np.where(left,.41,-.31)*profile*lobe(t,onset+np.where(left,.10,.15),np.where(left,5.91,5.96))
    out=np.column_stack((x,np.zeros(len(u)),z));out[v==0]=0.
    return out
def signed_xy(P,F):
    a,b,c=P[F,:2].transpose(1,0,2);s=b-a;q=c-a
    return s[:,0]*q[:,1]-s[:,1]*q[:,0]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--poses',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--frames',default=','.join(map(str,range(96,144))));a=ap.parse_args()
    assert sha(a.poses)==SOURCE;st=time.monotonic();d=np.load(a.poses,allow_pickle=False)
    ii=np.asarray([int(x) for x in a.frames.split(',')]);assert len(ii) and np.all((ii>=0)&(ii<144)) and np.all(np.diff(ii)>0)
    a.output.mkdir(parents=True,exist_ok=False)
    X=d['positions'][ii];P=X.copy();F=d['faces'];UV=d['uv'];sl=d['seam_left'];sr=d['seam_right'];mask=d['released'][ii]
    E=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0);j,l=E.T
    rows=[]
    for n,k in enumerate(ii):
        q=delta(UV,sl,sr,k/FPS,bool(mask[n].all()));P[n]+=q
        assert np.isfinite(P[n]).all() and np.array_equal(P[n,UV[:,1]==0],X[n,UV[:,1]==0]),'fixed heading'
        assert np.array_equal(P[n,:,1],X[n,:,1]),'unchanged y'
        assert np.min(signed_xy(P[n],F))>0 and np.min(signed_xy(P[n].astype(np.float32).astype(float),F))>0,'positive projected chart'
        gap=P[n,sr,0]-P[n,sl,0]
        assert np.min(gap)>=0 and np.all(P[n,sr,0].astype(np.float32)>=P[n,sl,0].astype(np.float32)),'positive seam separation'
        assert np.array_equal(P[n,sl[~mask[n]]],P[n,sr[~mask[n]]]),'intact seam'
        if not mask[n].all():assert np.array_equal(P[n],X[n]),'no pre-rupture swing'
        old=np.linalg.norm(X[n,j]-X[n,l],axis=1);new=np.linalg.norm(P[n,j]-P[n,l],axis=1);rat=new/old
        rows.append(dict(frame=int(k),time_s=float(k/FPS),left_hem_delta=q[sl[-1]].tolist(),right_hem_delta=q[sr[-1]].tolist(),max_abs_delta_m=float(np.linalg.norm(q,axis=1).max()),min_gap_m=float(gap.min()),edge_ratio_min=float(rat.min()),edge_ratio_max=float(rat.max())))
    path=a.output/'preview-poses.npz';np.savez(path,positions=P,faces=F,uv=UV,frame_indices=ii,seam_left=sl,seam_right=sr,released=mask,row_age=d['row_age'][ii],boundary=d['boundary'],seam_id=d['seam_id'])
    step=np.linalg.norm(np.diff(P,axis=0),axis=-1);base=np.linalg.norm(np.diff(X,axis=0),axis=-1)
    report=dict(scope='post-rupture authored settling excerpt only; no measured cloth or natural fracture claim',source_sha256=SOURCE,preview_sha256=sha(path),frames=rows,
         peak_frame_step_m=float(step.max()) if len(step) else 0.,baseline_peak_frame_step_m=float(base.max()) if len(base) else 0.,
         final_step_m=float(step[-1].max()) if len(step) else 0.,fixed_heading_exact=True,unchanged_y=True,positive_projected_area_and_seam=True,elapsed_s=time.monotonic()-st)
    (a.output/'preview-evidence.json').write_text(json.dumps(report,indent=2)+'\n')
    print('V4 excerpt',len(ii),report['preview_sha256'],report['peak_frame_step_m'],report['baseline_peak_frame_step_m'],'final',report['final_step_m'],'seconds',report['elapsed_s'],flush=True)
if __name__=='__main__':main()
