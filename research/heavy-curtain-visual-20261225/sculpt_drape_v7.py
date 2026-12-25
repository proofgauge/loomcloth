"""V7 distinct visual method: hand-shaped unequal gathered cross-sections.
One ordinary 18m x 9m projected hanging curtain, no tear or old shape reuse.
Control points are original authored geometry, inspired by observed irregular
real theatre drapes (not copied, not measured historical material). Nominal
90mm world-Z shell is visual. A single static selected pose only.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,time
import numpy as np
# Alternating actual crest/valley control points across an unequal gather.
# The shortest upper secondary folds lose depth and merge partway down.
W=np.array([
 [.30,.37,.34,.52,.30,.44,.39,.53,.28,.40,.50,.33,.41,.44,.34,.49,.37,.31,.42,.42,.29,.38],
 [.43,.28,.51,.34,.19,.24,.65,.47,.32,.51,.39,.22,.21,.67,.43,.36,.56,.21,.32,.48,.35,.28],
 [.46,.43,.23,.29,.62,.38,.21,.17,.64,.46,.35,.27,.59,.39,.26,.61,.38,.26,.55,.35,.22,.46]
],float)
Z=np.array([
 [.02,.24,-.21,.40,-.27,.29,-.18,.46,-.32,.32,-.22,.42,-.29,.35,-.26,.48,-.35,.25,-.17,.37,-.20,.20,-.01],
 [0.,.39,-.29,.48,-.34,.11,-.09,.50,-.40,.40,-.27,.15,-.11,.51,-.44,.41,-.28,.13,-.07,.46,-.30,.30,.02],
 [0.,.33,-.33,.45,-.31,.10,-.06,.43,-.37,.36,-.26,.12,-.08,.47,-.37,.27,-.19,.07,-.02,.38,-.31,.18,.02]
],float)
def ease(u):
    u=np.clip(u,0.,1.);return u*u*u*(10.+u*(-15.+6.*u))
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def section(v,x):
    # Deliberately different top, middle and bottom shapes, not a
    # repeated sinusoidal extrusion. Control peaks follow individual
    # curving paths as their width/strength changes down the curtain.
    if v<.50:i=0;a=ease(v/.5)
    else:i=1;a=ease((v-.5)/.5)
    w=(1.-a)*W[i]+a*W[i+1];w=w*(9./w.sum())
    zx=(1.-a)*Z[i]+a*Z[i+1];xp=np.r_[-4.5,-4.5+np.cumsum(w)]
    j=np.searchsorted(xp,x,side='right')-1;j=np.clip(j,0,len(w)-1);u=np.clip((x-xp[j])/w[j],0,1)
    # Smooth cubic crest/valley interpolation. Extrema retain their depth;
    # the fold curves are real mesh geometry, not painted shadows.
    a=u*u*(3.-2.*u);z=(1.-a)*zx[j]+a*zx[j+1]
    z+=.055*ease(v/.85)
    return z
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--output',type=Path,required=True);a=pa.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False);st=time.monotonic()
    N=121;R=61;xp=np.linspace(-4.5,4.5,N);eta=np.linspace(0,1,R)
    v=np.linspace(0,1,N)
    # Small authored uneven drape at header and hem, <2% of curtain height.
    tops=np.interp(v,[0,.09,.18,.27,.35,.44,.55,.67,.79,.90,1],[0,-.06,-.015,-.07,0,-.04,-.01,-.065,0,-.04,0])
    hems=np.interp(v,[0,.08,.17,.25,.33,.43,.53,.64,.74,.83,.91,1],[0,.03,-.09,.07,-.04,.10,-.08,.025,.11,-.05,.06,-.015])
    pos=[];uv=[]
    for h in eta:
        y=-18*h+(1-h)**5*tops+h**6*hems
        pos.append(np.column_stack((xp,y,section(h,xp))));uv.append(np.column_stack((v,np.full(N,h))))
    P=np.asarray(pos).reshape(-1,3);uv=np.asarray(uv).reshape(-1,2);reg=np.arange(N*R).reshape(R,N)
    sl=reg[:,N//2];sr=len(P)+np.arange(R)
    P=np.vstack((P,P[sl]));uv=np.vstack((uv,uv[sl]));F=[]
    for j in range(R-1):
        for i in range(N-1):
            ids=[reg[j,i],reg[j+1,i],reg[j,i+1],reg[j+1,i+1]]
            if i==N//2:ids[:2]=[sr[j],sr[j+1]]
            F.extend(((ids[0],ids[1],ids[2]),(ids[2],ids[1],ids[3])))
    F=np.asarray(F,dtype=np.int64)
    # Shared seam is never released; two index halves form one closed
    # shell via the existing renderer/export shell weld.
    edges=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]))
    _,ind,counts=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    assert np.all((counts==1)|(counts==2))
    boundary=edges[counts[ind]==1]
    sid=np.full(len(P),-1,dtype=np.int64);sid[sl]=np.arange(R);sid[sr]=np.arange(R)
    a0,b,c=P[F,:2].transpose(1,0,2);d=b-a0;e=c-a0
    assert np.min(d[:,0]*e[:,1]-d[:,1]*e[:,0])>0. and np.array_equal(P[sl],P[sr])
    path=out/'preview-poses.npz';np.savez(path,positions=P[None],faces=F,uv=uv,frame_indices=np.array([0]),seam_left=sl,seam_right=sr,released=np.zeros((1,R),bool),row_age=np.zeros((1,R)),boundary=boundary,seam_id=sid)
    arcs=np.linalg.norm(np.diff(P[reg],axis=1),axis=2).sum(axis=1)
    report=dict(scope='one new hand-sculpted ordinary static curtain, no tear/motion/physics or old shape reuse; original authored cross-sections inspired by modern reference observations',
      preview_sha256=sha(path),projected_width_m=9.,nominal_height_m=18.,horizontal_arclength_min_m=float(arcs.min()),horizontal_arclength_max_m=float(arcs.max()),
      horizontal_arclength_top_mid_bottom_m=arcs[[0,30,60]].tolist(),depth_range_m=float(np.ptp(P[:,2])),vertices=int(len(P)),triangles=int(len(F)),frame_count=1,elapsed_s=time.monotonic()-st)
    (out/'preview-evidence.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
