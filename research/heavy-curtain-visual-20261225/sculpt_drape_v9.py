"""V9: localized medial S-shape and converging subsidiary fold in V8 new sculpt.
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
# Hand-set actual x-position and depth controls (metres), not equal
# alternating rows. Four main folds remain. Smaller upper local peaks
# turn into monotonic shoulders lower down and visibly disappear.
X=np.array([
 [-4.5,-4.1,-3.67,-3.14,-2.62,-2.16,-1.72,-1.17,-.62,-.12,.34,.82,1.38,1.95,2.54,3.05,3.60,4.10,4.5],
 [-4.5,-4.22,-3.76,-3.38,-2.85,-2.05,-1.69,-.98,-.48,.05,.37,.80,1.65,2.02,2.45,2.89,3.68,4.22,4.5],
 [-4.5,-4.28,-3.83,-3.30,-2.75,-2.24,-1.53,-.97,-.42,.12,.50,.91,1.56,2.18,2.65,3.11,3.49,3.95,4.5]
],float)
Z=np.array([
 [.02,-.28,.50,.18,.27,-.42,-.12,.66,.33,-.23,.12,-.37,.38,.03,-.39,-.18,.52,-.16,0.],
 [.02,-.18,.62,.33,.04,-.48,-.18,.48,.27,-.28,-.21,-.33,.55,.21,-.29,-.11,.34,-.12,.01],
 [0.,-.14,.46,.28,.05,-.39,-.10,.56,.31,-.16,-.25,-.33,.31,.08,-.25,-.06,.46,.13,0.]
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
    xp=(1.-a)*X[i]+a*X[i+1];zx=(1.-a)*Z[i]+a*Z[i+1]
    # One broad middle S path for the left principal fold and its
    # neighboring shoulders, and a smaller independent rightward arch.
    # Keep crest/valley depths, top and hem cross-sections unchanged.
    band=ease(v/.12)*ease((1.-v)/.12)
    s=.43*np.sin(2*np.pi*v)*band
    xp[5:11]+=s*np.array([0.,.48,1.,.82,.30,0.])
    r=-.25*np.sin(np.pi*v)*band
    xp[10:16]+=r*np.array([0.,.28,1.,.70,.28,0.])
    # Short upper branch approaches its neighboring principal crest
    # just as its existing depth diminishes into a smooth shoulder.
    merge=-.26*ease(v/.30)*(1.-ease((v-.50)/.32))
    xp[3]+=.52*merge;xp[4]+=merge
    w=np.diff(xp)
    assert np.min(w)>.06,'positive unequal control intervals' 
    # Rounded, shape-preserving cubic slopes. At monotonic shoulders
    # the tangent flows onward instead of stopping at every control.
    sec=np.diff(zx)/w;slopes=np.zeros_like(zx);slopes[0]=sec[0];slopes[-1]=sec[-1]
    same=sec[:-1]*sec[1:]>0
    ma=2*w[1:]+w[:-1];mb=w[1:]+2*w[:-1]
    slopes[1:-1][same]=(ma[same]+mb[same])/(ma[same]/sec[:-1][same]+mb[same]/sec[1:][same])
    j=np.clip(np.searchsorted(xp,x,side='right')-1,0,len(w)-1);u=np.clip((x-xp[j])/w[j],0,1)
    h00=2*u**3-3*u**2+1;h10=u**3-2*u*u+u;h01=-2*u**3+3*u*u;h11=u**3-u*u
    z=h00*zx[j]+h10*w[j]*slopes[j]+h01*zx[j+1]+h11*w[j]*slopes[j+1]
    z+=.055*ease(v/.85)
    return z
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--output',type=Path,required=True);a=pa.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False);st=time.monotonic()
    N=121;R=61;xp=np.linspace(-4.5,4.5,N);eta=np.linspace(0,1,R)
    v=np.linspace(0,1,N)
    # Small authored uneven drape at header and hem, <2% of curtain height.
    tops=np.interp(v,[0,.09,.18,.27,.35,.44,.55,.67,.79,.90,1],[0,-.06,-.015,-.07,0,-.04,-.01,-.065,0,-.04,0])
    hems=np.interp(v,[0,.09,.19,.30,.40,.53,.65,.76,.88,1],[0,-.12,.12,.18,-.08,-.15,.12,.06,-.10,0])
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
