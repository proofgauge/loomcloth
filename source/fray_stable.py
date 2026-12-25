"""Original fine torn-yarn mesh for the heavy-curtain visual prototype.

Meters, world-X left/right, world-Y down, world-Z depth. This is authored
edge detailing, not a fracture or textile dynamics model. Deterministic
material-space roots are never generated across an unreleased seam.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class FrayMesh:
    positions: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    side_ids: np.ndarray       # per face, 0 left/1 right
    strand_ids: np.ndarray     # per face, stable seed id
    records: tuple             # small geometry/readback records
    @property
    def vertices(self):
        return self.positions
    def __iter__(self):
        yield self.positions; yield self.faces; yield self.uv

def _norm(v):
    return np.linalg.norm(v,axis=-1)

def _smooth(x):
    x=np.clip(x,0.,1.);return x*x*(3.-2.*x)

def _empty():
    return FrayMesh(np.empty((0,3),np.float32),np.empty((0,3),np.int32),np.empty((0,2),np.float32),np.empty(0,np.int8),np.empty(0,np.int32),())

def _tube(centers,radii,sides=5):
    """Tapered, closed low-poly thread. No duplicate radius-zero rings."""
    centers=np.asarray(centers,float);radii=np.asarray(radii,float)
    N=len(centers)
    tangent=np.empty_like(centers);tangent[0]=centers[1]-centers[0];tangent[-1]=centers[-1]-centers[-2];tangent[1:-1]=centers[2:]-centers[:-2]
    tangent/=np.maximum(_norm(tangent)[:,None],1e-15)
    # Transport an initial frame through the short curve instead of
    # independently spinning cross sections from a fixed world axis.
    normal=np.empty_like(centers);ref=np.array([0.,0.,1.]);
    if abs(tangent[0]@ref)>.91:ref=np.array([0.,1.,0.])
    normal[0]=np.cross(tangent[0],ref);normal[0]/=max(_norm(normal[0]),1e-15)
    for j in range(1,N):
        q=normal[j-1]-tangent[j]*(normal[j-1]@tangent[j]);normal[j]=q/max(_norm(q),1e-15)
    binormal=np.cross(tangent,normal)
    angle=np.arange(sides)*2*np.pi/sides;co=np.cos(angle);si=np.sin(angle)
    ring=centers[1:-1,None,:]+radii[1:-1,None,None]*(co[None,:,None]*normal[1:-1,None,:]+si[None,:,None]*binormal[1:-1,None,:])
    verts=np.concatenate([centers[:1],ring.reshape(-1,3),centers[-1:]],axis=0)
    faces=[]
    for k in range(sides):faces.append((0,1+(k+1)%sides,1+k))
    for j in range(N-3):
        a=1+j*sides;b=a+sides
        for k in range(sides):
            q=(k+1)%sides;faces.extend([(a+k,a+q,b+k),(a+q,b+q,b+k)])
    end=len(verts)-1;a=end-sides
    for k in range(sides):faces.append((a+k,a+(k+1)%sides,end))
    return verts,np.asarray(faces,dtype=np.int32)

def build_fray(left,right,released,t,seed=20261225,row_age=None,*,thickness=.09,threads_per_m=20.,max_length=.095,reference_row_height=None):
    """Build authored torn yarn bundles on paired seam polylines, top to bottom.

    left/right: (N,3) world seam midpoints in metres. Same row Y on both sides.
    released: bool[N] (only segments with both rows released are adorned).
    row_age: optional seconds[N] since each row released. Delay and settling are
    applied per strand using this actual age. If absent, positive gap controls
    visibility and t controls settling; no movement of the cloth itself.

    reference_row_height: fixed rest-space length of every row, scalar or (N-1,).
    If omitted, 18 m / 60 rows (the heavy curtain fixture only) is default;
    other fixtures must supply their own fixed heights. Root count depends on
    material spacing, not animated world Y; row compression cannot reroll yarns.

    Returns FrayMesh. The mesh occupies only a restricted portion of the measured
    open seam corridor per side, never the complementary side. Thin roots meet
    the actual cap. A tiny incomplete gap produces no exaggerated filament.
    """
    L=np.asarray(left,dtype=float);R=np.asarray(right,dtype=float);mask=np.asarray(released,dtype=bool)
    if L.ndim!=2 or L.shape[1]!=3 or L.shape!=R.shape or mask.shape!=(len(L),) or len(L)<2:
        raise ValueError('paired ordered seam curves and row release mask required')
    if not (np.isfinite(L).all() and np.isfinite(R).all() and np.isfinite(t) and thickness>0 and threads_per_m>0 and 0<max_length<=.15):
        raise ValueError('finite seam geometry')
    if reference_row_height is None:
        if len(L)!=61:raise ValueError('provide fixed material reference_row_height for an alternate fixture')
        reference_row_height=.3
    ref=np.asarray(reference_row_height,dtype=float)
    if ref.ndim==0:ref=np.full(len(L)-1,float(ref))
    if ref.shape!=(len(L)-1,) or not np.isfinite(ref).all() or np.min(ref)<=0:
        raise ValueError('positive fixed material reference row lengths required')
    if not np.any(mask):return _empty()
    yy=(L[:,1]+R[:,1])*.5
    if np.any(np.diff(yy)>=0) or np.max(abs(L[:,1]-R[:,1]))>1e-5:
        raise ValueError('same descending seam row coordinates required')
    ages=np.full(len(L),max(0.,float(t))) if row_age is None else np.asarray(row_age,float)
    if ages.shape!=mask.shape or not np.isfinite(ages).all():raise ValueError('row_age shape')
    vertices=[];faces=[];uv=[];face_side=[];face_strand=[];records=[];offset=0
    height=max(yy[0]-yy[-1],1e-6);thalf=thickness*.5
    for i in range(len(L)-1):
        if not (mask[i] and mask[i+1]):continue
        h=float(yy[i]-yy[i+1]);gap0=float(R[i,0]-L[i,0]);gap1=float(R[i+1,0]-L[i+1,0]);gmin=min(gap0,gap1)
        if h<1e-4 or gmin<.003:continue
        slope=max(abs((L[i+1,0]-L[i,0])/h),abs((R[i+1,0]-R[i,0])/h));
        # Nonuniform strand count with stable material seed, independent of frame.
        rowrng=np.random.default_rng(np.random.SeedSequence([int(seed),int(i),937]))
        count=int(np.clip(round(threads_per_m*ref[i]*(.65+.7*rowrng.random())),2,11))
        slot=h/count
        for side in (0,1):
            sign=1. if side==0 else -1.;own=L if side==0 else R
            for j in range(count):
                rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(i),int(side),int(j)]))
                # In a woven torn edge some yarns break flush; local groups leave
                # gaps. A minority of longer threads form an irregular silhouette.
                if rng.random()<.14:continue
                strand_id=i*64+side*32+j
                p=(j+.5+rng.uniform(-.13,.13))/count
                age=max(0.,float((1-p)*ages[i]+p*ages[i+1]))
                birth=float(_smooth(age/.17))*float(_smooth((gmin-.003)/.026))
                if birth<.012:continue
                # A 3–9 cm torn heavy fabric yarn bundle; rare longer strands,
                # and thin 1–4 mm radii, in actual metre scale, never hair-sized
                # waves across the gap. Tenacious stray threads relax after tear.
                nominal=float(np.clip(.033+.057*rng.beta(1.42,1.9),.025,max_length))
                if rng.random()<.07:nominal=min(max_length,nominal*1.28)
                length=min(nominal*birth,gmin*.30)
                if length<.0015:continue
                root_y=yy[i]-p*h; slot_top=yy[i]-j*slot;slot_bot=slot_top-slot
                own_root=(1-p)*own[i]+p*own[i+1]
                phase=rng.uniform(0,2*np.pi);rate=rng.uniform(8.,15.);settle=np.exp(-2.6*age)
                # Gravity droop, a slight depth curl and nonuniform short-lived
                # recoil. Each root stays fixed in material space, no cloth-level
                # sinusoidal wave and no persistent flutter after settling.
                droop=min(.48*length,.22*slot)*rng.uniform(.25,.98)
                sideways=min(.11*length,.07*slot)*rng.uniform(-1,1)
                recoil=min(.12*length,.055*slot)*settle*np.sin(rate*age+phase)
                zzoff=rng.uniform(-.82,.82)*thalf
                curl=rng.uniform(-.25,.35)*length
                pnt=np.linspace(0.,1.,6)
                # Tiny initial bend, then gravity; retain positive horizontal
                # distance from own edge throughout the centreline.
                y=root_y-droop*pnt**1.5+(sideways+recoil)*np.sin(np.pi*pnt)
                y=np.clip(y,slot_bot+.07*slot,slot_top-.07*slot)
                ff=(yy[i]-y)/h
                a=(1-ff)*own[i,0]+ff*own[i+1,0]
                other=R if side==0 else L
                b=(1-ff)*other[i,0]+ff*other[i+1,0]
                gap=sign*(b-a)
                distance=length*(pnt+.07*np.sin(np.pi*pnt));distance=np.minimum(distance,gap*.30)
                x=a+sign*distance
                z=(1-ff)*own[i,2]+ff*own[i+1,2]+zzoff+curl*np.sin(np.pi*pnt)**1.1+min(.018,length*.13)*settle*np.sin(phase+rate*age)*pnt
                centers=np.column_stack([x,y,z]);centers[0]=own_root;centers[0,2]+=zzoff
                # Independent safe width: stay within the side's reserved gap
                # fraction even when tube radius moves in both X and Y.
                rbase=rng.uniform(.0012,.0036)*birth
                radius=rbase*np.array([0.,.80,1.,.78,.47,0.])
                margin=np.minimum(distance,np.maximum(0.,gap*.38-distance))
                radius=np.minimum(radius,.42*margin/(1+slope))
                radius=np.minimum(radius,.38*np.minimum(slot_top-y,y-slot_bot))
                radius[0]=radius[-1]=0.
                if np.any(radius[1:-1]<1e-6):continue
                if np.min(_norm(np.diff(centers,axis=0)))<1e-7:continue
                V,F=_tube(centers,radius)
                frac=(yy[i]-V[:,1])/h
                xl=(1-frac)*L[i,0]+frac*L[i+1,0];xr=(1-frac)*R[i,0]+frac*R[i+1,0]
                gapv=xr-xl
                dist=V[:,0]-xl if side==0 else xr-V[:,0]
                # Fail closed for stray vertices, no generated threads in the
                # opposite material or between neighboring unreleased cells.
                if np.any(frac<-1e-8) or np.any(frac>1+1e-8) or np.min(dist)<-1e-7 or np.any(dist>gapv*.385+1e-7):continue
                if np.any(V[:,1]<slot_bot-1e-7) or np.any(V[:,1]>slot_top+1e-7):continue
                UV=np.column_stack([.5+sign*np.maximum(0.,dist)/10.8,(yy[0]-V[:,1])/height])
                vertices.append(V);faces.append(F+offset);uv.append(UV);face_side.append(np.full(len(F),side,np.int8));face_strand.append(np.full(len(F),strand_id,np.int32));offset+=len(V)
                records.append(dict(strand_id=strand_id,row=i,side=side,root=tuple(float(v) for v in centers[0]),tip=tuple(float(v) for v in centers[-1]),length_m=float(_norm(np.diff(centers,axis=0)).sum()),radius_max_m=float(radius.max()),age_s=float(age),gap_m=float(gmin)))
    if not vertices:return _empty()
    return FrayMesh(np.concatenate(vertices).astype(np.float32),np.concatenate(faces),np.concatenate(uv).astype(np.float32),np.concatenate(face_side),np.concatenate(face_strand),tuple(records))
