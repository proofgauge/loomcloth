"""V14 authored irregular torn-edge bundles, one still-only visual candidate.

Individual closed tapered strands emerge from material-space roots on the
actual paired seam caps. A core and a few shorter nearby fibres form a tuft;
they are allocated separate depth lanes rather than intersecting tubes.
This is visual detail, not a measured fibre-fracture model. Metres; Y down.
"""
from __future__ import annotations
import numpy as np
from fray_stable import FrayMesh, _norm, _smooth, _empty, _tube

def build_fray(left,right,released,t,seed=20261225,row_age=None,*,thickness=.09,threads_per_m=20.,max_length=.15,reference_row_height=None):
    """Same renderer interface as fray_stable. Only the fray geometry differs.

    Each root cluster has a deterministic material row/side/slot seed.
    Local coordinates (outward distance, row Y, cap-relative depth) are
    transformed by the actual straight seam segment. Tubes remain within
    its row slot, less than .38 of the open gap, and separate depth lanes.
    """
    L=np.asarray(left,float); R=np.asarray(right,float); mask=np.asarray(released,bool)
    if L.ndim!=2 or L.shape[1]!=3 or L.shape!=R.shape or mask.shape!=(len(L),) or len(L)<2:
        raise ValueError('paired seam curves and material row mask required')
    if not(np.isfinite(L).all() and np.isfinite(R).all() and np.isfinite(t) and thickness>0 and 0<max_length<=.15):
        raise ValueError('finite seam/thickness/length required')
    if reference_row_height is not None:
        ref=np.asarray(reference_row_height,float)
        if ref.ndim==0:ref=np.full(len(L)-1,float(ref))
        if ref.shape!=(len(L)-1,) or not np.isfinite(ref).all() or np.min(ref)<=0:
            raise ValueError('fixed reference row height')
    if not np.any(mask):return _empty()
    yy=.5*(L[:,1]+R[:,1])
    if np.any(np.diff(yy)>=0) or np.max(abs(L[:,1]-R[:,1]))>1e-5:
        raise ValueError('equal descending paired seam row coordinates required')
    ages=np.full(len(L),max(0.,float(t))) if row_age is None else np.asarray(row_age,float)
    if ages.shape!=mask.shape or not np.isfinite(ages).all():raise ValueError('row_age shape/finite')
    height=yy[0]-yy[-1];scale=min(1.,thickness/.09)
    vertices=[];faces=[];uvs=[];face_side=[];face_strand=[];records=[];offset=0
    # These are authored illustrative yarn groups, not ancient measurements.
    lanes=np.array([0.,-.0135,-.009,.009,.0135,.018])*scale
    for i in range(len(L)-1):
        if not (mask[i] and mask[i+1]):continue
        h=yy[i]-yy[i+1]; gmin=min(R[i,0]-L[i,0],R[i+1,0]-L[i+1,0])
        if h<.025 or gmin<.005:continue
        for side in (0,1):
            own=L if side==0 else R;other=R if side==0 else L;sign=1. if side==0 else -1.
            rowrng=np.random.default_rng(np.random.SeedSequence([seed,i,side,1401]))
            count=int(rowrng.integers(2,5))
            weights=rowrng.uniform(.65,1.35,count)
            edge=np.r_[0.,np.cumsum(weights)];edge/=edge[-1]
            for j in range(count):
                rng=np.random.default_rng(np.random.SeedSequence([seed,i,side,j,1402]))
                # Flush breaks between visible groups; avoid a regular comb.
                if rng.random()<.19:continue
                top=yy[i]-h*edge[j];bot=yy[i]-h*edge[j+1];slot=top-bot
                root_y=top-slot*rng.uniform(.24,.31); rfrac=(yy[i]-root_y)/h
                age=max(0.,float((1-rfrac)*ages[i]+rfrac*ages[i+1]))
                birth=float(_smooth(age/.22))*float(_smooth((gmin-.005)/.045))
                if birth<.016:continue
                # Most visible cores are modest. A minority extends farther
                # and hangs toward the hem. Even these remain in their row slot.
                nominal=min(max_length,float(.043+.074*rng.beta(1.5,2.2)))
                if rng.random()<.17:nominal=min(max_length,float(rng.uniform(.108,.145)))
                down=min(rng.uniform(.040,.080),.64*nominal,.55*slot)*birth
                outward=min(np.sqrt(max(nominal**2-(down/max(birth,1e-12))**2,.0001))*birth,.27*gmin)
                if outward<.002:continue
                zbase=rng.uniform(-.010,.010)*scale
                settle=np.exp(-2.8*age); phase=rng.uniform(0,2*np.pi)
                recoil=min(.007,.07*outward)*settle*np.sin(10.*age+phase)
                nfib=int(rng.integers(3,6))
                # A core plus short companion fibres: close roots, tapering
                # ends, different lengths and a downward resting direction.
                ids=[0]+list(rng.choice(np.arange(1,6),nfib,replace=False))
                group=[]
                for k in ids:
                    srng=np.random.default_rng(np.random.SeedSequence([seed,i,side,j,int(k),1403]))
                    ratio=1. if k==0 else float(srng.uniform(.38,.82))
                    dy=0. if k==0 else float(srng.uniform(-.006,.006))*scale
                    ry=root_y+dy
                    dmax=outward*ratio
                    ydrop=down*(1. if k==0 else float(srng.uniform(.38,.90)))
                    # Tube frame is formed in a row-local affine coordinate
                    # system: its X coordinate is exact clearance from own cap.
                    step=np.linspace(0.,1.,7)
                    d=dmax*(step+.05*np.sin(np.pi*step))
                    y=ry-ydrop*step**1.35+recoil*ratio*np.sin(np.pi*step)
                    z=np.full_like(step,zbase+lanes[k])
                    if np.any(y<bot+1e-5) or np.any(y>top-1e-5):continue
                    ctr=np.column_stack([d,y,z])
                    rb=(float(srng.uniform(.004,.006)) if k==0 else float(srng.uniform(.001,.002)))*birth*scale
                    rad=rb*np.array([0.,.75,1.,.86,.64,.37,0.])
                    rad=np.minimum(rad,.44*np.minimum(d,.375*gmin-d))
                    rad=np.minimum(rad,.40*np.minimum(y-bot,top-y))
                    rad[0]=rad[-1]=0.
                    if np.min(rad[1:-1])<1e-6 or np.min(_norm(np.diff(ctr,axis=0)))<1e-6:continue
                    V0,F=_tube(ctr,rad,sides=5)
                    # Exact row-local clearance before world affine mapping.
                    if np.min(V0[:,0])<-1e-8 or np.max(V0[:,0])>.38*gmin+1e-8 or np.min(V0[:,1])<bot-1e-8 or np.max(V0[:,1])>top+1e-8:
                        continue
                    if np.max(abs(V0[:,2]))>thickness*.5+1e-8:continue
                    # Same row-local depth lanes are mutually disjoint:
                    # the thick core never overlaps a companion tube.
                    lo=float(V0[:,2].min());hi=float(V0[:,2].max())
                    if any(not(hi<b-1e-8 or lo>c+1e-8) for b,c,*_ in group):continue
                    ff=(yy[i]-V0[:,1])/h
                    aa=(1-ff[:,None])*own[i]+ff[:,None]*own[i+1]
                    V=aa.copy();V[:,0]+=sign*V0[:,0];V[:,2]+=V0[:,2]
                    bb=(1-ff[:,None])*other[i]+ff[:,None]*other[i+1]
                    gapv=sign*(bb[:,0]-aa[:,0]);ds=sign*(V[:,0]-aa[:,0])
                    if np.min(ds)<-1e-8 or np.any(ds>.38*gapv+1e-8):continue
                    # Determine actual centreline length in world coordinates.
                    cff=(yy[i]-ctr[:,1])/h
                    cw=(1-cff[:,None])*own[i]+cff[:,None]*own[i+1]
                    cw[:,0]+=sign*ctr[:,0];cw[:,2]+=ctr[:,2]
                    clen=float(_norm(np.diff(cw,axis=0)).sum())
                    if clen>.16 or not np.isfinite(V).all():continue
                    UV=np.column_stack([.5+sign*ds/10.8,(yy[0]-V[:,1])/height])
                    group.append((lo,hi,int(k),V,F,UV,dict(
                        strand_id=i*128+side*64+j*8+int(k),tuft_id=i*16+side*8+j,
                        row=i,side=side,fibre=int(k),root=tuple(float(a) for a in cw[0]),
                        tip=tuple(float(a) for a in cw[-1]),length_m=clen,
                        droop_m=float(cw[0,1]-cw[-1,1]),radius_max_m=float(rad.max()),
                        age_s=float(age),gap_m=float(gmin),max_gap_fraction=float(np.max(ds/gapv)),
                        local_depth_min_m=lo,local_depth_max_m=hi)))
                # A cluster is meaningful only when its main rooted core
                # exists. Do not show an orphan companion group.
                if not group or group[0][2]!=0:continue
                for lo,hi,k,V,F,UV,rec in group:
                    vertices.append(V);faces.append(F+offset);uvs.append(UV)
                    face_side.append(np.full(len(F),side,np.int8))
                    face_strand.append(np.full(len(F),rec['strand_id'],np.int32))
                    records.append(rec);offset+=len(V)
    if not vertices:return _empty()
    return FrayMesh(np.concatenate(vertices).astype(np.float32),np.concatenate(faces).astype(np.int32),
                    np.concatenate(uvs).astype(np.float32),np.concatenate(face_side),np.concatenate(face_strand),tuple(records))
