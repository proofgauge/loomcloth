"""Visual-first 6 s top-down tearing curtain, built from the saved S5D fold field.

A material-row graph with an authored, age-dependent opening, variable
fold compression and decaying asymmetric swing. No physical fracture
or historical cloth reconstruction claim. Extruded depth shell is
explicit world-Z thickness, not normal offset or measured fabric.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,math,struct,time,resource
import numpy as np

FPS=24;FRAMES=144;ROWS=61;COLS=81;THICKNESS=.09
S5D_SHA='d45ff51124921e6163e35237b0471a205d5e61355238dbdfcdb7f060af0d5fc6'
STATIC_SHA='6403590c35f506e46f00aab2d2c5c4395c22ff60e4a53ba8d8122cd45f3ca628'
SEED=20261225

def ck(x,m):
    if not bool(x):raise ValueError(m)
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def arrsha(x):return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10.+x*(-15.+6.*x))
def norm(x):return np.linalg.norm(x,axis=-1)
def load(s5d,static):
    ck(sha(s5d)==S5D_SHA and sha(static)==STATIC_SHA,'S5D source hashes')
    with np.load(s5d,allow_pickle=False) as d,np.load(static,allow_pickle=False) as s:
        P=d['positions'].copy();F=s['faces'].copy();UV=s['uv'].copy();xy=s['material_xy'].copy();reg=s['regular'].copy();aux=s['aux'].copy()
        ck(P.shape==(48,6141,3) and F.shape==(12000,3) and xy.shape==(6141,2) and reg.shape==(ROWS,COLS),'S5D source shape')
        ck(np.array_equal(P[0],s['C1']) and np.array_equal(F,d['faces']) and np.array_equal(UV,d['uv']),'same source material field')
        ck(np.array_equal(d['source_display_indices'],np.arange(96,144)),'same actual S5D source period')
    return P,F,UV,xy,reg,aux
def source_at(P,t):
    # Smoothly traverse the existing two-second S5D authored displacement
    # field during the first 3.2 seconds of the new six-second shot.
    u=float(smooth(t/3.2))*47.;i=min(46,int(u));r=u-i
    return (1.-r)*P[i]+r*P[i+1]
def jitter_curve():
    eta=np.linspace(0,1,ROWS);rng=np.random.default_rng(SEED)
    a=.20*np.sin(2*np.pi*8.4*eta+.2)+.115*np.sin(2*np.pi*19.3*eta+1.2)+rng.uniform(-.055,.055,ROWS)
    a[0]=0.;return a
def release_schedule():
    t=np.linspace(.48,3.88,ROWS);t[-2]=t[-1]
    return t
def split_topology(F,UV,xy,reg,jag):
    n=len(UV);sl=reg[:,40];sr=n+np.arange(ROWS);x=xy[F,0]
    ck(not np.any((x.min(1)<40)&(x.max(1)>40)),'material seam splits real faces')
    right=x.min(1)>=40
    face=F.copy()
    remap=np.arange(n);remap[sl]=sr
    face[right]=remap[face[right]]
    uv=UV.copy();uv[sl,0]+=jag/80.
    uv=np.vstack((uv,uv[sl]))
    # Oriented boundary edges of both separated open graph patches.
    directed=np.vstack((face[:,[0,1]],face[:,[1,2]],face[:,[2,0]]))
    _,ii,counts=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
    boundary=directed[counts[ii]==1];ck(np.all((counts==1)|(counts==2)),'split boundary manifold')
    seam_id=np.full(n+ROWS,-1,np.int64);seam_id[sl]=np.arange(ROWS);seam_id[sr]=np.arange(ROWS)
    return face,uv,sl,sr,boundary,seam_id
def side_pose(orig,opening,age,side,t,eta):
    sign=-1. if side==0 else 1.
    d=np.diff(orig,axis=1);L=norm(d);theta0=np.arctan2(d[...,2],d[...,0])
    ck(np.min(d[...,0])>0 and np.min(L)>1e-9,'positive source row width')
    amp=(1.04 if side==0 else .95)*(.94+.06*eta)
    fade=1.-smooth((t-4.85)/1.15)
    swing=np.square(age/.72)*np.exp(-age/.65)*fade
    swing_phase=2*np.pi*(.76 if side==0 else .62)*age+(0.5 if side==0 else 1.4)
    shift=amp*opening*(1.+.085*eta**1.3*swing*np.sin(swing_phase))
    # Outer heading remains held. Lower free cloth shifts after local release.
    # Material arc is consumed by deeper/closer folds, not collapsed or stretched.
    desired_contraction=shift*(.22+.78*np.exp(-eta/.135))
    edge=np.arange(40);dist=(39-edge if side==0 else edge)/40
    tipcurl=(.19 if side==0 else .15)*opening*(.45+.55*np.exp(-age/.82))*(.72+.28*np.sin(2*np.pi*2.3*eta+.5))
    theta=theta0+sign*tipcurl[:,None]*np.exp(-dist[None,:]/.115)*np.cos(2.6*np.pi*dist[None,:]+.6)
    thmax=np.max(abs(theta),axis=1);hi=(np.pi/2-1e-4)/np.maximum(thmax,1e-12);lo=np.zeros_like(hi)
    oldwidth=orig[:,-1,0]-orig[:,0,0]
    room=oldwidth-np.sum(L*np.cos(theta*hi[:,None]),axis=1)
    ck(np.min(room)>0,'single row fold family has positive projected room')
    contraction=np.minimum(desired_contraction,.70*room)
    width=oldwidth-contraction
    ck(np.all(width>0) and np.all(width<np.sum(L,axis=1)),'positive compressed row projection')
    for _ in range(45):
        mid=(lo+hi)*.5
        test=np.sum(L*np.cos(theta*mid[:,None]),axis=1)>width
        lo=np.where(test,mid,lo);hi=np.where(test,hi,mid)
    theta=theta*(lo+hi)[:,None]*.5
    dx=L*np.cos(theta);dz=L*np.sin(theta)
    xx=np.column_stack((np.zeros(ROWS),np.cumsum(dx,axis=1)))
    zz=np.column_stack((np.zeros(ROWS),np.cumsum(dz,axis=1)))
    outershift=shift-contraction
    start=orig[:,0,0]+sign*(outershift if side==0 else shift)
    xx+=start[:,None]
    # Local suspended panel sway: damped lower depth excursion, not a
    # uniform lateral slide. Stronger/later at the released lower cloth.
    depth_swing=(.24 if side==0 else .18)*eta**1.22*swing*np.sin(swing_phase)
    zz+=(orig[...,2].mean(axis=1)+depth_swing-zz.mean(axis=1))[:,None]
    out=orig.copy();out[...,0]=xx;out[...,2]=zz
    out[opening==0]=orig[opening==0]
    return out,shift,contraction
def pose(P,xy,reg,aux,jag,rel,t):
    original=source_at(P,t)[reg].copy()
    seam=original[:,40].copy()
    # Complementary irregular cut across existing material strips; small
    # fractional movement along the current horizontal material edge.
    for j,a in enumerate(jag):
        if a>=0:seam[j]+=a*(original[j,41]-original[j,40])
        else:seam[j]+=(-a)*(original[j,39]-original[j,40])
    original[:,40]=seam
    eta=np.linspace(0,1,ROWS);age=np.maximum(t-rel,0.);opening=smooth(age/1.96)
    released=opening>0
    left,lshift,lc=side_pose(original[:,:41],opening,age,0,t,eta)
    right,rshift,rc=side_pose(original[:,40:],opening,age,1,t,eta)
    # Shared descending material rows keep the two surfaces from ever
    # crossing. Slight time-dependent lower settle, no hidden y remap.
    yy=original[:,0,1]-.05*eta**2*opening
    left[...,1]=yy[:,None];right[...,1]=yy[:,None]
    n=len(xy);out=np.empty((n+ROWS,3),float)
    regular=np.concatenate((left,right[:,1:]),axis=1)
    out[reg.ravel()]=regular.reshape(-1,3);out[n:]=right[:,0]
    j=xy[aux,1]//2;i=xy[aux,0]
    ck(np.all(i!=40),'no aux on seam')
    out[aux]=.5*(regular[j,i]+regular[j+1,i])
    return out,released,age,opening,lshift,rshift,lc,rc
def signed_xy(P,F):
    q=P[F,:2];a=q[:,1]-q[:,0];b=q[:,2]-q[:,0];return a[:,0]*b[:,1]-a[:,1]*b[:,0]
def normals(P,F,alias=None):
    tris=P[F];n=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    v=np.zeros_like(P);np.add.at(v,F[:,0],n);np.add.at(v,F[:,1],n);np.add.at(v,F[:,2],n)
    if alias is not None:
        dst,src=alias;v[dst]=v[src]
    length=norm(v);ck(np.isfinite(length).all() and length.min()>1e-15,'finite mesh normals')
    return v/length[:,None]
def shell(P,F,UV,sl,sr,boundary,seam_id,released):
    n=len(P);w=~released;remap=np.arange(n);remap[sr[w]]=sl[w];front=remap[F]
    back=front[:,::-1]+n
    s=seam_id[boundary];inner=(s[:,0]>=0)&(s[:,1]>=0)
    hide=inner.copy();ii=np.flatnonzero(inner);hide[ii]=w[s[ii,0]]&w[s[ii,1]]
    a,b=remap[boundary[~hide]].T
    cap=np.stack((np.column_stack((b,a,a+n)),np.column_stack((b,a+n,b+n))),axis=1).reshape(-1,3)
    ff=np.vstack((front,back,cap))
    p=np.vstack((P+[0,0,THICKNESS/2],P-[0,0,THICKNESS/2]))
    nn=normals(p,ff,(np.r_[sr[w],sr[w]+n],np.r_[sl[w],sl[w]+n]))
    return p,ff,nn,np.tile(UV,(2,1)),len(cap)
def glb_bytes(meshes,frame,t,released):
    views=[];acc=[];blob=bytearray()
    def put(a,ctype,kind,target,span=False):
        blob.extend(bytes(-len(blob)%4));pos=len(blob);bb=np.ascontiguousarray(a).tobytes();blob.extend(bb)
        views.append(dict(buffer=0,byteOffset=pos,byteLength=len(bb),target=target))
        x=dict(bufferView=len(views)-1,componentType=ctype,count=len(a),type=kind)
        if span:x.update(min=np.min(a,axis=0).tolist(),max=np.max(a,axis=0).tolist())
        acc.append(x);return len(acc)-1
    prim=[]
    for mid,(p,f,n,uv) in enumerate(meshes):
        attrs=dict(POSITION=put(np.asarray(p,dtype='<f4'),5126,'VEC3',34962,True),NORMAL=put(np.asarray(n,dtype='<f4'),5126,'VEC3',34962),
            TEXCOORD_0=put(np.asarray(uv,dtype='<f4'),5126,'VEC2',34962))
        ind=put(np.asarray(f.ravel(),dtype='<u4'),5125,'SCALAR',34963)
        prim.append(dict(attributes=attrs,indices=ind,mode=4,material=mid))
    mats=[dict(name='heavy woven cloth',pbrMetallicRoughness=dict(baseColorFactor=[.24,.045,.027,1],metallicFactor=0,roughnessFactor=.86)),
          dict(name='torn yarn',pbrMetallicRoughness=dict(baseColorFactor=[.32,.079,.043,1],metallicFactor=0,roughnessFactor=.91))]
    doc=dict(asset=dict(version='2.0',generator='loomcloth visual-first authored curtain'),scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],
             meshes=[dict(primitives=prim)],materials=mats[:len(prim)],buffers=[dict(byteLength=len(blob))],bufferViews=views,accessors=acc,
             extras=dict(frame=int(frame),time_s=float(t),fps=FPS,released_rows=int(released.sum()),units='metres',
                         representation='authored material-row graph, world-Z finite thickness, not measured dynamics'))
    j=json.dumps(doc,separators=(',',':'),allow_nan=False).encode();j+=b' '*(-len(j)%4);blob.extend(bytes(-len(blob)%4))
    return struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(blob))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(blob),b'BIN\0')+blob
def produce(args):
    out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    P,F,UV,xy,reg,aux=load(args.s5d,args.static);jag=jitter_curve();rel=release_schedule()
    faces,uv,sl,sr,boundary,seam_id=split_topology(F,UV,xy,reg,jag)
    poses=[];releases=[];ages=[];rows=[];all_shell=[];counts=[]
    for k in range(FRAMES):
        t=k/FPS;x,released,age,opening,lshift,rshift,lc,rc=pose(P,xy,reg,aux,jag,rel,t)
        gap=x[sr,0]-x[sl,0]
        areas=signed_xy(x,faces)
        ck(np.isfinite(x).all() and float(areas.min())>1e-10,'midsurface finite/positive projected triangles')
        ck(np.all(gap>=-1e-12) and np.array_equal(x[sr[~released]],x[sl[~released]]),'paired seam graph no penetration')
        ck(np.min(signed_xy(x.astype(np.float32).astype(float),faces))>0,'GLB float32 graph triangles')
        ck(np.all((x[sr,0].astype(np.float32)-x[sl,0].astype(np.float32))>=0),'float32 paired seam gap')
        ck(not releases or np.all(released|~releases[-1]),'no reseal')
        # Only face list required by renderer; actual shell arrays built per GLB later.
        poses.append(x);releases.append(released);ages.append(age)
        rows.append(dict(frame=k,time_s=t,released=int(released.sum()),top_gap_m=float(gap[0]),hem_gap_m=float(gap[-1]),min_projected_twice_area=float(areas.min()),
             left_max_shift=float(lshift.max()),right_max_shift=float(rshift.max()),left_max_fold_compression=float(lc.max()),right_max_fold_compression=float(rc.max()),
             peak_step_m=float(norm(x-poses[-2]).max()) if k else 0.))
    poses=np.asarray(poses);releases=np.asarray(releases);ages=np.asarray(ages)
    ck(len(poses)==FRAMES and not np.any(releases[0]) and releases[-1].all(),'all 144 frames complete tear')
    np.savez(out/'poses.npz',positions=poses,faces=faces,uv=uv,frame_indices=np.arange(FRAMES),seam_left=sl,seam_right=sr,released=releases,row_age=ages,
             boundary=boundary,seam_id=seam_id)
    report={'scope':'authored material-space visual prototype, no natural fracture or measured cloth claim',
      'source_s5d_sha256':S5D_SHA,'source_static_sha256':STATIC_SHA,'poses_sha256':sha(out/'poses.npz'),'vertices':int(poses.shape[1]),'triangles':len(faces),
      'fps':FPS,'frames':FRAMES,'duration_s':FRAMES/FPS,'last_pose_s':(FRAMES-1)/FPS,'world_z_shell_thickness_m':THICKNESS,
      'all_projected_triangles_positive':True,'all_float32_gap_nonnegative':True,'no_reseal':True,'shared_rows_nonpenetration':True,'frames_evidence':rows,
      'max_frame_step_m':max(r['peak_step_m'] for r in rows),'elapsed_s':time.monotonic()-start}
    (out/'poses-evidence.json').write_text(json.dumps(report,indent=2)+'\n')
    print('POSES',str(out/'poses.npz'),report['poses_sha256'],'time',report['elapsed_s'],'max frame step',report['max_frame_step_m'],flush=True)
def export(args):
    from fray import build_fray
    out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    with np.load(args.poses,allow_pickle=False) as e:
        P=e['positions'];F=e['faces'];UV=e['uv'];sl=e['seam_left'];sr=e['seam_right'];w=e['released'];age=e['row_age'];boundary=e['boundary'];seam_id=e['seam_id']
    records=[];topology_cache={}
    for k in range(FRAMES):
        p,f,n,uv,cap=shell(P[k],F,UV,sl,sr,boundary,seam_id,w[k])
        # Closed oriented shell topology only for distinct weld state; all
        # actual frame positions remain verified as positive XY graph.
        key=int(w[k].sum())
        if key not in topology_cache:
            directed=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]));edges=np.sort(directed,axis=1)
            _,ii,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
            wind=np.bincount(ii,weights=np.where(directed[:,0]==edges[:,0],1,-1))
            ck(np.all(counts==2) and np.all(wind==0),'closed outward shell')
            topology_cache[key]=True
        fray=build_fray(P[k,sl],P[k,sr],w[k],k/FPS,row_age=age[k],thickness=THICKNESS)
        meshes=[(p,f,n,uv)]
        if len(fray.faces):
            frayn=normals(fray.positions.astype(float),fray.faces)
            meshes.append((fray.positions,fray.faces,frayn,fray.uv))
        path=out/f'frame_{k:03d}.glb';path.write_bytes(glb_bytes(meshes,k,k/FPS,w[k]))
        records.append(dict(frame=k,time_s=k/FPS,sha256=sha(path),bytes=path.stat().st_size,shell_faces=len(f),fray_faces=len(fray.faces),threads=len(fray.records)))
    ck(len(records)==FRAMES,'all 144 GLB files')
    report=dict(frames=FRAMES,fps=FPS,duration_s=FRAMES/FPS,closed_shell_weld_states=len(topology_cache),all_zero_projected_penetration=True,
                scope='finite world-Z extruded graph shell; authored torn edge yarns',files=records,total_bytes=sum(r['bytes'] for r in records),elapsed_s=time.monotonic()-start)
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print('GLB',report['frames'],report['total_bytes'],'elapsed',report['elapsed_s'],flush=True)
def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('poses');q.add_argument('--s5d',type=Path,required=True);q.add_argument('--static',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q=s.add_parser('export');q.add_argument('--poses',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    a=p.parse_args();produce(a) if a.cmd=='poses' else export(a)
if __name__=='__main__':main()
