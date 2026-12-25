"""Package existing exact V4 authored poses, explicit V16 body/fray meshes, no new simulation."""
from pathlib import Path
import argparse,hashlib,json,struct,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))
from heavy_tear import shell, THICKNESS, normals
from fray_stable import build_fray
START_SHA='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32'
STATIC=('faces','uv','seam_left','seam_right','boundary','seam_id')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def glb_read(path):
    raw=path.read_bytes()
    m,v,total=struct.unpack_from('<4sII',raw,0);assert (m,v,total)==(b'glTF',2,len(raw))
    n,t=struct.unpack_from('<I4s',raw,12);assert t==b'JSON'
    doc=json.loads(raw[20:20+n]);bsize,t=struct.unpack_from('<I4s',raw,20+n);assert t==b'BIN\0'
    data=memoryview(raw)[28+n:28+n+bsize]
    def arr(i):
        a=doc['accessors'][i];bv=doc['bufferViews'][a['bufferView']]
        dt={5126:'<f4',5125:'<u4'}[a['componentType']];dim={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']]
        assert 'byteStride' not in bv
        x=np.frombuffer(data,dtype=dt,count=a['count']*dim,offset=bv.get('byteOffset',0)+a.get('byteOffset',0)).copy()
        return x.reshape(-1,dim)
    meshes=[]
    for p in doc['meshes'][0]['primitives']:
        at=p['attributes'];meshes.append((arr(at['POSITION']),arr(p['indices']).reshape(-1,3),arr(at['NORMAL']),arr(at['TEXCOORD_0'])))
    return doc['extras'],meshes
def frame_from_source(q,k):
    P=q['positions'][k];F=q['faces'];UV=q['uv'];sl=q['seam_left'];sr=q['seam_right'];w=q['released'][k]
    bp,bf,bn,bu,cap=shell(P,F,UV,sl,sr,q['boundary'],q['seam_id'],w)
    body=(bp.astype('<f4'),bf.astype('<u4'),bn.astype('<f4'),bu.astype('<f4'))
    fray=build_fray(P[sl],P[sr],w,k/24,row_age=q['row_age'][k],thickness=THICKNESS)
    if len(fray.faces): fn=normals(fray.positions.astype(float),fray.faces).astype('<f4')
    else: fn=np.empty((0,3),'<f4')
    f=(fray.positions.astype('<f4'),fray.faces.astype('<u4'),fn,fray.uv.astype('<f4'))
    return body,f,cap
def make_pack(q,indices,glb_path,glb_rows,verify_source):
    bp=[];bn=[];bf=[];br=[];bo=[0];fp=[];fn=[];fu=[];ff=[];vo=[0];fo=[0];rows=[];bu0=None
    for k in indices:
        k=int(k);P=q['positions'][k];n=len(q['faces'])
        if glb_path is not None:
            path=glb_path/f'frame_{k:03d}.glb';old=glb_rows[k];assert sha(path)==old['sha256']
            ex,m=glb_read(path);assert ex['frame']==k and ex['fps']==24 and ex['time_s']==k/24 and ex['released_rows']==int(q['released'][k].sum())
            b=m[0];f=m[1] if len(m)>1 else (np.empty((0,3),'<f4'),np.empty((0,3),'<u4'),np.empty((0,3),'<f4'),np.empty((0,2),'<f4'))
            cap=len(b[1])-2*n;assert cap>=0 and old['shell_faces']==len(b[1]) and old['fray_faces']==len(f[1])
            # Verify exact body generator and exact stable fray for every frame.
            if verify_source:
                bb,ffff,cc=frame_from_source(q,k);assert cap==cc
                assert all(a.shape==z.shape and a.dtype==z.dtype and a.tobytes()==z.tobytes() for a,z in zip(b,bb)),('body mismatch',k)
                assert all(a.shape==z.shape and a.dtype==z.dtype and a.tobytes()==z.tobytes() for a,z in zip(f,ffff)),('fray mismatch',k)
            oldsha=old['sha256']
        else:
            b,f,cap=frame_from_source(q,k);oldsha=None
        p,faces,normal,uv=b
        if bu0 is None:bu0=uv
        else:assert np.array_equal(bu0,uv)
        reg=np.r_[np.zeros(n,np.uint8),np.ones(n,np.uint8),np.full(cap,2,np.uint8)];assert len(faces)==len(reg)
        bp.append(p);bn.append(normal);bf.append(faces);br.append(reg);bo.append(bo[-1]+len(faces))
        p,faces,normal,uv=f;fp.append(p);ff.append(faces);fn.append(normal);fu.append(uv);vo.append(vo[-1]+len(p));fo.append(fo[-1]+len(faces))
        rows.append(dict(frame=k,time_s=k/24,pose_sha256=arrsha(P),old_glb_sha256=oldsha,body_vertices=len(b[0]),front_faces=n,back_faces=n,edge_faces=cap,fray_vertices=len(f[0]),fray_faces=len(f[1]),body_positions_sha256=arrsha(b[0]),body_indices_sha256=arrsha(b[1]),body_normals_sha256=arrsha(b[2]),body_uv_sha256=arrsha(b[3]),fray_positions_sha256=arrsha(f[0]),fray_indices_sha256=arrsha(f[1]),fray_normals_sha256=arrsha(f[2]),fray_uv_sha256=arrsha(f[3])))
    cat=np.concatenate
    d=dict(positions=q['positions'][indices],frame_indices=indices,released=q['released'][indices],row_age=q['row_age'][indices],**{x:q[x] for x in STATIC},
        body_positions=np.stack(bp),body_normals=np.stack(bn),body_uv=bu0,body_faces=cat(bf),body_face_region=cat(br),body_face_offsets=np.array(bo,np.int64),
        fray_positions=cat(fp),fray_normals=cat(fn),fray_uv=cat(fu),fray_faces=cat(ff),fray_vertex_offsets=np.array(vo,np.int64),fray_face_offsets=np.array(fo,np.int64))
    return d,rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--poses',type=Path,required=True);p.add_argument('--glb-dir',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--chunk',type=int,default=12);p.add_argument('--verify-source',action='store_true');a=p.parse_args()
    assert sha(a.poses)==START_SHA;assert 1<=a.chunk<=144
    q=np.load(a.poses,allow_pickle=False);assert q['positions'].shape==(144,6202,3) and np.array_equal(q['frame_indices'],np.arange(144))
    old=json.loads((a.glb_dir/'manifest.json').read_text())['files'] if a.glb_dir else None
    a.output.mkdir(parents=True,exist_ok=True);assert not list(a.output.glob('*.npz'))
    files=[];rows=[];t=time.monotonic()
    for st in range(0,144,a.chunk):
        ii=np.arange(st,min(st+a.chunk,144));d,rr=make_pack(q,ii,a.glb_dir,old,a.verify_source)
        f=a.output/f'frames_{ii[0]:03d}_{ii[-1]:03d}.npz';np.savez_compressed(f,**d);assert f.stat().st_size<50_000_000
        files.append(dict(path=f.name,first=int(ii[0]),last=int(ii[-1]),bytes=f.stat().st_size,sha256=sha(f)));rows.extend(rr);print(files[-1],flush=True)
    out=dict(format='loomcloth_delivery_npz_v1',fps=24,frames=144,duration_s=6.,units='metres',coordinates='X right, Y up (top Y=0, hanging down negative), Z depth; Blender mapping (X,-Z,Y)',nominal_projected_width_m=9,nominal_drop_m=18,world_Z_thickness_m=.09,body_regions={'0':'front','1':'back','2':'exposed/outer edge cap'},fray='separate true triangle mesh, frame-local indices',source_pose_archive_sha256=START_SHA,source_verification='original GLB file SHA and exact source generator comparison for every frame' if a.verify_source and a.glb_dir else 'source generator',files=files,records=rows,total_bytes=sum(f['bytes'] for f in files),wall_seconds=time.monotonic()-t)
    (a.output/'manifest.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('PACK',out['total_bytes'],out['wall_seconds'],flush=True)
if __name__=='__main__':main()
