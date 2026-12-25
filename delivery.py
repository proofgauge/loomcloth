"""Open, verify, extract, or join the exact offline Loomcloth NPZ delivery."""
from pathlib import Path
import argparse,hashlib,json,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'
STATIC=('faces','uv','seam_left','seam_right','boundary','seam_id','body_uv')
FRAME=('positions','frame_indices','released','row_age','body_positions','body_normals')
RAGGED=('body_faces','body_face_region','fray_positions','fray_normals','fray_uv','fray_faces')
OFFSET=('body_face_offsets','fray_vertex_offsets','fray_face_offsets')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrsha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def manifest(path=D):
    m=json.loads((path/'manifest.json').read_text())
    assert m['format']=='loomcloth_delivery_npz_v1' and m['frames']==144 and m['fps']==24
    return m
def parts(path=D):
    m=manifest(path);next_frame=0
    for row in m['files']:
        f=path/row['path'];assert f.is_file() and f.stat().st_size==row['bytes']<50_000_000 and sha(f)==row['sha256'],f.name
        assert row['first']==next_frame and row['last']>=row['first'];next_frame=row['last']+1
        with np.load(f,allow_pickle=False) as z:
            assert set(z.files)==set(STATIC+FRAME+RAGGED+OFFSET),f.name
            a={k:z[k] for k in z.files}
            assert np.array_equal(a['frame_indices'],np.arange(row['first'],row['last']+1))
        yield a
    assert next_frame==144
def frame(a,i):
    b0,b1=a['body_face_offsets'][i:i+2];v0,v1=a['fray_vertex_offsets'][i:i+2];f0,f1=a['fray_face_offsets'][i:i+2]
    return dict(index=int(a['frame_indices'][i]),positions=a['positions'][i],uv=a['uv'],faces=a['faces'],released=a['released'][i],row_age=a['row_age'][i],seam_left=a['seam_left'],seam_right=a['seam_right'],body_positions=a['body_positions'][i],body_normals=a['body_normals'][i],body_uv=a['body_uv'],body_faces=a['body_faces'][b0:b1],body_face_region=a['body_face_region'][b0:b1],fray_positions=a['fray_positions'][v0:v1],fray_normals=a['fray_normals'][v0:v1],fray_uv=a['fray_uv'][v0:v1],fray_faces=a['fray_faces'][f0:f1])
def load_frame(k,path=D):
    assert type(k) is int and 0<=k<144
    for a in parts(path):
        ii=np.flatnonzero(a['frame_indices']==k)
        if len(ii):return frame(a,int(ii[0]))
    raise ValueError('missing frame')
def verify(path=D):
    m=manifest(path);count=0;static=None;region_counts=np.zeros(3,np.int64);fray_n=0;maxf=0
    expected=m['records'];assert len(expected)==144
    for a in parts(path):
        if static is None:static={k:a[k] for k in STATIC}
        else:assert all(np.array_equal(static[k],a[k]) for k in STATIC)
        for o,other in zip(OFFSET,('body_faces','fray_positions','fray_faces')):
            v=a[o];assert v.shape==(len(a['frame_indices'])+1,) and v[0]==0 and v[-1]==len(a[other]) and np.all(np.diff(v)>=0)
        assert len(a['body_face_region'])==len(a['body_faces']) and len(a['fray_positions'])==len(a['fray_normals'])==len(a['fray_uv'])
        for i in range(len(a['frame_indices'])):
            f=frame(a,i);k=f['index'];r=expected[k];assert k==count==r['frame'] and r['time_s']==k/24
            assert f['positions'].shape==(6202,3) and f['positions'].dtype==np.float64
            assert f['body_positions'].shape==f['body_normals'].shape==(12404,3) and f['body_uv'].shape==(12404,2)
            assert f['fray_positions'].shape==f['fray_normals'].shape==(r['fray_vertices'],3) and f['fray_uv'].shape==(r['fray_vertices'],2)
            assert f['body_faces'].shape==(r['front_faces']+r['back_faces']+r['edge_faces'],3) and f['fray_faces'].shape==(r['fray_faces'],3)
            assert f['body_faces'].dtype==f['fray_faces'].dtype==np.dtype('<u4') and f['body_faces'].max()<len(f['body_positions'])
            assert not len(f['fray_faces']) or f['fray_faces'].max()<len(f['fray_positions'])
            for name in ('positions','body_positions','body_normals','body_uv','fray_positions','fray_normals','fray_uv'):
                assert np.isfinite(f[name]).all()
            for name,field in [('positions','pose_sha256'),('body_positions','body_positions_sha256'),('body_faces','body_indices_sha256'),('body_normals','body_normals_sha256'),('body_uv','body_uv_sha256'),('fray_positions','fray_positions_sha256'),('fray_faces','fray_indices_sha256'),('fray_normals','fray_normals_sha256'),('fray_uv','fray_uv_sha256')]:
                assert arrsha(f[name])==r[field],(k,name)
            rc=np.bincount(f['body_face_region'],minlength=3);assert rc.shape==(3,) and np.array_equal(rc,[r['front_faces'],r['back_faces'],r['edge_faces']])
            region_counts+=rc;fray_n+=len(f['fray_faces']);maxf=max(maxf,len(f['fray_faces']));count+=1
    assert count==144
    return dict(frames=count,fps=24,duration_s=6.,ordered_all=True,all_mesh_hashes=True,all_indices_UV_finite=True,front_back_edge_face_totals=region_counts.tolist(),fray_faces_total=fray_n,max_fray_faces=maxf,source_pose_archive_sha256=m['source_pose_archive_sha256'],npz_bytes=m['total_bytes'],chunks=len(m['files']))
def combine(path=D):
    aa=list(parts(path));first=aa[0]
    for a in aa[1:]:assert all(np.array_equal(first[k],a[k]) for k in STATIC)
    out={k:first[k] for k in STATIC}
    for k in FRAME+RAGGED:out[k]=np.concatenate([a[k] for a in aa],axis=0)
    for k in OFFSET:
        s=0;z=[0]
        for a in aa:
            z.extend((a[k][1:]+s).tolist());s=z[-1]
        out[k]=np.array(z,np.int64)
    assert np.array_equal(out['frame_indices'],np.arange(144))
    return out
def restore_raw(output,path=D):
    aa=list(parts(path));first=aa[0]
    # Exactly original V4 np.savez member order.
    raw={k:np.concatenate([a[k] for a in aa],axis=0) for k in ('positions','frame_indices','released','row_age')}
    raw.update({k:first[k] for k in STATIC if k!='body_uv'})
    np.savez(output,**raw)
    got=sha(output);assert got==manifest(path)['source_pose_archive_sha256'],('raw archive bytes mismatch',got)
    return got
def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);q=s.add_parser('verify');q.add_argument('--receipt',type=Path)
    q=s.add_parser('join');q.add_argument('output',type=Path);q=s.add_parser('raw');q.add_argument('output',type=Path)
    q=s.add_parser('frame');q.add_argument('index',type=int);q.add_argument('output',type=Path);a=p.parse_args()
    if a.cmd=='verify':
        m=verify()
        with tempfile.TemporaryDirectory() as t:m['restored_exact_original_npz_sha256']=restore_raw(Path(t)/'poses.npz')
        print(json.dumps(m,indent=2))
        if a.receipt:a.receipt.write_text(json.dumps(m,indent=2)+'\n')
    else:
        assert a.output.suffix=='.npz' and not a.output.exists()
        if a.cmd=='raw':print(restore_raw(a.output))
        elif a.cmd=='join':np.savez_compressed(a.output,**combine());print(sha(a.output))
        else:np.savez_compressed(a.output,**load_frame(a.index));print(sha(a.output))
if __name__=='__main__':main()
