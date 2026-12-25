"""Offline actual stored frame opening and V16 exact procedural material/stage rendering."""
from pathlib import Path
import sys, argparse, json, hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'source'/'render-visual'))
import delivery
import render_heavy_v16_undyed as v16
import numpy as np,bpy
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(Path(v16.__file__))=='d78cd35fa4b34963e2d979205ef170bbcc072d023ebe8fcdc1d33a95fede7dee'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--frame',type=int,default=72);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--blend',type=Path);ap.add_argument('--width',type=int,default=320);ap.add_argument('--height',type=int,default=360);ap.add_argument('--samples',type=int,default=6);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--denoise',action='store_true')
    a=ap.parse_args(sys.argv[sys.argv.index('--')+1:]);assert bpy.app.version==(4,3,2) and not bpy.app.online_access and not a.out.exists()
    f=delivery.load_frame(a.frame);m=delivery.manifest();r=m['records'][a.frame]
    sc,cam=v16.scene_settings(a)
    cloth=v16.cloth_material('full');cap=v16.safe_material('Cut face same undyed yarn interior',(.31,.295,.26));fray=v16.safe_material('Short exposed undyed fibres',(.40,.38,.34))
    # Load the actual explicit mesh arrays, not a simulated or authored replacement.
    ncap=int(np.count_nonzero(f['body_face_region']==2));obj=v16.mesh(f['body_positions'],f['body_faces'],f['body_uv'],cloth,f['body_normals'],ncap,cap)
    # Attribute preserves face classification while leaving both faces' original
    # colour/shader and edge cap exactly as V16.
    attr=obj.data.attributes.new('loomcloth_region','INT','FACE');attr.data.foreach_set('value',f['body_face_region'].astype(np.int32))
    yarn=None
    if len(f['fray_faces']):yarn=v16.mesh(f['fray_positions'],f['fray_faces'],f['fray_uv'],fray,name='Actual local exposed cut fibres')
    sup=v16.support_setup(f['positions'],f['uv']);v16.support_update(sup,f['positions'])
    sc.frame_set(a.frame+1);bpy.context.view_layer.update()
    def check_mesh(o,P,F,UV):
        vv=np.empty(P.size,np.float32);o.data.vertices.foreach_get('co',vv)
        assert vv.tobytes()==np.asarray(v16.ROT(P),np.float32).ravel().tobytes()
        ii=np.empty(F.size,np.int32);o.data.loops.foreach_get('vertex_index',ii);assert np.array_equal(ii,F.ravel())
        uu=np.empty(2*F.size,np.float32);o.data.uv_layers['MaterialUV'].data.foreach_get('uv',uu);assert uu.tobytes()==np.asarray(UV[F.ravel()],np.float32).ravel().tobytes()
    check_mesh(obj,f['body_positions'],f['body_faces'],f['body_uv'])
    if yarn is not None:check_mesh(yarn,f['fray_positions'],f['fray_faces'],f['fray_uv'])
    assert delivery.arrsha(f['positions'])==r['pose_sha256'];assert delivery.arrsha(f['body_positions'])==r['body_positions_sha256'];assert delivery.arrsha(f['fray_positions'])==r['fray_positions_sha256']
    if a.blend:
        assert not a.blend.exists();bpy.ops.wm.save_as_mainfile(filepath=str(a.blend.resolve()))
    sc.render.filepath=str(a.out.resolve());bpy.ops.render.render(write_still=True)
    result=dict(frame=a.frame,source_pose_sha256=r['pose_sha256'],actual_mesh_arrays_exact=True,body_vertices=len(obj.data.vertices),front_faces=r['front_faces'],back_faces=r['back_faces'],edge_faces=ncap,fray_vertices=0 if yarn is None else len(yarn.data.vertices),fray_faces=0 if yarn is None else len(yarn.data.polygons),UV_exact=True,renderer_sha256=sha(Path(v16.__file__)),render_sha256=sha(a.out),resolution=[a.width,a.height],samples=a.samples)
    a.out.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
