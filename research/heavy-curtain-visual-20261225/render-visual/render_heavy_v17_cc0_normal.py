"""Actual CPU curtain preview and final frames; no simulation, no synthesized/interpolated frames."""
from pathlib import Path
import sys,math,json,time,hashlib,argparse
import numpy as np,bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from heavy_tear import shell,THICKNESS
from fray_stable import build_fray
# V17 separate optional CC0 normal-only look. No changes to mesh, colour, roughness, light or motion.
USE_CC0='--cc0-normal' in sys.argv
ASSET=Path(__file__).resolve().parent/'v17-cc0-source'/'rough_linen_nor_gl_2k.exr'
ASSET_SHA='4a36d6b210303db67c175f65110290f6e477b8dc38e2fe3e9773294889bb4313'
TILE_X=.2707081392676629; TILE_Y=.27129998803138733
MAP_CYCLES=(10.8/TILE_X,18./TILE_Y,1.)
MAP_META={}
ROT=lambda p: np.asarray(p)[..., [0,2,1]]*np.array([1.,-1.,1.])
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def target():
 return (0.,-9.,0.)
def safe_material(name,color):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=.94;b.inputs['Specular IOR Level'].default_value=.18
 return m
def cloth_material(view):
 m=bpy.data.materials.new('Natural undyed oat-gray heavy wool visual analog - ours');m.use_nodes=True;nt=m.node_tree;nd=nt.nodes;bs=nd.get('Principled BSDF')
 bs.inputs['Roughness'].default_value=.91;bs.inputs['Metallic'].default_value=0.;bs.inputs['Specular IOR Level'].default_value=.20;bs.inputs['IOR'].default_value=1.46;bs.inputs['Coat Weight'].default_value=0.;bs.inputs['Sheen Weight'].default_value=.20;bs.inputs['Sheen Roughness'].default_value=.82;bs.inputs['Sheen Tint'].default_value=(.74,.72,.66,1.)
 # Metrically mapped material UV, no baked lighting. Coarse dye heterogeneity restrained.
 uv=nd.new('ShaderNodeUVMap');uv.uv_map='MaterialUV';mul=nd.new('ShaderNodeVectorMath');mul.operation='MULTIPLY';mul.inputs[1].default_value=(9.,18.,1.);nt.links.new(uv.outputs['UV'],mul.inputs[0])
 noise=nd.new('ShaderNodeTexNoise');noise.noise_dimensions='3D';noise.inputs['Scale'].default_value=2.7;noise.inputs['Detail'].default_value=2.;noise.inputs['Roughness'].default_value=.62;nt.links.new(mul.outputs['Vector'],noise.inputs['Vector'])
 col=nd.new('ShaderNodeMixRGB');col.blend_type='MIX';col.inputs['Color1'].default_value=(.32,.307,.272,1.);col.inputs['Color2'].default_value=(.39,.375,.338,1.);nt.links.new(noise.outputs['Fac'],col.inputs[0]);nt.links.new(col.outputs[0],bs.inputs['Base Color'])
 # Whole 18m view: individual 1–3mm threads below a pixel; roughness/she​en instead of aliased weave bumps.
 grain=nd.new('ShaderNodeTexNoise');grain.noise_dimensions='3D';grain.inputs['Scale'].default_value=18.;grain.inputs['Detail'].default_value=1.;nt.links.new(mul.outputs['Vector'],grain.inputs['Vector'])
 rm=nd.new('ShaderNodeMapRange');rm.inputs['From Min'].default_value=0.;rm.inputs['From Max'].default_value=1.;rm.inputs['To Min'].default_value=.88;rm.inputs['To Max'].default_value=.94;nt.links.new(grain.outputs['Fac'],rm.inputs['Value']);nt.links.new(rm.outputs['Result'],bs.inputs['Roughness'])
 if view=='detail' and not USE_CC0:
  # Actual later wool fragment analogue pitch (2.5mm warp/.714mm weft).
  # Relief 0.12mm ours; only native macro view resolves yarn; full view uses roughness/she​en.
  sep=nd.new('ShaderNodeSeparateXYZ');nt.links.new(mul.outputs['Vector'],sep.inputs[0])
  def wave(axis,pitch):
   a=nd.new('ShaderNodeMath');a.operation='MULTIPLY';a.inputs[1].default_value=2*math.pi/pitch;nt.links.new(sep.outputs[axis],a.inputs[0]);b=nd.new('ShaderNodeMath');b.operation='SINE';nt.links.new(a.outputs[0],b.inputs[0]);return b.outputs[0]
  a=wave('X',.0025);b=wave('Y',.000714);z=nd.new('ShaderNodeMath');z.operation='MULTIPLY';nt.links.new(a,z.inputs[0]);nt.links.new(b,z.inputs[1]);bp=nd.new('ShaderNodeBump');bp.inputs['Strength'].default_value=.43;bp.inputs['Distance'].default_value=.00018;nt.links.new(z.outputs[0],bp.inputs['Height']);nt.links.new(bp.outputs['Normal'],bs.inputs['Normal'])
 if USE_CC0:
  assert sha(ASSET)==ASSET_SHA,'pinned CC0 normal only'
  im=bpy.data.images.load(str(ASSET),check_existing=False);im.colorspace_settings.name='Non-Color';assert im.colorspace_settings.name=='Non-Color'
  size=tuple(im.size);assert all(2000<=x<=2096 for x in size),'2K expected'
  scale=nd.new('ShaderNodeVectorMath');scale.operation='MULTIPLY';scale.inputs[1].default_value=MAP_CYCLES;nt.links.new(uv.outputs['UV'],scale.inputs[0]);tex=nd.new('ShaderNodeTexImage');tex.image=im;tex.interpolation='Linear';tex.extension='REPEAT';tex.projection='FLAT';nt.links.new(scale.outputs['Vector'],tex.inputs['Vector'])
  nm=nd.new('ShaderNodeNormalMap');nm.space='TANGENT';nm.uv_map='MaterialUV';nm.inputs['Strength'].default_value=1.;nt.links.new(tex.outputs['Color'],nm.inputs['Color']);nt.links.new(nm.outputs['Normal'],bs.inputs['Normal'])
  MAP_META.update(source_sha=ASSET_SHA,image_dimensions=list(size),normal_GL=True,non_color=True,tangent_uv='MaterialUV',strength=1.,rest_scale_m=[10.8,18.],tile_m=[TILE_X,TILE_Y],repeat_cycles=list(MAP_CYCLES),actual_displacement=False)
 return m
def cyclorama(sc):
 x=45.;r=5.;z0=-18.65;points=[(-55.,z0),(1.6,z0)]+[(1.6+r*math.sin(math.pi*k/32),z0+r*(1-math.cos(math.pi*k/32))) for k in range(1,17)]+[(1.6+r,25.)]
 V=[(s,y,z) for y,z in points for s in (-x,x)];F=[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(points)-1)]
 m=bpy.data.meshes.new('Neutral seamless stage');m.from_pydata(V,[],F);m.update();o=bpy.data.objects.new('Neutral seamless stage',m);sc.collection.objects.link(o);m.polygons.foreach_set('use_smooth',np.ones(len(F),bool));m.materials.append(safe_material('Muted neutral gray brown stage',(.135,.128,.119)))
 return o
def scene_settings(args):
 bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=args.samples;sc.cycles.use_adaptive_sampling=False;sc.cycles.use_denoising=args.denoise;sc.cycles.seed=20261225;sc.cycles.use_animated_seed=False;sc.cycles.max_bounces=5;sc.cycles.diffuse_bounces=3;sc.cycles.glossy_bounces=2;sc.render.threads_mode='FIXED';sc.render.threads=args.threads;sc.render.use_persistent_data=True
 sc.render.resolution_x=args.width;sc.render.resolution_y=args.height;sc.render.resolution_percentage=100;sc.render.film_transparent=True;sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGB';sc.render.image_settings.color_depth='8';sc.render.dither_intensity=0.;sc.view_settings.view_transform='AgX';sc.view_settings.look='None';sc.view_settings.exposure=0.;sc.view_settings.gamma=1.
 sc.world=bpy.data.worlds.new('Muted neutral interior');sc.world.use_nodes=True;bg=sc.world.node_tree.nodes['Background'];bg.inputs['Color'].default_value=(.115,.105,.095,1.);bg.inputs['Strength'].default_value=.60
 # Large dark floor; no painted light, no architectural props or historic reconstruction claims.
 # Renderer actual floor shadow catcher on neutral studio background. No painted shadow/texture.
 bpy.ops.mesh.primitive_plane_add(size=80.,location=(0,0,-18.65));floor=bpy.context.object;floor.name='Actual floor shadow catcher';floor.data.materials.append(safe_material('Neutral matte floor',(.135,.128,.119)));floor.is_shadow_catcher=True
 sc.use_nodes=True;nt=sc.node_tree;nt.nodes.clear();rl=nt.nodes.new('CompositorNodeRLayers');over=nt.nodes.new('CompositorNodeAlphaOver');over.inputs[0].default_value=1.;over.inputs[1].default_value=(.16,.145,.13,1.);nt.links.new(rl.outputs['Image'],over.inputs[2]);comp=nt.nodes.new('CompositorNodeComposite');nt.links.new(over.outputs['Image'],comp.inputs['Image'])
 # Key at oblique side; broad sources shape actual geometry. Light positions in original coordinates.
 def sun(name,d,energy,color,ang):
  l=bpy.data.lights.new(name,'SUN');l.energy=energy;l.color=color;l.angle=math.radians(ang);o=bpy.data.objects.new(name,l);sc.collection.objects.link(o);o.rotation_euler=(-Vector(ROT(d))).to_track_quat('-Z','Y').to_euler()
 sun('Warm side key',(-.62,.53,.60),1.65,(1.,.88,.77),28.)
 sun('Soft neutral fill',(.53,.20,.83),1.10,(.87,.91,1.),32.)
 sun('Rear soft rim',(.38,.36,-.83),.30,(1.,.85,.70),25.)
 camd=bpy.data.cameras.new('Fixed curtain view');camd.sensor_fit='VERTICAL';camd.lens=camd.sensor_height/(2*math.tan(math.radians(42.)/2));camd.clip_start=.05;camd.clip_end=140.
 cam=bpy.data.objects.new('Fixed curtain view',camd);sc.collection.objects.link(cam);sc.camera=cam;cam.location=Vector(ROT((4.8,-8.3,29.0)));cam.rotation_euler=(Vector(ROT(target()))-cam.location).to_track_quat('-Z','Y').to_euler()
 sc.render.fps=24;sc.render.fps_base=1.
 return sc,cam
def mesh(P,F,UV,material,normals=None,cap=0,cap_mat=None,name='Curtain'):
 m=bpy.data.meshes.new('Actual material mesh');m.from_pydata(ROT(P).tolist(),[],F.tolist());m.update()
 o=bpy.data.objects.new(name,m);bpy.context.scene.collection.objects.link(o);m.polygons.foreach_set('use_smooth',np.ones(len(F),bool))
 uv=m.uv_layers.new(name='MaterialUV');uv.data.foreach_set('uv',np.asarray(UV[F.ravel()],np.float32).ravel());m.materials.append(material)
 if normals is not None:m.normals_split_custom_set_from_vertices(ROT(normals).tolist())
 if cap:
  m.materials.append(cap_mat);ids=np.zeros(len(F),np.int32);ids[-cap:]=1;m.polygons.foreach_set('material_index',ids)
 m.update()
 return o
def support_setup(P,UV):
 # Preview-only neutral support. Dynamic strap endpoints follow actual top UV material IDs.
 # Not part of cloth geometry export or physical simulations.
 top=np.flatnonzero(np.isclose(UV[:,1],0.,atol=1e-8));u=np.linspace(.04,.96,12)
 top=np.array([top[np.argmin(abs(UV[top,0]-x))] for x in u],np.int32);assert len(np.unique(top))==12
 bar=safe_material('Neutral rail preview',(.14,.12,.10));rope=safe_material('Dark plain woven support straps',(.09,.06,.035))
 bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=.085,depth=13.6,location=(0,0,.34),rotation=(0,math.pi/2,0));rail=bpy.context.object;rail.name='Preview-only plain top rail';rail.data.materials.append(bar)
 rods=[]
 for j in top:
  bpy.ops.mesh.primitive_cylinder_add(vertices=8,radius=.034,depth=1.,location=(0,0,0));o=bpy.context.object;o.name='Preview-only support strap';o.data.materials.append(rope);rods.append(o)
 return rail,rods,top
def support_update(s,P):
 rail,rods,top=s
 for o,j in zip(rods,top):
  a=Vector(ROT(P[j]));b=Vector((float(a.x),0.,.34));d=b-a;o.location=(a+b)*.5;o.rotation_euler=d.to_track_quat('Z','Y').to_euler();o.scale.z=max(d.length,.001)
def clear_object(o):
 if o is not None:
  data=o.data;bpy.data.objects.remove(o,do_unlink=True)
  if data.users==0:bpy.data.meshes.remove(data)

def read_data(args):
 data=np.load(args.input,allow_pickle=False);P=np.asarray(data['positions']);F=np.asarray(data['faces']);UV=np.asarray(data['uv'])
 assert P.ndim==3 and P.shape[1:]==(len(UV),3) and F.ndim==2 and F.shape[1]==3 and np.isfinite(P).all() and np.isfinite(UV).all()
 ii=np.asarray(data['frame_indices']) if 'frame_indices' in data.files else np.asarray(data['source_display_indices'])
 assert len(ii)==len(P)
 return P,F,UV,ii
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--rail',action='store_true');ap.add_argument('--shell',action='store_true');ap.add_argument('--view',choices=['full','close','detail','tear_close'],default='full');ap.add_argument('--mode',choices=['still','stills','all'],default='still');ap.add_argument('--indices',default='0');ap.add_argument('--width',type=int,default=320);ap.add_argument('--height',type=int,default=360);ap.add_argument('--samples',type=int,default=8);ap.add_argument('--threads',type=int,default=2);ap.add_argument('--denoise',action='store_true');ap.add_argument('--cc0-normal',action='store_true');args=ap.parse_args(sys.argv[sys.argv.index('--')+1:]);assert bpy.app.version==(4,3,2) and not bpy.app.online_access
 st=time.monotonic();args.output.mkdir(parents=True,exist_ok=False);P,F,UV,ii=read_data(args)
 select=range(len(P)) if args.mode=='all' else [int(n) for n in args.indices.split(',')];select=list(select);assert all(0<=i<len(P) for i in select)
 sc,cam=scene_settings(args);material=cloth_material(args.view);capmat=safe_material('Cut face same undyed yarn interior',(.31,.295,.26));fraymat=safe_material('Short exposed undyed fibres',(.40,.38,.34));rows=[];obj=None;frayobj=None
 raw=np.load(args.input,allow_pickle=False)
 sup=support_setup(P[select[0]],UV) if args.rail else None
 if args.shell:
  assert all(k in raw.files for k in ('seam_left','seam_right','released','row_age','boundary','seam_id'))

 if args.view in ('close','detail','tear_close'):
  if args.view=='close':
   t=(-3.1,-15.3,0.);e=(t[0]+1.65,t[1]+.2,t[2]+5.1)
  elif args.view=='tear_close':
   k=select[0];ids=np.flatnonzero(raw['released'][k]);assert len(ids)>6;j=int(ids[-1])-5
   t=tuple((P[k,raw['seam_left'][j]]+P[k,raw['seam_right'][j]])*.5);e=(t[0]+1.2,t[1]+.12,t[2]+4.8)
  else:
   # Pick an actual material point, not a fabricated patch/crop.
   v=int(np.argmin(np.linalg.norm(UV-np.array([.24,.76]),axis=1)));t=tuple(P[select[0],v]+np.array([0.,0.,THICKNESS/2 if args.shell else 0.]));e=(t[0]+.04,t[1]+.015,t[2]+.20)
  cam.location=Vector(ROT(e));cam.rotation_euler=(Vector(ROT(t))-cam.location).to_track_quat('-Z','Y').to_euler()

 for i in select:
  t=time.monotonic();clear_object(obj);clear_object(frayobj);frayobj=None
  if args.shell:
   pp,ff,nn,uu,caps=shell(P[i],F,UV,raw['seam_left'],raw['seam_right'],raw['boundary'],raw['seam_id'],raw['released'][i])
   fy=build_fray(P[i,raw['seam_left']],P[i,raw['seam_right']],raw['released'][i],int(ii[i])/24,row_age=raw['row_age'][i],thickness=THICKNESS)
   if len(fy.faces):frayobj=mesh(fy.positions,fy.faces,fy.uv,fraymat,name='Actual local exposed cut fibres')
  else:pp,ff,nn,uu,caps=P[i],F,None,UV,0
  obj=mesh(pp,ff,uu,material,nn,caps,capmat)
  if sup is not None:support_update(sup,P[i])
  sc.frame_set(int(ii[i])+1);bpy.context.view_layer.update()
  co=np.asarray(ROT(pp),np.float32).ravel();rarr=np.empty(len(co),np.float32);obj.data.vertices.foreach_get('co',rarr);assert rarr.tobytes()==co.tobytes()
  path=args.output/f'frame_{int(ii[i]):03d}.png';sc.render.filepath=str(path);bpy.ops.render.render(write_still=True)
  rows.append(dict(index=int(ii[i]),source_pose=arrsha(P[i]),cloth_vertices=len(pp),cloth_faces=len(ff),exposed_fibre_faces=0 if frayobj is None else len(frayobj.data.polygons),file=path.name,sha256=sha(path),seconds=time.monotonic()-t));print('FRAME',rows[-1],flush=True)
  (args.output/'progress.json').write_text(json.dumps(dict(rows=rows),indent=2))
 result=dict(input=str(args.input),input_sha=sha(args.input),source_sha=sha(Path(__file__)),frames=rows,resolution=[args.width,args.height],samples=args.samples,cpu_threads=args.threads,denoise=args.denoise,wall_seconds=time.monotonic()-st,material='authored natural undyed oat-gray heavy wool analog; not historical photometry; actual same 0.09m world-Z shell + stable fray' if args.shell else 'authored matte wool visual analog; input midsurface only',preview_support=args.rail,camera='42deg vertical FOV fixed view '+args.view+'; neutral background compositor and actual shadow-catcher floor, no historic architecture',scope='actual provided positions only; no physics claim, no new geometry motion')
 result['cc0_normal_mode']=bool(USE_CC0);result['normal_map']=dict(MAP_META);result['camera_world_original']=list(ROT(cam.location));result['camera_rotation']=list(cam.rotation_euler);result['view_detail_target_uv']=[.24,.76] if args.view=='detail' else None;result['detail_view_field_m']=2*math.sqrt(.04**2+.015**2+.2**2)*math.tan(math.radians(21.)) if args.view=='detail' else None;result['scope']='V17 optional renderer-only CC0 normal-map comparison. V16 colours, roughness, geometry and lighting preserved; no historical material/mechanics claim.';
 (args.output/'evidence.json').write_text(json.dumps(result,indent=2,allow_nan=False));print('DONE',result['wall_seconds'],flush=True)
if __name__=='__main__': main()
