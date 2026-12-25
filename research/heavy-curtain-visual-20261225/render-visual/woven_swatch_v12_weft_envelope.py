"""Original dense weft-dominant surface envelope, one physical-scale appearance coupon.
No copied image, no separated giant tube yarns, no historic-veil reconstruction or simulation.
Later wool analogue, Costantini et al. 2020, Fig.4: https://eprints.gla.ac.uk/218051/7/218051.pdf#page=7 (read 2026-12-25 JST by reference reviewer). Pitch only; all other values ours.
"""
from pathlib import Path
import bpy,math,sys,time,hashlib,json
import numpy as np
from mathutils import Vector
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D));from render_heavy_v7_stable import cloth_material,safe_material
W=.056;H=.059;NX=641;NY=661;WEFT=.000714;WARP=.0025;SEED=20261225;AMP=.000085
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
def surface(X,Y):
 # Narrow, continuous weft ridges whose broad tops and width vary slowly,
 # longitudinal fibre direction X, cross-bundle direction Y. Small coherent
 # wandering avoids identical sinusoidal bars and does not break continuity.
 rng=np.random.default_rng(SEED);phi=rng.uniform(0,2*np.pi,7)
 drift=WEFT*(.065*np.sin(2*np.pi*X/.012 + .9*np.sin(2*np.pi*Y/.016+phi[0])+phi[1])+.025*np.sin(2*np.pi*X/.0067+2*np.pi*Y/.023+phi[2])+.038*np.sin(2*np.pi*Y/.0089+phi[3]))
 q=(Y+drift)/WEFT; row=np.floor(q); frac=q-row
 s=np.sin(np.pi*frac)**2
 width=.115+.025*np.sin(2*np.pi*X/.019+2*np.pi*Y/.0084+phi[4])
 crown=1-np.exp(-s/width)
 unif=.94+.055*np.sin(2*np.pi*Y/.0064+phi[5])+.035*np.sin(2*np.pi*X/.018+2*np.pi*Y/.014+phi[6])
 # Staggered crossings, thin low recessed warp visible only locally. All share
 # one non-self-crossing height surface, not a claim to model hidden yarn volumes.
 xp=(X+.000061*np.sin(2*np.pi*Y/.013+phi[2]))/WARP;k=np.rint(xp); dx=(xp-k)*WARP
 stagger=((row.astype(np.int64)+k.astype(np.int64))%2==0)
 gate=stagger*s*np.exp(-(dx/(.00036+.000035*np.sin(2*np.pi*Y/.011+phi[1])))**2)
 z=AMP*crown*unif*(1-.33*gate)+.000018*gate*np.exp(-(dx/.00017)**2)
 assert np.isfinite(z).all() and z.min()>=0 and z.max()<.00011
 return z

def main():
 out=Path(sys.argv[sys.argv.index('--')+1]);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;assert bpy.app.version==(4,3,2) and not bpy.app.online_access
 sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.render.threads_mode='FIXED';sc.render.threads=3;sc.cycles.samples=20;sc.cycles.use_adaptive_sampling=False;sc.cycles.use_denoising=False;sc.cycles.seed=SEED;sc.cycles.max_bounces=5;sc.cycles.diffuse_bounces=3;sc.cycles.glossy_bounces=2
 sc.render.resolution_x=640;sc.render.resolution_y=640;sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGB';sc.view_settings.view_transform='AgX';sc.view_settings.look='None';sc.view_settings.exposure=0
 x=np.linspace(-W/2,W/2,NX);y=np.linspace(-H/2,H/2,NY);X,Y=np.meshgrid(x,y);Z=surface(X,Y);P=np.stack([X,Y,Z],axis=-1).reshape(-1,3)
 # Actual height-derived broad bundle normals from one closed geometric patch;
 # top quads 87.5/89.4 micrometre native spacing, no exaggerated fibre geometry.
 f=np.arange(NY*NX).reshape(NY,NX);F=np.stack((f[:-1,:-1],f[:-1,1:],f[1:,1:],f[1:,:-1]),axis=-1).reshape(-1,4)
 boundary=np.r_[f[0,:],f[1:,-1],f[-1,-2::-1],f[-2:0:-1,0]];nb=len(boundary);assert len(np.unique(boundary))==nb
 Q=P[boundary].copy();Q[:,2]=-.00072;N=len(P);P=np.vstack([P,Q]);b2=np.roll(boundary,-1);lb=np.arange(N,N+nb);lb2=np.roll(lb,-1);sides=np.stack([boundary,lb,lb2,b2],axis=-1);faces=F.tolist()+sides.tolist()+[lb[::-1].tolist()]
 mat=cloth_material('full');nt=mat.node_tree;nodes=nt.nodes;bs=nodes.get('Principled BSDF');uv=next(n for n in nodes if n.bl_idname=='ShaderNodeUVMap');basevec=next(n for n in nodes if n.bl_idname=='ShaderNodeVectorMath');
 # Actual fine directional height→normal at intrinsic scale only, no visible
 # enlarged noise/coloured holes. Micrometre relief is ours; pitch is analogue.
 stretch=nodes.new('ShaderNodeVectorMath');stretch.operation='MULTIPLY';stretch.inputs[1].default_value=(600.,15000.,1.);nt.links.new(basevec.outputs['Vector'],stretch.inputs[0]);noise=nodes.new('ShaderNodeTexNoise');noise.noise_dimensions='3D';noise.inputs['Scale'].default_value=1.;noise.inputs['Detail'].default_value=1.;noise.inputs['Roughness'].default_value=.5;nt.links.new(stretch.outputs[0],noise.inputs['Vector']);bp=nodes.new('ShaderNodeBump');bp.inputs['Strength'].default_value=.35;bp.inputs['Distance'].default_value=.000012;nt.links.new(noise.outputs['Fac'],bp.inputs['Height']);nt.links.new(bp.outputs['Normal'],bs.inputs['Normal'])
 me=bpy.data.meshes.new('Actual dense low weft envelope');me.from_pydata(P.tolist(),[],faces);me.update();ob=bpy.data.objects.new('Original dense weft material coupon',me);sc.collection.objects.link(ob);me.materials.append(mat)
 # Top smooth, side/bottom geometric faces remain flat; original cloth graph
 # maps these UVs to literal meters. Side normals are not smoothed into top.
 smooth=np.zeros(len(faces),bool);smooth[:len(F)]=True;me.polygons.foreach_set('use_smooth',smooth)
 tex=me.uv_layers.new(name='MaterialUV');loop=np.empty(len(me.loops),np.int32);me.loops.foreach_get('vertex_index',loop);uvxy=np.c_[(P[:,0]+W/2)/9.,(P[:,1]+H/2)/18.];tex.data.foreach_set('uv',np.asarray(uvxy[loop],np.float32).ravel())
 bpy.ops.mesh.primitive_plane_add(size=.4,location=(0,0,-.00102));floor=bpy.context.object;floor.data.materials.append(safe_material('Neutral macro ground',(.045,.040,.035)))
 sc.world=bpy.data.worlds.new('Neutral macro ambient');sc.world.use_nodes=True;bg=sc.world.node_tree.nodes['Background'];bg.inputs['Color'].default_value=(.19,.18,.17,1);bg.inputs['Strength'].default_value=.55
 def area(name,pos,power,size,color):
  d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;d.color=color;o=bpy.data.objects.new(name,d);sc.collection.objects.link(o);o.location=Vector(pos);o.rotation_euler=(-o.location).to_track_quat('-Z','Y').to_euler()
 area('Large warm macro key',(-.10,-.09,.16),.50,.14,(1.,.88,.75));area('Diffuse fill',(.13,.06,.14),.24,.18,(.86,.91,1.));area('Soft rear rim',(.015,.10,.10),.16,.10,(1.,.89,.76))
 cd=bpy.data.cameras.new('Macro camera physically 0.42 m');cd.lens=205.;cd.sensor_width=36.;cd.clip_start=.001;cd.clip_end=5.;cam=bpy.data.objects.new('Camera',cd);sc.collection.objects.link(cam);sc.camera=cam;cam.location=(.13,-.15,.37);cam.rotation_euler=(-cam.location).to_track_quat('-Z','Y').to_euler()
 img=out/'woven-swatch-actual.png';sc.render.filepath=str(img);bpy.ops.render.render(write_still=True)
 evidence=dict(status='One original continuous closed surface-envelope appearance coupon; not actual hidden yarn volumes or historical textile',reference=dict(url='https://eprints.gla.ac.uk/218051/7/218051.pdf#page=7',read='2026-12-25 JST',scope='later wool analogue Fig4 visually referenced by reference reviewer; pitch only, no image or pattern copied'),author_parameters=dict(width_m=W,height_m=H,source_weft_pitch_m=WEFT,source_warp_pitch_m=WARP,own_height_peak_nominal_m=AMP,actual_height_min_max_m=[float(Z.min()),float(Z.max())],own_micro_bump_distance_m=.000012,own_micro_direction_m=[1/600.,1/15000.],closed_back_z_m=-.00072,seed=SEED),actual_mesh=dict(vertices=len(P),faces=len(faces),top_grid=[NX,NY],top_dx_dy_m=[W/(NX-1),H/(NY-1)],scope='positive closed thickness, top piecewise-linear surface-envelope; no yarn crossing/penetration model'),shader='existing V4 material graph + micro directional height-to-normal only, no baked light',camera_distance_m=float(cam.location.length),lens_mm=cd.lens,width=640,height=640,renderer='Blender Cycles CPU3 20spp offline',wall_s=time.monotonic()-start,image_sha=sha(img),source_sha=sha(Path(__file__)),v4_base_shader_source_sha=sha(D/'render_heavy_v7_stable.py'))
 (out/'evidence.json').write_text(json.dumps(evidence,indent=2,allow_nan=False));print('RESULT',json.dumps(evidence),flush=True)
if __name__=='__main__':main()
