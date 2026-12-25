"""Original small geometric coarse-yarn swatch; art diagnostic, not a historical textile model."""
from pathlib import Path
import sys,math,time,json,hashlib
import numpy as np,bpy
from mathutils import Vector
SEED=20261225;RNG=np.random.default_rng(SEED)
NX=45;NY=47;DX=.00125;DY=.00125
# Coarse yarn bundle pitch/radii/relief are authored, no historical physical calibration.
HEIGHT=.00042
COLORS=[(.082,.019,.012),(.10,.026,.016),(.128,.033,.021),(.143,.041,.025),(.11,.028,.019)]
def mat(name,c,rough=.87,sheen=.28):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=0.;b.inputs['IOR'].default_value=1.46;b.inputs['Specular IOR Level'].default_value=.18;b.inputs['Sheen Weight'].default_value=sheen;b.inputs['Sheen Roughness'].default_value=.76;b.inputs['Sheen Tint'].default_value=(.66,.43,.31,1)
 return m
def smooth(s):return s*s*(3.-2.*s)
def yarn(axis,idx,xx,yy):
 # Finer 2-over/2-under weave with each yarn formed by TWO continuous helical plies.
 if axis==0:
  ts=yy;fixed=xx[idx];zbase=np.where((idx+np.arange(NY))%4<2,HEIGHT,-HEIGHT);step=DY
 else:
  ts=xx;fixed=yy[idx];zbase=-np.where((np.arange(NX)+idx)%4<2,HEIGHT,-HEIGHT);step=DX
 knots=np.r_[ts[0]-step*.42,ts,ts[-1]+step*.42];z=np.r_[zbase[0],zbase,zbase[-1]];u=[];h=[]
 for i in range(len(knots)-1):
  a=np.linspace(0,1,6,endpoint=False);u.extend(knots[i]+a*(knots[i+1]-knots[i]));h.extend(z[i]+smooth(a)*(z[i+1]-z[i]))
 u.append(knots[-1]);h.append(z[-1]);u=np.array(u);h=np.array(h)
 center=np.c_[np.full(len(u),fixed),u,h] if axis==0 else np.c_[u,np.full(len(u),fixed),h]
 tangent=np.gradient(center,axis=0);tangent/=np.linalg.norm(tangent,axis=1,keepdims=True);lat=np.tile([1.,0.,0.] if axis==0 else [0.,1.,0.],(len(u),1));up=np.cross(tangent,lat);up[up[:,2]<0]*=-1;up/=np.linalg.norm(up,axis=1,keepdims=True)
 distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(center,axis=0),axis=1))]
 ang=np.linspace(0,2*np.pi,8,endpoint=False);phase=RNG.uniform(0,2*np.pi);pitch=.0036
 # Two separate plies, narrow actual gap/contact; authored 0.62mm overall radius.
 ovs=[];ofs=[];strands=[];offset=0
 for ply in range(2):
  a=phase+2*np.pi*distance/pitch+ply*np.pi
  c=center+lat*(.00031*np.cos(a))[:,None]+up*(.00020*np.sin(a))[:,None]
  # Fine natural bundle irregularity, respecting coarse yarn envelope.
  bw=.000285*(1+.035*np.sin(2*np.pi*distance/.0019+phase+ply));bh=.000185*(1+.035*np.sin(2*np.pi*distance/.0023+phase))
  rings=c[:,None,:]+lat[:,None,:]*(bw[:,None,None]*np.cos(ang)[None,:,None])+up[:,None,:]*(bh[:,None,None]*np.sin(ang)[None,:,None])
  v=np.vstack((rings.reshape(-1,3),c[0],c[-1]));f=[];n=len(u);s=len(ang)
  for i in range(n-1):
   for j in range(s):
    a0=i*s+j;b=i*s+(j+1)%s;c0=(i+1)*s+j;d=(i+1)*s+(j+1)%s;f.extend([(a0,c0,b),(b,c0,d)] if axis==0 else [(a0,b,c0),(b,d,c0)])
  for j in range(s):
   a0=j;b=(j+1)%s;aa=(n-1)*s+j;bb=(n-1)*s+(j+1)%s
   f.extend([(n*s,b,a0),(n*s+1,aa,bb)] if axis==1 else [(n*s,a0,b),(n*s+1,bb,aa)])
  # Exposed rounded plies: short, irregular fibres rooted on actual outer ring vertices.
  candidates=np.flatnonzero((h>.00030)&(np.sin(a)>.15)&(np.arange(n)>3)&(np.arange(n)<n-4))
  if len(candidates):
   for k in range(19):
    j=int(RNG.choice(candidates));q=int(RNG.choice([1,2,3]));r0=rings[j,q].copy();normal=lat[j]*math.cos(ang[q])+up[j]*math.sin(ang[q]);normal/=np.linalg.norm(normal);length=RNG.uniform(.00035,.0010);drift=lat[j]*RNG.uniform(-.28,.28);direction=tangent[j]*(1 if RNG.random()>.5 else -1)
    strands.append([r0,r0+length*(normal*.30+direction*.20),r0+length*(normal*.40+direction*.55+drift*.5),r0+length*(normal*.23+direction*.85+drift)])
  ovs.append(v);ofs.append(np.asarray(f,np.int32)+offset);offset+=len(v)
 return np.vstack(ovs),np.vstack(ofs),strands
def main():
 out=Path(sys.argv[sys.argv.index('--')+1]);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
 sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.render.threads_mode='FIXED';sc.render.threads=3;sc.cycles.samples=20;sc.cycles.use_adaptive_sampling=False;sc.cycles.use_denoising=False;sc.cycles.seed=SEED;sc.cycles.max_bounces=5;sc.cycles.diffuse_bounces=3;sc.cycles.glossy_bounces=2
 sc.render.resolution_x=640;sc.render.resolution_y=640;sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGB';sc.view_settings.view_transform='AgX';sc.view_settings.look='None';sc.view_settings.exposure=0
 xx=(np.arange(NX)-(NX-1)/2)*DX;yy=(np.arange(NY)-(NY-1)/2)*DY;vs=[];fs=[];ids=[];hair=[];count=0
 for axis,m in ((0,NX),(1,NY)):
  for j in range(m):
   v,f,h=yarn(axis,j,xx,yy);vs.append(v);fs.append(f+count);ids.append(np.full(len(f),int(RNG.integers(0,len(COLORS))),np.int32));hair.extend(h);count+=len(v)
 P=np.vstack(vs);F=np.vstack(fs);M=np.concatenate(ids);me=bpy.data.meshes.new('Real coarse interlaced yarns');me.from_pydata(P.tolist(),[],F.tolist());me.update();ob=bpy.data.objects.new('Original woven swatch',me);sc.collection.objects.link(ob);me.polygons.foreach_set('use_smooth',np.ones(len(F),bool))
 for i,c in enumerate(COLORS):me.materials.append(mat('Dyed yarn variation '+str(i),c))
 me.polygons.foreach_set('material_index',M)
 # Fine actual strands (purely authored) in a single efficient curve data block.
 cu=bpy.data.curves.new('Sparse surface fibres','CURVE');cu.dimensions='3D';cu.resolution_u=1;cu.bevel_depth=.000024;cu.bevel_resolution=1;cu.resolution_u=1
 for h in hair:
  sp=cu.splines.new('POLY');sp.points.add(3)
  for k,p in enumerate(h):sp.points[k].co=(*p,1.);sp.points[k].radius=(1.,.9,.65,.15)[k]
 fo=bpy.data.objects.new('Attached short wool-like fuzz',cu);sc.collection.objects.link(fo);cu.materials.append(mat('Soft dyed fibres',(.19,.060,.042),.94,.44))
 bpy.ops.mesh.primitive_plane_add(size=.4,location=(0,0,-.0021));floor=bpy.context.object;floor.data.materials.append(mat('Neutral macro ground',(.045,.040,.035),.95,0))
 sc.world=bpy.data.worlds.new('Neutral macro ambient');sc.world.use_nodes=True;bg=sc.world.node_tree.nodes['Background'];bg.inputs['Color'].default_value=(.19,.18,.17,1);bg.inputs['Strength'].default_value=.55
 def area(name,pos,power,size,color):
  d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;d.color=color;o=bpy.data.objects.new(name,d);sc.collection.objects.link(o);o.location=Vector(pos);o.rotation_euler=(-o.location).to_track_quat('-Z','Y').to_euler()
 area('Large warm macro key',(-.10,-.09,.16),.50,.14,(1.,.88,.75));area('Diffuse fill',(.13,.06,.14),.24,.18,(.86,.91,1.));area('Soft rear rim',(.015,.10,.10),.16,.10,(1.,.89,.76))
 cd=bpy.data.cameras.new('Macro camera physically 0.42 m');cd.lens=205.;cd.sensor_width=36.;cd.clip_start=.001;cd.clip_end=5.;cam=bpy.data.objects.new('Camera',cd);sc.collection.objects.link(cam);sc.camera=cam;cam.location=(.13,-.15,.37);cam.rotation_euler=(-cam.location).to_track_quat('-Z','Y').to_euler()
 img=out/'woven-swatch-actual.png';sc.render.filepath=str(img);bpy.ops.render.render(write_still=True)
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 evidence=dict(status='Original geometric coarse yarn material art diagnostic; no historical calibration, no full curtain change',author_parameters=dict(warp_count=NX,weft_count=NY,warp_pitch_m=DX,weft_pitch_m=DY,centerline_relief_m=HEIGHT,ply_radii_m=[.000285,.000185],ply_twist_period_m=.0036,plies_per_yarn=2,weave='generic 2/2 diagonal interlacing',fibre_radius_m=.000024,seed=SEED),actual_yarn_mesh=dict(vertices=len(P),faces=len(F),fuzz_strands=len(hair)),camera_distance_m=float(cam.location.length),lens_mm=cd.lens,width=640,height=640,renderer='Blender Cycles CPU3 20spp offline',wall_s=time.monotonic()-start,image_sha=sha(img),source_sha=sha(Path(__file__)))
 (out/'evidence.json').write_text(json.dumps(evidence,indent=2));print('RESULT',json.dumps(evidence),flush=True)
if __name__=='__main__':main()
