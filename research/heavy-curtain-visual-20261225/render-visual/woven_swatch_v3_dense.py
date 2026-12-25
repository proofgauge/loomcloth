"""Dense flattened-bundle plain-weave visual swatch; all dimensions authored, no historical textile model."""
from pathlib import Path
import sys,math,time,json,hashlib
import numpy as np,bpy
from mathutils import Vector
SEED=20261225;RNG=np.random.default_rng(SEED)
NX=45;NY=47;DX=.00125;DY=.00125
# Coarse yarn bundle pitch/radii/relief are authored, no historical physical calibration.
HEIGHT=.00036; HALF_WIDTH=.00060; HALF_THICK=.000145; STEPS=8; SIDES=12
COLORS=[(.082,.019,.012),(.10,.026,.016),(.128,.033,.021),(.143,.041,.025),(.11,.028,.019)]
def mat(name,c,rough=.87,sheen=.28):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=0.;b.inputs['IOR'].default_value=1.46;b.inputs['Specular IOR Level'].default_value=.18;b.inputs['Sheen Weight'].default_value=sheen;b.inputs['Sheen Roughness'].default_value=.76;b.inputs['Sheen Tint'].default_value=(.66,.43,.31,1)
 return m
def gap_guard():
 # Narrow flattened yarns, plane cross-sections, piecewise-linear cosine
 # centerlines. Convex ellipse bounds all interpolated polygon sections.
 # At a crossing, vertical gap >= f(u)+f(v); both variables in [-a,a].
 k=np.linspace(0,DX,STEPS+1); z=HEIGHT*np.cos(np.pi*k/DX)
 vals=[]
 def f(x,j):
  c=z[j]+(z[j+1]-z[j])*(x-k[j])/(k[j+1]-k[j]); return c-HALF_THICK*math.sqrt(max(0.,1-(x/HALF_WIDTH)**2))
 for j in range(STEPS):
  lo=k[j]; hi=min(k[j+1],HALF_WIDTH)
  if hi<lo:continue
  slope=(z[j+1]-z[j])/(k[j+1]-k[j]); q=-slope*HALF_WIDTH/HALF_THICK; crit=HALF_WIDTH*q/math.sqrt(1+q*q)
  vals.extend([f(lo,j),f(hi,j)])
  if lo<crit<hi: vals.append(f(crit,j))
 gap=2*min(vals); parallel=DX-2*HALF_WIDTH
 if not(gap>0 and parallel>0 and DX==DY):raise RuntimeError('Yarn envelope overlaps')
 return dict(min_conservative_crossing_gap_m=gap,min_parallel_gap_m=parallel,nominal_orthogonal_full_width_coverage=1-(parallel/DX)**2,scope='flattened continuous yarn bodies; fuzz is decorative short attached surface fibre')
def yarn(axis,idx,xx,yy):
 # One continuous compressed yarn body, interlacing over/under every crossing.
 # Shallow inward helical lobes suggest gathered twisted fibre bundles without
 # separate wires or increasing the strictly disjoint enclosing ellipse.
 if axis==0:
  ts=yy;fixed=xx[idx];sgn=(-1)**idx;step=DY
 else:
  ts=xx;fixed=yy[idx];sgn=-(-1)**idx;step=DX
 u=np.r_[ts[0]-step*.42,np.linspace(ts[0],ts[-1],(len(ts)-1)*STEPS+1),ts[-1]+step*.42]
 h=sgn*HEIGHT*np.cos(np.pi*(u-ts[0])/step);h[0]=h[1];h[-1]=h[-2]
 center=np.c_[np.full(len(u),fixed),u,h] if axis==0 else np.c_[u,np.full(len(u),fixed),h]
 lat=np.array([1.,0.,0.] if axis==0 else [0.,1.,0.]);up=np.array([0.,0.,1.]); along=np.array([0.,1.,0.] if axis==0 else [1.,0.,0.]);
 distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(center,axis=0),axis=1))]
 ang=np.linspace(0,2*np.pi,SIDES,endpoint=False); phase=RNG.uniform(0,2*np.pi)
 # Less than 10% inward modulation; radii never exceed bounding ellipse.
 tooth=.5+.5*np.cos(3*ang[None,:]-2*np.pi*distance[:,None]/.0034+phase)
 shrink=1.-.087*tooth
 bw=HALF_WIDTH*(.997+.003*np.sin(2*np.pi*distance/.0049+phase));bh=HALF_THICK*(.97+.03*np.sin(2*np.pi*distance/.0038+phase))
 rings=center[:,None,:]+lat[None,None,:]*(bw[:,None,None]*shrink[:,:,None]*np.cos(ang)[None,:,None])+up[None,None,:]*(bh[:,None,None]*shrink[:,:,None]*np.sin(ang)[None,:,None])
 v=np.vstack((rings.reshape(-1,3),center[0],center[-1]));f=[];n=len(u);s=len(ang)
 for i in range(n-1):
  for j in range(s):
   a0=i*s+j;b=i*s+(j+1)%s;c0=(i+1)*s+j;d=(i+1)*s+(j+1)%s;f.extend([(a0,c0,b),(b,c0,d)] if axis==0 else [(a0,b,c0),(b,d,c0)])
 for j in range(s):
  a0=j;b=(j+1)%s;aa=(n-1)*s+j;bb=(n-1)*s+(j+1)%s
  f.extend([(n*s,b,a0),(n*s+1,aa,bb)] if axis==1 else [(n*s,a0,b),(n*s+1,bb,aa)])
 # Fine short fibres on the top crests only, extending toward the descending
 # side of the yarn; avoid tall needles or artificial patch-spanning wires.
 hair=[];cand=np.flatnonzero((h>=.95*HEIGHT)&(np.arange(n)>3)&(np.arange(n)<n-4))
 for k in range(38):
  j=int(RNG.choice(cand));q=int(RNG.choice([2,3,4]));r0=rings[j,q].copy();length=RNG.uniform(.00017,.00047)
  direction=along*(1 if h[j+1]<=h[j-1] else -1);drift=lat*RNG.uniform(-.15,.15)
  hair.append([r0,r0+length*(up*.19+direction*.16),r0+length*(up*.31+direction*.48+drift*.4),r0+length*(up*.20+direction*.82+drift)])
 return v,np.asarray(f,np.int32),hair
def main():
 out=Path(sys.argv[sys.argv.index('--')+1]);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();guard=gap_guard();bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene
 sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.render.threads_mode='FIXED';sc.render.threads=3;sc.cycles.samples=20;sc.cycles.use_adaptive_sampling=False;sc.cycles.use_denoising=False;sc.cycles.seed=SEED;sc.cycles.max_bounces=5;sc.cycles.diffuse_bounces=3;sc.cycles.glossy_bounces=2
 sc.render.resolution_x=640;sc.render.resolution_y=640;sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG';sc.render.image_settings.color_mode='RGB';sc.view_settings.view_transform='AgX';sc.view_settings.look='None';sc.view_settings.exposure=0
 xx=(np.arange(NX)-(NX-1)/2)*DX;yy=(np.arange(NY)-(NY-1)/2)*DY;vs=[];fs=[];ids=[];hair=[];count=0
 for axis,m in ((0,NX),(1,NY)):
  for j in range(m):
   v,f,h=yarn(axis,j,xx,yy);vs.append(v);fs.append(f+count);ids.append(np.full(len(f),int(RNG.integers(0,len(COLORS))),np.int32));hair.extend(h);count+=len(v)
 P=np.vstack(vs);F=np.vstack(fs);M=np.concatenate(ids);me=bpy.data.meshes.new('Flattened interlaced yarn bundles');me.from_pydata(P.tolist(),[],F.tolist());me.update();ob=bpy.data.objects.new('Original dense woven swatch',me);sc.collection.objects.link(ob);me.polygons.foreach_set('use_smooth',np.ones(len(F),bool))
 for i,c in enumerate(COLORS):me.materials.append(mat('Dyed yarn variation '+str(i),c))
 me.polygons.foreach_set('material_index',M)
 # Fine actual strands (purely authored) in a single efficient curve data block.
 cu=bpy.data.curves.new('Sparse surface fibres','CURVE');cu.dimensions='3D';cu.resolution_u=1;cu.bevel_depth=.000018;cu.bevel_resolution=1;cu.resolution_u=1
 for h in hair:
  sp=cu.splines.new('POLY');sp.points.add(3)
  for k,p in enumerate(h):sp.points[k].co=(*p,1.);sp.points[k].radius=(1.,.9,.65,.15)[k]
 fo=bpy.data.objects.new('Attached short wool-like fuzz',cu);sc.collection.objects.link(fo);cu.materials.append(mat('Soft dyed fibres',(.14,.041,.026),.96,.38))
 bpy.ops.mesh.primitive_plane_add(size=.4,location=(0,0,-.0021));floor=bpy.context.object;floor.data.materials.append(mat('Neutral macro ground',(.045,.040,.035),.95,0))
 sc.world=bpy.data.worlds.new('Neutral macro ambient');sc.world.use_nodes=True;bg=sc.world.node_tree.nodes['Background'];bg.inputs['Color'].default_value=(.19,.18,.17,1);bg.inputs['Strength'].default_value=.55
 def area(name,pos,power,size,color):
  d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;d.color=color;o=bpy.data.objects.new(name,d);sc.collection.objects.link(o);o.location=Vector(pos);o.rotation_euler=(-o.location).to_track_quat('-Z','Y').to_euler()
 area('Large warm macro key',(-.10,-.09,.16),.50,.14,(1.,.88,.75));area('Diffuse fill',(.13,.06,.14),.24,.18,(.86,.91,1.));area('Soft rear rim',(.015,.10,.10),.16,.10,(1.,.89,.76))
 cd=bpy.data.cameras.new('Macro camera physically 0.42 m');cd.lens=205.;cd.sensor_width=36.;cd.clip_start=.001;cd.clip_end=5.;cam=bpy.data.objects.new('Camera',cd);sc.collection.objects.link(cam);sc.camera=cam;cam.location=(.13,-.15,.37);cam.rotation_euler=(-cam.location).to_track_quat('-Z','Y').to_euler()
 img=out/'woven-swatch-actual.png';sc.render.filepath=str(img);bpy.ops.render.render(write_still=True)
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 evidence=dict(status='Dense flattened-bundle plain-weave art diagnostic; no historical calibration, no full curtain change',author_parameters=dict(warp_count=NX,weft_count=NY,warp_pitch_m=DX,weft_pitch_m=DY,centerline_relief_m=HEIGHT,bundle_half_width_m=HALF_WIDTH,bundle_half_thickness_m=HALF_THICK,shallow_inward_lobe_period_m=.0034,weave='generic 1/1 plain interlacing',fibre_radius_m=.000018,seed=SEED),enclosing_yarn_gap_guard=guard,actual_yarn_mesh=dict(vertices=len(P),faces=len(F),fuzz_strands=len(hair)),camera_distance_m=float(cam.location.length),lens_mm=cd.lens,width=640,height=640,renderer='Blender Cycles CPU3 20spp offline',wall_s=time.monotonic()-start,image_sha=sha(img),source_sha=sha(Path(__file__)))
 (out/'evidence.json').write_text(json.dumps(evidence,indent=2));print('RESULT',json.dumps(evidence),flush=True)
if __name__=='__main__':main()
