"""S1 calibrated x S4 heading one comparison. Native flat rest, identical
solver/mass/force/time, only top boundary changes from seven pins to actual
S4 21-point heading. No tearing, no render proxy, no network; no material
calibration. Source S1 retained otherwise. Two arms differ only in pulse.
"""
from pathlib import Path
import os, sys, json, time, math, hashlib, resource
import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(os.environ["LOOMCLOTH_RESEARCH_ROOT"]).resolve()
SRC=ROOT/"loomcloth-tear-curtain-local/corrected/native-study/native-actual/native-reference.npz"
ORIGIN=ROOT/"loomcloth-tear-curtain-local/corrected/native-study/probe_native_blender_gather.py"
ORIGIN_SHA="fb7b3742557dc6fe7ef27a19e21add3c3790365f07c0ea650be3b4c4f4c2c53f"
S4=ROOT/"loomcloth-tear-curtain-local/corrected/s4-heading/actual-s4/material.npz"
S4_SHA="13d53cc295379dbc17f7cd9bd3417af493b94c1804550fab6ac0ce3fc642c15c"
S4_SOURCE=ROOT/"loomcloth-tear-curtain-local/corrected/s4-heading/probe_s4_heading.py"
S4_SOURCE_SHA="55fdef3a813a52aa95fc4cd1d7f672eb81329c2d04bd33d6f660419d0440ccae"
FPS=24; N=144; GATHER_END=49; UNIT_SCALE=.576
def accel(t):return 1.2*math.sin(math.pi*(t-4.))**2 if 4.<t<5. else 0.
MASS=2.5
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
norm=lambda q:np.linalg.norm(q,axis=-1)
def area(p,F):
 q=p[F];return .5*norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]))
def linear(action):
 for c in action.fcurves:
  for p in c.keyframe_points:p.interpolation="LINEAR"
def reset():
 bpy.ops.wm.read_factory_settings(use_empty=True)
 scene=bpy.context.scene
 scene.render.fps=FPS;scene.frame_start=1;scene.frame_end=N
 scene.gravity=(0,0,-9.81/UNIT_SCALE);scene.use_gravity=True
 return scene
def make_object(scene,P,F,name):
 me=bpy.data.meshes.new(name+"Mesh");me.from_pydata(P.tolist(),[],F.tolist());me.update()
 o=bpy.data.objects.new(name,me);scene.collection.objects.link(o)
 bpy.context.view_layer.objects.active=o; o.select_set(True)
 return o
def simulation(rest,F,E,pins,target,pulse):
 sc=reset()
 o=make_object(sc,rest,F,"FlatSource")
 basis=o.shape_key_add(name="Basis")
 # Relative to the unchanged flat basis, one-hot keys reproduce exact
 # saved S4 heading at display times; interpolate their positions linearly.
 # Internal cloth substep sampling is Blender-defined, not claimed equal.
 for f in range(2,GATHER_END+1):
  g=o.shape_key_add(name=f"Heading{f:03d}",from_mix=False)
  for i in pins:g.data[int(i)].co=target[f-1,i]
  g.value=0.;g.keyframe_insert(data_path="value",frame=f-1)
  g.value=1.;g.keyframe_insert(data_path="value",frame=f)
  if f<GATHER_END:
   g.value=0.;g.keyframe_insert(data_path="value",frame=f+1)
 linear(o.data.shape_keys.animation_data.action)
 # Preflight the evaluated input shape, BEFORE applying the cloth modifier.
 # Includes every 24-Hz knot and midpoint fractional-frame check.
 def read_shape():
  dg=bpy.context.evaluated_depsgraph_get();ob=o.evaluated_get(dg);me=ob.to_mesh()
  try:
   co=np.empty(3*len(rest),dtype=np.float32);me.vertices.foreach_get("co",co)
   return co.reshape(-1,3).astype(np.float64)
  finally:ob.to_mesh_clear()
 headerr=interperr=nonpinerr=0.;free=np.setdiff1d(np.arange(len(rest)),pins)
 for f in range(1,N+1):
  sc.frame_set(f)
  pos=read_shape()
  headerr=max(headerr,float(norm(pos[pins]-target[f-1,pins]).max()))
  nonpinerr=max(nonpinerr,float(norm(pos[free]-rest[free]).max()))
  if f<GATHER_END:
   sc.frame_set(f,subframe=.5)
   pos=read_shape()
   want=.5*(target[f-1,pins]+target[f,pins])
   interperr=max(interperr,float(norm(pos[pins]-want).max()))
   nonpinerr=max(nonpinerr,float(norm(pos[free]-rest[free]).max()))
 if max(headerr,interperr,nonpinerr)>2e-6:raise RuntimeError(f"source shape preflight failed {headerr,interperr,nonpinerr}")
 sc.frame_set(1)
 vg=o.vertex_groups.new(name="Pins");vg.add(pins.tolist(),1.0,"REPLACE")
 m=o.modifiers.new("NativeCPUCloth","CLOTH");s=m.settings
 settings=dict(quality=6,mass=MASS*float(area(rest,F).sum())/len(rest),air_damping=3.,
    tension_stiffness=3000.,compression_stiffness=1000.,shear_stiffness=1500.,
    bending_model="ANGULAR",bending_stiffness=.2,tension_damping=5.,
    compression_damping=5.,shear_damping=5.,bending_damping=.5,
    use_dynamic_mesh=False,pin_stiffness=1.)
 for k,v in settings.items():setattr(s,k,v)
 s.vertex_group_mass=vg.name;s.rest_shape_key=basis
 c=m.collision_settings;c.use_self_collision=True;c.self_distance_min=.02;c.collision_quality=3;c.self_friction=5.
 m.point_cache.frame_start=1;m.point_cache.frame_end=N
 # B0: uniform body acceleration, not a wind field. Explicit displayed-frame values.
 # Blender's internal integration sampling is not assumed equal to XPBD's 1/144 s clock.
 assert sc.bl_rna.properties["gravity"].is_animatable
 assert abs(s.effector_weights.gravity-1.)<1e-8
 for f in range(1,N+1):
  sc.gravity[1]=accel((f-1)/FPS)/UNIT_SCALE if pulse else 0.
  sc.keyframe_insert(data_path="gravity",index=1,frame=f)
 linear(sc.animation_data.action)
 L=norm(rest[E[:,1]]-rest[E[:,0]]);A=area(rest,F)
 samples=[];records=[];started=time.monotonic()
 for f in range(1,N+1):
  sc.frame_set(f)
  dg=bpy.context.evaluated_depsgraph_get();ob=o.evaluated_get(dg);me=ob.to_mesh()
  try:
   co=np.empty(3*len(rest),dtype=np.float32);me.vertices.foreach_get("co",co)
   p=co.reshape(-1,3).astype(np.float64)
   af=np.array([tuple(x.vertices) for x in me.polygons],np.int64)
  finally:ob.to_mesh_clear()
  if p.shape!=rest.shape or not np.array_equal(F,af) or not np.isfinite(p).all():raise RuntimeError("invalid flat source")
  goal=target[f-1]
  er=norm(p[E[:,1]]-p[E[:,0]])/L;ar=area(p,F)/A;total=float(np.dot(ar,A)/A.sum())
  r=dict(frame=f,time_s=(f-1)/FPS,depth_accel_native_input=float(sc.gravity[1]),depth_accel_scene_m_s2=float(sc.gravity[1])*UNIT_SCALE,depth_accel_target_m_s2=accel((f-1)/FPS) if pulse else 0.,gravity_z_native_input=float(sc.gravity[2]),gravity_z_scene_m_s2=float(sc.gravity[2])*UNIT_SCALE,
    pin_max_m=float(norm(p[pins]-goal[pins]).max()),edge_min=float(er.min()),edge_max=float(er.max()),
    face_min=float(ar.min()),face_max=float(ar.max()),total_ratio=total,depth_range_m=float(np.ptp(p[:,1])),
    hem_height_range_m=float(np.ptp(p[-21:,2])),top_sag_m=float(-p[:21,2].min()),
    mean_depth_m=float(p[:,1].mean()),hem_mean_depth_m=float(p[-21:,1].mean()),
    max_speed_m_s=float(norm(p-samples[-1]).max()*FPS) if samples else 0.,
    rms_speed_m_s=float(np.sqrt(np.mean(norm(p-samples[-1])**2))*FPS) if samples else 0.)
  assert abs(sc.gravity[1]*UNIT_SCALE-r["depth_accel_target_m_s2"])<1e-6 and abs(sc.gravity[2]*UNIT_SCALE+9.81)<1e-6
  r["material_gate"]=bool(er.min()>=.92 and er.max()<=1.08 and ar.min()>=.92 and ar.max()<=1.08 and .98<=total<=1.02)
  records.append(r);samples.append(p)
  if f in (1,49,97,109,121,144):print("FRAME",pulse,json.dumps(r),flush=True)
 report=dict(arm="pulse" if pulse else "gravity-only",shape_input_preflight=dict(display_pin_error_m=headerr,mid_display_pin_error_m=interperr,unpinned_flat_error_m=nonpinerr),settings={k:getattr(s,k) for k in settings},collision=dict(self_enabled=c.use_self_collision,self_distance_m=c.self_distance_min,iterations=c.collision_quality,self_friction=c.self_friction),
    field=dict(type="scene.gravity vector",global_gravity_weight=s.effector_weights.gravity,
      units="prevalidated factor .576 in native 24Hz free translation, compensated input 1/.576; internal integration timing unverified"),
    material_shell="zero thickness simulation; self-distance numerical only",elapsed_s=time.monotonic()-started,records=records)
 return np.stack(samples),report


def main():
 if bpy.app.version!=(4,3,2) or bpy.app.online_access:raise RuntimeError("require installed offline CPU Blender 4.3.2")
 out=Path(sys.argv[sys.argv.index("--")+1]);out.mkdir(parents=True,exist_ok=False)
 assert sha(ORIGIN)==ORIGIN_SHA
 started=time.monotonic();cf=json.loads((ROOT/"loomcloth-native-wind-independent/actual-s1-calibration-coupon/evidence.json").read_text());assert cf["passed"] and cf["predeclared_scale"]==UNIT_SCALE;print("INDEPENDENT_CALIBRATION_VALID",cf["second_fit_acceleration_xyz"],flush=True)
 d=np.load(SRC,allow_pickle=False);rest=d["rest_xyz"];F=d["faces"];E=d["edges"];pins7=d["pins"];target7=d["target_final_xyz"]
 assert rest.shape==(651,3) and F.shape==(1200,3) and np.all(rest[:,1]==0) and len(pins7)==7 and abs(area(rest,F).sum()-194.4)<1e-9
 assert sha(S4)==S4_SHA and sha(S4_SOURCE)==S4_SOURCE_SHA
 y=np.load(S4,allow_pickle=False)
 assert np.array_equal(y["rest"][:,[0,2,1]],rest) and np.array_equal(y["faces"],F) and np.array_equal(y["edges"],E)
 pins=y["pins"];assert np.array_equal(pins,np.arange(21)) and np.array_equal(y["original7"],pins7)
 heads=y["heading_targets"][:,:,[0,2,1]].copy()
 assert heads.shape==(865,21,3) and np.array_equal(heads[0],rest[pins]) and np.array_equal(heads[288:],np.broadcast_to(heads[288],heads[288:].shape))
 assert np.max(abs(heads[-1,pins7]-target7[pins7]))<1e-12
 target=np.broadcast_to(rest,(N,*rest.shape)).copy();target[:,pins]=heads[np.arange(N)*6]
 # The native scene only keys at 24 Hz, unlike S4's 144 Hz exact target.
 k=np.arange((N-1)*6+1);lo=k//6;hi=np.minimum(lo+1,N-1);u=(k%6)/6.
 linear_head=(1-u[:,None,None])*target[lo][:,pins]+u[:,None,None]*target[hi][:,pins]
 ratio=norm(np.diff(linear_head,axis=1))/norm(np.diff(rest[pins],axis=0))
 heading=dict(target_stage_count=int(len(heads)),source_gather_stage_count=289,source_hz=144,display_hz=24,
   display_target_equal=True,original7_final_max_m=float(abs(heads[-1,pins7]-target7[pins7]).max()),
   interpolation_target_error_max_m=float(norm(linear_head-heads[k]).max()),
   interpolated_top_edge_ratio=[float(ratio.min()),float(ratio.max())],source_final_top_arc_m=float(norm(np.diff(heads[-1],axis=0)).sum()),
   source_final_top_width_m=float(np.ptp(heads[-1,:,0])))
 print("HEADING",heading,flush=True)
 a0,a=simulation(rest,F,E,pins,target,False);a1,b=simulation(rest,F,E,pins,target,True)
 np.savez(out/"states.npz",rest_xyz=rest,faces=F,edges=E,pins=pins,target_final_xyz=target[-1],heading_display=target[:,pins],heading_source_144Hz=heads,positions_gravity=a0,positions_pulse=a1,fps=FPS)
 report=dict(blender=list(bpy.app.version),offline=not bpy.app.online_access,source_sha256=sha(SRC),source_probe_sha256=sha(ORIGIN),s4_material_sha256=sha(S4),s4_source_sha256=sha(S4_SOURCE),heading=heading,mass_areal_ours_kg_m2=MASS,total_mass_ours_kg=486.,rest_area_m2=float(area(rest,F).sum()),v=651,faces=1200,frame_count=N,pre_pulse_bytes_exact=np.array_equal(a0[:97],a1[:97]),arms=[a,b],calibration=cf,elapsed_sim_s=time.monotonic()-started,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
 status="S1 calibrated x S4 one support-only ablation. Same native material parameters, force, 24Hz display clock, 1/.576 prevalidated free-translation correction. Top 21 kinematic nodes instead of 7; prescribed S4 heading sampled at 24Hz; internal interpolation and native reaction/elastic energy not measured. Thin sheet, material unknown, no physical/art acceptance.")
 (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
 print("S1_READY",report["elapsed_sim_s"],report["pre_pulse_bytes_exact"],flush=True)
if __name__=="__main__":main()

