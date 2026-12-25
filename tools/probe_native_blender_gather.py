"""Independent Blender 4.3 native CPU cloth reference: flat rest to gathered heading.

Not the Loomcloth production mesh. One bounded low-resolution experiment,
no imported assets, unknown material properties explicitly chosen for study.
Run via blender -b --factory-startup --offline-mode --threads 1 --python FILE -- OUT.
"""
import sys, json, time, math
from pathlib import Path
import bpy
import numpy as np

COLS=21;ROWS=31;WIDTH=10.8;HEIGHT=18.;DISPLAY_WIDTH=9.
FPS=24;FRAME_END=73;GATHER_END=49;MASS_AREAL_OURS=2.5
PIN_COLS=(0,3,6,10,14,17,20)
PIN_DEPTH_OFFSETS=(0.,.025,-.018,.012,-.028,.02,0.)
def norms(a):return np.linalg.norm(a,axis=-1)
def face_areas(p,F):
 q=p[F];return .5*norms(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]))
def main():
 if bpy.app.version!=(4,3,2) or bpy.app.online_access:
  raise RuntimeError("fixed offline Blender 4.3.2 reference required")
 if "--" not in sys.argv or len(sys.argv[sys.argv.index("--")+1:])!=1:
  raise ValueError("one fresh output directory required")
 out=Path(sys.argv[sys.argv.index("--")+1]);out.mkdir(parents=True,exist_ok=False)
 started=time.monotonic()
 bpy.ops.object.select_all(action="SELECT");bpy.ops.object.delete(use_global=False)
 scene=bpy.context.scene;scene.render.fps=FPS;scene.frame_start=1;scene.frame_end=FRAME_END
 scene.gravity=(0.,0.,-9.81);scene.use_gravity=True
 xx,zz=np.meshgrid(np.linspace(-WIDTH/2,WIDTH/2,COLS),np.linspace(0.,-HEIGHT,ROWS))
 rest=np.stack([xx.ravel(),np.zeros(xx.size),zz.ravel()],axis=1)
 faces=[]
 for r in range(ROWS-1):
  for c in range(COLS-1):
   a=r*COLS+c;b=a+1;d=a+COLS;e=d+1
   if (r+c)%2:faces.extend(((a,d,e),(a,e,b)))
   else:faces.extend(((a,d,b),(b,d,e)))
 F=np.asarray(faces,np.int64);E=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
 L=norms(rest[E[:,1]]-rest[E[:,0]]);A=face_areas(rest,F)
 assert np.isclose(A.sum(),WIDTH*HEIGHT)
 mesh=bpy.data.meshes.new("FlatRest");mesh.from_pydata(rest.tolist(),[],F.tolist());mesh.update()
 obj=bpy.data.objects.new("NativeFlatCurtain",mesh);scene.collection.objects.link(obj)
 bpy.context.view_layer.objects.active=obj;obj.select_set(True)
 basis=obj.shape_key_add(name="Basis");gather=obj.shape_key_add(name="GatherHeading")
 pins=np.asarray(PIN_COLS,np.int64)
 target=rest.copy()
 target[pins,0]*=DISPLAY_WIDTH/WIDTH
 target[pins,1]=np.asarray(PIN_DEPTH_OFFSETS)
 for i in pins:gather.data[int(i)].co=target[i]
 for f in range(1,FRAME_END+1):
  u=np.clip((f-1)/(GATHER_END-1),0,1);gather.value=float(u*u*(3-2*u));gather.keyframe_insert(data_path="value",frame=f)
 for fc in obj.data.shape_keys.animation_data.action.fcurves:
  for pt in fc.keyframe_points:pt.interpolation="LINEAR"
 vg=obj.vertex_groups.new(name="Pins");vg.add(pins.tolist(),1.0,"REPLACE")
 mod=obj.modifiers.new("IndependentNativeCloth","CLOTH");s=mod.settings
 # Relative stiffness chosen before test. Blender property semantics,
 # not measured material values. Uniform per-vertex mass is documented
 # by Blender; exact area lumping not available in this native fixture.
 values=dict(quality=6,mass=MASS_AREAL_OURS*WIDTH*HEIGHT/len(rest),air_damping=3.,
             tension_stiffness=3000.,compression_stiffness=1000.,shear_stiffness=1500.,
             bending_model="ANGULAR",bending_stiffness=.2,tension_damping=5.,
             compression_damping=5.,shear_damping=5.,bending_damping=.5,
             use_dynamic_mesh=False,pin_stiffness=1.)
 for name,value in values.items():setattr(s,name,value)
 s.vertex_group_mass=vg.name
 s.rest_shape_key=basis
 cs=mod.collision_settings;cs.use_self_collision=True;cs.self_distance_min=.02;cs.collision_quality=3;cs.self_friction=5.
 mod.point_cache.frame_start=1;mod.point_cache.frame_end=FRAME_END
 frames=[];pold=None;raw=[]
 try:
  for f in range(1,FRAME_END+1):
   scene.frame_set(f)
   dep=bpy.context.evaluated_depsgraph_get();ob=obj.evaluated_get(dep);me=ob.to_mesh()
   try:
    p=np.asarray([v.co[:] for v in me.vertices],float)
    actualF=np.asarray([tuple(x.vertices) for x in me.polygons],np.int64)
   finally:ob.to_mesh_clear()
   if p.shape!=rest.shape or not np.array_equal(actualF,F) or not np.isfinite(p).all():
    raise RuntimeError("native source mesh changed/nonfinite")
   u=np.clip((f-1)/(GATHER_END-1),0,1);a=u*u*(3-2*u);goal=rest+(target-rest)*a
   er=norms(p[E[:,1]]-p[E[:,0]])/L;ar=face_areas(p,F)/A
   rec=dict(frame=f,time_s=(f-1)/FPS,pin_goal_width_m=float(np.ptp(goal[pins,0])),
            actual_pin_width_m=float(np.ptp(p[pins,0])),pin_error_max_m=float(norms(p[pins]-goal[pins]).max()),
            edge_min=float(er.min()),edge_max=float(er.max()),face_area_min=float(ar.min()),face_area_max=float(ar.max()),
            area_sum_ratio=float(face_areas(p,F).sum()/A.sum()),depth_range_m=float(np.ptp(p[:,1])),
            top_vertical_min_m=float(p[:COLS,2].min()),hem_vertical_range_m=float(np.ptp(p[-COLS:,2])),
            max_step_m=float(norms(p-pold).max()) if pold is not None else 0.)
   rec["strict_sampled_material_gate"]=bool(.92<=er.min()<=er.max()<=1.08 and .92<=ar.min()<=ar.max()<=1.08 and .98<=rec["area_sum_ratio"]<=1.02)
   frames.append(rec);raw.append(p.copy());pold=p
   if f in (1,13,25,37,49,61,73):print("FRAME",json.dumps(rec,allow_nan=False),flush=True)
 except Exception as exc:
  print("HOLD",str(exc),flush=True)
  if not raw:raise
 np.savez(out/"native-reference.npz",rest_xyz=rest,faces=F,edges=E,pins=pins,positions_xyz=np.asarray(raw),target_final_xyz=target)
 report=dict(blender_version=list(bpy.app.version),offline=not bpy.app.online_access,
             native_settings={name:getattr(s,name) for name in values},
             native_self_collision=dict(enabled=cs.use_self_collision,distance_m=cs.self_distance_min,iterations=cs.collision_quality),
             mass_vertex_kg=s.mass,uniform_vertex_mass_not_area_lumped=True,flat_rest_area_m2=float(A.sum()),
             frame_count=len(frames),frame_end_requested=FRAME_END,gather_end=GATHER_END,pins=PIN_COLS,
             pin_depth_offsets_ours_m=PIN_DEPTH_OFFSETS,rest_shape_key=s.rest_shape_key.name,
             source_mesh_vertices=len(rest),source_mesh_triangles=len(F),records=frames,
             sampled_material_hold_frames=[x["frame"] for x in frames if not x["strict_sampled_material_gate"]],
             physical_calibration=False,not_looomcloth_production_material_mesh=True,elapsed_s=time.monotonic()-started)
 (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
 print("RESULT",json.dumps({k:v for k,v in report.items() if k!="records"},allow_nan=False),flush=True)
if __name__=="__main__":main()

