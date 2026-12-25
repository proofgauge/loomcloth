"""One offline Blender 4.3.2 two-arm reference. No retuning or rendering.

Read only the exact saved SC1 input. Native coefficients are not XPBD
equivalents. All native trial states are raw, not independently accepted.
One full integration per integer 144-Hz knot (1/6 native time unit).
"""
import bpy,sys,numpy as np,json,math,time,hashlib,resource,traceback
from pathlib import Path
SCRIPT=Path(__file__).resolve(); BASE=SCRIPT.parent.parent; REF=BASE/"sc1-selfcontact/actual-sc1/ON-actual.npz"
EXPECTED="0694070155d64212595680a5618c72e50a322a876704ce0d9c7cfc0a2385cf0a"
FPS=144; END=72; N=73; SCALE=.576; TSC=1/6; MASS=.0375/39; AIR=100*MASS*math.expm1(1.3/FPS)/TSC; EPS=.00225*9/16
OUT=Path(sys.argv[sys.argv.index("--")+1]).resolve()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(p):return np.linalg.norm(p,axis=-1)
def chk(ok,msg):
 if not bool(ok):raise RuntimeError(msg)
def savej(name,obj):
 p=OUT/name;p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def rot(P):return np.stack([P[...,0],-P[...,2],P[...,1]],axis=-1)
def invrot(P):return np.stack([P[...,0],P[...,2],-P[...,1]],axis=-1)
def reset():
 bpy.ops.wm.read_factory_settings(use_empty=True)
 sc=bpy.context.scene;sc.frame_start=1;sc.frame_end=N
 sc.render.fps=FPS;sc.render.fps_base=1.;sc.unit_settings.system="METRIC";sc.unit_settings.scale_length=1.
 sc.use_gravity=True;sc.gravity=(0,0,-9.81/SCALE)
 return sc
def obj(sc,P,F):
 m=bpy.data.meshes.new("SC-source-mesh");m.from_pydata(P.tolist(),[],F.tolist());m.update()
 o=bpy.data.objects.new("SC-coupon",m);sc.collection.objects.link(o)
 bpy.context.view_layer.objects.active=o;o.select_set(True)
 return o
def read(o,F):
 eo=o.evaluated_get(bpy.context.evaluated_depsgraph_get());me=eo.to_mesh()
 try:
  co=np.empty(3*len(me.vertices),np.float32);me.vertices.foreach_get("co",co)
  a=co.reshape(-1,3).astype(np.float64);f=np.array([tuple(t.vertices) for t in me.polygons],np.int64)
  chk(np.array_equal(f,F) and np.isfinite(a).all(),"native topology/nonfinite")
  result=eo.modifiers.get("Native")
  if result:
   sr=result.solver_result
   status=sorted(sr.status) if sr else []
   st=dict(status=status,max_error=float(sr.max_error),max_iterations=int(sr.max_iterations)) if sr else {}
  else:st={}
  return a,st
 finally:eo.to_mesh_clear()
def settings(o,collide,preflight=False):
 m=o.modifiers.new("Native","CLOTH");s=m.settings
 # Existing S1 native stiffness/shear/bending and internal damping, exactly
 # retained. Only global drag maps free decay 1.3/s, not SC1 quadratic air.
 cfg=dict(quality=1,time_scale=TSC,mass=.31 if preflight else MASS,air_damping=0. if preflight else AIR,
 tension_stiffness=3000.,compression_stiffness=1000.,shear_stiffness=1500.,
 bending_model="ANGULAR",bending_stiffness=.2,tension_damping=0. if preflight else 5.,
 compression_damping=0. if preflight else 5.,shear_damping=0. if preflight else 5.,
 bending_damping=0. if preflight else .5,use_dynamic_mesh=False,pin_stiffness=1.,
 use_internal_springs=False,use_pressure=False,use_sewing_springs=False,shrink_min=0.,shrink_max=0.)
 for k,v in cfg.items():setattr(s,k,v)
 chk(s.effector_weights.gravity==1.,"gravity weight")
 for k,v in cfg.items():
  actual=getattr(s,k);chk(actual==v if isinstance(v,(str,bool,int)) else abs(float(actual)-v)<=max(1e-9,abs(v)*1e-6),"settings clamp "+k)
 c=m.collision_settings;c.use_collision=False;c.use_self_collision=collide
 c.self_friction=0.;c.self_impulse_clamp=0.;c.self_distance_min=EPS;c.collision_quality=3;c.vertex_group_self_collisions=""
 chk(c.use_collision==False and c.use_self_collision==collide and abs(c.self_distance_min-EPS)<1e-9,"collision settings readback")
 m.point_cache.frame_start=1;m.point_cache.frame_end=N;m.point_cache.frame_step=1;m.point_cache.use_disk_cache=False
 return m,{k:getattr(s,k) for k in cfg},dict(use_collision=False,use_self_collision=collide,self_friction=c.self_friction,self_clamp=c.self_impulse_clamp,epsilon=c.self_distance_min,collision_quality=c.collision_quality)
def calibration():
 sc=reset();P=np.array([[0.,0.,0.],[.73,0.,0.],[.73,0.,.29],[0.,0.,.29]],np.float64);F=np.array([(0,1,2),(0,2,3)],np.int64)
 o=obj(sc,P,F);_,cfg,_=settings(o,False,True)
 a=np.array([-2.5,.4,-6.4]);target=np.array([0.,0.,-9.81]);comp=target/SCALE
 for f in range(1,N+1):
  sc.gravity=tuple(a if f<=37 else comp);sc.keyframe_insert(data_path="gravity",frame=f)
 for c in sc.animation_data.action.fcurves:
  for k in c.keyframe_points:k.interpolation="CONSTANT"
 sample=[];inputs=[];statuses=[]
 for f in range(1,N+1):
  sc.frame_set(f);p,st=read(o,F);sample.append(p);inputs.append(tuple(sc.gravity));statuses.append(st)
  chk(sc.frame_current==f and sc.frame_subframe==0.,"calibration integer clock")
  if f>1:chk(st.get("status")==["SUCCESS"],"calibration native solver "+str(st))
 q=np.stack(sample);com=(q-q[0]).mean(axis=1);shape=float(norm((q-q[0])-com[:,None]).max());t=np.arange(N)/FPS
 def fit(a,b):
  r=t[a:b]-t[a];return np.linalg.lstsq(np.column_stack([np.ones(len(r)),r,.5*r*r]),com[a:b],rcond=None)[0][2]
 f1=fit(1,37);f2=fit(39,N);ratio=f1/a
 passed=bool(np.max(abs(ratio/SCALE-1))<=.002 and np.max(abs(f2-target))<=.01 and shape<=.0001)
 np.savez(OUT/"calibration.npz",positions=q,inputs=np.asarray(inputs),times=t,rest=P,faces=F)
 report=dict(passed=passed,scale=ratio.tolist(),first_fit=f1.tolist(),second_fit=f2.tolist(),target=target.tolist(),max_target_error_m_s2=float(np.max(abs(f2-target))),max_scale_relative_error=float(np.max(abs(ratio/SCALE-1))),shape_drift_m=shape,settings=cfg,clock=dict(fps=sc.render.fps,base=sc.render.fps_base,time_scale=TSC,frames=N),actual_sha256=sha(OUT/"calibration.npz"),solver_statuses=statuses)
 savej("calibration.json",report);print("CALIBRATION",json.dumps({k:v for k,v in report.items() if k!="solver_statuses"}),flush=True)
 chk(passed,"locked gravity/time/translation preflight failed")
 return report
def driver(P,k):
 u=min(1.,k/36);theta=math.pi/3*(u*u*(3.-2*u));p=P.copy();z=P[:12,2]
 p[:12,1]=z*math.sin(theta);p[:12,2]=z*math.cos(theta)
 return p
def arm(name,R,P,F,E,pins,targets):
 sc=reset();rp=rot(R);p0=rot(P);tg=rot(targets);n=len(R);free=np.setdiff1d(np.arange(n),pins)
 o=obj(sc,p0,F);basis=o.shape_key_add(name="U-initial");rest_key=o.shape_key_add(name="Flat-rest",from_mix=False)
 for i in range(n):rest_key.data[i].co=rp[i]
 rest_key.value=0.
 for k in range(1,37):
  g=o.shape_key_add(name="K%02d"%k,from_mix=False)
  for i in pins:g.data[int(i)].co=tg[k,i]
  g.value=0.;g.keyframe_insert(data_path="value",frame=k)
  g.value=1.;g.keyframe_insert(data_path="value",frame=k+1)
  if k<36:g.value=0.;g.keyframe_insert(data_path="value",frame=k+2)
 for c in o.data.shape_keys.animation_data.action.fcurves:
  for k in c.keyframe_points:k.interpolation="LINEAR"
 # Validate source input at every knot, and middle of all moving intervals.
 pinerr=freeerr=miderr=0.
 for f in range(1,N+1):
  sc.frame_set(f);q,_=read(o,F);pinerr=max(pinerr,float(norm(q[pins]-tg[f-1,pins]).max()));freeerr=max(freeerr,float(norm(q[free]-p0[free]).max()))
  if f<=36:
   sc.frame_set(f,subframe=.5);q,_=read(o,F)
   miderr=max(miderr,float(norm(q[pins]-.5*(tg[f-1,pins]+tg[f,pins])).max()))
   freeerr=max(freeerr,float(norm(q[free]-p0[free]).max()))
 resterror=float(norm(np.array([v.co[:] for v in rest_key.data])-rp).max())
 pre=dict(pin_input_max_m=pinerr,free_input_max_m=freeerr,midpoint_input_max_m=miderr,flat_rest_key_max_m=resterror)
 savej(name+"-input.json",pre)
 chk(max(pinerr,freeerr,miderr,resterror)<=2e-6,"source shape/pin/rest preflight failed")
 sc.frame_set(1);vg=o.vertex_groups.new(name="Exact27");vg.add(pins.tolist(),1.,"REPLACE")
 m,cfg,cs=settings(o,name=="ON")
 m.settings.vertex_group_mass=vg.name;m.settings.rest_shape_key=rest_key
 chk(m.settings.rest_shape_key==rest_key and not m.settings.use_dynamic_mesh,"rest key mapping")
 report=dict(settings=cfg,collision=cs,input_preflight=pre,records=[],stop=None,preflight_passed=False)
 samples=[]
 try:
  for f in range(1,N+1):
   sc.frame_set(f);q,st=read(o,F);p=invrot(q);samples.append(p)
   pin=float(norm(p[pins]-targets[f-1,pins]).max());tt=sc.frame_current-1+sc.frame_subframe
   rec=dict(tick=f-1,time_s=tt/FPS,pin_error=pin,native=st,gravity_input=list(sc.gravity))
   report["records"].append(rec)
   chk(sc.frame_current==f and sc.frame_subframe==0. and abs(sc.gravity[2]*SCALE+9.81)<1e-5,"clock/gravity readback")
   if f==1:chk(float(norm(p-P).max())<=2e-6,"initial output changed")
   chk(pin<=.0001,"native pin gate")
   if f>1:chk(st.get("status")==["SUCCESS"],"native solver "+str(st))
   if f==2:report["preflight_passed"]=True
 except (RuntimeError,ValueError,AssertionError) as ex:report["stop"]=str(ex)
 if samples:
  file=OUT/(name+"-raw.npz");n=len(samples)
  np.savez(file,positions=np.stack(samples),rest=R,initial=P,faces=F,edges=E,pins=pins,native_mass=np.full(len(R),MASS),ticks=np.arange(n),times=np.arange(n)/FPS,targets=targets[:n])
  report["raw_sha256"]=sha(file);report["ticks_saved"]=n
 savej(name+"-raw.json",report)
 print("ARM",name,"RAW",len(samples),"STOP",report["stop"],"PREFLIGHT",report["preflight_passed"],flush=True)
 return report

def main():
 st=time.monotonic();OUT.mkdir(exist_ok=False,parents=False)
 rep=dict(status="native independent reference only, no output declared accepted",source_sha256=sha(SCRIPT),sc1_source_sha256=sha(BASE/"sc1-selfcontact/probe_sc1.py"),source_npz_sha256=sha(REF),native_blender=list(bpy.app.version),build_hash=bpy.app.build_hash.decode(),declared=dict(fps=FPS,quality=1,time_scale=TSC,scene_g=-9.81/SCALE,mass_per_vertex_kg=MASS,total_kg=MASS*39,global_air_damping=AIR,epsilon_m=EPS,response_m=.00225,no_retry=True,gravity_preflight=True,material_equivalence=False,render=False),arms={},stop=None)
 try:
  chk(bpy.app.version==(4,3,2) and not bpy.app.online_access,"offline native 4.3.2")
  chk(sha(REF)==EXPECTED and rep["sc1_source_sha256"]=="a84bf52e4698e95912f06309116dee3845e907e315d15fcb1ace44dc25825941","source provenance")
  with np.load(REF,allow_pickle=False) as d:R,P,F,E,pins,mass=(d[k].copy() for k in ("rest","initial","faces","edges","pins","mass"))
  chk(R.shape==P.shape==(39,3) and F.shape==(48,3) and E.shape==(86,2) and np.array_equal(pins,np.arange(27)) and abs(mass.sum()-.0375)<1e-12,"exact SC1 geometry")
  targets=np.stack([driver(P,k) for k in range(N)])
  rep["mass_source"]=dict(total=float(mass.sum()),free=float(mass[27:].sum()),native_free=MASS*12)
  rep["calibration"]=calibration()["passed"]
  for name in ("OFF","ON"):
   a=arm(name,R,P,F,E,pins,targets);rep["arms"][name]={k:a[k] for k in ("preflight_passed","stop","ticks_saved","raw_sha256") if k in a}
   chk(a["preflight_passed"],name+" native pin/clock/solver preflight failed")
 except Exception as ex:
  rep["stop"]=str(ex);rep["trace"]=traceback.format_exc()
 rep["wall_s"]=time.monotonic()-st;rep["cpu_s"]=time.process_time();rep["rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 savej("native-manifest.json",rep);print("NATIVE",json.dumps(rep),flush=True)
if __name__=="__main__":main()
