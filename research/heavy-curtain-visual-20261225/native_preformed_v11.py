"""Short native Blender gravity-hanging visual sample from a preformed sculpt.
One prior V8 hand-shaped rest reduced to 41x31 material grid; actual solver
with irregular fixed top attachments, no tear/wind, fabricated material
properties explicitly not historical. One actual final ordinary pose only.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,math,time,sys
import numpy as np
import bpy
SOURCE='854e5d415e6af14acf8613d7cbe12d4eabad4929f4b6708b2b3274be67ec836d'
FPS=24;N=31;NC=41;NR=31;UNIT_SCALE=.576;SIGMA=2.5
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def norm(x):return np.linalg.norm(x,axis=-1)
def area(p,F):
    a,b,c=p[F].transpose(1,0,2);return .5*norm(np.cross(b-a,c-a))
def original_to_blender(p):return p[:,[0,2,1]]*np.array([1.,-1.,1.])
def blender_to_original(p):return p[:,[0,2,1]]*np.array([1.,1.,-1.])
def check_projected(P,F,bnd):
    a,b,c=P[F,:2].transpose(1,0,2);s=b-a;q=c-a
    signed=s[:,0]*q[:,1]-s[:,1]*q[:,0]
    xy=P[bnd,:2];ends=np.roll(xy,-1,axis=0);i,j=np.triu_indices(len(xy),1)
    ok=(j!=i+1)&~((i==0)&(j==len(xy)-1));i=i[ok];j=j[ok]
    a,b=xy[i],ends[i];c,d=xy[j],ends[j]
    cross=lambda u,v:u[:,0]*v[:,1]-u[:,1]*v[:,0]
    a0=cross(b-a,c-a);a1=cross(b-a,d-a);b0=cross(d-c,a-c);b1=cross(d-c,b-c)
    broad=np.all(np.maximum(np.minimum(a,b),np.minimum(c,d))<=np.minimum(np.maximum(a,b),np.maximum(c,d)),axis=1)
    hit=broad&(a0*a1<=0)&(b0*b1<=0)
    return float(signed.min()),int(hit.sum())
def closed_shell(p,F,uv):
    n=len(p);directed=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]));_,ix,ct=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
    boundary=directed[ct[ix]==1];assert np.all((ct==1)|(ct==2))
    a,b=boundary.T;caps=np.stack((np.column_stack((b,a,a+n)),np.column_stack((b,a+n,b+n))),axis=1).reshape(-1,3)
    return np.vstack((p+[0,0,.045],p-[0,0,.045])),np.vstack((F,F[:,::-1]+n,caps)),np.tile(uv,(2,1))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--static',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args(sys.argv[sys.argv.index('--')+1:])
    assert bpy.app.version==(4,3,2) and not bpy.app.online_access and sha(a.static)==SOURCE
    a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    d=np.load(a.static,allow_pickle=False);assert np.array_equal(d['frame_indices'],[0])
    reg=np.arange(61*121).reshape(61,121)[::2,::3]
    rest=d['positions'][0,reg.ravel()];uv=d['uv'][reg.ravel()];assert rest.shape==(1271,3)
    ii=np.arange(NR*NC).reshape(NR,NC);F=[]
    for r in range(NR-1):
        for c in range(NC-1):
            a0,b,c0,d0=ii[r,c],ii[r+1,c],ii[r,c+1],ii[r+1,c+1]
            F.extend(((a0,b,c0),(c0,b,d0)))
    F=np.array(F,np.int64);bnd=np.r_[ii[0],ii[1:,-1],ii[-1,-2::-1],ii[-2:0:-1,0]]
    pins=np.array([0,4,9,14,20,26,31,36,40],np.int64)
    E=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0);j,k=E.T
    A0=area(rest,F);L0=norm(rest[j]-rest[k]);assert np.min(A0)>0 and np.min(L0)>0
    bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene
    scene.render.fps=FPS;scene.render.fps_base=1.;scene.frame_start=1;scene.frame_end=N
    scene.gravity=(0,0,-9.81/UNIT_SCALE);scene.use_gravity=True
    scene.render.threads_mode='FIXED';scene.render.threads=1
    mesh=bpy.data.meshes.new('Actual preformed sculpt rest');mesh.from_pydata(original_to_blender(rest).tolist(),[],F.tolist());mesh.update()
    o=bpy.data.objects.new('Native cloth hanging from unequal pins',mesh);scene.collection.objects.link(o);bpy.context.view_layer.objects.active=o;o.select_set(True)
    basis=o.shape_key_add(name='Preformed sculpt rest')
    vg=o.vertex_groups.new(name='Nine fixed uneven attachments');vg.add(pins.tolist(),1.,'REPLACE')
    m=o.modifiers.new('One native CPU cloth relaxation','CLOTH');s=m.settings
    settings=dict(quality=6,mass=SIGMA*float(A0.sum())/len(rest),air_damping=3.,tension_stiffness=3000.,compression_stiffness=1000.,shear_stiffness=1500.,bending_model='ANGULAR',bending_stiffness=.2,tension_damping=5.,compression_damping=5.,shear_damping=5.,bending_damping=.5,use_dynamic_mesh=False,pin_stiffness=1.)
    for k0,x in settings.items():setattr(s,k0,x)
    s.vertex_group_mass=vg.name;s.rest_shape_key=basis
    c=m.collision_settings;c.use_self_collision=True;c.self_distance_min=.02;c.collision_quality=3;c.self_friction=5.
    m.point_cache.frame_start=1;m.point_cache.frame_end=N
    samples=[];rows=[]
    for f in range(1,N+1):
        scene.frame_set(f);dg=bpy.context.evaluated_depsgraph_get();ob=o.evaluated_get(dg);me=ob.to_mesh()
        try:
            co=np.empty(3*len(rest),np.float32);me.vertices.foreach_get('co',co)
            p=blender_to_original(co.reshape(-1,3).astype(float));af=np.asarray([tuple(x.vertices) for x in me.polygons],np.int64)
        finally:ob.to_mesh_clear()
        assert p.shape==rest.shape and np.array_equal(af,F) and np.isfinite(p).all(),'valid actual native state'
        er=norm(p[j]-p[k])/L0;ar=area(p,F)/A0;minimum,cross=check_projected(p,F,bnd)
        rows.append(dict(frame=f-1,time_s=(f-1)/FPS,pin_max_m=float(norm(p[pins]-rest[pins]).max()),edge_ratio_min=float(er.min()),edge_ratio_max=float(er.max()),area_ratio_min=float(ar.min()),area_ratio_max=float(ar.max()),total_area_ratio=float(np.dot(ar,A0)/A0.sum()),min_projected_twice_area=minimum,boundary_crossing_or_touch=cross,depth_range_m=float(np.ptp(p[:,2])),hem_height_range_m=float(np.ptp(p[-NC:,1])),peak_step_m=float(norm(p-samples[-1]).max()) if samples else 0.))
        samples.append(p)
        if f in (1,7,13,19,25,31):print('FRAME',json.dumps(rows[-1]),flush=True)
    samples=np.asarray(samples);np.savez(a.output/'states.npz',positions=samples,rest=rest,faces=F,uv=uv,pins=pins,frame_indices=np.arange(N),fps=FPS)
    graph_ok=all(x['min_projected_twice_area']>0 and x['boundary_crossing_or_touch']==0 for x in rows)
    actual_pin=max(x['pin_max_m'] for x in rows)
    # Thick render only when each sampled XY mesh remains an injective
    # graph. Native cloth is a midsurface with numerical .02m contact;
    # unknown in-between solver motion is not certified.
    if graph_ok:
        pp,ff,uu=closed_shell(samples[-1],F,uv);representation='actual native final sampled geometry, closed nominal world-Z 90mm shell'
    else:
        pp,ff,uu=samples[-1],F,uv;representation='HOLD: native final midsurface ONLY, thick shell not made because projected chart gate failed'
    preview=a.output/'preview-poses.npz';np.savez(preview,positions=pp[None],faces=ff,uv=uu,frame_indices=np.array([30]),support_indices=pins)
    report=dict(scope='one short native preformed gravity-hang ordinary sample; no tear, no wind, no real fabric property or continuous contact claim',source_sha256=SOURCE,source_v8_preview_geometry=sha(a.static),vertices=len(rest),faces=len(F),pins=pins.tolist(),gravity_scene_input=scene.gravity[2],previous_solver_calibration_scale=UNIT_SCALE,mass_area_ours_kg_m2=SIGMA,rest_area_m2=float(A0.sum()),total_mass_ours_kg=float(A0.sum()*SIGMA),settings={k:getattr(s,k) for k in settings},self_collision_enabled=bool(c.use_self_collision),native_self_distance_m=float(c.self_distance_min),sampled_pose_graph_ok=graph_ok,pin_max_m=actual_pin,representation=representation,preview_sha256=sha(preview),states_sha256=sha(a.output/'states.npz'),frames=rows,elapsed_s=time.monotonic()-started)
    (a.output/'evidence.json').write_text(json.dumps(report,indent=2)+'\n');print('DONE',json.dumps({x:report[x] for x in ('preview_sha256','sampled_pose_graph_ok','pin_max_m','representation','elapsed_s')}),flush=True)
if __name__=='__main__':main()
