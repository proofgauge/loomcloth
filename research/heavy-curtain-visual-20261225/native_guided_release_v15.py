"""V15 actual native guided pull then sequential seam-support release sample.
Same V13 two panels and solver. Each paired seam row is briefly guided
outward by a real moving shape-key pin target, then fully released.
This is externally directed support release, not measured textile tearing.
Physical coupon height2.4m, overall width1.2m, display scale7.5 only.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,time,sys
import numpy as np
import bpy
FPS=24;T=48;NC=13;NR=17;SCALE=7.5;SIGMA=2.5;G_SCALE=.576
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def norm(x):return np.linalg.norm(x,axis=-1)
def area(p,F):
    a,b,c=p[F].transpose(1,0,2);return .5*norm(np.cross(b-a,c-a))
def to_b(p):return p[:,[0,2,1]]*np.array([1.,-1.,1.])
def from_b(p):return p[:,[0,2,1]]*np.array([1.,1.,-1.])
def setup_arrays():
    R=[];C=[];UV=[];F=[];B=[];reg=[];seam=[];pins=[]
    v=np.linspace(0,1,NR);u=np.linspace(0,1,NC)
    for side in [0,1]:
        offset=side*NR*NC;ids=offset+np.arange(NR*NC).reshape(NR,NC);reg.append(ids)
        if side==0:
            x=np.linspace(-.6,-.035,NC);xc=np.linspace(-.6,-.007,NC)
            zz=np.interp(u,[0,.19,.46,.72,1],[0,.028,-.016,.036,0]);uvx=u*.5;seam.append(ids[:,-1]);pins.extend(ids[0,[0,4,8]])
        else:
            x=np.linspace(.035,.6,NC);xc=np.linspace(.007,.6,NC)
            zz=np.interp(u,[0,.25,.53,.81,1],[0,-.019,.040,-.013,0]);uvx=.5+u*.5;seam.append(ids[:,0]);pins.extend(ids[0,[4,8,12]])
        for h in v:
            z=zz*(.85+.15*h);y=np.full(NC,-2.4*h)
            R.extend(np.column_stack((x,y,z)));C.extend(np.column_stack((xc,y,z)));UV.extend(np.column_stack((uvx,np.full(NC,h))))
        fb=[]
        for r in range(NR-1):
            for c in range(NC-1):
                a,b,k,d=ids[r,c],ids[r+1,c],ids[r,c+1],ids[r+1,c+1];fb.extend(((a,b,k),(k,b,d)))
        F.extend(fb)
        B.append(np.r_[ids[0],ids[1:,-1],ids[-1,-2::-1],ids[-2:0:-1,0]])
    return np.asarray(R,float),np.asarray(C,float),np.asarray(UV,float),np.asarray(F,np.int64),np.asarray(reg),np.asarray(seam),np.asarray(pins,np.int64),B
def projected(P,F,bnd):
    a,b,c=P[F,:2].transpose(1,0,2);s=b-a;q=c-a;ar=s[:,0]*q[:,1]-s[:,1]*q[:,0]
    xy=P[bnd,:2];end=np.roll(xy,-1,axis=0);i,j=np.triu_indices(len(xy),1)
    take=(j!=i+1)&~((i==0)&(j==len(xy)-1));i=i[take];j=j[take]
    a,b=xy[i],end[i];c,d=xy[j],end[j];cross=lambda u,v:u[:,0]*v[:,1]-u[:,1]*v[:,0]
    broad=np.all(np.maximum(np.minimum(a,b),np.minimum(c,d))<=np.minimum(np.maximum(a,b),np.maximum(c,d)),axis=1)
    hit=broad&(cross(b-a,c-a)*cross(b-a,d-a)<=0)&(cross(d-c,a-c)*cross(d-c,b-c)<=0)
    return float(ar.min()),int(hit.sum())
def closed(P,F,uv):
    n=len(P);di=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]));_,ix,ct=np.unique(np.sort(di,axis=1),axis=0,return_inverse=True,return_counts=True)
    a,b=di[ct[ix]==1].T;assert np.all((ct==1)|(ct==2))
    cap=np.stack((np.column_stack((b,a,a+n)),np.column_stack((b,a+n,b+n))),axis=1).reshape(-1,3)
    return np.vstack((P+[0,0,.006],P-[0,0,.006]))*SCALE,np.vstack((F,F[:,::-1]+n,cap)),np.tile(uv,(2,1))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args(sys.argv[sys.argv.index('--')+1:])
    assert bpy.app.version==(4,3,2) and not bpy.app.online_access
    a.output.mkdir(parents=True,exist_ok=False);st=time.monotonic()
    rest,initial,uv,F,reg,seams,pins,bnd=setup_arrays();assert rest.shape==(442,3)
    start=5+np.rint(1.5*np.arange(NR)).astype(int);release=start+6;assert release[-1]<T-2
    pull_m=.075;pull_duration=5
    def pull_fraction(k):
        u=np.clip((k-start)/pull_duration,0.,1.);return u*u*(3.-2.*u)
    def target(k):
        out=initial.copy();q=pull_fraction(k)*pull_m
        out[seams[0],0]-=q;out[seams[1],0]+=q
        return out
    A=area(rest,F);E=np.unique(np.sort(np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0);ei,ej=E.T;L0=norm(rest[ei]-rest[ej])
    bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;sc.render.fps=FPS;sc.render.fps_base=1.;sc.frame_start=1;sc.frame_end=T;sc.gravity=(0,0,-9.81/G_SCALE);sc.use_gravity=True;sc.render.threads_mode='FIXED';sc.render.threads=1
    mesh=bpy.data.meshes.new('Two presplit panels natural rest');mesh.from_pydata(to_b(rest).tolist(),[],F.tolist());mesh.update();ob=bpy.data.objects.new('Two actual native panels',mesh);sc.collection.objects.link(ob);bpy.context.view_layer.objects.active=ob;ob.select_set(True)
    basis=ob.shape_key_add(name='Natural narrower rest');closedkey=ob.shape_key_add(name='Initial modest transverse preload')
    for i,p in enumerate(to_b(initial)):closedkey.data[i].co=p
    closedkey.value=1.
    # Actual per-row shape keys modify only the evaluated pin targets.
    # Each additive shape starts from the unmoved natural rest basis.
    for r in range(NR):
        key=ob.shape_key_add(name=f'Pull target row {r:02d}',from_mix=False)
        for i,p in enumerate(to_b(rest)):key.data[i].co=p
        key.data[int(seams[0,r])].co.x-=pull_m
        key.data[int(seams[1,r])].co.x+=pull_m
        for k in range(T):
            key.value=float(pull_fraction(k)[r]);key.keyframe_insert(data_path='value',frame=k+1)
    for fc in ob.data.shape_keys.animation_data.action.fcurves:
        for kp in fc.keyframe_points:kp.interpolation='LINEAR'
    vg=ob.vertex_groups.new(name='Temporary seam + permanent supports');vg.add(np.r_[pins,seams.ravel()].tolist(),1.,'REPLACE')
    # One animated modifier per seam pair. A minus B, B selected.
    # Group member weights are never edited during the actual simulation.
    for r in range(NR):
        g=ob.vertex_groups.new(name=f'Pair {r:02d}');g.add(seams[:,r].tolist(),1.,'REPLACE')
        m=ob.modifiers.new(f'Release row {r:02d}','VERTEX_WEIGHT_MIX');m.vertex_group_a=vg.name;m.vertex_group_b=g.name;m.default_weight_a=0.;m.default_weight_b=0.;m.mix_mode='SUB';m.mix_set='B'
        m.mask_constant=0.;m.keyframe_insert(data_path='mask_constant',frame=1);m.keyframe_insert(data_path='mask_constant',frame=int(release[r]))
        m.mask_constant=1.;m.keyframe_insert(data_path='mask_constant',frame=int(release[r]+1));m.keyframe_insert(data_path='mask_constant',frame=T)
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points:kp.interpolation='LINEAR'
    def evaluated():
        dg=bpy.context.evaluated_depsgraph_get();o=ob.evaluated_get(dg);me=o.to_mesh()
        try:
            co=np.empty(3*len(rest),np.float32);me.vertices.foreach_get('co',co);p=from_b(co.reshape(-1,3).astype(float))
            weights=np.zeros(len(rest))
            for vertex in me.vertices:
                for g in vertex.groups:
                    if g.group==vg.index:weights[vertex.index]=g.weight
            af=np.asarray([tuple(x.vertices) for x in me.polygons],np.int64)
        finally:o.to_mesh_clear()
        assert p.shape==rest.shape and np.array_equal(F,af) and np.isfinite(p).all() and np.isfinite(weights).all()
        return p,weights
    def expected(k):
        w=np.zeros(len(rest));w[pins]=1.;w[seams[:,release>k].ravel()]=1.;return w
    pre=[]
    for k in [0,24,47]:
        sc.frame_set(k+1);p,w=evaluated();want=expected(k);err=float(abs(w-want).max());pe=float(abs(p-target(k)).max())
        pre.append(dict(frame=k,weight_max_error=err,actual_target_max_error_m=pe,active_pairs=int((release>k).sum()),pull_started_rows=int((start<=k).sum())))
        assert err<1e-6 and pe<1e-6,'pre-cloth animated release weights/shape not effective'
    (a.output/'preflight.json').write_text(json.dumps(pre,indent=2)+'\n')
    sc.frame_set(1);m=ob.modifiers.new('Native gravity and self contact','CLOTH');s=m.settings
    settings=dict(quality=6,mass=SIGMA*float(A.sum())/len(rest),air_damping=3.,tension_stiffness=3000.,compression_stiffness=1000.,shear_stiffness=1500.,bending_model='ANGULAR',bending_stiffness=.2,tension_damping=5.,compression_damping=5.,shear_damping=5.,bending_damping=.5,use_dynamic_mesh=False,pin_stiffness=1.)
    for z,x in settings.items():setattr(s,z,x)
    s.vertex_group_mass=vg.name;s.rest_shape_key=basis;c=m.collision_settings;c.use_self_collision=True;c.self_distance_min=.004;c.collision_quality=3;c.self_friction=5.;m.point_cache.frame_start=1;m.point_cache.frame_end=T
    samples=[];weights=[];rows=[];first_fail=None
    for k in range(T):
        sc.frame_set(k+1);p,w=evaluated();want=expected(k);err=float(abs(w-want).max())
        pinned=np.r_[pins,seams[:,release>k].ravel()]
        pin=float(norm(p[pinned]-target(k)[pinned]).max());gap=p[seams[1],0]-p[seams[0],0]
        min0,c0=projected(p,F[:len(F)//2],bnd[0]);min1,c1=projected(p,F[len(F)//2:],bnd[1])
        separation=float(p[reg[1],0].min()-p[reg[0],0].max())
        rat=norm(p[ei]-p[ej])/L0
        rr=dict(frame=k,time_s=k/FPS,released_rows=int((release<=k).sum()),pull_started_rows=int((start<=k).sum()),weight_max_error=err,pin_max_m=pin,top_gap_m=float(gap[0]),bottom_gap_m=float(gap[-1]),max_gap_m=float(gap.max()),min_gap_m=float(gap.min()),global_projected_separation_m=separation,min_projected_twice_area=min(min0,min1),own_boundary_crossing_or_touch=c0+c1,edge_ratio_min=float(rat.min()),edge_ratio_max=float(rat.max()),max_frame_step_m=float(norm(p-samples[-1]).max()) if samples else 0.)
        rows.append(rr);samples.append(p);weights.append(w)
        if k in [0,5,12,24,35,47]:print('FRAME',json.dumps(rr),flush=True)
        if err>=1e-6 or pin>.002 or separation<0 or min(min0,min1)<=0 or c0+c1 or gap.min()<0:
            first_fail=k;print('HOLD',json.dumps(rr),flush=True);break
    samples=np.asarray(samples);weights=np.asarray(weights)
    np.savez(a.output/'native-states.npz',positions=samples,rest=rest,initial=initial,faces=F,uv=uv,pins=pins,seams=seams,release_frames=release,pull_start_frames=start,pull_targets=np.asarray([target(k) for k in range(len(samples))]),weights=weights,frame_indices=np.arange(len(samples)),fps=FPS)
    ii=np.unique(np.array([0,min(24,len(samples)-1),len(samples)-1]));allgraph=first_fail is None and len(samples)==T
    pp=[]
    for k in ii:
        if allgraph:q,ff,uu=closed(samples[k],F,uv)
        else:q,ff,uu=samples[k]*SCALE,F,uv
        pp.append(q)
    preview=a.output/'preview-poses.npz';np.savez(preview,positions=np.asarray(pp),faces=ff,uv=uu,frame_indices=ii,support_indices=pins)
    # Effective release must produce actual free-node motion, not
    # merely evaluated data-group changes. The visible opening remains
    # a result to inspect; no guaranteed fracture or elastic accuracy.
    response=float(norm(samples[-1,seams.ravel()]-initial[seams.ravel()]).max())
    released_responses=[]
    for r,k in enumerate(release):
        if k<len(samples):
            v=samples[k:,seams[:,r]]-samples[k-1,seams[:,r]]
            released_responses.append(dict(row=r,release_frame=int(k),max_free_change_m=float(norm(v).max()),final_free_change_m=float(norm(v[-1]).max()),last_held_gap_m=float(samples[k-1,seams[1,r],0]-samples[k-1,seams[0,r],0]),final_gap_m=float(samples[-1,seams[1,r],0]-samples[-1,seams[0,r],0])))
    max_free=max((x['max_free_change_m'] for x in released_responses),default=0.)
    report=dict(scope='actual small native previously presplit supported two-panel coupon; top-to-bottom moving pin target then animated seam pin release; external authored pull, not physical fracture, not full curtain, authored material; display scale7.5',physical_size_m=[1.2,2.4],display_scale=SCALE,physical_initial_seam_gap_m=.014,physical_natural_rest_gap_m=.070,initial_transverse_preload_ratio=.593/.565,frames=len(samples),requested_frames=T,release_display_frames=release.tolist(),pull_started_display_frames=start.tolist(),pull_duration_display_frames=pull_duration,per_side_target_offset_m=pull_m,preflight=pre,settings={z:getattr(s,z) for z in settings},native_self_collision=True,self_distance_m=float(c.self_distance_min),mass_area_ours_kg_m2=SIGMA,material_rest_area_m2=float(A.sum()),total_mass_ours_kg=float(A.sum()*SIGMA),gravity_scene_input=float(sc.gravity[2]),prior_calibration_scale=G_SCALE,actual_response_m=response,max_post_release_free_change_m=max_free,released_row_responses=released_responses,first_failed_frame=first_fail,all_sampled_graph_disjoint=allgraph,preview_representation='closed .012m nominal world-Z actual sample shell displayed 7.5x' if allgraph else 'thin diagnostic HOLD after first graph/weight/pin failure',preview_sha256=sha(preview),native_states_sha256=sha(a.output/'native-states.npz'),records=rows,elapsed_s=time.monotonic()-st)
    (a.output/'evidence.json').write_text(json.dumps(report,indent=2)+'\n');print('DONE',json.dumps({x:report[x] for x in ['preview_sha256','frames','first_failed_frame','all_sampled_graph_disjoint','actual_response_m','max_post_release_free_change_m','elapsed_s']}),flush=True)
if __name__=='__main__':main()
