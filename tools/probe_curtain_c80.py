"""C80: one fixed construction-fullness-only numerical static comparison.

Two separately declared flat material patterns, identical sampling and
S4 conservative/XPBD law, final 7 anchor world targets, full top holding.
Gravity-only 6 seconds from vertically extruded same-family isometric
headings, zero velocity, no temporary guides or gather motion. Mid-surface
chord proof is not finite-thickness contact, measured velvet, or history.
No render, no tuning, no reuse as B0 force/clock evidence.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from loomcloth import tear
from loomcloth.physics import ClothParams,compliance
from probe_b0_loomcloth import B0Cloth,ExactGraphGuard,metric
import probe_b0_loomcloth,loomcloth.physics

SOURCE_MAT="13d53cc295379dbc17f7cd9bd3417af493b94c1804550fab6ac0ce3fc642c15c"
SOURCE_BENCH={
 str(Path(probe_b0_loomcloth.__file__)): "4c572eb90614b05912a202a5dce24543ac0ae7d0aaec0c02af66fcbd56824cb7",
 str(Path(loomcloth.physics.__file__)): "0e16909251bc74da13374c8ad7d379676ee2c11d70fdff254556c48ab2a70f34",
 str(Path(tear.__file__)): "b52af0cd4ae8dfeece26953d90cde86a9dfc832516933cd784185472826e2290",
}
DX=.27; DY=.6; ROWS=31; COLS={"C20":41,"C80":61}
SPAN={"C20":(6,6,8,8,6,6),"C80":(9,9,12,12,9,9)}
SOURCE_PINS=(0,3,6,10,14,17,20)
HZ=144; END=864; TOL=1e-12; PIN_LIMIT=.0001
SETTLE_RMS=.01; SETTLE_MAX=.05; SETTLE_RANGE=.01; SETTLE_COUNT=73
# External 180 second wall limit, reserve output serialization time.
INTERNAL_SECONDS=166.
STATIONS=(0,6,15,24,30)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def norm(x):return np.linalg.norm(x,axis=-1)
def check(ok,msg):
    if not ok:raise ValueError(msg)
def params():
    return ClothParams(gravity=9.81,damping=1.3,wind=(0.,0.,0.),turbulence=0.,mass=2.5,structural=1.,
                       shear=.97,bending=.018,drag=1.1,tangent_drag=.04,seed=tear.SEED,iterations=8,substeps=1)
def make_top(anchors,counts):
    # Identical S4 angle shape family; only arc length/material count change.
    # Use exact original world endpoints, not new-width times a guessed ratio.
    points=[];info=[]
    for i,n in enumerate(counts):
        a=anchors[i,[0,2]];b=anchors[i+1,[0,2]]
        delta=b-a;ell=float(norm(delta));phi=math.atan2(delta[1],delta[0])
        w=np.cos(np.pi*(np.arange(n)+.5)/n)*(-1 if i%2 else 1)
        lo=0.;hi=(np.pi/2-abs(phi)-1e-8)/max(abs(w))
        check(0<ell<n*DX and hi>0 and DX*np.cos(hi*w).sum()<ell,"strict arc bracket")
        for _ in range(56):
            mid=.5*(lo+hi)
            if DX*np.cos(mid*w).sum()>ell:lo=mid
            else:hi=mid
        theta=phi+.5*(lo+hi)*w
        step=DX*np.column_stack([np.cos(theta),np.sin(theta)])
        xz=np.vstack([a,a+np.cumsum(step,axis=0)])
        end_error=float(norm(xz[-1]-b));check(end_error<TOL,"arc endpoint before exact snap")
        # Eliminate only floating point endpoint reconstruction error.
        xz[-1]=b
        check(np.max(abs(norm(np.diff(xz,axis=0))-DX))<TOL,"arc edge length")
        check(np.min(np.diff(xz[:,0]))>0,"strict positive projected x")
        info.append(dict(span=i,edges=n,arc_m=n*DX,chord_m=ell,max_angle_deg=float(np.max(abs(theta))*180/np.pi),
                         min_dx_m=float(np.min(np.diff(xz[:,0]))),endpoint_roundoff_m=end_error))
        points.extend(xz[:-1])
    points.append(anchors[-1,[0,2]]);xz=np.asarray(points)
    q=np.column_stack([xz[:,0],np.zeros(len(xz)),xz[:,1]])
    idx=np.r_[0,np.cumsum(counts)]
    check(np.array_equal(q[idx],anchors),"source seven anchor bytes mismatch")
    check(abs(np.ptp(q[:,0])-9.)<TOL,"source projected opening")
    return q,idx,info
def group_energy(c,p):
    # This is the declared numerical proxy potential, not true textile
    # material constants. Hard structural error is separately reported.
    out={"gravity_J":float(np.sum(c.area*c.params.mass*c.params.gravity*p[:,1]))}
    for k in ("struct","shear","bend"):
        d=np.concatenate([norm(p[pair[:,1]]-p[pair[:,0]])-L for pair,L in c.constraints[k]])
        out[k+"_error_max_m"]=float(np.max(abs(d)))
        if k!="struct":
            a=compliance(c.params.shear if k=="shear" else c.params.bending)
            out[k+"_J"]=float(.5*np.sum(d*d)/a)
    out["kinetic_J"]=float(.5*np.sum((c.area*c.params.mass)[:,None]*c.vel*c.vel))
    return out
def make(name,anchors):
    cols=COLS[name];wide=(cols-1)*DX
    head,idx,spans=make_top(anchors,SPAN[name])
    x,y=np.meshgrid((np.arange(cols)-(cols-1)/2)*DX,-np.arange(ROWS)*DY)
    rest=np.stack([x.ravel(),y.ravel(),np.zeros(x.size)],axis=1)
    initial=np.tile(head,(ROWS,1));initial[:,1]=y.ravel()
    pins=np.zeros(len(rest),bool);pins[:cols]=True
    c=B0Cloth(rest,cols,ROWS,params(),pinned=pins)
    c.pos=initial.copy();c.prev=initial.copy();c.vel[:]=0.;c.time=0.
    F=c.tris.copy();E=tear._edges(F);L=norm(rest[E[:,1]]-rest[E[:,0]]);A=tear._areas(rest,F)
    check(abs(A.sum()-wide*18.)<TOL,"flat material area")
    mass=c.area*c.params.mass
    check(abs(mass.sum()-wide*18.*2.5)<TOL,"area-lumped total mass")
    target=rest.copy();target[:cols]=head
    check(np.array_equal(c.rest,rest) and np.array_equal(c.pos,initial),"flat rest not initial posed")
    iv=group_energy(c,initial)
    check(max(iv["struct_error_max_m"],iv["shear_error_max_m"])<=TOL,"initial structural/shear isometry")
    m=metric(initial,initial,F,E,L,A)
    check(max(abs(m[k]-1.) for k in ("material_chord_edge_min_bound","material_chord_edge_max_bound","material_chord_face_min_bound","material_chord_face_max_bound","total_area_ratio"))<=TOL,"initial face/edge/area isometry")
    guard=ExactGraphGuard(F);g=guard.verify(initial,initial)
    check(g["certified"],"initial projected graph")
    uv=np.column_stack([rest[:,0]/wide+.5,-rest[:,1]/18.])
    return dict(name=name,cols=cols,c=c,rest=rest,head=head,idx=idx,spans=spans,initial=initial,guard=guard,F=F,E=E,L=L,A=A,
                mass=mass,pins=pins,target=target,uv=uv,positions=np.empty((END+1,len(rest),3)),velocities=np.empty((END+1,len(rest),3)),
                records=[],last=-1,internal_wall=0.,initial_energy=iv)
def rec(d,k,prev):
    c=d["c"];p=c.pos;v=c.vel
    check(np.isfinite(p).all() and np.isfinite(v).all(),"nonfinite state")
    m=metric(prev,p,d["F"],d["E"],d["L"],d["A"]);g=d["guard"].verify(prev,p)
    pin=float(np.max(norm(p[d["pins"]]-d["target"][d["pins"]])))
    cols=d["cols"];grid=p.reshape(ROWS,cols,3);rows_width=np.ptp(grid[:,:,0],axis=1);rows_depth=np.ptp(grid[:,:,2],axis=1)
    vn=norm(v[~d["pins"]]);fm=d["mass"][~d["pins"]]
    vmax=float(vn.max());vrms=float(np.sqrt(np.sum(fm*vn*vn)/fm.sum()))
    clockerr=abs(c.time-k/HZ)
    good=bool(m["material_gate"] and g["certified"] and pin<=PIN_LIMIT and clockerr<=1e-10)
    d["positions"][k]=p;d["velocities"][k]=v;d["last"]=k
    d["records"].append(dict(tick=k,time_s=k/HZ,internal_time_s=c.time,clock_error_s=clockerr,metric=m,graph=g,pin_error_m=pin,
                               speed_max_m_s=vmax,mass_weighted_free_speed_RMS_m_s=vrms,max_step_m=float(np.max(norm(p-prev))),
                               row_widths_m=rows_width.tolist(),row_depth_ranges_m=rows_depth.tolist(),passed=good))
    return good
def wave_stats(p):
    x=p[:,0];z=p[:,2];d=np.diff(z)
    # Resolved discrete positive peaks; no smoothing, forced extrema or
    # extrapolation. The full row width/depth profile is available.
    i=np.flatnonzero((d[:-1]>0)&(d[1:]<0))+1
    if len(i)>1:
        dx=np.diff(x[i]);vals=dict(crest_spacing_m=dx.tolist(),median_crest_spacing_m=float(np.median(dx)))
    else:vals=dict(crest_spacing_m=[],median_crest_spacing_m=None)
    return dict(crest_count=len(i),crest_material_indices=i.tolist(),projected_width_m=float(np.ptp(x)),depth_range_m=float(np.ptp(z)),**vals)
def motion(p,hz):
    if len(p)<2:return dict(samples=len(p))
    v=np.diff(p,axis=0)*hz;a=np.diff(v,axis=0)*hz;j=np.diff(a,axis=0)*hz
    stats=lambda a:dict(max=float(np.max(a)),p95=float(np.quantile(a,.95))) if len(a) else None
    return dict(samples=len(p),step_m=stats(norm(np.diff(p,axis=0))),speed_m_s=stats(norm(v)),
                accel_m_s2=stats(norm(a)),jerk_m_s3=stats(norm(j)))
def finish(d,out):
    c=d["c"];last=d["last"];rr=d["records"];p=d["positions"][:last+1];v=d["velocities"][:last+1]
    complete=(last==END);tail=rr[-SETTLE_COUNT:]
    settle=None
    if complete:
        maxrms=max(r["mass_weighted_free_speed_RMS_m_s"] for r in tail);maxspeed=max(r["speed_max_m_s"] for r in tail)
        width=float(np.max(np.ptp(np.asarray([r["row_widths_m"] for r in tail]),axis=0)))
        depth=float(np.max(np.ptp(np.asarray([r["row_depth_ranges_m"] for r in tail]),axis=0)))
        settle=dict(ticks=[tail[0]["tick"],tail[-1]["tick"]],max_mass_weighted_free_speed_RMS_m_s=maxrms,
                    max_free_speed_m_s=maxspeed,max_station_width_range_m=width,max_station_depth_range_m=depth,
                    passed=bool(maxrms<=SETTLE_RMS and maxspeed<=SETTLE_MAX and width<=SETTLE_RANGE and depth<=SETTLE_RANGE))
    # Save all computed states, never fabricated frames or missing ticks.
    target=out/(d["name"]+"-actual.npz")
    np.savez(target,positions=p,velocities=v,rest=d["rest"],initial_pos=d["initial"],mass=d["mass"],faces=d["F"],edges=d["E"],
             uv=d["uv"],pinned=np.flatnonzero(d["pins"]),original_anchor_indices=d["idx"],heading_world=d["head"],ticks=np.arange(last+1),
             display_ticks=np.arange(0,last+1,6))
    stations={}
    if len(p):
        for k in (0,last):
            q=p[k].reshape(ROWS,d["cols"],3)
            stations[str(k)]={str(i):wave_stats(q[i]) for i in STATIONS}
    return dict(actual_internal_tick_count=last+1,completed=complete,all_geometry_clock_pass=bool(rr and all(r["passed"] for r in rr)),
                static_settle=settle,records=rr,flat_rest_width_m=(d["cols"]-1)*DX,flat_area_m2=float(d["A"].sum()),total_mass_kg=float(d["mass"].sum()),
                free_mass_kg=float(d["mass"][~d["pins"]].sum()),vertices=len(d["rest"]),faces=len(d["F"]),anchor_indices=d["idx"].tolist(),
                top_spans=d["spans"],initial_energy=d["initial_energy"],final_energy=group_energy(c,c.pos),
                stations=stations,display_motion=motion(p[::6],24),internal_motion=motion(p,HZ),
                simulation_and_audit_wall_s=d["internal_wall"],actual_sha256=sha(target),
                material_bounds=dict(edge_min=min(r["metric"]["material_chord_edge_min_bound"] for r in rr),
                    edge_max=max(r["metric"]["material_chord_edge_max_bound"] for r in rr),
                    face_min=min(r["metric"]["material_chord_face_min_bound"] for r in rr),
                    face_max=max(r["metric"]["material_chord_face_max_bound"] for r in rr),
                    total_min=min(r["metric"]["total_area_ratio"] for r in rr),
                    total_max=max(r["metric"]["total_area_ratio"] for r in rr)))
def run(source,out):
    start=time.monotonic();cpu=time.process_time()
    check(sha(source)==SOURCE_MAT,"actual S4 source material mismatch")
    for path,h in SOURCE_BENCH.items():check(sha(path)==h,"existing bench source mismatch: "+path)
    with np.load(source,allow_pickle=False) as z:
        check(tuple(z["original7"])==SOURCE_PINS,"actual anchor source indices")
        anchors=z["heading_targets"][288,np.asarray(SOURCE_PINS)].copy()
        check(np.array_equal(anchors,z["heading_targets"][576,np.asarray(SOURCE_PINS)]) and np.array_equal(anchors,z["heading_targets"][864,np.asarray(SOURCE_PINS)]),"actual S4 support not fixed")
    out.mkdir(parents=True,exist_ok=False)
    ds=[];status=None;results={}
    try:
        for name in ("C20","C80"):
            d=make(name,anchors);ds.append(d)
            check(rec(d,0,d["initial"]),name+": initial source gate")
        for k in range(1,END+1):
            if time.monotonic()-start>=INTERNAL_SECONDS:status="predeclared numerical wall cap; time remaining reserved for evidence";break
            gates=[]
            for d in ds:
                t=time.monotonic()
                c=d["c"];prev=c.pos.copy()
                c.advance(1/HZ,d["target"],(0.,0.,0.))
                gates.append(rec(d,k,prev))
                d["internal_wall"]+=time.monotonic()-t
            if k%144==0:
                print("ACTUAL_TICK",k,"wall",time.monotonic()-start,"RMS",[d["records"][-1]["mass_weighted_free_speed_RMS_m_s"] for d in ds],flush=True)
            if not all(gates):
                status="first old gate failure at matched tick "+str(k)+": "+str([(d["name"],r) for d,r in zip(ds,gates,strict=True) if not r]);break
    except (RuntimeError,ValueError,FloatingPointError) as ex:
        status="fail-closed: "+str(ex)
    for d in ds:
        if d["last"]>=0:results[d["name"]]=finish(d,out)
    numerical=bool(status is None and len(results)==2 and all(r["completed"] and r["all_geometry_clock_pass"] and r["static_settle"]["passed"] for r in results.values()))
    if status is None and not numerical:status="terminal static settle or complete geometry gate failed"
    report=dict(status="STATIC NUMERIC COMPARISON ONLY; FINITE THICKNESS/ART/REAL MATERIAL/HISTORICAL HOLD",numerical_pass=numerical,stop_reason=status,
                source_material_sha256=SOURCE_MAT,bench_sha256=SOURCE_BENCH,source_script_sha256=sha(Path(__file__)),source_anchors_world=anchors.tolist(),
                declared=dict(sole_factor="flat material construction fullness20% versus80%; area-density/gravity unchanged, hence mass changes",
                              dx_m=DX,dy_m=DY,cols=COLS,spans=SPAN,height_m=18.,opening_m=9.,params=vars(params()),hz=HZ,duration_s=6.,
                              initialized="exact extruded isometric final heading, zero velocity, original flat rest, no gathering/guide",
                              thickness_contact="HOLD: only exact projected linear-chord mid-surface graph proof",
                              terminal_window_ticks=SETTLE_COUNT,terminal_speed_rms_limit_m_s=SETTLE_RMS,terminal_speed_max_m_s=SETTLE_MAX,
                              terminal_row_width_depth_range_limit_m=SETTLE_RANGE,wall_limit_s=180.,internal_compute_cap_s=INTERNAL_SECONDS,
                              no_render=True,no_retune=True,no_new_dependencies=True),
                cases=results,wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(json.dumps({**{k:report[k] for k in ("status","numerical_pass","stop_reason","wall_s","cpu_s","maxrss_KiB","source_script_sha256")},
                     "cases":{k:{a:b for a,b in r.items() if a!="records"} for k,r in results.items()}},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)

