"""S4 research-only top-heading comparison, ordinary uncut thin curtain.
Same flat pattern, mass, flat-bend XPBD and force as B0 S2.
Only the boundary changes: a continuous idealized top-row heading
follows an isometric material arc into the 9 m projected width over 2 s.
No full-height preform, guide, row constraints, or rest reset. Real
sewing/tape/contact, historical authenticity, physical wind are not claimed.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from PIL import Image
from loomcloth import tear
from loomcloth.physics import ClothParams
from loomcloth.render import vertex_normals
from probe_b0_loomcloth import (
    B0Cloth,ExactGraphGuard,metric,target,pulse,COLS,ROWS,FPS,HZ,END,FRAMES,PINS,PULSE_START,SAMPLE_INDICES
)
from probe_s3_predrape import sha,digest_constraints,summarize,clock_stats,energy_window,statistics
GATHER_END=2*HZ
def build_arc(rest,pin):
    """Only a 1D top heading. Set final original seven support endpoints
    with equal material edge lengths and positive X. No geometry below
    the top row constructed by this function.
    """
    fixed=target(rest,GATHER_END,pin)
    edges=np.diff(rest[:COLS,0]);angles=np.empty(COLS-1);details=[]
    for span,(i,j) in enumerate(zip(pin[:-1],pin[1:],strict=True)):
        n=j-i;L=float(edges[i])
        assert np.max(abs(edges[i:j]-L))<1e-12
        a=fixed[i,[0,2]];b=fixed[j,[0,2]];d=b-a;D=float(np.linalg.norm(d))
        phi=math.atan2(d[1],d[0]);w=np.cos(np.pi*(np.arange(n)+.5)/n)*(-1 if span%2 else 1)
        lo=0.;hi=(math.pi/2-abs(phi)-1e-8)/max(abs(w))
        assert 0<D<n*L and L*np.cos(hi*w).sum()<D
        for _ in range(56):
            mid=(lo+hi)*.5
            if L*np.cos(mid*w).sum()>D:lo=mid
            else:hi=mid
        angle=phi+((lo+hi)*.5)*w
        angles[i:j]=angle
        assert np.max(abs(angle))<math.pi/2
        details.append(dict(start=int(i),end=int(j),arc_m=float(sum(edges[i:j])),target_chord_m=D,
                            maximum_abs_angle_rad=float(np.max(abs(angle)))))
    return edges,angles,fixed,details
def heading(rest,edges,ang,k):
    f=min(1.,k/GATHER_END);u=f*f*(3.-2.*f)
    a=u*ang
    pair=np.column_stack([edges*np.cos(a),edges*np.sin(a)])
    points=np.vstack([np.zeros(2),np.cumsum(pair,axis=0)])
    points[:,0]-=.5*points[-1,0]
    t=rest.copy();t[:COLS,0]=points[:,0];t[:COLS,2]=points[:,1]
    if k==0:t[:COLS]=rest[:COLS]  # exact original t=0 only
    return t
def preflight(rest,pi,edges,ang,fixed):
    hs=np.asarray([heading(rest,edges,ang,k)[:COLS] for k in range(GATHER_END+1)])
    dx=np.diff(hs[:,:,0],axis=1);width=np.ptp(hs[:,:,0],axis=1)
    L=tear._norm(np.diff(hs,axis=1));r=L/edges
    a=np.diff(hs[:-1],axis=1);b=np.diff(hs[1:],axis=1);d=b-a;dd=np.sum(d*d,axis=2)
    t=np.clip(np.divide(-np.sum(a*d,axis=2),dd,out=np.zeros_like(dd),where=dd>0),0.,1.)
    min_chord=(tear._norm(a+t[:,:,None]*d)/edges).min()
    fixed_err=float(np.max(abs(hs[-1,pi]-fixed[pi])))
    assert np.max(abs(r-1))<=1e-12 and min_chord>=.92 and r.max()<=1.08
    assert np.min(dx)>0 and np.all(np.diff(width)<=1e-12)
    assert abs(width[-1]-9.)<=1e-12 and fixed_err<=1e-12
    v=np.diff(hs,axis=0)*HZ
    return dict(tick_count=len(hs),rest_edge_ratio_min=float(r.min()),rest_edge_ratio_max=float(r.max()),
                heading_chord_min_ratio=float(min_chord),min_horizontal_edge_step_m=float(dx.min()),
                width_start_m=float(width[0]),width_end_m=float(width[-1]),max_final_original_7pin_error_m=fixed_err,
                max_heading_speed_m_s=float(tear._norm(v).max()),
                first_tick_heading_speed_max=float(tear._norm(v[0]).max()),
                final_tick_heading_speed_max=float(tear._norm(v[-1]).max()))
def rec(c,guard,k,old,F,E,L,A,value,head):
    p=c.pos;assert np.isfinite(p).all() and np.isfinite(c.vel).all()
    r=metric(old,p,F,E,L,A);graph=guard.verify(old,p)
    pe=float(tear._norm(p[c.pinned]-head[c.pinned]).max())
    r.update(tick=k,time_s=k/HZ,pin_error_m=pe,pin_pass=pe<=.0001,exact_linear_projected_graph=graph,
             external_depth_acceleration_previous_m_s2=value,
             max_step_m=float(tear._norm(p-old).max()),speed_max_m_s=float(tear._norm(c.vel).max()),
             speed_p95_m_s=float(np.quantile(tear._norm(c.vel),.95)),
             hem_depth_mean_m=float(np.mean(p[-COLS:,2])),mean_depth_m=float(np.mean(p[:,2])),
             top_sag_m=float(-p[:COLS,1].min()),hem_height_range_m=float(np.ptp(p[-COLS:,1])),
             fold_vertical_station_depth_ranges_m=[float(np.ptp(p.reshape(ROWS,COLS,3)[i,:,2])) for i in (6,15,24)],
             fold_vertical_station_widths_m=[float(np.ptp(p.reshape(ROWS,COLS,3)[i,:,0])) for i in (6,15,24)],
             depth_range_m=float(np.ptp(p[:,2])))
    return r
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--b0-material",type=Path,required=True);ap.add_argument("--b0-data",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    with np.load(args.b0_material,allow_pickle=False) as data:
        rest=data["rest"].copy();F=data["faces"].copy();p7=data["pins"].copy()
        uv=data["uv"].copy();mass=data["mass"].copy();E=data["edges"].copy()
    assert rest.shape==(651,3) and F.shape==(1200,3) and tuple(p7)==PINS
    pins=np.zeros(len(rest),bool);pins[:COLS]=True
    pins7=np.zeros(len(rest),bool);pins7[p7]=True
    prm=ClothParams(gravity=9.81,damping=1.3,wind=(0.,0.,0.),turbulence=0.,mass=2.5,structural=1.,
                    shear=.97,bending=.018,drag=1.1,tangent_drag=.04,seed=tear.SEED,iterations=8,substeps=1)
    c=B0Cloth(rest,COLS,ROWS,prm,pinned=pins);base=B0Cloth(rest,COLS,ROWS,prm,pinned=pins7)
    cd=digest_constraints(c);assert cd==digest_constraints(base) and np.array_equal(c.tris,F)
    assert np.array_equal(c.area*prm.mass,mass) and np.array_equal(c.rest,base.rest)
    assert np.all(c.inv_mass[~pins]==base.inv_mass[~pins]) and np.all(c.inv_mass[pins]==0)
    E0=tear._edges(F);assert np.array_equal(E,E0)
    L=tear._norm(rest[E[:,1]]-rest[E[:,0]]);A=tear._areas(rest,F)
    edges,angles,fixed,details=build_arc(rest,p7);pre=preflight(rest,p7,edges,angles,fixed)
    print("PREFLIGHT",json.dumps(pre),flush=True)
    heads=np.asarray([heading(rest,edges,angles,k)[:COLS] for k in range(END+1)])
    print("FIXED_MASS",float(mass[pins].sum()),float(mass[pins7].sum()),flush=True)
    h=1/HZ;guard=ExactGraphGuard(F)
    def head(k):
        t=rest.copy();t[:COLS]=heads[k];return t
    ps=[c.pos.copy()];vs=[c.vel.copy()];rs=[rec(c,guard,0,c.pos,F,E,L,A,0.,head(0))]
    for k in range(PULSE_START):
        old=c.pos.copy();hh=head(k+1);c.advance(h,hh,(0.,0.,0.))
        r=rec(c,guard,k+1,old,F,E,L,A,0.,hh);ps.append(c.pos.copy());vs.append(c.vel.copy());rs.append(r)
        if k+1 in (1,87,144,288,432,576):print("COMMON",json.dumps(r,allow_nan=False),flush=True)
    outcomes={}
    for name in ("control","pulse"):
        a=copy.deepcopy(c);P=list(ps);V=list(vs);R=list(rs);work=0.
        for k in range(PULSE_START,END):
            old=a.pos.copy();v=pulse(k) if name=="pulse" else 0.
            hh=head(k+1);work+=a.advance(h,hh,(0.,0.,v));r=rec(a,guard,k+1,old,F,E,L,A,v,hh)
            r["pulse_work_cumulative_J"]=work;P.append(a.pos.copy());V.append(a.vel.copy());R.append(r)
            if k+1 in (648,720,858,864):print(name.upper(),json.dumps(r,allow_nan=False),flush=True)
        assert sha(a.rest)==sha(rest) and digest_constraints(a)==cd and np.array_equal(a.area*prm.mass,mass)
        np.savez(out/f"{name}-actual.npz",positions=np.asarray(P),velocities=np.asarray(V))
        outcomes[name]=dict(records=R,pulse_work_J=work)
    with np.load(out/"pulse-actual.npz",allow_pickle=False) as b:
        p=b["positions"];v=b["velocities"]
    with np.load(out/"control-actual.npz",allow_pickle=False) as b:
        ctrl=b["positions"];cv=b["velocities"]
    assert np.array_equal(p[:PULSE_START+1],ctrl[:PULSE_START+1]) and np.array_equal(v[:PULSE_START+1],cv[:PULSE_START+1])
    assert np.array_equal(p[:,:COLS],heads)
    # Same free-node comparison for window K; seven vs 21 pins is a
    # different boundary condition, not a same-energy/load comparison.
    with np.load(args.b0_data,allow_pickle=False) as b:
        oldp=b["positions"];oldv=b["velocities"]
    s2clk=clock_stats(oldp);clk=clock_stats(p)
    s2energy=energy_window(oldp,oldv,mass,pins);newenergy=energy_window(p,v,mass,pins)
    fixed_motion=dict(s4_kinematic_mass_kg=float(mass[pins].sum()),s2_kinematic_mass_kg=float(mass[pins7].sum()),
                      s4_heading_peak_kinematic_K_J=float((.5*np.sum(mass[None,pins,None]*v[:,pins]**2,axis=(1,2))).max()),
                      s2_heading_peak_kinematic_K_J=float((.5*np.sum(mass[None,pins7,None]*oldv[:,pins7]**2,axis=(1,2))).max()),
                      prescribed_support_work_not_measured=True)
    summary={n:summarize(z["records"],z["pulse_work_J"]) for n,z in outcomes.items()}
    causal={str(i):dict(tick=i*6,mean_depth_delta_m=float((p[i*6,:,2]-ctrl[i*6,:,2]).mean()),
                         rms_delta_m=float(np.sqrt(np.mean(np.sum((p[i*6]-ctrl[i*6])**2,axis=1)))),
                         hem_mean_depth_delta_m=float((p[i*6,-COLS:,2]-ctrl[i*6,-COLS:,2]).mean()),
                         rms_delta_speed_m_s=float(np.sqrt(np.mean(np.sum((v[i*6]-cv[i*6])**2,axis=1))))) for i in SAMPLE_INDICES}
    print("NUMERICAL",json.dumps(dict(summary=summary,S2=s2clk,S4=clk,energy_S2=s2energy,energy_S4=newenergy),allow_nan=False),flush=True)
    images=[]
    for i in SAMPLE_INDICES:
        x=p[i*6];frame=tear.MeshFrame(x,F,vertex_normals(x,F),uv,np.arange(len(x)),np.arange(len(F)),np.zeros(len(F),bool))
        for ob in ((False,True) if i==96 else (False,)):
            t=time.monotonic();im=tear.render_frame(frame,oblique=ob);name=f"pulse_{i:03d}"+("_oblique" if ob else "")+".png"
            Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(out/name)
            images.append(dict(frame=i,oblique=ob,name=name,sha256=hashlib.sha256((out/name).read_bytes()).hexdigest(),wall_s=time.monotonic()-t))
            print("IMAGE",name,images[-1]["wall_s"],flush=True)
    np.savez(out/"material.npz",rest=rest,faces=F,edges=E,mass=mass,pins=np.flatnonzero(pins),original7=p7,initial_pos=rest,uv=uv,heading_targets=heads)
    report=dict(status="S4 one research comparison; no production changes",base_b0_material_sha256=hashlib.sha256(args.b0_material.read_bytes()).hexdigest(),
                rest_sha256=sha(rest),constraint_targets_sha256=cd,material_mass_sha256=sha(mass),params=vars(prm),
                same_flat_initial_pos=True,guides_absent=True,changed_top_boundary=True,heading_spans=details,preflight=pre,kinematic_support=fixed_motion,
                source_force_not_calibrated=True,thin_only=True,no_self_collision_solver=True,represented_projected_graph_only=True,
                summary=summary,causal=causal,clock_S2=s2clk,clock_S4=clk,energy_common_free_mask_S2=s2energy,energy_common_free_mask_S4=newenergy,
                images=images,outcomes=outcomes,wall_s=time.monotonic()-start,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("RESULT",json.dumps(dict(summary=summary,clock=clk,causal=causal,wall_s=report["wall_s"]),allow_nan=False),flush=True)
if __name__=="__main__":run()
