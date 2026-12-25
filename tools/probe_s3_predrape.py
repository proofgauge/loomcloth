"""S3: one ordinary-curtain formation-only ablation. No production changes.

Flat pattern, area-lumped mass, native Loomcloth XPBD material targets,
clock and acceleration pulse identical to B0 S2. Only the formation path
changes: isometric preform at final supports, temporary x/z point guides
fade out over two seconds. No guide at all from tick 288 onward. The
guides are an invented setup constraint, not measured textile supports.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from PIL import Image
from loomcloth import tear
from loomcloth.physics import ClothParams,compliance
from loomcloth.render import vertex_normals
from probe_b0_loomcloth import (
    B0Cloth,ExactGraphGuard,metrics,metric,target,pulse,freefall_control,
    COLS,ROWS,FPS,HZ,END,FRAMES,PINS,PULSE_START,PULSE_END,SAMPLE_INDICES
)
GUIDE_END=2*HZ
def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def digest_constraints(c):
    h=hashlib.sha256()
    for name,batches in c.constraints.items():
        h.update(name.encode())
        for pair,L in batches:
            h.update(pair.tobytes());h.update(L.tobytes())
    return h.hexdigest()
def initial_shape(rest,pin):
    """Arc chain: each span has the same rest segment lengths, both fixed endpoints.
    Symmetric cosine angles give zero transverse resultant in the chord
    basis; solve monotone scalar resultant length, no tuning on images.
    Alternating span phase avoids a sharp sign reversal at each support.
    """
    fixed=target(rest,GUIDE_END,pin)
    q=rest.copy();profile=np.zeros((COLS,2));details=[]
    for span,(i,j) in enumerate(zip(pin[:-1],pin[1:],strict=True)):
        n=j-i; L=float(rest[i+1,0]-rest[i,0])
        assert np.max(abs(np.diff(rest[i:j+1,0])-L))<1e-12
        a=fixed[i,[0,2]];b=fixed[j,[0,2]];d=b-a;D=float(np.linalg.norm(d))
        axis=math.atan2(d[1],d[0]);w=np.cos(np.pi*(np.arange(n)+.5)/n)*(-1 if span%2 else 1)
        lo=0.;hi=(math.pi/2-abs(axis)-1e-8)/max(abs(w))
        assert 0<D<n*L and L*np.cos(hi*w).sum()<D
        for _ in range(56):
            mid=(lo+hi)*.5
            if L*np.cos(mid*w).sum()>D:lo=mid
            else:hi=mid
        amp=(lo+hi)*.5;ang=axis+amp*w
        step=np.column_stack([np.cos(ang),np.sin(ang)])*L
        p=np.vstack([a,a+np.cumsum(step,axis=0)])
        assert np.max(abs(p[-1]-b))<=1e-12 and np.all(step[:,0]>0)
        p[-1]=b # roundoff only; analytically same fixed end
        profile[i:j+1]=p
        details.append(dict(start=int(i),end=int(j),rest_arc_m=float(n*L),target_chord_m=D,
                            amplitude_rad=amp,max_abs_angle_rad=float(np.max(abs(ang)))))
    q[:,0]=np.tile(profile[:,0],ROWS);q[:,2]=np.tile(profile[:,1],ROWS)
    assert np.array_equal(q[pin],fixed[pin]) and np.array_equal(q[:,1],rest[:,1])
    return q,fixed,details
def guide_stiffness(tick):
    if tick>=GUIDE_END:return 0.
    r=tick/GUIDE_END
    return 1.-r*r*(3.-2.*r)

class GuidedCloth(B0Cloth):
    def advance_formation(self,h,heading,external,g,preform):
        # EXACT off branch; the material compliance() utility floors zero
        # stiffness upward, so do not call a guide solver at weight zero.
        if g==0:
            w=super().advance(h,heading,external)
            return w,dict(guide_passes=0,guide_displacement_max_m=0.,guide_mass_displacement_kg_m=0.,
                          guide_provisional_kinetic_change_J=0.)
        prm=self.params;free=self.inv_mass>0;ids=np.flatnonzero(free); h2=h*h
        n=self.vertex_normals();rel=-self.vel
        vn=np.sum(rel*n,axis=1);speed=np.linalg.norm(rel,axis=1)+1e-9
        f=n*(prm.drag*vn*abs(vn)*self.area)[:,None]
        tang=rel-vn[:,None]*n
        f+=tang*(prm.tangent_drag*speed*self.area)[:,None]
        acc=f*self.inv_mass[:,None];acc[:,1]-=prm.gravity;acc+=np.asarray(external,float)
        vel=(self.vel+acc*h)*np.exp(-prm.damping*h)
        self.prev=self.pos.copy();x=self.pos+vel*h;x[~free]=heading[~free]
        lam={key:[np.zeros(len(pair)) for pair,_ in batches] for key,batches in self.constraints.items()}
        stiff=dict(struct=prm.structural,shear=prm.shear,bend=prm.bending)
        # Temporary bilateral point constraints only in x,z. The explicit
        # guide compliance follows the base numerical convention, and their
        # correction energy is estimated, not a real force/work calibration.
        # Unlike row locks, each free node has its own independent guide.
        ix=np.ix_(ids,[0,2]);alpha=compliance(g)/h2;inv=self.inv_mass[ids,None]
        gl=np.zeros((len(ids),2));mass=(self.area[ids]*prm.mass)
        dmax=md=ke=0.
        for _ in range(max(1,prm.iterations)):
            for name in ("struct","shear","bend"):
                self._solve(name,x,compliance(stiff[name])/h2,lam[name])
            vbefore=(x[ix]-self.prev[ix])/h
            delta=(-(x[ix]-preform[ix])-alpha*gl)/(inv+alpha);gl+=delta
            correction=inv*delta;x[ix]+=correction
            d=tear._norm(correction);dmax=max(dmax,float(d.max()));md+=float(np.sum(mass*d))
            vafter=(x[ix]-self.prev[ix])/h
            ke+=float(.5*np.sum(mass[:,None]*(vafter*vafter-vbefore*vbefore)))
            self._collide(x)
        self.vel=(x-self.prev)/h;self.pos=x;self.time+=h
        w=float(np.sum((self.area*prm.mass)[:,None]*np.asarray(external)*(x-self.prev)))
        return w,dict(guide_passes=max(1,prm.iterations),guide_displacement_max_m=dmax,
                      guide_mass_displacement_kg_m=md,guide_provisional_kinetic_change_J=ke)

def rec(c,guard,k,old,rest,F,E,L,A,value,heading):
    # Reuse exact metrics on the same material and represented chord;
    # B0's moving support error is irrelevant to S3, which has fixed final
    # supports from t0. Keep exactly the same 0.1 mm pin gate.
    r=metrics(c,guard,k,old,rest,F,E,L,A,value)
    pe=float(tear._norm(c.pos[c.pinned]-heading[c.pinned]).max())
    r["pin_error_m"]=pe;r["pin_pass"]=pe<=.0001
    return r

def summarize(records,work):
    return dict(tick_count=len(records),
        projected_graph_uncertified_ticks=[x["tick"] for x in records if not x["exact_linear_projected_graph"]["certified"]],
        material_hold_ticks=[x["tick"] for x in records if not x["material_gate"]],
        pin_fail_ticks=[x["tick"] for x in records if not x["pin_pass"]],
        maximum_edge_bound=max(x["material_chord_edge_max_bound"] for x in records),
        minimum_edge_bound=min(x["material_chord_edge_min_bound"] for x in records),
        maximum_area_bound=max(x["material_chord_face_max_bound"] for x in records),
        minimum_area_bound=min(x["material_chord_face_min_bound"] for x in records),
        total_area_min=min(x["total_area_ratio"] for x in records),
        total_area_max=max(x["total_area_ratio"] for x in records),
        max_pin_error_m=max(x["pin_error_m"] for x in records),
        max_step_m=max(x["max_step_m"] for x in records),pulse_work_J=work,
        final=records[-1])
def statistics(x):
    return dict(max=float(np.max(x)),p95=float(np.quantile(x,.95)),rms=float(np.sqrt(np.mean(x*x))))
def clock_stats(pos):
    disp=tear._norm(np.diff(pos,axis=0));t=int(np.argmax(disp)//disp.shape[1])+1;i=int(np.argmax(disp)%disp.shape[1])
    d=np.diff(pos[:FRAMES*6:6],axis=0)*FPS
    v=d;ac=np.diff(v,axis=0)*FPS;jerk=np.diff(ac,axis=0)*FPS
    # time for derived vectors is their last underlying sample; phase
    # indexing explicitly documented to avoid mixing full vs phase p95.
    j=tear._norm(jerk);ph={}
    for name,sl in (("formation",slice(0,46)),("hold",slice(46,94)),("pulse",slice(94,118)),("postpulse",slice(118,141))):
        ph[name]=statistics(j[sl])
    return dict(max_internal_step=dict(tick=t,node=i,m=float(disp[t-1,i]),equivalent_speed_m_s=float(disp[t-1,i]*HZ)),
                display_motion=dict(displacement_m=statistics(tear._norm(d)/FPS),speed_m_s=statistics(tear._norm(v)),
                                    acceleration_m_s2=statistics(tear._norm(ac)),jerk_m_s3=statistics(j)),
                jerk_by_phase_m_s3=ph)
def energy_window(pos,vel,mass,pins):
    free=~pins; m=mass[free]
    p=pos[:,free];v=vel[:,free]
    K=.5*np.sum(m[None,:,None]*v*v,axis=(1,2));U=9.81*np.sum(m[None,:]*p[:,:,1],axis=1)
    acc=np.diff(v,axis=0)*HZ;jerk=np.diff(acc,axis=0)*HZ
    rows={}
    for label,lo,hi in (("release",GUIDE_END-12,GUIDE_END+12),("settle",504,576)):
        vv=tear._norm(v[lo:hi+1]);aa=tear._norm(acc[lo-1:hi]);jj=tear._norm(jerk[lo-2:hi-1])
        dif=p[hi]-p[lo]
        rows[label]=dict(start_tick=lo,end_tick=hi,kinetic_peak_J=float(K[lo:hi+1].max()),kinetic_mean_J=float(K[lo:hi+1].mean()),
                         kinetic_end_J=float(K[hi]),gravity_potential_start_J=float(U[lo]),gravity_potential_end_J=float(U[hi]),
                         mass_rms_speed_m_s=float(np.sqrt(2*K[lo:hi+1].mean()/m.sum())),
                         mass_rms_end_speed_m_s=float(np.sqrt(2*K[hi]/m.sum())),speed=statistics(vv),accel=statistics(aa),jerk=statistics(jj),
                         mass_rms_displacement_m=float(np.sqrt(np.sum(m[:,None]*dif*dif)/m.sum())))
    return rows
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--b0-material",type=Path,required=True)
    ap.add_argument("--b0-data",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    with np.load(args.b0_material,allow_pickle=False) as data:
        rest=data["rest"].copy();F=data["faces"].copy();pi=data["pins"].copy()
        uv=data["uv"].copy();oldmass=data["mass"].copy();E=data["edges"].copy()
    assert rest.shape==(651,3) and F.shape==(1200,3) and tuple(pi)==PINS
    pins=np.zeros(len(rest),bool);pins[pi]=True
    prm=ClothParams(gravity=9.81,damping=1.3,wind=(0.,0.,0.),turbulence=0.,mass=2.5,structural=1.,
                    shear=.97,bending=.018,drag=1.1,tangent_drag=.04,seed=tear.SEED,iterations=8,substeps=1)
    c=GuidedCloth(rest,COLS,ROWS,prm,pinned=pins)
    base=B0Cloth(rest,COLS,ROWS,prm,pinned=pins)
    assert np.array_equal(c.tris,F) and np.array_equal(tear._edges(F),E)
    assert np.array_equal(c.area*prm.mass,oldmass) and np.array_equal(c.rest,base.rest)
    cd=digest_constraints(c);assert cd==digest_constraints(base)
    L=tear._norm(rest[E[:,1]]-rest[E[:,0]]);A=tear._areas(rest,F)
    q,heading,profile=initial_shape(rest,pi)
    initial=metric(q,q,F,E,L,A)
    assert max(abs(initial["material_chord_edge_max_bound"]-1),abs(initial["material_chord_edge_min_bound"]-1),
               abs(initial["material_chord_face_max_bound"]-1),abs(initial["material_chord_face_min_bound"]-1))<1e-12
    guard=ExactGraphGuard(F);assert guard.verify(q,q)["certified"]
    # Physical rest, bending targets, mass remain the flat original.
    c.pos=q.copy();c.prev=q.copy()
    h=1/HZ
    # Exact guide-off one-step control, not a second candidate.
    a=copy.deepcopy(c);b=copy.deepcopy(c);w,gd=a.advance_formation(h,heading,(0.,0.,0.),0.,q)
    w0=b.advance(h,heading,(0.,0.,0.))
    assert np.array_equal(a.pos,b.pos) and np.array_equal(a.vel,b.vel) and w==w0 and gd["guide_passes"]==0
    print("INITIAL",json.dumps(dict(initial=initial,profile=profile,flat_rest_digest=sha(rest),constraints_digest=cd)),flush=True)
    prefix_p=[q.copy()];prefix_v=[c.vel.copy()];prefix_r=[rec(c,guard,0,q,rest,F,E,L,A,0.,heading)]
    prefix_r[0].update(guide_strength_previous=None,guide_passes=0,guide_displacement_max_m=0.,
                       guide_mass_displacement_kg_m=0.,guide_provisional_kinetic_change_J=0.)
    for k in range(PULSE_START):
        old=c.pos.copy();g=guide_stiffness(k);_,gd=c.advance_formation(h,heading,(0.,0.,0.),g,q)
        r=rec(c,guard,k+1,old,rest,F,E,L,A,0.,heading);r.update(gd,guide_strength_previous=g)
        prefix_p.append(c.pos.copy());prefix_v.append(c.vel.copy());prefix_r.append(r)
        if k+1 in (1,87,144,287,288,289,432,576):
            print("FORMATION",json.dumps(r,allow_nan=False),flush=True)
    assert all(r["guide_passes"]==0 and r["guide_strength_previous"]==0. for r in prefix_r[GUIDE_END+1:])
    outcomes={}
    for which in ("control","pulse"):
        a=copy.deepcopy(c);ps=list(prefix_p);vs=list(prefix_v);rs=list(prefix_r);work=0.
        for k in range(PULSE_START,END):
            old=a.pos.copy();value=pulse(k) if which=="pulse" else 0.
            w,gd=a.advance_formation(h,heading,(0.,0.,value),0.,q)
            work+=w;r=rec(a,guard,k+1,old,rest,F,E,L,A,value,heading)
            r.update(gd,guide_strength_previous=0.,pulse_work_cumulative_J=work)
            ps.append(a.pos.copy());vs.append(a.vel.copy());rs.append(r)
            if k+1 in (648,720,858,864):print(which.upper(),json.dumps(r,allow_nan=False),flush=True)
        assert sha(a.rest)==sha(rest) and digest_constraints(a)==cd and np.array_equal(a.area*prm.mass,oldmass)
        np.savez(out/f"{which}-actual.npz",positions=np.asarray(ps),velocities=np.asarray(vs))
        outcomes[which]=dict(records=rs,pulse_work_J=work)
    with np.load(out/"pulse-actual.npz",allow_pickle=False) as b:
        ps=b["positions"];pv=b["velocities"]
    with np.load(out/"control-actual.npz",allow_pickle=False) as b:
        ctr=b["positions"];cv=b["velocities"]
    assert np.array_equal(ps[:PULSE_START+1],ctr[:PULSE_START+1]) and np.array_equal(pv[:PULSE_START+1],cv[:PULSE_START+1])
    s3clk=clock_stats(ps)
    with np.load(args.b0_data,allow_pickle=False) as a:
        s2clk=clock_stats(a["positions"]);s2v=a["velocities"]
        s2settle={str(k):statistics(tear._norm(s2v[k,~pins])) for k in (288,432,576)}
        s2energy=energy_window(a["positions"],s2v,oldmass,pins)
    s3energy=energy_window(ps,pv,oldmass,pins)
    settle={str(k):statistics(tear._norm(pv[k,~pins])) for k in (288,432,576)}
    # No proof of equilibrium: actual speed and force response reported.
    delta=ps-ctr
    causal={str(i):dict(tick=i*6,mean_depth_delta_m=float(delta[i*6,:,2].mean()),
                         rms_delta_m=float(np.sqrt(np.mean(np.sum(delta[i*6]**2,axis=1)))),
                         hem_mean_depth_delta_m=float(delta[i*6,-COLS:,2].mean()),
                         rms_delta_speed_m_s=float(np.sqrt(np.mean(np.sum((pv[i*6]-cv[i*6])**2,axis=1))))) for i in SAMPLE_INDICES}
    summary={name:summarize(z["records"],z["pulse_work_J"]) for name,z in outcomes.items()}
    print("NUMERICAL",json.dumps(dict(summary=summary,S2=s2clk,S3=s3clk,settle=settle,S2settle=s2settle),allow_nan=False),flush=True)
    images=[]
    for i in SAMPLE_INDICES:
        x=ps[i*6]
        frame=tear.MeshFrame(x,F,vertex_normals(x,F),uv,np.arange(len(x)),np.arange(len(F)),np.zeros(len(F),bool))
        for ob in ((False,True) if i==96 else (False,)):
            t=time.monotonic();im=tear.render_frame(frame,oblique=ob)
            name=f"pulse_{i:03d}"+("_oblique" if ob else "")+".png"
            Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(out/name)
            images.append(dict(frame=i,oblique=ob,name=name,sha256=hashlib.sha256((out/name).read_bytes()).hexdigest(),wall_s=time.monotonic()-t))
            print("IMAGE",name,images[-1]["wall_s"],flush=True)
    np.savez(out/"material.npz",rest=rest,faces=F,edges=E,mass=oldmass,pins=pi,initial_pos=q,uv=uv,heading=heading)
    report=dict(status="S3 research, qualification pending; no production change",base_b0_material_sha256=hashlib.sha256(args.b0_material.read_bytes()).hexdigest(),
                rest_sha256=sha(rest),constraint_targets_sha256=cd,material_mass_sha256=sha(oldmass),params=vars(prm),
                initial=initial,initial_arc_spans=profile,guide_end_tick=GUIDE_END,guide_off_exact_one_step=True,
                guide_dofs="x,z independent point XPBD constraints; no y nor row lock; no guide pass after t=2s",
                guide_measurements=dict(max_per_projection_m=max(r["guide_displacement_max_m"] for r in prefix_r),
                                        sum_mass_displacement_kg_m=sum(r["guide_mass_displacement_kg_m"] for r in prefix_r),
                                        sum_provisional_kinetic_change_J=sum(r["guide_provisional_kinetic_change_J"] for r in prefix_r),
                                        guide_update_count=sum(r["guide_passes"] for r in prefix_r)),
                source_force_not_calibrated=True,same_initial_conditions_as_B0=False,thin_only=True,
                no_self_collision_solver=True,represented_projected_graph_only=True,causal=causal,summary=summary,
                clock_S2=s2clk,clock_S3=s3clk,settle_S2=s2settle,settle_S3=settle,energy_window_S2=s2energy,energy_window_S3=s3energy,images=images,outcomes=outcomes,
                wall_s=time.monotonic()-start,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("RESULT",json.dumps(dict(summary=summary,guide=report["guide_measurements"],clock=s3clk,settle=settle,wall_s=report["wall_s"]),allow_nan=False),flush=True)
if __name__=="__main__":run()
