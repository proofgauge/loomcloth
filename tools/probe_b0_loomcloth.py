"""B0 S2 one free-3D Loomcloth XPBD comparison. No row lock or tear.

Same flat material, grid, prescribed heading and external acceleration
schedule as B0. Existing distance-constraint solver, nominal area mass
and a directly added acceleration term in an isolated research adapter.
Native Blender coefficient/mass distribution/internal time semantics are
not asserted equivalent. No physical self-collision solver is added:
a separate exact projected graph guard and finite diagnostic determine
whether a represented shape can be accepted.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,resource,time
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from loomcloth import tear
from loomcloth.physics import Cloth,ClothParams,compliance
from loomcloth.render import vertex_normals

COLS=21;ROWS=31;FPS=24;HZ=144;END=864;FRAMES=144
PINS=(0,3,6,10,14,17,20)
DEPTH=(0.,.025,-.018,.012,-.028,.02,0.)
PULSE_START=576;PULSE_END=720
SAMPLE_INDICES=(0,48,96,108,120,143)
def pulse(k):return 1.2*math.sin(math.pi*(k/HZ-4.))**2 if PULSE_START<=k<=PULSE_END else 0.
def target(rest,k,pins):
    u=min(1.,k/(2*HZ));f=u*u*(3-2*u)
    p=rest.copy();p[pins,0]*=1.+f*(9/10.8-1.);p[pins,2]=np.asarray(DEPTH)*f
    return p
class B0Cloth(Cloth):
    def advance(self,h,pin_target,external):
        # Original update law, with explicit acceleration/kinematic pin
        # target. Same graph-coloured XPBD projection and material rest.
        prm=self.params;free=self.inv_mass>0
        n=self.vertex_normals()
        rel=-self.vel
        vn=np.sum(rel*n,axis=1);speed=np.linalg.norm(rel,axis=1)+1e-9
        f=n*(prm.drag*vn*abs(vn)*self.area)[:,None]
        tang=rel-vn[:,None]*n
        f+=tang*(prm.tangent_drag*speed*self.area)[:,None]
        acc=f*self.inv_mass[:,None]
        acc[:,1]-=prm.gravity
        acc+=np.asarray(external,float)
        vel=(self.vel+acc*h)*np.exp(-prm.damping*h)
        self.prev=self.pos.copy()
        x=self.pos+vel*h;x[~free]=pin_target[~free]
        lam={key:[np.zeros(len(pair)) for pair,_ in batches] for key,batches in self.constraints.items()}
        stiff=dict(struct=prm.structural,shear=prm.shear,bend=prm.bending)
        for _ in range(max(1,prm.iterations)):
            for name in ("struct","shear","bend"):
                self._solve(name,x,compliance(stiff[name])/(h*h),lam[name])
            self._collide(x)  # no colliders; no self-contact solver in base
        self.vel=(x-self.prev)/h;self.pos=x
        self.time+=h
        return float(np.sum((self.area*prm.mass)[:,None]*np.asarray(external)*(x-self.prev)))

def freefall_control():
    c=3;r=3;x,y=np.meshgrid(np.linspace(0,.2,c),np.linspace(0,-.2,r))
    p=np.stack([x.ravel(),y.ravel(),np.zeros(x.size)],axis=1)
    prm=ClothParams(gravity=9.81,damping=0.,wind=(0.,0.,0.),turbulence=0.,drag=0.,tangent_drag=0.,
                    structural=1.,shear=.97,bending=.018,substeps=1,iterations=4)
    s=B0Cloth(p,c,r,prm);h=1/HZ
    hist=[s.pos.mean(0)]
    for k in range(HZ):s.advance(h,p,(0.,0.,1.2));hist.append(s.pos.mean(0))
    t=np.arange(len(hist))*h;X=np.column_stack([np.ones(len(t)),t,.5*t*t])
    a=np.linalg.lstsq(X,np.asarray(hist),rcond=None)[0][-1]
    if not np.allclose(a,[0.,-9.81,1.2],atol=1e-8,rtol=0):
        raise RuntimeError("free fall acceleration unit mismatch")
    # Exact arithmetic comparison of one ordinary fixed-pin step.
    prm2=ClothParams(wind=(0.,0.,0.),turbulence=0.,substeps=1)
    pins=np.zeros(len(p),bool);pins[:c]=True
    A=Cloth(p,c,r,copy.deepcopy(prm2),pinned=pins)
    B=B0Cloth(p,c,r,copy.deepcopy(prm2),pinned=pins)
    rng=np.random.default_rng(172);d=rng.normal(0,.002,p.shape);d[pins]=0
    A.pos+=d;B.pos+=d;A._substep(h);B.advance(h,p,(0.,0.,0.))
    if not np.array_equal(A.pos,B.pos) or not np.array_equal(A.vel,B.vel):
        raise RuntimeError("original fixed solver arithmetic parity failure")
    return dict(fitted_acceleration_m_s2=a.tolist(),original_fixed_step_pos_vel_exact=True)

def orient(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
def sumpt(a,b):return (a[0]+b[0],a[1]+b[1])
def cross2(a,b):return a[0]*b[1]-a[1]*b[0]
def coeff_orient(a,b,c,A,B,C):
    # Twice the Bernstein coefficients of the projected orientation
    # polynomial, all integer coordinates at a common dyadic scale.
    a0=orient(a,b,c);a1=orient(A,B,C)
    amid4=orient(sumpt(a,A),sumpt(b,B),sumpt(c,C))
    return (2*a0,amid4-a0-a1,2*a1)
def dotvec(a,b,c):
    # dot(B-A, C-A) used to exclude backtracking adjacent boundary edges.
    return (b[0]-a[0])*(c[0]-a[0])+(b[1]-a[1])*(c[1]-a[1])
def coeff_dot(a,b,c,A,B,C):
    d0=dotvec(a,b,c);d1=dotvec(A,B,C)
    dm4=dotvec(sumpt(a,A),sumpt(b,B),sumpt(c,C))
    return (2*d0,dm4-d0-d1,2*d1)
def strict_same(p,q):
    return (min(p)>0 and min(q)>0) or (max(p)<0 and max(q)<0)
def dyadic(p,q):
    vals=np.concatenate((p[:,:2],q[:,:2])).ravel()
    pairs=[float(v).as_integer_ratio() for v in vals]
    ex=[d.bit_length()-1 for _,d in pairs]
    scale=max(ex);ints=[n<<(scale-e) for (n,_),e in zip(pairs,ex,strict=True)]
    xy=list(zip(ints[0::2],ints[1::2],strict=True))
    return xy[:len(p)],xy[len(p):]

class ExactGraphGuard:
    """Sufficient exact projected injectivity over represented chords."""
    def __init__(self,F):
        self.F=[tuple(map(int,f)) for f in F]
        d={}
        for f in self.F:
            for i,j in ((f[0],f[1]),(f[1],f[2]),(f[2],f[0])):
                k=tuple(sorted((i,j)));d[k]=None if k in d else (i,j)
        self.B=[v for v in d.values() if v is not None]
        self.unrelated=[];self.adjacent=[]
        for i,(a,b) in enumerate(self.B):
            for j in range(i+1,len(self.B)):
                c,d=self.B[j];s=set((a,b))&set((c,d))
                if not s:self.unrelated.append((i,j))
                else:
                    q=s.pop();self.adjacent.append((q,b if q==a else a,d if q==c else c))
    def verify(self,p,q):
        a,b=dyadic(p,q)
        for i,j,k in self.F:
            if min(coeff_orient(a[i],a[j],a[k],b[i],b[j],b[k]))<=0:
                return dict(certified=False,reason="triangle projection orientation not certified")
        boxes=[]
        for i,j in self.B:
            z=(a[i],a[j],b[i],b[j])
            boxes.append((min(x[0] for x in z),max(x[0] for x in z),min(x[1] for x in z),max(x[1] for x in z)))
        for i,j in self.unrelated:
            l,r,d,u=boxes[i];L,R,D,U=boxes[j]
            if r<L or R<l or u<D or U<d:continue
            I,J=self.B[i];K,M=self.B[j]
            s=coeff_orient(a[I],a[J],a[K],b[I],b[J],b[K]);t=coeff_orient(a[I],a[J],a[M],b[I],b[J],b[M])
            S=coeff_orient(a[K],a[M],a[I],b[K],b[M],b[I]);T=coeff_orient(a[K],a[M],a[J],b[K],b[M],b[J])
            if not (strict_same(s,t) or strict_same(S,T)):
                return dict(certified=False,reason="unrelated boundary edge chord unresolved")
        for i,j,k in self.adjacent:
            o=coeff_orient(a[i],a[j],a[k],b[i],b[j],b[k])
            d=coeff_dot(a[i],a[j],a[k],b[i],b[j],b[k])
            if not (min(o)>0 or max(o)<0 or max(d)<0):
                return dict(certified=False,reason="adjacent boundary backtracking unresolved")
        return dict(certified=True,reason=None)

def metric(p,q,F,E,L,A):
    v0=p[F][:,1:]-p[F][:,:1];v1=q[F][:,1:]-q[F][:,:1]
    n0=np.cross(v0[:,0],v0[:,1]);n1=np.cross(v1[:,0],v1[:,1])
    if min(tear._norm(n0).min(),tear._norm(n1).min())<=1e-12:
        raise RuntimeError("degenerate material triangle")
    v=(v0+v1)*.5;nb=2*np.cross(v[:,0],v[:,1])-.5*(n0+n1);N=n0/tear._norm(n0)[:,None]
    loA=np.minimum.reduce([tear._norm(n0),(nb*N).sum(1),(n1*N).sum(1)])*.5/A
    hiA=np.maximum.reduce([tear._norm(n0),tear._norm(nb),tear._norm(n1)])*.5/A
    a=p[E[:,1]]-p[E[:,0]];b=q[E[:,1]]-q[E[:,0]];d=b-a;dd=(d*d).sum(1)
    k=np.clip(np.divide(-(a*d).sum(1),dd,out=np.zeros_like(dd),where=dd>0),0,1)
    loE=tear._norm(a+k[:,None]*d)/L;hiE=np.maximum(tear._norm(a),tear._norm(b))/L
    area=float(tear._norm(n1).sum()*.5/A.sum())
    passed=bool(loE.min()>=.92 and hiE.max()<=1.08 and loA.min()>=.92 and hiA.max()<=1.08 and .98<=area<=1.02)
    return dict(material_chord_edge_min_bound=float(loE.min()),material_chord_edge_max_bound=float(hiE.max()),
                material_chord_face_min_bound=float(loA.min()),material_chord_face_max_bound=float(hiA.max()),
                total_area_ratio=area,material_gate=passed)
def metrics(c,guard,k,old,rest,F,E,L,A,pulse_value):
    p=c.pos
    if not np.isfinite(p).all() or not np.isfinite(c.vel).all():raise RuntimeError("nonfinite simulation")
    pe=float(tear._norm(p[c.pinned]-target(rest,k,np.flatnonzero(c.pinned))[c.pinned]).max())
    r=metric(old,p,F,E,L,A)
    graph=guard.verify(old,p)
    r.update(tick=k,time_s=k/HZ,pin_error_m=pe,pin_pass=pe<=.0001,exact_linear_projected_graph=graph,
             external_depth_acceleration_previous_m_s2=pulse_value,
             max_step_m=float(tear._norm(p-old).max()),speed_max_m_s=float(tear._norm(c.vel).max()),
             speed_p95_m_s=float(np.quantile(tear._norm(c.vel),.95)),
             hem_depth_mean_m=float(np.mean(p[-COLS:,2])),
             mean_depth_m=float(np.mean(p[:,2])),
             top_sag_m=float(-p[:COLS,1].min()),hem_height_range_m=float(np.ptp(p[-COLS:,1])),
             fold_vertical_station_depth_ranges_m=[float(np.ptp(p.reshape(ROWS,COLS,3)[i,:,2])) for i in (6,15,24)],
             fold_vertical_station_widths_m=[float(np.ptp(p.reshape(ROWS,COLS,3)[i,:,0])) for i in (6,15,24)],
             depth_range_m=float(np.ptp(p[:,2])))
    return r

def run():
    ap=argparse.ArgumentParser();ap.add_argument("--native-rest",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    with np.load(args.native_rest,allow_pickle=False) as data:
        rest=data["rest_xyz"][:,[0,2,1]].copy();F=data["faces"].copy();pi=data["pins"].copy()
    assert rest.shape==(651,3) and F.shape==(1200,3) and tuple(pi)==PINS
    pins=np.zeros(len(rest),bool);pins[pi]=True
    prm=ClothParams(gravity=9.81,damping=1.3,wind=(0.,0.,0.),turbulence=0.,mass=2.5,structural=1.,
                    shear=.97,bending=.018,drag=1.1,tangent_drag=.04,seed=tear.SEED,iterations=8,substeps=1)
    c=B0Cloth(rest,COLS,ROWS,prm,pinned=pins)
    assert np.array_equal(c.tris,F)
    E=tear._edges(F);L=tear._norm(rest[E[:,1]]-rest[E[:,0]]);A=tear._areas(rest,F)
    assert np.isclose(A.sum(),194.4) and np.isclose(np.sum(c.area*prm.mass),486)
    guard=ExactGraphGuard(F)
    cal=freefall_control()
    print("CALIBRATION",json.dumps(cal),flush=True)
    prefix_p=[rest.copy()];prefix_v=[c.vel.copy()];prefix_r=[metrics(c,guard,0,rest,rest,F,E,L,A,0.)]
    h=1/HZ
    for k in range(PULSE_START):
        old=c.pos.copy();c.advance(h,target(rest,k+1,pi),(0.,0.,0.))
        r=metrics(c,guard,k+1,old,rest,F,E,L,A,0.)
        prefix_p.append(c.pos.copy());prefix_v.append(c.vel.copy());prefix_r.append(r)
        if (k+1)%144==0:print("COMMON",json.dumps(r,allow_nan=False),flush=True)
    outcomes={}
    for which in ("control","pulse"):
        a=copy.deepcopy(c);ps=list(prefix_p);vs=list(prefix_v);rs=list(prefix_r);work=0.
        for k in range(PULSE_START,END):
            old=a.pos.copy();value=pulse(k) if which=="pulse" else 0.
            work+=a.advance(h,target(rest,k+1,pi),(0.,0.,value))
            rec=metrics(a,guard,k+1,old,rest,F,E,L,A,value)
            rec["pulse_work_cumulative_J"]=work
            ps.append(a.pos.copy());vs.append(a.vel.copy());rs.append(rec)
            if (k+1) in (648,720,864):print(which.upper(),json.dumps(rec,allow_nan=False),flush=True)
        np.savez(out/f"{which}-actual.npz",positions=np.asarray(ps),velocities=np.asarray(vs))
        outcomes[which]=dict(records=rs,pulse_work_J=work)
    # All generated states kept local; this script renders only selected
    # pulse sample geometry. Exact projected graph may be conservative:
    # if uncertified, there is no self collision solver here and status HOLD.
    with np.load(out/"pulse-actual.npz",allow_pickle=False) as b:
        ps=b["positions"]
    uv=np.column_stack([rest[:,0]/10.8+.5,-rest[:,1]/18.])
    images=[]
    for i in SAMPLE_INDICES:
        x=ps[i*6]
        q=tear.MeshFrame(x,F,vertex_normals(x,F),uv,np.arange(len(x)),np.arange(len(F)),np.zeros(len(F),bool))
        for ob in ((False,True) if i==96 else (False,)):
            t=time.monotonic();im=tear.render_frame(q,oblique=ob)
            name=f"pulse_{i:03d}"+("_oblique" if ob else "")+".png"
            Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(out/name)
            images.append(dict(frame=i,oblique=ob,name=name,sha256=hashlib.sha256((out/name).read_bytes()).hexdigest(),wall_s=time.monotonic()-t))
            print("IMAGE",name,images[-1]["wall_s"],flush=True)
    with np.load(out/"control-actual.npz",allow_pickle=False) as b:
        ctrl=b["positions"]
    delta=ps-ctrl
    if not np.array_equal(ps[:PULSE_START+1],ctrl[:PULSE_START+1]):raise RuntimeError("prefix differs")
    # Actual frame-level causal difference; continuous native vs this
    # input semantics explicitly unequal. No wind material coefficient fit.
    hem=np.mean(delta[:,-COLS:,2],axis=1)
    allmean=np.mean(delta[:,:,2],axis=1)
    causal=dict(prefix_exact=True,first_nonzero_tick=int(np.flatnonzero(np.max(abs(delta),axis=(1,2))>1e-10)[0]) if np.any(abs(delta)>1e-10) else None,
                hem_mean_depth_delta_m_at_end=float(hem[-1]),hem_max_abs_delta_m=float(np.max(abs(hem))),
                mean_depth_delta_m_at_end=float(allmean[-1]),mean_depth_delta_m_at_5s=float(allmean[720]),
                mean_depth_delta_m_at_4_5s=float(allmean[648]))
    summary={}
    for which,z in outcomes.items():
        rs=z["records"]
        uncert=[x["tick"] for x in rs if not x["exact_linear_projected_graph"]["certified"]]
        material=[x["tick"] for x in rs if not x["material_gate"]]
        summary[which]=dict(tick_count=len(rs),projected_graph_uncertified_ticks=uncert,material_hold_ticks=material,
            maximum_edge_bound=max(x["material_chord_edge_max_bound"] for x in rs),
            minimum_edge_bound=min(x["material_chord_edge_min_bound"] for x in rs),
            maximum_area_bound=max(x["material_chord_face_max_bound"] for x in rs),
            minimum_area_bound=min(x["material_chord_face_min_bound"] for x in rs),
            total_area_min=min(x["total_area_ratio"] for x in rs),total_area_max=max(x["total_area_ratio"] for x in rs),
            max_pin_error_m=max(x["pin_error_m"] for x in rs),max_step_m=max(x["max_step_m"] for x in rs),
            final=rs[-1],pulse_work_J=z["pulse_work_J"])
    np.savez(out/"material.npz",rest=rest,faces=F,edges=E,mass=c.area*prm.mass,pins=pi,initial_pos=rest,uv=uv)
    report=dict(status="B0 RESEARCH; QUALIFICATION PENDING",source_rest_sha256=hashlib.sha256(args.native_rest.read_bytes()).hexdigest(),
                params=vars(prm),calibration=cal,area_lumped_mass_kg=float(np.sum(c.area*prm.mass)),material_area_m2=float(A.sum()),
                native_coefficients_not_equivalent=True,exact_clock_hz=HZ,display_frames=FRAMES,
                pressure_wind_not_applied_explicit_acceleration=True,force_start_sampled=True,numerical_self_collision_solver_absent=True,
                projected_exact_chord_guard_sufficient_only=True,summary=summary,causal=causal,images=images,
                outcomes=outcomes,wall_s=time.monotonic()-start,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("RESULT",json.dumps(dict(summary=summary,causal=causal,calibration=cal,wall_s=report["wall_s"]),allow_nan=False),flush=True)
if __name__=="__main__":run()

