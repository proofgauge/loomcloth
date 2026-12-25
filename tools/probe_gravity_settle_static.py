"""One sparse-suspension gravity study of the intact material curtain.

A distinct physical-coordinate experiment: one merged material grid, no
shared-row Y constraint or tear animation. Existing XPBD constraints,
area mass, original folded curvature memory and actual uneven heading
pins. A one-second load ramp and one-second hold are a quasi-static
attempt, not a calibrated textile or claim of converged equilibrium.
A projected injectivity guard stops before generating a self-crossed
solid graph. Only one rendered small still is produced.
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from loomcloth import tear
from loomcloth.physics import Cloth,ClothParams
from loomcloth.render import vertex_normals

PIN_COLUMNS=(0,3,7,12,16,20,24,29,33,37,40)
TICK_HZ=144
RAMP_TICKS=144
TOTAL_TICKS=288

def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def orient(A,B,C):return cross2(B-A,C-A)
def coeff_orient(A0,B0,C0,A1,B1,C1):
    x=orient(A0,B0,C0);y=orient(A1,B1,C1);m=orient((A0+A1)*.5,(B0+B1)*.5,(C0+C1)*.5)
    return np.stack([x,2*m-.5*(x+y),y],axis=-1)
def orientation_exclusion(A0,A1,B0,B1):
    a,b=A0[:,0],A0[:,1];c,d=B0[:,0],B0[:,1]
    A,B=A1[:,0],A1[:,1];C,D=B1[:,0],B1[:,1]
    p=coeff_orient(a,b,c,A,B,C);q=coeff_orient(a,b,d,A,B,D)
    r=coeff_orient(c,d,a,C,D,A);s=coeff_orient(c,d,b,C,D,B)
    eps=1e-10
    return (((p>eps).all(1)&(q>eps).all(1))|((p<-eps).all(1)&(q<-eps).all(1))|
            ((r>eps).all(1)&(s>eps).all(1))|((r<-eps).all(1)&(s<-eps).all(1)))
def boundary_edges(F):
    directed=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]])
    keys=np.sort(directed,axis=1)
    _,idx,count=np.unique(keys,axis=0,return_index=True,return_counts=True)
    e=directed[idx[count==1]]
    return e
class GraphGuard:
    def __init__(self,F):
        self.F=F;self.B=boundary_edges(F)
        q=np.triu_indices(len(self.B),k=1)
        x,y=q
        good=~((self.B[x,:,None]==self.B[y,None,:]).any((1,2)))
        self.I=x[good];self.J=y[good]
    def verify(self,p0,p1):
        # For an oriented triangulated disk, positive projected det
        # and a simple boundary imply an injective piecewise-affine
        # map (degree one). The orientation polynomial is quadratic
        # along each declared linear chord; use Bernstein coefficients.
        a,b=p0[self.F][:,:,:2],p1[self.F][:,:,:2]
        bc=coeff_orient(a[:,0],a[:,1],a[:,2],b[:,0],b[:,1],b[:,2])
        minarea=float(bc.min()*.5)
        if minarea<=1e-10:
            return dict(pass_graph=False,reason="projected area bound",min_projected_area_bound_m2=minarea)
        A=p0[self.B][:,:,:2];B=p1[self.B][:,:,:2]
        lo=np.minimum(A.min(1),B.min(1));hi=np.maximum(A.max(1),B.max(1))
        i,j=self.I,self.J
        keep=((lo[i]<=hi[j]+1e-10)&(lo[j]<=hi[i]+1e-10)).all(1)
        i=i[keep];j=j[keep]
        clear=orientation_exclusion(A[i],B[i],A[j],B[j])
        return dict(pass_graph=bool(clear.all()),reason=None if clear.all() else "uncertain finite boundary chord",
                    min_projected_area_bound_m2=minarea,unrelated_boundary_pair_candidates=len(i),
                    unresolved_boundary_pairs=int((~clear).sum()))
def metric(old,p,F,E,L,A):
    q0=old[F];q1=p[F]
    v0=q0[:,1:]-q0[:,:1];v1=q1[:,1:]-q1[:,:1]
    n0=np.cross(v0[:,0],v0[:,1]);n1=np.cross(v1[:,0],v1[:,1]);v=(v0+v1)*.5
    nb=2*np.cross(v[:,0],v[:,1])-.5*(n0+n1)
    N0=n0/tear._norm(n0)[:,None]
    a0=np.minimum.reduce([tear._norm(n0),np.sum(nb*N0,axis=1),np.sum(n1*N0,axis=1)])*.5/A
    a1=np.maximum.reduce([tear._norm(n0),tear._norm(nb),tear._norm(n1)])*.5/A
    e0=old[E[:,1]]-old[E[:,0]];e1=p[E[:,1]]-p[E[:,0]];de=e1-e0;den=np.sum(de*de,axis=1)
    k=np.clip(np.divide(-np.sum(e0*de,axis=1),den,out=np.zeros_like(den),where=den>0),0,1)
    l0=tear._norm(e0+k[:,None]*de)/L;l1=np.maximum(tear._norm(e0),tear._norm(e1))/L
    total=float(tear._norm(n1).sum()*.5/A.sum())
    ok=bool(l0.min()>=tear.MIN_MATERIAL_RATIO and l1.max()<=tear.MAX_MATERIAL_RATIO and
            a0.min()>=tear.MIN_MATERIAL_RATIO and a1.max()<=tear.MAX_MATERIAL_RATIO and
            tear.TOTAL_AREA_MIN<=total<=tear.TOTAL_AREA_MAX)
    return dict(edge_min_bound=float(l0.min()),edge_max_bound=float(l1.max()),area_min_bound=float(a0.min()),
                area_max_bound=float(a1.max()),total_area_ratio=total,material_gate=ok,
                normal_component_thickness_min_m=float((tear.THICKNESS_Z_M*n1[:,2]/tear._norm(n1)).min()))

def shell(p,F,uv,ids,B):
    n=len(p);front=F;back=F[:,::-1]+n
    cap=np.array([(j,i,i+n) for i,j in B]+[(j,i+n,j+n) for i,j in B],np.int64)
    faces=np.vstack([front,back,cap])
    pos=np.vstack([p+[0,0,tear.THICKNESS_Z_M/2],p-[0,0,tear.THICKNESS_Z_M/2]])
    norms=vertex_normals(pos,faces)
    return tear.MeshFrame(pos,faces,norms,np.tile(uv,(2,1)),np.tile(ids,2),np.arange(len(faces)),np.r_[np.zeros(2*len(F),bool),np.ones(len(cap),bool)])

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();base=tear.Curtain(moving_heading=False)
    ids,first=np.unique(base.material_ids,return_index=True)
    rest=base.rest[first];initial=base.initial_pos[first];uv=base.uv[first]
    cols=2*base.cols-1;rows=base.rows;assert len(ids)==cols*rows and cols==41
    F=base.material_ids[base.faces];pins=np.zeros(len(ids),bool);pins[list(PIN_COLUMNS)]=True
    prm=ClothParams(gravity=0.,damping=1.3,wind=(0.,0.,0.),turbulence=0.,mass=tear.MASS_KG_M2,
                    structural=1.0,shear=.97,bending=.018,drag=1.1,tangent_drag=.04,seed=tear.SEED,
                    iterations=tear.ITERATIONS,substeps=1)
    c=Cloth(rest,cols,rows,prm,pinned=pins)
    if not np.array_equal(c.tris,F):
        # Face order may differ by interleaving rows across the two panels.
        if set(map(tuple,c.tris))!=set(map(tuple,F)):raise RuntimeError("merged material topology changed")
    F=c.tris;E=tear._edges(F);L=tear._norm(rest[E[:,1]]-rest[E[:,0]]);A=tear._areas(rest,F)
    assert np.isclose(A.sum(),194.4) and np.isclose(np.sum(c.area*prm.mass),486)
    # Explicit curvature-memory reference, unchanged material in-plane
    # metric. The intact merged grid includes bend links across the
    # future seam, unlike V2's pre-cut seam model.
    c.constraints["bend"]=[(pairs,tear._norm(initial[pairs[:,0]]-initial[pairs[:,1]])) for pairs,_ in c.constraints["bend"]]
    c.pos=initial.copy();c.prev=initial.copy()
    guard=GraphGuard(F);old=initial.copy();last_safe=initial.copy();graph_stop=None;history=[];holds=[]
    for k in range(TOTAL_TICKS+1):
        if k:
            c.params.gravity=9.81*min(k/RAMP_TICKS,1.)
            c.step(1/TICK_HZ)
        p=c.pos
        if not np.isfinite(p).all() or not np.array_equal(p[pins],initial[pins]):
            graph_stop=dict(tick=k,reason="nonfinite or pin mismatch");break
        r=guard.verify(old,p)
        if not r["pass_graph"]:
            graph_stop=dict(tick=k,**r);break
        m=metric(old,p,F,E,L,A)
        if not m["material_gate"]:holds.append(k)
        # First boundary row sag and lower-shape deviations, physical
        # solver quantities (no photo-derived parameter feedback).
        top=p[:cols];bottom=p[-cols:]
        rec=dict(tick=k,gravity_m_s2=c.params.gravity,max_speed_m_s=float(tear._norm(c.vel).max()),
                 top_y_min_m=float(top[:,1].min()),bottom_y_range_m=float(np.ptp(bottom[:,1])),
                 fold_z_change_max_m=float(np.max(abs(p[:,2]-initial[:,2]))),**r,**m)
        history.append(rec);last_safe=p.copy();old=p.copy()
        if k%72==0:print("TICK",json.dumps(rec,allow_nan=False),flush=True)
    q=shell(last_safe,F,uv,ids,guard.B);topo=tear.topology_report(q,1)
    t=time.monotonic();im=tear.render_frame(q)
    Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(out/"gravity-static.png")
    report=dict(status="STATIC-GRAVITY-ATTEMPT; HOLD" if graph_stop or holds else "STATIC RESEARCH; PHYSICAL/ART HOLD",
                checked_ticks=len(history),graph_stop=graph_stop,material_hold_ticks=holds,
                final_safe=history[-1],topology=topo,simulation_time_s=history[-1]["tick"]/TICK_HZ,
                support_columns=list(PIN_COLUMNS),pinned_count=int(pins.sum()),material_count=len(rest),face_count=len(F),seed=tear.SEED,
                material_area_m2=float(A.sum()),material_mass_kg=float(np.sum(c.area*prm.mass)),
                gravity_ramp_s=RAMP_TICKS/TICK_HZ,total_trial_s=TOTAL_TICKS/TICK_HZ,
                actual_old_main_solver=True,projected_graph_guard_restricted=True,full_equilibrium_not_claimed=True,
                image_sha256=hashlib.sha256((out/"gravity-static.png").read_bytes()).hexdigest(),
                image_seconds=time.monotonic()-t,elapsed_s=time.monotonic()-start,history=history)
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("RESULT",json.dumps({k:v for k,v in report.items() if k not in ("history","material_hold_ticks")}|{"material_hold_count":len(holds),"material_first_hold":min(holds) if holds else None},allow_nan=False),flush=True)
if __name__=="__main__":main()

