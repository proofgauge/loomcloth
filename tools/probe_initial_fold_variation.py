"""One initial-fold visual comparator: no simulation or texture change.
Irregular transverse fold groups are our shape design, informed only by
observation of nonuniform primary/secondary shadows on real curtains.
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from loomcloth import tear
from loomcloth.render import vertex_normals

GROUPS=(3,5,3,4,6,3,5,3,4,3)
AMPLITUDES=(.76,1.18,.85,1.10,.62,1.24,.88,1.04,.70,1.12)
SUBFOLD=(0.,.18,0.,0.,.22,0.,.16,0.,0.,0.)

def candidate(c):
    cuts=np.delete(np.linspace(-tear.MATERIAL_WIDTH_M/2,tear.MATERIAL_WIDTH_M/2,2*c.cols-1),c.cols-1)
    dx=np.diff(cuts);assert sum(GROUPS)==len(dx)
    mid=(cuts[1:]+cuts[:-1])*.5
    wave=np.zeros_like(dx);groups=[];j=0
    for count,amp,sub in zip(GROUPS,AMPLITUDES,SUBFOLD,strict=True):
        k=j+count
        phase=(mid[j:k]-cuts[j])/(cuts[k]-cuts[j])
        # Distinct principal pitches and depths; fine shoulders only
        # where the current transverse mesh can actually resolve them.
        wave[j:k]=amp*np.sin(2*np.pi*phase)+sub*np.sin(4*np.pi*phase+.5)
        groups.append((j,k))
        j=k
    wave-=float(dx@wave/dx.sum());wave/=np.max(abs(wave))
    lo,hi=0.,1.45
    if float(dx@np.cos(hi*wave))>tear.WIDTH_M:
        raise RuntimeError("fold pattern cannot consume the material width")
    for _ in range(55):
        u=(lo+hi)*.5
        if float(dx@np.cos(u*wave))>tear.WIDTH_M:lo=u
        else:hi=u
    theta=(lo+hi)*.5*wave
    sx=np.r_[0.,np.cumsum(dx*np.cos(theta))]
    sx-=(sx[0]+sx[-1])*.5
    sz=np.r_[0.,np.cumsum(dx*np.sin(theta))]
    sz-=(sz.max()+sz.min())*.5
    p=c.rest.copy();p[:,0]=np.interp(c.rest[:,0],cuts,sx);p[:,2]=np.interp(c.rest[:,0],cuts,sz)
    # Same affine material strips including the varying centre boundary.
    e=c.edge_ids
    er=tear._norm(p[e[:,1]]-p[e[:,0]])/c.rest_len
    ar=tear._areas(p,c.faces)/c.rest_areas
    if np.max(abs(er-1))>1e-11 or np.max(abs(ar-1))>1e-11:
        raise RuntimeError("initial material metric changed")
    if not np.array_equal(p[c.left_seam],p[c.right_seam]):raise RuntimeError("weld mismatch")
    r=p[c.row_ids]
    if np.min(np.diff(r[...,0],axis=2))<=tear.MIN_X_GAP or np.min(-np.diff(r[:,0,0,1]))<=tear.MIN_Y_GAP:
        raise RuntimeError("projected strip invalid")
    q=c.mesh(c.frame());n=len(p)
    pos=np.vstack([p+[0,0,tear.THICKNESS_Z_M/2],p-[0,0,tear.THICKNESS_Z_M/2]])
    norms=vertex_normals(pos,q.faces)
    norms[c.right_seam]=norms[c.left_seam];norms[c.right_seam+n]=norms[c.left_seam+n]
    mesh=tear.MeshFrame(pos,q.faces,norms,q.uv,q.material_ids,q.face_ids,q.is_cap)
    top=tear.topology_report(mesh,1)
    fb=[];old=[]
    for a,b in groups:
        fb.append(dict(material_arc_m=float(cuts[b]-cuts[a]),projected_width_m=float(sx[b]-sx[a]),
                       depth_range_m=float(np.ptp(sz[a:b+1])),group_intervals=b-a))
    x0,z0=tear._actual_fold_curve(cuts)
    for a,b in groups:
        old.append(dict(projected_width_m=float(x0[b]-x0[a]),depth_range_m=float(np.ptp(z0[a:b+1]))))
    normal= np.cross(p[c.faces[:,1]]-p[c.faces[:,0]],p[c.faces[:,2]]-p[c.faces[:,0]])
    h=tear.THICKNESS_Z_M*normal[:,2]/tear._norm(normal)
    # Quantify changed pre-crease bend targets without using/solving
    # them. In-plane rest/mass/support count unchanged; anchor geometry is
    # a new initial hanging arrangement, not the old dynamics.
    changes=[]
    for panel,cloth in enumerate(c.panels):
        z=p[panel*c.count:(panel+1)*c.count]
        for pairs,rr in cloth.constraints["bend"]:
            changes.extend((tear._norm(z[pairs[:,0]]-z[pairs[:,1]])-rr).tolist())
    return mesh,dict(status="STATIC VISUAL COMPARISON ONLY; DYNAMICS HOLD",groups=fb,baseline_same_material_groups=old,
        actual_width_m=float(sx[-1]-sx[0]),material_width_m=tear.MATERIAL_WIDTH_M,material_area_m2=float(c.rest_areas.sum()),
        actual_area_ratio=float(tear._areas(p,c.faces).sum()/c.rest_areas.sum()),
        initial_edge_ratio_min=float(er.min()),initial_edge_ratio_max=float(er.max()),
        initial_face_ratio_min=float(ar.min()),initial_face_ratio_max=float(ar.max()),
        row_min_dx_m=float(np.min(np.diff(r[...,0],axis=2))),normal_component_thickness_min_m=float(h.min()),
        normal_component_thickness_max_m=float(h.max()),topology=top,actual_depth_range_m=float(np.ptp(sz)),
        baseline_depth_range_m=float(np.ptp(z0)),peak_turn_angle_rad=float(np.max(abs(theta))),
        changed_precrease_target_count=int(np.sum(abs(np.array(changes))>1e-10)),max_precrease_target_change_m=float(np.max(abs(np.array(changes)))),
        rest_mass_unchanged=True,welded_boundary_exact=True,photo_observations_not_measured_fold_parameters=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();c=tear.Curtain(moving_heading=False)
    original=c.mesh(c.frame());new,report=candidate(c);images=[]
    for name,m in (("base",original),("varied",new)):
        for oblique in (False,True):
            t=time.monotonic();im=tear.render_frame(m,oblique=oblique)
            p=out/(name+("_oblique" if oblique else "")+".png")
            Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(p)
            images.append(dict(name=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),elapsed_s=time.monotonic()-t))
    report["images"]=images;report["elapsed_s"]=time.monotonic()-start
    report["scope"]="One fixed arrangement. No animation, new source coefficients or accepted natural drape."
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":main()

