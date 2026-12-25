"""S5C single static fine-fold geometry comparison, t=4s S5B.

C0 exact subdivision of prior PL triangles on 80×60 regular lattice
plus minimal old-diagonal vertices. C1 uses SAME connectivity and
material IDs, only redistributes row tangent angles into a declared
nonuniform band mixture while preserving exact row arc/projected
width/mean depth and top heading. No force or motion, no PBR changes.
"""
from __future__ import annotations
import argparse,hashlib,json,math,resource,time
from fractions import Fraction
from pathlib import Path
import numpy as np
from PIL import Image
from loomcloth import tear
from loomcloth.render import vertex_normals
from probe_b0_loomcloth import ExactGraphGuard,metric
STATE_SHA="c91297aa54529e3401786368da029f06f8462039264ea39ca9f792988310d5e9"
MAT_SHA="d5836cb1b7568c55c6ce72847876ed19955ac806f1e5dcb983c59db29c0ca76b"
CX=21;CY=31;NX=80;NY=60;K=576
TOL=1e-12
def n(x):return np.linalg.norm(x,axis=-1)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def sub(a,b):return a[0]-b[0],a[1]-b[1]
def clip(poly,side):
    out=[]
    for a,b in zip(poly,poly[1:]+poly[:1],strict=True):
        x=side(a);y=side(b);inside=x<=0;outside=y>0
        if inside:out.append(a)
        if (x<=0)!=(y<=0):
            u=Fraction(x,x-y)
            point=tuple(Fraction(a[i])+u*(b[i]-a[i]) for i in (0,1))
            assert all(z.denominator==1 for z in point)
            out.append(tuple(int(z) for z in point))
    clean=[]
    for p in out:
        if not clean or p!=clean[-1]:clean.append(p)
    if len(clean)>1 and clean[-1]==clean[0]:clean.pop()
    return clean
def old_xy(i):return ((int(i)%CX)*4,(int(i)//CX)*4)
def bary(x,tri):
    a,b,c=tri
    d=cross(sub(b,a),sub(c,a));assert d<0
    s=Fraction(cross(sub(x,a),sub(c,a)),d)
    t=Fraction(cross(sub(b,a),sub(x,a)),d)
    w=(1-s-t,s,t)
    assert min(w)>=0 and sum(w)==1
    return np.array([float(z) for z in w])
def fine_mesh(rest,F,P,uv):
    groups=[];parent=[];coords=set()
    for r in range(CY-1):
        for c in range(CX-1):
            a=r*CX+c;b=a+1;d=a+CX;e=d+1
            # Source bench alternates anti-diagonal vs main-diagonal.
            even=(r+c)%2==0
            old=((a,d,b),(b,d,e)) if even else ((a,d,e),(a,e,b))
            p=(r*(CX-1)+c)*2
            assert np.array_equal(F[p:p+2],np.array(old))
            x0=4*c;y0=4*r
            def signed(v):
                x,y=v[0]-x0,v[1]-y0
                return x+y-4 if even else x-y
            for yy in (y0,y0+2):
                for xx in range(x0,x0+4):
                    # Clockwise material coordinate ordering = +z normal
                    # in world x and negative-down y.
                    box=[(xx,yy),(xx,yy+2),(xx+1,yy+2),(xx+1,yy)]
                    for i,sig in ((0,1),(1,-1)):
                        poly=clip(box,lambda v,sig=sig:sig*signed(v))
                        for j in range(1,len(poly)-1):
                            tri=(poly[0],poly[j],poly[j+1])
                            cr=cross(sub(tri[1],tri[0]),sub(tri[2],tri[0]))
                            if cr==0:raise ValueError("degenerate clipped subtriangle")
                            if cr>0:raise ValueError("orientation mismatch")
                            groups.append(tri);parent.append(p+i);coords.update(tri)
    keys=sorted(coords,key=lambda x:(x[1],x[0]));ids={xy:i for i,xy in enumerate(keys)}
    ff=np.asarray([[ids[v] for v in t] for t in groups],np.int64);pid=np.asarray(parent,np.int64)
    regular=np.asarray([[ids[(i,2*j)] for i in range(NX+1)] for j in range(NY+1)],np.int64)
    aux=np.asarray([i for i,(x,y) in enumerate(keys) if y%2],np.int64)
    xy=np.asarray(keys,np.int64);N=len(keys)
    assert len(regular.ravel())==(NX+1)*(NY+1) and N==len(regular.ravel())+len(aux)
    # Exact material barycentric correspondence on every fine triangle.
    weights=np.empty((len(ff),3,3));R=np.empty((N,3));Q=np.empty((N,3));UV=np.empty((N,2));seen=np.zeros(N,bool)
    max_parent=0.;max_rest=0.;max_uv=0.
    for i,tri in enumerate(groups):
        old=F[pid[i]];ot=[old_xy(k) for k in old]
        for j,x in enumerate(tri):
            w=bary(x,ot);weights[i,j]=w
            k=ff[i,j];p=w@P[old];r=w@rest[old];u=w@uv[old]
            if seen[k]:
                max_parent=max(max_parent,float(n(p-Q[k])));max_rest=max(max_rest,float(n(r-R[k])))
                max_uv=max(max_uv,float(n(u-UV[k])))
            else:Q[k]=p;R[k]=r;UV[k]=u;seen[k]=True
    assert seen.all() and max(max_parent,max_rest,max_uv)<=TOL
    E=tear._edges(ff)
    # Closed boundary loop of the open disk (no cracks/T-junctions).
    ef=np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]],axis=0);ef=np.sort(ef,axis=1)
    ee,inc=np.unique(ef,axis=0,return_counts=True)
    assert np.array_equal(ee,E) and np.all((inc==1)|(inc==2))
    boundary=ee[inc==1];assert len(boundary)==2*(NX+NY) and N-len(E)+len(ff)==1
    assert np.all(np.bincount(boundary.ravel(),minlength=N)[np.unique(boundary)]==2)
    # Each coarse face is exhaustively partitioned; actual 3D child areas
    # sum to each parent area, not merely bounding box coincidence.
    original_area=tear._areas(P,F);refined=tear._areas(Q,ff)
    sums=np.bincount(pid,weights=refined,minlength=len(F))
    old_rest_area=tear._areas(rest,F);refined_rest_area=tear._areas(R,ff)
    sums_r=np.bincount(pid,weights=refined_rest_area,minlength=len(F))
    err=float(np.max(abs(sums-original_area)));err_r=float(np.max(abs(sums_r-old_rest_area)))
    assert max(err,err_r)<=TOL
    # Original material vertices and source surface exactly present.
    old_ids=np.array([ids[old_xy(i)] for i in range(len(rest))])
    assert np.max(n(Q[old_ids]-P))<=TOL and np.max(n(R[old_ids]-rest))<=TOL
    report=dict(lattice_vertices=len(regular.ravel()),aux_diagonal_vertices=len(aux),actual_vertices=N,actual_faces=len(ff),
                edges=len(E),boundary_edges=len(boundary),Euler=1,parent_face_count=len(np.unique(pid)),
                shared_parent_point_error_m=max_parent,shared_parent_rest_error_m=max_rest,shared_parent_uv_error=max_uv,
                parent_area_partition_error_m2=err,parent_rest_area_partition_error_m2=err_r,
                old_vertex_error_m=float(n(Q[old_ids]-P).max()))
    return R,Q,UV,ff,E,pid,weights,xy,regular,aux,report

def smooth(x):return x*x*(3.-2.*x)
def c1_pose(R,Q,regular,aux,xy):
    q=Q[regular].copy();r=R[regular]
    # Band-limited material-coordinate angle pattern: not a uniform
    # sine, no noise. Peak groups and minor subfolds interfere with the
    # broad legacy curve; phases vary continuously along height.
    u=(np.arange(NX)+.5)/NX;records=[]
    for j in range(NY+1):
        eta=j/NY;L=n(np.diff(r[j],axis=0))
        d=np.diff(Q[regular[j]],axis=0);theta0=np.arctan2(d[:,2],d[:,0])
        width=float(Q[regular[j,-1],0]-Q[regular[j,0],0]);mean=float(Q[regular[j],2].mean())
        if j:
            w=smooth(eta)
            fine=.78*np.sin(2*np.pi*7*u+.37+.30*eta)+.46*np.sin(2*np.pi*11*u-.63-.40*eta)+.24*np.sin(2*np.pi*13*u+1.23+.60*eta)+.18*np.sin(2*np.pi*3*u-.35)
            p=(1-w)*theta0+w*fine
            ma=float(np.max(abs(p)));hi=(np.pi/2-1e-6)/ma;lo=0.
            if not (ma>0 and np.sum(L*np.cos(hi*p))<width<np.sum(L)):
                raise ValueError(f"row {j}: target width unreachable by single monotone root")
            for _ in range(64):
                mid=(lo+hi)*.5
                if np.sum(L*np.cos(mid*p))>width:lo=mid
                else:hi=mid
            amp=(lo+hi)*.5;theta=amp*p
            step=L[:,None]*np.column_stack([np.cos(theta),np.sin(theta)])
            xz=np.vstack([np.zeros(2),np.cumsum(step,axis=0)])
            xz[:,0]+=Q[regular[j,0],0]
            xz[:,1]+=mean-xz[:,1].mean()
            q[j,:,0]=xz[:,0];q[j,:,2]=xz[:,1]
        else:amp=1.
        # Top and every lower regular row consume the same material arc;
        # no hidden horizontal compression.
        e=n(np.diff(q[j],axis=0));rel=float(np.max(abs(e/L-1.)))
        ww=float(q[j,-1,0]-q[j,0,0]);md=float(q[j,:,2].mean())
        if rel>TOL or abs(ww-width)>TOL or abs(md-mean)>TOL or np.min(np.diff(q[j,:,0]))<=0:
            raise ValueError(f"row {j}: strict arc or width or depth gate")
        records.append(dict(row=j,eta=eta,width_target_m=width,width_actual_m=ww,
                            arc_target_m=float(L.sum()),arc_actual_m=float(e.sum()),max_arc_edge_relative_error=rel,
                            mean_depth_target_m=mean,mean_depth_actual_m=md,
                            depth_range_old_m=float(np.ptp(Q[regular[j],2])),depth_range_new_m=float(np.ptp(q[j,:,2])),
                            scale=amp))
    out=Q.copy();out[regular.ravel()]=q.reshape(-1,3)
    # Each auxiliary node lies on a refined vertical edge at half-step.
    # Interpolate the two actual bounding fine regular vertices; same
    # y and material ID, no added displacement at split segments.
    for i in aux:
        x,y=xy[i];j=y//2
        out[i]=.5*(q[j,x]+q[j+1,x])
    if not np.array_equal(out[regular[0]],Q[regular[0]]) or np.max(abs(out[:,1]-Q[:,1]))>TOL:raise ValueError("top/height change")
    return out,records

def run():
    ap=argparse.ArgumentParser();ap.add_argument("--actual",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic();cpu0=time.process_time()
    assert sha(args.actual/"states.npz")==STATE_SHA and sha(args.actual/"material.npz")==MAT_SHA
    with np.load(args.actual/"states.npz",allow_pickle=False) as z:
        P=z["gust_positions"][K].copy();assert np.array_equal(P,z["control_positions"][K])
    with np.load(args.actual/"material.npz",allow_pickle=False) as z:
        rest=z["rest"].copy();F=z["faces"].copy();uv=z["uv"].copy()
    R,Q,UV,ff,E,pid,weights,xy,regular,aux,top=fine_mesh(rest,F,P,uv)
    print("TOPOLOGY",json.dumps(top,allow_nan=False),flush=True)
    L=n(R[E[:,1]]-R[E[:,0]]);A=tear._areas(R,ff)
    g=ExactGraphGuard(ff)
    m0=metric(Q,Q,ff,E,L,A);g0=g.verify(Q,Q)
    print("C0",json.dumps(dict(metric=m0,graph=g0)),flush=True)
    failure=None;M=None;rows=[];m1=None;g1=None
    if not m0["material_gate"] or not g0["certified"]:failure="C0 refined exact source gate"
    else:
        try:
            M,rows=c1_pose(R,Q,regular,aux,xy)
            m1=metric(M,M,ff,E,L,A);g1=g.verify(M,M)
            if not m1["material_gate"] or not g1["certified"]:failure="C1 existing material/static graph gate"
        except ValueError as e:failure=f"fail-closed: {e}"
    if M is not None:print("C1",json.dumps(dict(metric=m1,graph=g1,rows=rows[::12]),allow_nan=False),flush=True)
    images=[]
    if failure is None:
        for name,X in (("C0",Q),("C1",M)):
            for ob in (False,True):
                if time.monotonic()-start>95:
                    failure="render time cap";break
                t=time.monotonic()
                frame=tear.MeshFrame(X,ff,vertex_normals(X,ff),UV,np.arange(len(X)),np.arange(len(ff)),np.zeros(len(ff),bool))
                im=tear.render_frame(frame,640,720,oblique=ob)
                file=f"{name}"+("_oblique" if ob else "")+".png"
                Image.fromarray(np.uint8(np.clip(im,0,1)*255+.5)).save(out/file)
                images.append(dict(name=file,wall_s=time.monotonic()-t,sha256=sha(out/file)))
                print("IMAGE",file,images[-1]["wall_s"],flush=True)
            if failure:break
    data=dict(rest=R,C0=Q,faces=ff,edges=E,uv=UV,source_face_id=pid,parent_barycentric=weights,material_xy=xy,regular=regular,aux=aux)
    if M is not None:data.update(C1=M)
    np.savez(out/"actual.npz",**data)
    report=dict(status="static numerical comparator; no dynamic/physical/art acceptance" if failure is None else "HOLD",failure=failure,
                source_states_sha256=STATE_SHA,source_material_sha256=MAT_SHA,source_tick=K,
                topology=top,C0_metric=m0,C0_graph=g0,C1_metric=m1,C1_graph=g1,
                rows=rows,shape_max_delta_m=float(n(M-Q).max()) if M is not None else None,
                shape_rms_delta_m=float(np.sqrt(np.mean(n(M-Q)**2))) if M is not None else None,
                exact_top_bytes=bool(np.array_equal(M[regular[0]],Q[regular[0]])) if M is not None else False,
                images=images,wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu0,
                maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,raw_actual_sha256=sha(out/"actual.npz"))
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps({k:v for k,v in report.items() if k!="rows"},allow_nan=False),flush=True)
if __name__=="__main__":run()
