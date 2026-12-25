"""Independent read-only acceptance helpers for the Loomcloth curtain tear proof.

Not a solver, exporter, physical material calibration, or production change.
One fixed specimen first. Caller supplies each frame's source topology,
geometry, integer tear frontier, and exact state. No external URI followed.
"""
from __future__ import annotations
import hashlib,json,math,struct
from collections import defaultdict,deque,Counter
from pathlib import Path
import numpy as np

def require(ok,message):
    if not bool(ok):raise ValueError(message)

def get_mesh(vertices,faces):
    v=np.asarray(vertices);f=np.asarray(faces)
    require(v.ndim==2 and v.shape[1]==3 and v.dtype.kind=="f" and np.isfinite(v).all(),"finite Nx3 positions")
    require(f.ndim==2 and f.shape[1]==3 and f.dtype.kind in "iu" and len(f)>0,"indexed triangle faces")
    require(len(v)>0 and f.min()>=0 and f.max()<len(v),"face index out of bounds")
    return v.astype(np.float64,copy=False),f.astype(np.int64,copy=False)

def components(adjacency):
    left=set(adjacency);out=[]
    while left:
        u=left.pop();group={u};todo=[u]
        while todo:
            for v in adjacency[todo.pop()]:
                if v in left:left.remove(v);group.add(v);todo.append(v)
        out.append(group)
    return out

def adjacency(edges):
    g=defaultdict(set)
    for u,v in edges:g[int(u)].add(int(v));g[int(v)].add(int(u))
    return g

def topology_report(vertices,faces,closed=None):
    """Surface topology, orientation consistency, nondegeneracy.
    Global normals may turn under legitimate folds; no fixed-axis test.
    If closed=True, every edge must have two incident opposite faces
    and each vertex link one cycle. If open, allow manifold boundaries.
    """
    v,f=get_mesh(vertices,faces);s=np.sort(f,axis=1)
    require(not np.any(s[:,1:]==s[:,:-1]),"degenerate face index")
    require(len(np.unique(s,axis=0))==len(s),"duplicate triangle")
    require(len(np.unique(f))==len(v),"unreferenced vertex; compact export or map explicitly")
    n=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    area=np.linalg.norm(n,axis=1)/2
    require(np.isfinite(area).all() and np.all(area>0),"zero area / overflow")
    directed=np.stack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]),axis=1).reshape(-1,2)
    e,inv,count=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
    w=np.bincount(inv,weights=np.where(directed[:,0]<directed[:,1],1,-1))
    require(np.all(count<=2) and np.all(w[count==2]==0),"nonmanifold edge or inconsistent winding")
    boundary=e[count==1];bg=adjacency(boundary)
    require(all(len(a)==2 for a in bg.values()),"branched/open boundary vertex")
    if closed is True:require(not len(boundary),"closed shell requires 2 faces per edge")
    if closed is False:require(len(boundary)>0,"open sheet expected")
    # A bow-tie vertex can pass edge counts; verify every vertex link
    # is exactly one simple cycle (interior) or one simple path (boundary).
    links=defaultdict(list)
    for a,b,c in f:
        links[int(a)].append((b,c));links[int(b)].append((c,a));links[int(c)].append((a,b))
    for i,ls in links.items():
        L=adjacency(ls);cs=components(L);d=Counter(len(x) for x in L.values())
        require(len(cs)==1,"vertex link disconnected")
        if i in bg:require(d[1]==2 and d[2]==len(L)-2,"nonmanifold boundary vertex link")
        else:require(d[2]==len(L),"nonmanifold interior vertex link")
    g=adjacency(e);cs=components(g);labels=np.empty(len(v),int)
    for k,group in enumerate(cs):
        labels[list(group)]=k
    nv=np.bincount(labels,minlength=len(cs));ne=np.bincount(labels[e[:,0]],minlength=len(cs));nf=np.bincount(labels[f[:,0]],minlength=len(cs))
    require(np.all(labels[f]==labels[f[:,0,None]]),"component face mismatch")
    return dict(vertices=len(v),faces=len(f),edges=len(e),components=len(cs),
        euler_per_component=sorted((nv-ne+nf).tolist()),boundary_edges=len(boundary),
        boundary_loops=len(components(bg)),min_triangle_area_m2=float(area.min()),
        total_area_m2=float(area.sum()),oriented_manifold=True)

def state_digest(fields,metadata):
    """Hash exact in-memory solver state and sorted scalar metadata.
    Caller must include pos/prev/vel, material/source IDs, connectivity,
    active/released topology flags, pinned targets and all mutable solver
    state needed to resume, not merely a render vertex array."""
    h=hashlib.sha256()
    h.update(json.dumps(metadata,sort_keys=True,allow_nan=False,separators=(",",":")).encode())
    for name,x in sorted(fields.items()):
        x=np.asarray(x)
        require(x.dtype.kind in "biuf" and (x.dtype.kind!="f" or np.isfinite(x).all()),"invalid numeric state")
        h.update(json.dumps([name,x.dtype.str,x.shape],separators=(",",":")).encode())
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def tear_history_check(records,n_segments):
    """One seam of n top->bottom material segments. The caller maps
    actual break IDs to 0..n-1 in material order; no world-Y sorting.
    Records must include all 144 physical samples, frame0 inclusive."""
    require(isinstance(n_segments,int) and n_segments>=1,"positive seam length")
    require(len(records)==144,"exactly 144 frames for 6s at 24fps")
    prev=0
    for k,row in enumerate(records):
        require(row["frame"]==k and math.isclose(row["timestamp_s"],k/24,rel_tol=0,abs_tol=1e-12),"wrong frame/time")
        ids=list(row["released_material_segment_order"])
        require(sorted(set(ids))==list(range(len(ids))) and len(ids)<=n_segments,"nonprefix tear or duplicate break ID")
        require(len(ids)>=prev,"reweld/backwards break")
        if k==0:require(not ids and row["components"]==1,"frame0 must be intact")
        prev=len(ids)
        if len(ids)<n_segments:require(row["components"]==1,"premature independent tear component")
        else:require(row["components"]==2,"full split must have exactly two panels")
    require(prev==n_segments and records[-1]["components"]==2,"final seam incomplete")
    return dict(frames=144,duration_s=6,last_timestamp_s=143/24,complete_top_to_bottom=True)

def _bytes(path,limit):
    path=Path(path);require(path.is_file() and not path.is_symlink(),"regular local file only")
    size=path.stat().st_size;require(0<size<=limit,"file size exceeds proof budget")
    return path.read_bytes()

def read_obj(path,limit=64*1024*1024):
    v=[];vn=[];vt=[];f=[];fn=[];ft=[]
    for line in _bytes(path,limit).decode("utf8").splitlines():
        row=line.split("#",1)[0].split()
        if not row:continue
        k,*a=row
        if k=="v":require(len(a)==3,"XYZ vertex expected");v.append([float(x) for x in a])
        elif k=="vn":require(len(a)==3,"XYZ normal expected");vn.append([float(x) for x in a])
        elif k=="vt":require(len(a)==2,"UV expected");vt.append([float(x) for x in a])
        elif k=="f":
            require(len(a)==3,"triangulated OBJ required")
            tri=[];tn=[];tu=[]
            for item in a:
                p=item.split("/");require(1<=len(p)<=3 and p[0],"invalid face token")
                ix=int(p[0]);require(ix>=1,"positive 1-based index");tri.append(ix-1)
                u=int(p[1]) if len(p)>1 and p[1] else 0
                n=int(p[2]) if len(p)>2 and p[2] else 0
                require((len(p)<=1 or not p[1] or u>0) and (len(p)<=2 or not p[2] or n>0),"invalid normal or UV index")
                tu.append(u-1);tn.append(n-1)
            f.append(tri);fn.append(tn);ft.append(tu)
        # Ignore material directives: this parser never follows a URI.
    v,f=get_mesh(np.asarray(v,np.float64),np.asarray(f,np.int64))
    vn=np.asarray(vn,np.float64).reshape(-1,3);vt=np.asarray(vt,np.float64).reshape(-1,2)
    fn=np.asarray(fn,np.int64);ft=np.asarray(ft,np.int64)
    require(np.isfinite(vn).all() and np.isfinite(vt).all(),"invalid normal/UV")
    require((fn[fn>=0]<len(vn)).all() and (ft[ft>=0]<len(vt)).all(),"normal/UV face index out of range")
    return dict(positions=v,faces=f,normals=vn,uv=vt,normal_faces=fn,uv_faces=ft)

def read_glb(path,limit=64*1024*1024):
    """Strict local indexed triangle GLB 2.0 reader for the simple
    curtain proof; no external buffers/images, sparse/accessor extension,
    skins, or nonidentity node transform. Return primitives separately.
    """
    raw=_bytes(path,limit);require(len(raw)>=20,"truncated GLB")
    magic,version,length=struct.unpack_from("<4sII",raw,0)
    require(magic==b"glTF" and version==2 and length==len(raw),"GLB2 header/size mismatch")
    off=12;chunks=[]
    while off<len(raw):
        require(off+8<=len(raw),"truncated chunk header")
        size,kind=struct.unpack_from("<I4s",raw,off);off+=8
        require(size%4==0 and off+size<=len(raw),"chunk alignment/bounds")
        chunks.append((kind,raw[off:off+size]));off+=size
    require([x[0] for x in chunks]==[b"JSON",b"BIN\0"],"unexpected GLB chunk structure")
    J=json.loads(chunks[0][1].decode("utf8"));B=chunks[1][1]
    require(J["asset"]["version"]=="2.0" and not J.get("extensionsRequired"),"asset version or required extension")
    require(len(J["buffers"])==1 and "uri" not in J["buffers"][0],"one embedded buffer")
    n=J["buffers"][0]["byteLength"]
    require(type(n) is int,"integer buffer length")
    require(0<n<=len(B)<=n+3,"BIN declared length/padding")
    require(all(x==0 for x in B[n:]),"nonzero BIN padding")
    require(all("uri" not in image for image in J.get("images",[])),"external image URI disallowed")
    spec={5121:np.dtype("u1"),5123:np.dtype("<u2"),5125:np.dtype("<u4"),5126:np.dtype("<f4")}
    width={"SCALAR":1,"VEC2":2,"VEC3":3}
    def integer(x):
        require(type(x) is int and x>=0,"nonnegative integer expected");return x
    def at(arr,i):
        i=integer(i);require(i<len(arr),"array index out of range");return arr[i]
    def access(i):
        a=at(J["accessors"],i);bv=at(J["bufferViews"],a["bufferView"])
        require("sparse" not in a and not a.get("normalized",False),"unsupported accessor")
        require(bv.get("buffer",0)==0 and a["componentType"] in spec and a["type"] in width,"accessor layout")
        dt=spec[a["componentType"]];c=width[a["type"]];cnt=integer(a["count"])
        bo=integer(bv.get("byteOffset",0));bl=integer(bv["byteLength"]);ao=integer(a.get("byteOffset",0));s=integer(bv.get("byteStride",c*dt.itemsize))
        require(cnt>0 and bo>=0 and bl>0 and ao>=0 and bo+bl<=n and s>=c*dt.itemsize
                and (bo+ao)%dt.itemsize==0 and s%dt.itemsize==0 and ao+(cnt-1)*s+c*dt.itemsize<=bl,"accessor out of bounds")
        x=np.ndarray(shape=(cnt,c),dtype=dt,buffer=B,offset=bo+ao,strides=(s,dt.itemsize)).copy()
        require(np.isfinite(x).all(),"nonfinite accessor")
        return a,x
    for node in J.get("nodes",[]):
        require("skin" not in node and node.get("translation",[0,0,0])==[0,0,0] and node.get("rotation",[0,0,0,1])==[0,0,0,1] and
            node.get("scale",[1,1,1])==[1,1,1] and node.get("matrix",[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1])==[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],"unexpected node transform")
    # All proof geometry must actually be loaded into the default scene.
    scene=at(J["scenes"],J.get("scene",0));todo=list(scene["nodes"]);visited=set();seen_mesh=[]
    while todo:
        i=integer(todo.pop());require(i not in visited,"scene cycle or repeated instance")
        visited.add(i);node=at(J["nodes"],i);todo.extend(node.get("children",[]))
        if "mesh" in node:at(J["meshes"],node["mesh"]);seen_mesh.append(node["mesh"])
    require(sorted(seen_mesh)==list(range(len(J["meshes"]))),"each proof mesh must appear once in scene")
    primitives=[]
    for m,mesh in enumerate(J["meshes"]):
        for k,pr in enumerate(mesh["primitives"]):
            require(pr.get("mode",4)==4 and "indices" in pr and "POSITION" in pr["attributes"],"indexed triangle primitive")
            pa,v=access(pr["attributes"]["POSITION"]);ia,f=access(pr["indices"])
            require(pa["componentType"]==5126 and pa["type"]=="VEC3","POSITION must float32 VEC3")
            require(ia["componentType"] in (5121,5123,5125) and ia["type"]=="SCALAR" and f.size%3==0,"triangle index accessor")
            require("min" in pa and "max" in pa and np.array_equal(np.asarray(pa["min"],np.float32),v.min(0)) and np.array_equal(np.asarray(pa["max"],np.float32),v.max(0)),"POSITION bounds mismatch")
            _,f=get_mesh(v,f.reshape(-1,3))
            normal=None
            if "NORMAL" in pr["attributes"]:
                na,normal=access(pr["attributes"]["NORMAL"])
                require(na["componentType"]==5126 and na["type"]=="VEC3" and normal.shape==v.shape,"NORMAL shape/type")
                require(np.allclose(np.linalg.norm(normal.astype(float),axis=1),1,atol=2e-6,rtol=0),"nonunit normal")
            primitives.append(dict(mesh=m,primitive=k,positions=v,faces=f,normals=normal))
    require(len(primitives)>0,"no render primitives")
    return primitives

def compare_single_mesh(obj_path,glb_path,positions,faces,obj_atol_m):
    """For a single shared-index primitive; multipart callers compare
    each primitive from read_glb against its manifest source mapping."""
    p,f=get_mesh(positions,faces);ob=read_obj(obj_path);gb=read_glb(glb_path)
    require(len(gb)==1,"use per-primitive mapping for multipart GLB")
    require(np.array_equal(ob["faces"],f) and np.array_equal(gb[0]["faces"],f),"export connectivity changed")
    require(ob["positions"].shape==p.shape and np.max(abs(ob["positions"]-p))<=obj_atol_m,"OBJ precision/correspondence")
    require(np.array_equal(gb[0]["positions"],p.astype(np.float32)),"GLB positional correspondence")
    return dict(obj_max_error_m=float(np.max(abs(ob["positions"]-p))),glb_float32_exact=True,face_identity_exact=True)

def finite_self_gate(vertices,faces,audit,allowed_boundary_pairs=()):
    """Use the independently audited finite-triangle FAST.audit
    same_mesh=True contract or independently equivalent callable.

    Strict interior crossings and coplanar area overlap fail even for
    shared-index pairs. Adjacent intended shared point/edge contact is
    not a self-crossing. Nonadjacent near/touch/threshold pairs remain
    unresolved unless specifically designated seam boundary contact;
    never let an allowance pardon an interior or area overlap.
    This is a sampled static surface test, not CCD/physical thickness.
    """
    p,f=get_mesh(vertices,faces)
    rows,summary=audit(p,f,p,f,0.,same_mesh=True)
    allowed={tuple(sorted(k)) for k in allowed_boundary_pairs};used=set()
    strict=[];overlap=[];unknown=[];near=[];adjacent=0
    for pair,r in rows.items():
        tag=r["contact"];shared=r["shared"]
        if tag=="strict_interior_cross":strict.append(pair)
        elif tag=="coplanar_overlap_or_near":overlap.append(pair)
        elif tag in ("degenerate_unresolved","coordinate_precision_unresolved") or r["distance_m"] is None:unknown.append(pair)
        elif shared:
            adjacent+=1
        elif tag!="separated" or r["clearance"]!="diagnostic_separated":
            if pair in allowed and tag in ("boundary_contact_or_near","coplanar_boundary_or_near"):
                used.add(pair)
            else:near.append(pair)
    return dict(candidate_pairs=len(rows),strict_crossings=len(strict),coplanar_area_overlap_or_near=len(overlap),
        unresolved_geometry=len(unknown),nonadjacent_unresolved_contact_or_band=len(near),
        adjacent_expected_or_shared_boundary=adjacent,explicit_boundary_allowances_used=len(used),
        static_finite_pass=not (strict or overlap or unknown or near),
        strict_or_overlap_pair_sample=(strict+overlap)[:10],
        unresolved_pair_sample=(unknown+near)[:10],continuous_time_or_physical_thickness_proven=False,
        broadphase_s=summary.get("broadphase_s"),narrowphase_s=summary.get("narrowphase_s"))
    
def _test():
    # Tetrahedron and two disjoint tetrahedra: closed shell chi=2 ->4.
    p=np.array([[0.,0.,0.],[1,0,0],[0,1,0],[0,0,1]])
    f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    a=topology_report(p,f,closed=True);assert a["components"]==1 and a["euler_per_component"]==[2]
    q=np.r_[p,p+3.];g=np.r_[f,f+4];a=topology_report(q,g,closed=True);assert a["components"]==2 and a["euler_per_component"]==[2,2]
    ff=f.copy();ff[2]=ff[2,::-1]
    try:topology_report(p,ff,closed=True)
    except ValueError:pass
    else:raise AssertionError("bad winding accepted")
    # Bow-tie vertex: two triangles joined only by a point.
    try:topology_report(np.r_[p,[[0.,-1.,1.]]],[[0,1,2],[0,3,4]],closed=False)
    except ValueError:pass
    else:raise AssertionError("bow-tie accepted")
    hist=[]
    for k in range(144):
        n=0 if k<10 else min(10,(k-10)//12+1)
        hist.append(dict(frame=k,timestamp_s=k/24,released_material_segment_order=list(range(n)),components=2 if n==10 else 1))
    assert tear_history_check(hist,10)["frames"]==144
    bad=[dict(x) for x in hist];bad[45]["released_material_segment_order"]=[0,2]
    try:tear_history_check(bad,10)
    except ValueError:pass
    else:raise AssertionError("out-of-order tear accepted")
    h=state_digest({"pos":p,"tri":f},{"frame":0,"tick":0})
    assert h==state_digest({"tri":f,"pos":p.copy()},{"tick":0,"frame":0})
    assert h!=state_digest({"pos":p,"tri":f},{"frame":1,"tick":1})
    # Independent small literal OBJ and minimal GLB reader controls.
    # Only synthetic tetrahedron data, not an actual curtain asset.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);obj=d/"fixture.obj";glb=d/"fixture.glb"
        obj.write_text("".join("v %.9f %.9f %.9f\n"%tuple(x) for x in p)+"".join("f %d %d %d\n"%tuple(x+1) for x in f),encoding="utf8")
        arrays=p.astype("<f4").tobytes()+f.astype("<u2").tobytes()
        J={"asset":{"version":"2.0"},"buffers":[{"byteLength":len(arrays)}],
          "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":len(p)*12},{"buffer":0,"byteOffset":len(p)*12,"byteLength":len(f)*6}],
          "accessors":[{"bufferView":0,"componentType":5126,"count":len(p),"type":"VEC3","min":p.min(0).tolist(),"max":p.max(0).tolist()},
                       {"bufferView":1,"componentType":5123,"count":f.size,"type":"SCALAR"}],
          "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}
        def write(J,data=arrays):
            a=json.dumps(J,separators=(",",":")).encode();a+=b" "*((-len(a))%4);b=data+b"\0"*((-len(data))%4)
            chunks=struct.pack("<I4s",len(a),b"JSON")+a+struct.pack("<I4s",len(b),b"BIN\0")+b
            glb.write_bytes(struct.pack("<4sII",b"glTF",2,12+len(chunks))+chunks)
        write(J);assert compare_single_mesh(obj,glb,p,f,1e-9)["glb_float32_exact"]
        J["nodes"][0]["translation"]=[0,1,0];write(J)
        try:read_glb(glb)
        except ValueError:pass
        else:raise AssertionError("node transform accepted")
        J["nodes"][0].pop("translation");J["accessors"][1]["count"]=999;write(J)
        try:read_glb(glb)
        except ValueError:pass
        else:raise AssertionError("accessor overflow accepted")
        obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1//0 2//0 3//0\n")
        try:read_obj(obj)
        except ValueError:pass
        else:raise AssertionError("zero normal index accepted")
    print("TEAR_QA_CONTROL_PASS")
if __name__=="__main__":_test()
