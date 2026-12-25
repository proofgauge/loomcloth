"""Small deterministic research contracts; full 144 actual evidence separate."""
import json
import struct
from dataclasses import replace

import numpy as np
import pytest

from loomcloth import tear
from loomcloth.physics import Cloth, ClothParams, pin_mask

def test_rest_metric_mass_weld_and_material_partition():
    c=tear.Curtain(moving_heading=False)
    assert len(c.rest)==2058 and len(c.faces)==3840
    assert np.isclose(c.mass.sum(),486) and np.isclose(c.rest_areas.sum(),194.4)
    assert np.isclose(np.ptp(c.initial_pos[:,0]),9) and np.isclose(np.ptp(c.initial_pos[:,1]),18)
    assert np.array_equal(c.material_ids[c.left_seam],c.material_ids[c.right_seam])
    count=np.unique(c.material_ids,return_counts=True)[1]
    assert np.count_nonzero(count==2)==49 and np.max(count)==2
    assert np.allclose(tear._areas(c.initial_pos,c.faces),c.rest_areas,atol=1e-12,rtol=0)
    p=c.initial_pos[c.edge_ids[:,1]]-c.initial_pos[c.edge_ids[:,0]]
    assert np.allclose(np.linalg.norm(p,axis=1),c.rest_len,atol=1e-12,rtol=0)
    assert c.last_tick_audit["material_gate"]
    f=c.frame();q=c.mesh(f);r=tear.topology_report(q,1)
    assert r["euler"]==2 and r["closed_oriented_edges"] and np.isclose(r["volume_m3"],14.58)

def test_logged_xpbd_is_same_math_as_existing_cpu():
    cols=5;rows=4;x,y=np.meshgrid(np.linspace(-1,1,cols),np.linspace(0,-1,rows))
    r=np.stack([x.ravel(),y.ravel(),np.zeros(x.size)],axis=1)
    c=Cloth(r,cols,rows,ClothParams(),pinned=pin_mask(cols,rows,"top-edge"))
    rng=np.random.default_rng(10)
    p=r+rng.normal(0,.02,r.shape);p[c.pinned]=r[c.pinned]
    for name in c.constraints:
        a=p.copy();b=p.copy()
        lam1=[rng.uniform(-.01,.01,len(pair)) for pair,_ in c.constraints[name]]
        lam2=[z.copy() for z in lam1]
        fq=np.zeros_like(a)
        c._solve(name,a,.01,lam1)
        tear._solve_logged(c,name,b,.01,lam2,fq,1/144)
        assert np.array_equal(a,b) and all(np.array_equal(x,y) for x,y in zip(lam1,lam2))
        assert np.all(fq[~c.pinned]==0) and np.isfinite(fq).all()
    assert np.allclose(p[c.pinned],r[c.pinned])

def test_same_clock_last_material_strip_no_point_only_join():
    c=tear.Curtain(moving_heading=False)
    assert c.release_ticks[-2]==c.release_ticks[-1]==648
    assert sum(c.release_ticks==648)==2
    assert all(sum(c.release_ticks>k)!=1 for k in range(tear.END_TICK+1))
    for k in (72,630,648):
        c.tick=k
        c.active_weld=c.release_ticks>=k
        oldp=c.positions();oldv=c.velocities()
        c._events_now()
        assert np.array_equal(oldp,c.positions())
        assert np.array_equal(oldv,c.velocities())
        assert np.array_equal(c.active_weld,c.release_ticks>k)
        frame=c.frame();q=c.mesh(frame)
        assert tear.topology_report(q,1 if c.active_weld.any() else 2)["euler"]==(2 if c.active_weld.any() else 4)

def test_heading_prescribed_clock_smooth_and_fixed_control():
    a=tear.Curtain(moving_heading=True);b=tear.Curtain(moving_heading=False)
    assert np.array_equal(a.initial_pos,b.initial_pos)
    assert np.array_equal(a.support_target(72),a.initial_pos)
    assert np.array_equal(b.support_target(648),b.initial_pos)
    delta=a.support_target(648)-a.initial_pos
    assert np.allclose(abs(delta[a.pin_mask,0]),tear.SUPPORT_SHIFT_EACH_M)
    assert np.all(delta[:,1:]==0)
    targets=np.stack([a.support_target(k)[a.pin_mask] for k in range(tear.END_TICK+1)])
    d=np.diff(targets,axis=0)*tear.TICK_HZ
    assert np.max(np.linalg.norm(d,axis=-1))<=.28125+1e-10
    assert np.array_equal(targets[0],targets[72])
    assert np.array_equal(targets[648],targets[-1])

def test_motion_state_frames_hold_invalid_geometry():
    c=tear.Curtain(moving_heading=True);f0=c.frame()
    q=c.mesh(f0)
    for bad in (-1,144,1.0,True):
        with pytest.raises(ValueError):c.advance_frame(bad)
    with pytest.raises(ValueError):c.mesh(replace(f0,tick=False))
    p=f0.positions.copy();p[200,0]=p[201,0]+1
    bad=replace(f0,positions=p,state_sha256=tear._state_hash(p,f0.velocities,f0.active_weld))
    with pytest.raises(ValueError):c.mesh(bad)
    p=f0.positions.copy();p[c.pin_mask,0]+=1
    bad=replace(f0,positions=p,state_sha256=tear._state_hash(p,f0.velocities,f0.active_weld))
    with pytest.raises(ValueError):c.mesh(bad)
    g=c.advance_frame(1)
    assert g.tick==6 and c.last_tick_audit["material_gate"] and c.last_tick_audit["projected_domain_chord_safe"]
    with pytest.raises(ValueError):c.advance_frame(0)
    assert c._material_hash()==c._initial_material_hash

def test_frame_zero_obj_glb_actual_geometry():
    c=tear.Curtain();f=c.frame();q=c.mesh(f)
    ob=tear.obj_bytes(q,f).decode("ascii").splitlines()
    p=np.array([[float(x) for x in line.split()[1:]] for line in ob if line.startswith("v ")])
    tris=np.array([[int(x.split("/")[0])-1 for x in line.split()[1:]] for line in ob if line.startswith("f ")])
    assert np.array_equal(p,q.positions) and np.array_equal(tris,q.faces)
    gb=tear.glb_bytes(q,f);magic,version,size=struct.unpack_from("<4sII",gb)
    assert magic==b"glTF" and version==2 and size==len(gb)
    n,tag=struct.unpack_from("<I4s",gb,12);assert tag==b"JSON"
    doc=json.loads(gb[20:20+n])
    r,typ=struct.unpack_from("<I4s",gb,20+n);assert typ==b"BIN\x00" and r==len(gb)-(28+n)
    raw=gb[28+n:]
    primitive=doc["meshes"][0]["primitives"][0]
    def acc(idx,dtype,shape):
        a=doc["accessors"][idx];v=doc["bufferViews"][a["bufferView"]]
        data=np.frombuffer(raw,dtype,offset=v.get("byteOffset",0)+a.get("byteOffset",0),count=a["count"]*{"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]])
        return data.reshape(-1,shape)
    assert np.array_equal(acc(primitive["attributes"]["POSITION"],"<f4",3),q.positions.astype("<f4"))
    assert np.array_equal(acc(primitive["indices"],"<u4",3),q.faces)
    assert np.array_equal(acc(primitive["attributes"]["_MATERIAL_ID"],"<f4",1).ravel(),q.material_ids)

