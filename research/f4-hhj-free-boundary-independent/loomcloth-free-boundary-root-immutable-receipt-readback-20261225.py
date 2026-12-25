# Independent saved raw receipt verification of root-executed fixed-state HHJ diagnostic.
# No import of boundary runner, no solve, no new geometry.
from pathlib import Path
import hashlib,json,time
from collections import Counter
import numpy as np
p=Path("loomcloth-free-boundary-independent-root-20261225");t0=time.perf_counter()
pins={"boundary-independent.py":"e507d905022c098c2a0822a129fd0b5f84e909eef103645d4801b00921226982","PLAN.md":"6e3a0e85928fe7d49a14820466fcac1aa71277ff4c6a1496b3e80ffecb06024e","actual/actual-start.json":"9e7fe90b41895fceeec2a91dd339c91c630356416241ef6777f5e0fb97f12111","actual/evidence.json":"9b11a0e63449629c3bfc7d2706602ddc2f5652b0cdf4282c4f0911348c28bea7","actual/preflight.json":"386590572c9f9b9f4cafcee8336dbac6675d73b445f93584118c28473b31eb0e","actual/raw-receipt.json":"5fa9dc1f409f2db1fe29346a60b9f82ac0be2b14f42d8db70e2d31d0474047b4","actual/raw.npz":"d5ecdb16d2e0d233af9c4c5ca9491e574122ba5b030a264fb69fab0ffa550196"}
sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest();ss=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
assert all(sha(p/k)==v for k,v in pins.items())
a=p/"actual";r=json.loads((a/"raw-receipt.json").read_text());e=json.loads((a/"evidence.json").read_text());pf=json.loads((a/"preflight.json").read_text());start=json.loads((a/"actual-start.json").read_text())
assert r["raw_file_sha256"]==pins["actual/raw.npz"] and e["raw_receipt_sha256"]==pins["actual/raw-receipt.json"] and r["state"]=="RAW_PRESERVED_BEFORE_ACTUAL_SUMMARY"
assert r["source_sha256"]==e["source_sha256"]==pf["source_sha256"]==pins["boundary-independent.py"]
assert r["plan_sha256"]==e["plan_sha256"]==pf["plan_sha256"]==pins["PLAN.md"]
assert pf["passed"] and e["old_boundary_HOLD"] and e["old_G1_HOLD"] and e["status"]=="FIXED_STATE_FREE_TRACE_DIAGNOSTIC_COMPLETE__EQUILIBRIUM_HOLD"
assert len(pf["dummy"]["negative_cases"])==9 and len(pf["mass_negative"])==3 and len(pf["mask_negative"])==3
base=Path("loomcloth-tear-curtain-local/corrected")
assert all(sha(base/k)==v for k,v in r["inputs"].items())
raw=np.load(a/"raw.npz",allow_pickle=False);assert set(raw.files)==set(r["arrays"])
for k,v in r["arrays"].items():
    z=raw[k];assert np.isfinite(z).all() and list(z.shape)==v["shape"] and z.dtype.str==v["dtype"] and ss(z)==v["sha256"]
P=raw["P"];assert ss(P)==r["P_sha256"]==start["P_sha256"]
G1=np.load(base/"f4-g1-split-radial/actual/arrays.npz",allow_pickle=False);HHJ=np.load(base/"f4-hhj-curvature/actual/geometry.npz",allow_pickle=False)
G1e=json.loads((base/"f4-g1-split-radial/actual/evidence.json").read_text())
ref=json.loads((base/"f4-c1-strip-equilibrium/actual/evidence.json").read_text())["loads"][0]["reference"]["metrics"]["clamp_moment_Nm"]
bits=lambda a,b:a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
for k,key in [("P","last_P"),("rho","last_rho"),("old_d","old_d"),("r","r"),("f","f3"),("f6","f6"),("clamp","clamp"),("mass","mass"),("v","last_v"),("j","last_j"),("m_saved","last_m")]:assert bits(raw[k],G1[key])
assert bits(raw["M"],HHJ["n16_alt0_mass_warp"])
# Verify exact material edge partition independently from actual P1 connectivity.
f=raw["f"];r=raw["r"];c=Counter(tuple(sorted((int(x),int(y)))) for a,b,d in f for x,y in [(a,b),(b,d),(d,a)])
edges=np.array(sorted(c),dtype=np.int64);assert bits(edges,raw["ey"])
groups={k:[] for k in ("clamp","tip","side_minus","side_plus","interior")}
for i,(a,b) in enumerate(edges):
    p0=r[[a,b]]
    if c[(a,b)]==2:k="interior"
    elif np.all(p0[:,0]==r[:,0].min()):k="clamp"
    elif np.all(p0[:,0]==r[:,0].max()):k="tip"
    elif np.all(p0[:,1]==r[:,1].min()):k="side_minus"
    elif np.all(p0[:,1]==r[:,1].max()):k="side_plus"
    else:raise ValueError("invalid boundary")
    groups[k].append(i)
assert {k:len(v) for k,v in groups.items()}=={"clamp":2,"tip":2,"side_minus":16,"side_plus":16,"interior":78}
F=np.array(sorted([k for i in groups["tip"]+groups["side_minus"]+groups["side_plus"] for k in (2*i,2*i+1)]),dtype=np.int64)
I=np.setdiff1d(np.arange(420),F);assert bits(F,raw["F"]) and bits(I,raw["I"])
M=raw["M"];v=raw["v"];j=raw["j"];b=raw["b"];assert bits(v+j,b)
m=raw["m_old"];eta=raw["m_new"];assert np.all(eta[F]==0)
close=lambda a,b,atol=1e-13,rtol=1e-9:np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
def mag(a):return float(np.linalg.norm(a.ravel()))
def mx(a):return float(np.max(abs(a)))
def residual(q,Q):return mag(q)/max(mag(Q),1e-20)
old=.5*float(b@m);new=.5*float(b@eta);distance=.5*float((m-eta)@M@(m-eta))
assert residual(M@m-b,b)<=1e-10 and residual((M@eta-b)[I],b[I])<=1e-10
assert abs(old-new-distance)<=max(1e-20,2e-8*old)
close([old,new,distance],[e["dual"][k] for k in ("old_J","new_J","distance_J")],1e-20)
close(new,.5*eta@M@eta,1e-20);close(old,.5*m@M@m,1e-20)
close(mag((b-M@eta)[F]),e["dual"]["excluded_residual_norm"],1e-15)
for tag,z in [("old",m),("new",eta)]:
    for k,ids in groups.items():
        i=np.array(ids);a0=z[2*i];a1=z[2*i+1];mx0=mx(np.r_[4*a0-6*a1,-2*a0+6*a1])
        close(mx0,e[tag+"_trace"][k]["max_abs_endpoint"],1e-18)
        if tag=="new" and k in ("side_minus","side_plus","tip"):assert mx0==0
# Independently pull back *saved* differential matrices, no reassembly.
C=raw["clamp"];_,ss,V=np.linalg.svd(C,full_matrices=False);Qc=V.T;assert np.sum(ss>ss[0]*1e-10)==19
W=.025*9.81*raw["mass"].sum();pro=lambda Q,x:Q@(Q.T@x)
basis={"radial":raw["Qradial"],"old_radial":raw["Qoldradial"],"extra_radial":raw["Qextra"],"old_all":raw["Qoldall"],"angle":raw["Qangle"]}
_,sang,_=np.linalg.svd(raw["Jangle"],full_matrices=False);assert np.sum(sang>sang[0]*1e-10)==16 and mx(C@raw["Jangle"])<1e-10
for k,Q in basis.items():assert mx(Q.T@Q-np.eye(Q.shape[1]))<1e-10 and mx(C@Q)<1e-10
metrics={}
for tag,z in [("old",m),("new",eta)]:
    gg={k:raw[tag+"_"+k] for k in ["g_mem","g_volume","g_edge","g_gravity"]};g=raw[tag+"_g"];close(sum(gg.values()),g,1e-19)
    assert bits(gg["g_mem"],G1["last_g_mem"]) and bits(gg["g_gravity"],G1["last_g_gravity"])
    vv=(raw["Jv16"].T@z).reshape(165,3);ee=(raw["Jj16"].T@z).reshape(165,3)
    close(vv,gg["g_volume"],1e-18);close(ee,gg["g_edge"],1e-18)
    if tag=="old":
        for k,x in gg.items():close(x,G1["last_"+k],1e-17)
        close(g,G1["last_g"],1e-17)
    q8=raw["m_"+tag+"8"];b8=raw["v8"]+raw["j8"];d8=(M@q8-b8)
    assert residual(d8 if tag=="old" else d8[I],b8 if tag=="old" else b8[I])<=1e-10
    qenergy=.5*b8@q8;g8=gg["g_mem"]+gg["g_gravity"]+(raw["Jv8"].T@q8).reshape(165,3)+(raw["Jj8"].T@q8).reshape(165,3)
    close(mx(g-g8),e["quadrature_8_16"][tag]["force_error_N"],1e-18)
    close(abs((old if tag=="old" else new)-qenergy),e["quadrature_8_16"][tag]["bending_energy_error_J"],1e-20)
    internal=gg["g_mem"]+gg["g_volume"]+gg["g_edge"];fnet=mag(internal.sum(0));torque=mag(np.cross(P,internal).sum(0));assert fnet<=1e-9 and torque<=1e-9
    f0=g.ravel();sup=pro(Qc,f0);free=f0-sup;w=free.reshape(33,5,3);mean=np.broadcast_to(w.mean(1,keepdims=True),w.shape);dev=w-mean
    even=(dev+dev[:,::-1])/2;odd=(dev-dev[:,::-1])/2
    summary=e["summary"][tag]
    def rm(x):return np.array([mag(x),mx(x),mag(x)/W,mx(x)/W])
    for k,x in [("full",free),("width_uniform",mean),("width_deviation",dev),("width_even",even),("width_odd",odd),*[(k,pro(Q,free)) for k,Q in basis.items()]]:
        close(rm(x),[summary[k][h] for h in ("l2_N","inf_N","l2_W","inf_W")],1e-11)
    sf=sup.reshape(165,3);gf=-gg["g_gravity"];Fsup=sf.sum(0);Msup=np.cross(P,sf).sum(0);Fg=gf.sum(0);Mg=np.cross(P,gf).sum(0)
    errF=mag(Fsup+Fg);errM=mag(Msup+Mg);errref=abs(mag(Msup)-abs(ref))/abs(ref)
    close([errF,errM,errref],[summary[k] for k in ("force_error_N","moment_error_Nm","reference_moment_rel_error")],1e-12)
    for key,part in gg.items():
        vv=part.ravel();fpart=vv-pro(Qc,vv);rec=summary["component"][key]
        for k,vv in [("full_nodal",vv),("clamp_free",fpart),("radial",pro(basis["radial"],fpart)),("angle",pro(basis["angle"],fpart))]:close(rm(vv),[rec[k][h] for h in ("l2_N","inf_N","l2_W","inf_W")],1e-11)
    metrics[tag]={"full_l2_W":mag(free)/W,"full_inf_W":mx(free)/W,"support_force_err_N":errF,"support_moment_err_Nm":errM,"reference_moment_error":errref,"radial_l2_W":mag(pro(basis["radial"],free))/W,"shared_angle_l2_W":mag(pro(basis["angle"],free))/W,"width_deviation_l2_W":mag(dev)/W,"width_even_l2_W":mag(even)/W,"width_odd_l2_W":mag(odd)/W,"internal_force_N":fnet,"internal_torque_Nm":torque}
    assert metrics[tag]["full_l2_W"]>1e-4 and metrics[tag]["full_inf_W"]>1e-5 and errF>1e-4*W and errM>1e-4*W*.06 and errref>.02
o=metrics["old"];n=metrics["new"];imp=1-n["full_l2_W"]/o["full_l2_W"]
assert imp<.25 and n["support_moment_err_Nm"]>o["support_moment_err_Nm"] and n["support_force_err_N"]<o["support_force_err_N"]
assert not e["summary"]["screen"]["future_solve_motivation"]
print("raw verified",len(raw.files),"dual",old,new,"diff",old-new,"relative decrease",(old-new)/old,"mismatch",abs(old-new-distance),"metrics",json.dumps(metrics),"improvement",imp,"wall",time.perf_counter()-t0)
print("Original and fixed-state equilibrium HOLD; saved raw receipt independent readback only.")
