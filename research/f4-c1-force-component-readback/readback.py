"""One frozen geometry force-component readback; no deformation solver."""
import ast, sys, hashlib, json, math, resource, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'f4-c1-strip-equilibrium'
START=time.monotonic()
FROZEN={
 'f4-c1-strip-equilibrium/strip.py':'cd5b1b227b4200a761d8a5133fe778392953165586dd75f7c00150c3a4ebab72',
 'f4-c1-strip-equilibrium/PLAN.md':'fb59d8e9aa7894f6d09605d5a59a98fb5b922e6ceaccb5dcf01c4cb9a7da9247',
 'f4-c1-strip-equilibrium/actual/arrays.npz':'2eab5523af9d0d7559c3f0889ca867e4cf65e2843769d158f2cedea01d28797b',
 'f4-c1-strip-equilibrium/actual/evidence.json':'7b5f084b436e53e941f31f8e0bd90953ee4fb12092d2dd7109455eebcc685d3b',
 'f4-regge-projection/regge.py':'d41dea5e67a395260fbbe14cf7dd881ac6e77983592696206eb75d4c8f7c133f',
 'f4-hhj-curvature/hhj.py':'70a3779e57b42473ec2135c7214d2c5d63b976090d8e5d0c7d89b220fb378662',
 'f4-ruled-patch/ruled.py':'9d0b32669124c14105328898c3f09e07bffc31aec6156cd4c7e6dc5d12cccb61',
 'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
 'material-f4-surrogate/f4_gradient.py':'1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f',
 'face-invariant-certificate/face_exact.py':'0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57',
 '../../research-common-preflight-private-20261225/research_preflight.py':'524c7676c0f4e6811745a4b73d26036e043979214b35b3beec2b7797ef87d44b',
}
E={"status":"HOLD","scope":"One frozen .025 C1 geometry component readback; not solver/equilibrium acceptance.","actual_force_calls":[]}
RAW={}
def need(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def arrhash(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def fi(x): return float(x)
def nrm(a): return np.linalg.norm(a)
def diff(a,b):
    need(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),"comparison shape/nonfinite")
    d=a-b
    return {"array_equal":bool(np.array_equal(a,b)),"byte_equal":arrhash(a)==arrhash(b),
            "max_abs":fi(np.max(np.abs(d))),"l2":fi(nrm(d))}
def projector(A,rank_expected=None):
    U,S,V=np.linalg.svd(A,full_matrices=False)
    rank=int(np.sum(S>1e-10*S[0]))
    if rank_expected is not None: need(rank==rank_expected,"rank")
    return U[:,:rank],S,rank

def load_imports():
    dirs=['f4-hhj-curvature','f4-regge-projection','f4-ruled-patch','material-f4-surrogate','face-invariant-certificate','../../research-common-preflight-private-20261225']
    sys.path[:0]=[str((ROOT/d).resolve()) for d in dirs]
    import regge as RG
    import hhj as HJ
    import ruled, f4_unit, f4_gradient, face_exact, research_preflight
    mods=[RG,HJ,ruled,f4_unit,f4_gradient,face_exact,research_preflight]
    expected=['f4-regge-projection/regge.py','f4-hhj-curvature/hhj.py','f4-ruled-patch/ruled.py','material-f4-surrogate/f4_unit.py',
              'material-f4-surrogate/f4_gradient.py','face-invariant-certificate/face_exact.py','../../research-common-preflight-private-20261225/research_preflight.py']
    for m,p in zip(mods,expected): need(Path(m.__file__).resolve()==(ROOT/p).resolve() and sha(Path(m.__file__))==FROZEN[p],"module location/hash")
    E["module_paths"]={m.__name__:str(Path(m.__file__).resolve()) for m in mods}
    return RG,HJ,(f4_unit.YW,f4_unit.YF,f4_unit.BW,f4_unit.BF)

def work_basis(z):
    r=z["r"];s=z["s"];d=z["load0.025_last_d"];J=z["load0.025_last_J"].reshape(-1,33);C=z["clamp"]
    tau=d/np.linalg.norm(d,axis=1)[:,None];A=np.zeros((len(r),3,32))
    for v,x in enumerate(r[:,0]):
        for i in range(16):
            h=s[i+1]-s[i];u=np.clip((x-s[i])/h,0,1)
            A[v,[0,2],2*i]=(u-.5*u*u)*h*tau[i]
            A[v,[0,2],2*i+1]=(.5*u*u)*h*tau[i+1]
    A=A.reshape(-1,32);Qa,Sa,ra=projector(A,32)
    Qj,Sj,rj=projector(J,33)
    Qc,Sc,rc=projector(C.T,19)
    Ap=A-Qj@(Qj.T@A);Qn,Snew,rn=projector(Ap,15)
    membership=nrm(J[:,:17]-Qa@(Qa.T@J[:,:17]))
    need(membership<=1e-12 and nrm(C@A)<=1e-12 and nrm(C@J)<=1e-12 and nrm(Qj.T@Qn)<=1e-10,"virtual subspace consistency")
    RAW.update(radial32=A,Qa=Qa,Qj=Qj,Qnew=Qn,Qc=Qc)
    E["work_basis"]={"ranks":[ra,rj,rn,rc],"old_radial_membership_error":fi(membership),"C_radial":fi(nrm(C@A)),
                     "C_oldJ":fi(nrm(C@J)),"new_old_orthogonality":fi(nrm(Qj.T@Qn)),"new_singular":Snew.tolist(),
                     "radial_singular":Sa.tolist(),"scope":"analytic virtual basis from stored directions, no actual moved geometry"}
    return Qa,Qj,Qn,Qc

def analyze(z,P,components,original,edge_by):
    r=z["r"];d=z["load0.025_last_d"];s=z["s"];mass=z["mass"];C=z["clamp"]
    W=fi(.025*9.81*mass.sum());L=.06
    Qa,Qj,Qn,Qc=work_basis(z)
    def free(v):
        x=v.ravel();return (x-Qc@(Qc.T@x)).reshape(v.shape)
    f=free(original);oldfree=z["load0.025_clamp_free_residual"].reshape(-1,3)
    E["old_free_readback"]=diff(f,oldfree)
    need(E["old_free_readback"]["max_abs"]<=E["tolerance_N"],"saved free projection mismatch")
    total_n=nrm(f);newt=Qn.T@f.ravel();new_n=nrm(newt)
    tau=np.stack([np.interp(r[:,0],s,d[:,a]) for a in range(2)],axis=1);tau/=np.linalg.norm(tau,axis=1)[:,None]
    ii=np.rint(r[:,0]/.06*32).astype(int);jj=np.rint((r[:,1]+.0025)/.005*4).astype(int)
    need(len(set(zip(ii,jj)))==165 and np.array_equal(r[:,0],.06*ii/32) and np.array_equal(r[:,1],-.0025+.005*jj/4),"reference row IDs")
    out={}
    for key,v in {**components,**edge_by,"total":original}.items():
        ff=free(v);tf=ff.ravel();un=Qn.T@tf
        local=np.column_stack((ff[:,0]*tau[:,0]+ff[:,2]*tau[:,1],ff[:,1],-ff[:,0]*tau[:,1]+ff[:,2]*tau[:,0]))
        pnorm=nrm(v);net=v.sum(0);mom=np.cross(P,v).sum(0);riglim=1e-10*max(W,math.sqrt(len(P))*pnorm)
        item={"norm_N":fi(pnorm),"free_norm_W":fi(nrm(tf)/W),"net_N":net.tolist(),"moment_Nm":mom.tolist(),
              "net_W":(net/W).tolist(),"moment_WL":(mom/(W*L)).tolist(),"rigid_limit_N":riglim,"rigid_moment_limit_Nm":riglim*L,
              "local_component_norm_W":(np.linalg.norm(local,axis=0)/W).tolist(),
              "signed_total_free_direction_W":fi(np.dot(tf,f.ravel())/(total_n*W)),
              "fixed_radial32_projection_W":fi(nrm(Qa.T@tf)/W),"new15_projection_W":fi(nrm(un)/W),
              "signed_total_new15_direction_W":fi(np.dot(un,newt)/(new_n*W)),
              "new15_coordinates_N":un.tolist(),
              "longitudinal_rows_net_N":np.stack([ff[ii==i].sum(0) for i in range(33)]).tolist(),
              "longitudinal_rows_local_N":np.stack([local[ii==i].sum(0) for i in range(33)]).tolist(),
              "width_rows_net_N":np.stack([ff[jj==j].sum(0) for j in range(5)]).tolist()}
        if key in ("g_mem","g_HHJvol","g_HHJedge"):
            item["rigid_pass"]=bool(nrm(net)<=riglim and nrm(mom)<=riglim*L)
            need(item["rigid_pass"],key+" rigid imbalance")
        RAW[key+"_free"]=ff;RAW[key+"_local"]=local;out[key]=item
    E["forces"]=out;E["weight_N"]=W
    grav=components["g_gravity"]
    E["total_rigid_closure_minus_gravity"]={"net_N":(original-grav).sum(0).tolist(),"moment_Nm":np.cross(P,original-grav).sum(0).tolist()}
    need(nrm((original-grav).sum(0))<=1e-10*W and nrm(np.cross(P,original-grav).sum(0))<=1e-10*W*L,"total rigid internal closure")

def run():
    before={k:sha(ROOT/k) for k in FROZEN};E["frozen_before"]=before;need(before==FROZEN,"frozen source hash")
    z=np.load(BASE/'actual/arrays.npz',allow_pickle=False);old=json.loads((BASE/'actual/evidence.json').read_text())
    need(old["source_sha"]==FROZEN['f4-c1-strip-equilibrium/strip.py'] and old["arrays_sha"]==FROZEN['f4-c1-strip-equilibrium/actual/arrays.npz'],"source evidence link")
    P=z["load0.025_last_P"];r=z["r"];f3=z["f3"];f6=z["f6"];mass=z["mass"];g0=z["load0.025_full_force"]
    need(P.shape==(165,3) and r.shape==(165,2) and f3.shape==(64,3) and f6.shape==(64,6) and mass.shape==(165,) and np.isfinite(P).all() and g0.shape==P.shape,"frozen geometry schema")
    P.setflags(write=False);r.setflags(write=False);f3.setflags(write=False);f6.setflags(write=False)
    beforeP=arrhash(P);E["frozen_P_sha256"]=beforeP;RAW["P_frozen"]=P;RAW["r_frozen"]=r;RAW["f3"]=f3;RAW["f6"]=f6;RAW["g_stored"]=g0
    RG,HJ,props=load_imports()
    def stored_mesh(n,alt=False):
        need(n==16 and alt is False,"frozen reference setup only")
        U=r[f3];dm=np.stack((U[:,1]-U[:,0],U[:,2]-U[:,0]),axis=-1)
        inv=np.linalg.inv(dm);ar=np.linalg.det(dm)/2
        need(np.all(ar>0),"rest orientation")
        return r,f3,f6,np.unique(f3),inv,ar
    # Use the original reference quadrature setup, supply stored coordinates rather than regenerate even rest mesh.
    old_mesh=HJ.mesh;HJ.mesh=stored_mesh
    try: ctx,setup=HJ.setup(16,False)
    finally: HJ.mesh=old_mesh
    need(np.array_equal(ctx["r"],r) and np.array_equal(ctx["f3"],f3) and np.array_equal(ctx["f6"],f6),"stored setup identity")
    E["reference_setup"]=setup
    # Only these 5 original function definitions; no strip import, solver, or runner.
    path=BASE/'strip.py';tree=ast.parse(path.read_text());names={"dot","norm","normal_pull","assemble_full","full_hhj"}
    defs=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    need({node.name for node in defs}==names and len(defs)==5,"exact extracted function list")
    ns={"np":np,"HJ":HJ}
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),"exec"),ns)
    original_assemble=ns["assemble_full"]
    gvol=np.zeros_like(P);gedge=np.zeros_like(P);captures=[]
    def tracked(local,ids,dst):
        k=len(captures);need(k<3,"unexpected original assembly passes")
        original_assemble(local,ids,dst)
        original_assemble(local,ids,gvol if k==0 else gedge)
        captures.append((local.copy(),ids.copy()))
    ns["assemble_full"]=tracked
    E["actual_force_calls"].append("original RG.integrate order16 frozen P")
    mem,md=RG.integrate(P,ctx["f6"],ctx["inv"],ctx["ar"],2,ctx["C2"],props,16,True,True,False)
    E["actual_force_calls"].append("original strip.full_hhj one call order16 frozen P, exact assembly capture")
    eb,gb,hd=ns["full_hhj"](ctx,P,16)
    need(len(captures)==3 and captures[0][0].shape==(64,6,3) and all(a[0].shape==(len(ctx["adj"]),6,3) for a in captures[1:]),"assembly count/shape")
    gg=np.zeros_like(P);gg[:,2]=-.025*9.81*mass
    gm=mem["gradient"];original=gm+gb+gg;split=gm+gvol+gedge+gg
    tol=max(1e-13,1e-10*fi(np.max(np.abs(g0))));E["tolerance_N"]=tol
    E["comparisons"]={"original_vs_stored":diff(original,g0),"split_vs_stored":diff(split,g0),"bend_split_vs_original":diff(gvol+gedge,gb)}
    RAW.update(g_mem=gm,g_HHJvol=gvol,g_HHJedge=gedge,g_gravity=gg,g_HHJoriginal=gb,g_total_original=original,g_total_split=split,
               g_vol_local=captures[0][0],vol_ids=captures[0][1],g_edge_left_local=captures[1][0],edge_left_ids=captures[1][1],
               g_edge_right_local=captures[2][0],edge_right_ids=captures[2][1],adj=ctx["adj"],edges=ctx["ey"],
               hhj_v=hd["v"],hhj_j=hd["j"],hhj_m=hd["m"],edge_angles=hd["delta"])
    need(all(x["max_abs"]<=tol for x in E["comparisons"].values()),"force readback mismatch")
    oldroot=old["loads"][0]["root"];eg=-.025*9.81*fi(mass@P[:,2])
    En={"Em":fi(mem["energy"]),"Eb":fi(eb),"Eg":eg,"E":fi(mem["energy"]+eb+eg)}
    E["energy"]={k:{"recomputed":v,"stored_direct":oldroot[k],"abs_error":abs(v-oldroot[k])} for k,v in En.items()}
    need(all(x["abs_error"]<=max(1e-14,2e-8*abs(x["stored_direct"])) for x in E["energy"].values()),"energy old tolerance")
    E["HHJ"]={"edge_angle_max":fi(np.max(np.abs(hd["delta"]))),"edge_functional_l2":fi(nrm(hd["j"])),"volume_functional_l2":fi(nrm(hd["v"])),"moment_solve_residual":fi(hd["residual"])}
    # Orientation decomposition of the actual 78 original internal-edge adjoint pairs.
    ee=ctx["ey"][ctx["adj"][:,0]];delta=r[ee[:,1]]-r[ee[:,0]]
    groups={"edge_s_aligned":delta[:,1]==0,"edge_t_aligned":delta[:,0]==0,
            "edge_diagonal":(delta[:,0]!=0)&(delta[:,1]!=0)}
    need(sum(int(x.sum()) for x in groups.values())==len(ee),"edge group partition")
    edges={}
    for key,mask in groups.items():
        g=np.zeros_like(P)
        for local,ids in captures[1:]:original_assemble(local[mask],ids[mask],g)
        edges[key]=g;RAW[key]=g
    edge_sum=sum(edges.values(),np.zeros_like(P));E["edge_groups"]={"counts":{k:int(m.sum()) for k,m in groups.items()},"sum_vs_all":diff(edge_sum,gedge)}
    need(E["edge_groups"]["sum_vs_all"]["max_abs"]<=tol,"edge partition closure")
    analyze(z,P,{"g_mem":gm,"g_HHJvol":gvol,"g_HHJedge":gedge,"g_gravity":gg},original,edges)
    need(arrhash(P)==beforeP,"actual geometry modified")
    after={k:sha(ROOT/k) for k in FROZEN};E["frozen_after"]=after;need(after==before,"source mutated")
    E["status"]="READBACK_COMPONENTS_MATCH_ONLY_OLD_EQUILIBRIUM_HOLD"

if __name__=="__main__":
    resource.setrlimit(resource.RLIMIT_CPU,(20,20))
    E.update(plan_sha=sha(HERE/"PLAN.md"),source_sha=sha(Path(__file__)))
    try:run()
    except Exception as exc:E["error"]=type(exc).__name__+": "+str(exc)
    np.savez(HERE/"components.npz",**RAW);E["components_sha"]=sha(HERE/"components.npz")
    E.update(wall_s=fi(time.monotonic()-START),cpu_s=fi(time.process_time()),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (HERE/"evidence.json").write_text(json.dumps(E,indent=2,allow_nan=False)+"\n")
    print(E["status"],E.get("error"),E["actual_force_calls"],E["wall_s"],flush=True)
    if E["status"]=="HOLD":raise SystemExit(1)
