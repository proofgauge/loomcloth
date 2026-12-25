"""Independent prospective fixed-state HHJ free-edge moment test.
Run exactly once in authorized private workspace only. No original solver/runner import.
Use: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 30s python -B SOURCE --workspace WORKSPACE --plan PLAN --source-sha SHA --out NEWDIR
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse,hashlib,json,math,time,resource
from pathlib import Path
from collections import defaultdict
import numpy as np

PLAN_SHA="6e3a0e85928fe7d49a14820466fcac1aa71277ff4c6a1496b3e80ffecb06024e"
PINS={
"f4-g1-split-radial/PLAN.md":"9d38c65668faa65489c6f7d8657baeca0ff668d89acf1c0dafbd8cb07ee38fc5",
"f4-g1-split-radial/split.py":"c4f0041cda6ee61f9395b23c4afb7deb983a03ff8c2581306ae75b5523262228",
"f4-g1-split-radial/actual/arrays.npz":"670dcdc4b48369f517165fe6024770fea5cd73fd73196b917c2415e7ef335c52",
"f4-g1-split-radial/actual/evidence.json":"b40832cec46916d6f7a018cfa8d010b8411d10dde03ea27869521c2d3d80a658",
"f4-c1-strip-equilibrium/actual/evidence.json":"7b5f084b436e53e941f31f8e0bd90953ee4fb12092d2dd7109455eebcc685d3b",
"f4-c1-strip-equilibrium/actual/arrays.npz":"2eab5523af9d0d7559c3f0889ca867e4cf65e2843769d158f2cedea01d28797b",
"f4-hhj-curvature/hhj.py":"70a3779e57b42473ec2135c7214d2c5d63b976090d8e5d0c7d89b220fb378662",
"f4-hhj-curvature/actual/geometry.npz":"eca29b4998f628082aa9ae3fc326134b8c4c240cf78415e75302a398cc0a12ce",
"f4-hhj-curvature/actual/evidence.json":"0202e9aa0901390096b56863201be15fe1b45e646c9d9a0b678c75f5739d1509",
"f4-hhj-free-boundary/PLAN.md":"587bf0eafc010a54858ad9f5c91729f0d2b4e267f614c7cda0ab29a0e570d2ad",
"f4-hhj-free-boundary/boundary.py":"807986b2dd1fef07738b6453821c21cc9350fd2f4a55b9e199d0e6050e7ab0f9",
"f4-hhj-free-boundary/actual/arrays.npz":"a1a0dd9c6b12dc6364707835a3f02d679d59f30fb16bdc4583bd3a40027804a0",
"f4-hhj-free-boundary/actual/evidence.json":"fafe278a3a7bd4cdb08fd3cb8336a5ea4a9739e1e989f16d64ed8017ba1a3ac3",
"f4-regge-projection/regge.py":"d41dea5e67a395260fbbe14cf7dd881ac6e77983592696206eb75d4c8f7c133f",
"material-f4-surrogate/f4_unit.py":"17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba",
"face-invariant-certificate/face_exact.py":"0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57"}
UV=np.array([[0.,0.],[1.,0.],[0.,1.]])
EDGES=((0,1),(1,2),(2,0))
U6=np.concatenate([UV,np.array([(UV[i]+UV[j])/2 for i,j in EDGES])])
LAW=np.array([7.6e-6,3.9e-6,.5*math.sqrt(7.6e-6*3.9e-6)])
G=9.81;LAM=.025;L=.06;PARTS=("g_mem","g_volume","g_edge","g_gravity")
N=420;NN=165;DOF=495;T=64
def ck(ok,msg):
    if not bool(ok):raise ValueError(str(msg))
def sha(p):
    q=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):q.update(b)
    return q.hexdigest()
def ss(x):return hashlib.sha256(x.tobytes()).hexdigest()
def finite_scalar(v,name):
    ck(type(v) in (float,int,np.float64,np.int64) and not isinstance(v,(bool,np.bool_)) and math.isfinite(float(v)),name+" scalar")
    return float(v)
def arr(x,shape,name,kind="f"):
    ck(type(x) is np.ndarray and x.shape==shape and x.dtype.kind==kind and x.dtype.itemsize==8 and np.isfinite(x).all(),name+" ndarray shape/dtype/finite")
    return x
def magnitude(x):return float(np.linalg.norm(np.asarray(x).ravel()))
def maxabs(x):return float(np.max(np.abs(x)))
def near(a,b,atol,rtol=0.):
    return np.asarray(a).shape==np.asarray(b).shape and maxabs(np.asarray(a)-np.asarray(b))<=max(atol,rtol*maxabs(np.asarray(b)))
def bits(a,b):return a is not None and b is not None and a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
def write_json(path,value):
    payload=json.dumps(value,indent=2,allow_nan=False,sort_keys=True)+"\n"
    with path.open("x",encoding="utf-8") as f:
        f.write(payload);f.flush();os.fsync(f.fileno())
    ck(json.loads(path.read_text())==json.loads(payload),"JSON readback")
def f64(x):return np.array(x,dtype=np.float64)
def rank_basis(J,k):
    u,s,v=np.linalg.svd(J,full_matrices=False)
    ck(np.sum(s>s[0]*1e-10)==k,"basis rank")
    return u[:,:k],float(s[k-1])
def project(U,v):return U@(U.T@v)
def mrec(v,W):
    return {"l2_N":magnitude(v),"inf_N":maxabs(v),"l2_W":magnitude(v)/W,"inf_W":maxabs(v)/W}
METRICS={"full","radial","old_radial","extra_radial","old_all","angle","width_uniform","width_deviation","width_even","width_odd"}
SIDE_KEYS=METRICS|{"force_support_N","force_gravity_N","moment_support_Nm","moment_gravity_Nm","force_error_N","moment_error_Nm","reference_moment_rel_error","full_pass","support_pass","reference_moment_pass","component","axis_l2","row_sum","internal_net_force_N","internal_net_torque_Nm","total_force_gravity_mismatch_N"}
def summary(P,old,new,C,Qn,Qo,Qe,Qall,Qang,W,refm):
    P=arr(P,(NN,3),"summary geometry");arr(C,(19,DOF),"summary clamp")
    for u,k in [(Qn,32),(Qo,17),(Qe,15),(Qall,33),(Qang,16)]:
        arr(u,(DOF,k),"summary basis")
        ck(maxabs(u.T@u-np.eye(k))<1e-10,"summary basis orthonormal")
    W=finite_scalar(W,"total weight");refm=finite_scalar(refm,"reference moment");ck(W>0 and abs(refm)>0,"positive denominators")
    Qc,_=rank_basis(C.T,19)
    def one(parts):
        ck(type(parts) is dict and set(parts)==set(PARTS),"force components schema")
        for k,x in parts.items():arr(x,(NN,3),k)
        g=sum(parts.values());v=g.ravel();sup=project(Qc,v);free=v-sup;d=free.reshape(33,5,3)
        uniform=np.broadcast_to(d.mean(1,keepdims=True),d.shape);dev=d-uniform
        even=(dev+dev[:,::-1])/2;odd=(dev-dev[:,::-1])/2
        ck(near(even+odd,dev,1e-18,1e-12),"width decomposition")
        ck(abs(magnitude(dev)**2-magnitude(even)**2-magnitude(odd)**2)<=1e-12*max(1e-20,magnitude(dev)**2),"width orthogonal")
        force=sup.reshape(NN,3).sum(0);mf=np.cross(P,sup.reshape(NN,3)).sum(0)
        fg=-parts["g_gravity"];wf=fg.sum(0);wm=np.cross(P,fg).sum(0)
        ef=magnitude(force+wf);em=magnitude(mf+wm);mr=abs(magnitude(mf)-abs(refm))/abs(refm)
        internal=parts["g_mem"]+parts["g_volume"]+parts["g_edge"]
        net=magnitude(internal.sum(0));torque=magnitude(np.cross(P,internal).sum(0));gf=magnitude(g.sum(0)+wf)
        result={k:mrec(x,W) for k,x in [("full",free),("radial",project(Qn,free)),("old_radial",project(Qo,free)),("extra_radial",project(Qe,free)),("old_all",project(Qall,free)),("angle",project(Qang,free)),("width_uniform",uniform),("width_deviation",dev),("width_even",even),("width_odd",odd)]}
        cr={}
        for k,x in parts.items():
            x=x.ravel();y=x-project(Qc,x)
            cr[k]={"full_nodal":mrec(x,W),"clamp_free":mrec(y,W),"radial":mrec(project(Qn,y),W),"angle":mrec(project(Qang,y),W)}
        result.update(force_support_N=force.tolist(),force_gravity_N=wf.tolist(),moment_support_Nm=mf.tolist(),moment_gravity_Nm=wm.tolist(),force_error_N=ef,moment_error_Nm=em,reference_moment_rel_error=mr,full_pass=bool(result["full"]["l2_W"]<=1e-4 and result["full"]["inf_W"]<=1e-5),support_pass=bool(ef<=1e-4*W and em<=1e-4*W*L),reference_moment_pass=bool(mr<=.02),component=cr,axis_l2=np.linalg.norm(d.reshape(-1,3),axis=0).tolist(),row_sum=d.sum(1).tolist(),internal_net_force_N=net,internal_net_torque_Nm=torque,total_force_gravity_mismatch_N=gf)
        ck(set(result)==SIDE_KEYS,"summary side keys")
        return result
    x=one(old);y=one(new);baseline=x["full"]["l2_W"];ck(baseline>0,"baseline residual nonzero")
    improve=1-y["full"]["l2_W"]/baseline
    screen={"full_residual_improvement":improve,"support_force_nonworse":bool(y["force_error_N"]<=x["force_error_N"]),"support_moment_nonworse":bool(y["moment_error_Nm"]<=x["moment_error_Nm"]),"future_solve_motivation":bool(improve>=.25 and y["force_error_N"]<=x["force_error_N"] and y["moment_error_Nm"]<=x["moment_error_Nm"]),"full_gates_pass":bool(y["full_pass"] and y["support_pass"] and y["reference_moment_pass"])}
    result={"old":x,"new":y,"screen":screen}
    # Explicit leaf-type check, catches float(array), unhandled numpy scalar, NaN/Inf.
    def check_tree(z):
        if type(z) is dict:
            ck(all(type(k) is str for k in z),"summary key")
            for v in z.values():check_tree(v)
        elif type(z) is list:
            for v in z:check_tree(v)
        elif type(z) in (float,int):ck(math.isfinite(z),"summary numeric finite")
        else:ck(type(z) is bool,"summary leaf type")
    check_tree(result)
    ck(json.loads(json.dumps(result,allow_nan=False))==result,"complete summary roundtrip")
    return result
def dummy_summary_preflight():
    # Actual-rank and actual-shape synthetic *force aggregation*, no physical state.
    E=np.eye(DOF);C=E[:,:19].T.copy();qn=E[:,19:51].copy();qo=qn[:,:17].copy();qe=qn[:,17:].copy();qa=E[:,19:52].copy();qang=E[:,52:68].copy()
    p=np.column_stack([np.repeat(np.linspace(0,.06,33),5),np.tile(np.linspace(-.0025,.0025,5),33),np.zeros(NN)])
    g=np.zeros((NN,3));g[50,2]=2.;g[50+4,2]=-1.;gravity=np.zeros_like(g);gravity[0,2]=-1.
    z=np.zeros_like(g);old={"g_mem":g,"g_volume":z.copy(),"g_edge":z.copy(),"g_gravity":gravity};new={**old,"g_mem":g*.5}
    args=(C,qn,qo,qe,qa,qang,1.,1.)
    r=summary(p,old,new,*args)
    ck(abs(r["old"]["full"]["l2_W"]-math.sqrt(5))<1e-14,"dummy full exact")
    ck(abs(r["new"]["full"]["l2_W"]-math.sqrt(5)/2)<1e-14 and r["screen"]["full_residual_improvement"]==.5,"dummy scaled exact")
    ck(r["old"]["width_even"]["l2_W"]>0 and r["old"]["width_odd"]["l2_W"]>0,"dummy higher rank aggregation")
    bad=[]
    for tag,pos,o,n,aa in [
        ("bad_shape",p,old,{**new,"g_mem":g.ravel()},args),
        ("nan",p,{**old,"g_edge":np.full_like(g,np.nan)},new,args),
        ("inf",p,{**old,"g_edge":np.full_like(g,np.inf)},new,args),
        ("bad_list",p,{**old,"g_mem":g.tolist()},new,args),
        ("scalar_vector",p,old,new,(*args[:-1],np.array([1.]))),
        ("bad_extra",p,{**old,"other":z},new,args),
        ("bad_missing",p,{k:v for k,v in old.items() if k!="g_edge"},new,args),
        ("bool_scalar",p,old,new,(*args[:-2],True,1.)),
        ("bad_basis",p,old,new,(C,qn[:,:31],qo,qe,qa,qang,1.,1.))]:
        try:summary(pos,o,n,*aa)
        except ValueError:bad.append(tag)
        else:raise ValueError("dummy invalid accepted "+tag)
    return {"full_shape_dummy":True,"negative_cases":bad,"old_full":r["old"]["full"],"new_full":r["new"]["full"],"width_even":r["old"]["width_even"],"width_odd":r["old"]["width_odd"]}
def quad(n):
    x,w=np.polynomial.legendre.leggauss(n);x=(x+1)/2;w=w/2
    uv=np.array([(u,(1-u)*v) for u in x for v in x]);qw=np.array([2*(1-u)*a*b for u,a in zip(x,w) for b in w])
    return x,w,uv,qw
def poly(uv):return np.concatenate([np.ones((*uv.shape[:-1],1)),uv],axis=-1)
def grad(uv,B):
    if uv.ndim==2:uv=np.broadcast_to(uv,(len(B),*uv.shape))
    l=np.concatenate([1-uv.sum(2)[:,:,None],uv],axis=2)
    return np.concatenate([B[:,None,:,:]*(4*l[:,:,:,None]-1),np.stack([4*(l[:,:,a,None]*B[:,None,b,:]+l[:,:,b,None]*B[:,None,a,:]) for a,b in EDGES],axis=2)],axis=2)
def second(B):
    return np.concatenate([4*np.einsum("tai,taj->taij",B,B),np.stack([4*(np.einsum("ti,tj->tij",B[:,a],B[:,b])+np.einsum("ti,tj->tij",B[:,b],B[:,a])) for a,b in EDGES],axis=1)],axis=1)
def dvec(K):return np.stack([K[...,0,0],K[...,1,1],2*K[...,0,1]],axis=-1)
def dot(a,b):return np.sum(a*b,axis=-1)
def nfield(p):
    cr=np.cross(p[...,0],p[...,1]);jac=np.linalg.norm(cr,axis=-1);ck(jac.min()>1e-12,"positive surface Jacobian")
    return cr/jac[...,None],jac
def dnfield(F,dF,n,jac):
    dc=np.cross(dF[...,0],F[...,1])+np.cross(F[...,0],dF[...,1])
    return (dc-dot(dc,n)[...,None]*n)/jac[...,None]
def geometry_setup(Z,A):
    z=lambda k:Z["n16_alt0_"+k]
    r=arr(A["r"],(NN,2),"rest");f=arr(A["f3"],(T,3),"faces","i");f6=arr(A["f6"],(T,6),"P2 faces","i")
    for k in ("r","f3","f6"):ck(bits(A[k],z(k)),"HHJ frozen rest "+k)
    R=r[f];Jr=np.stack([R[:,1]-R[:,0],R[:,2]-R[:,0]],axis=-1);inv=np.linalg.inv(Jr);B=np.concatenate([-inv.sum(1)[:,None,:],inv],axis=1);ar=np.linalg.det(Jr)/2
    ck(np.min(ar)>0 and near(ar,z("ar"),1e-20),"rest orientation area")
    HH=second(B);ck(near(HH,z("HH"),1e-10,1e-12),"shape Hessians")
    raw=defaultdict(list);ori=np.zeros((T,3,2),dtype=np.int64)
    for t,face in enumerate(f):
        ck(len(set(map(int,face)))==3,"triangle unique")
        for k,(a,b) in enumerate(EDGES):
            i,j=sorted([int(face[a]),int(face[b])]);u,v=(a,b) if face[a]<face[b] else (b,a);ori[t,k]=[u,v]
            raw[(i,j)].append((t,u,v,int(f6[t,3+k]),a==u))
    ey=np.array(sorted(raw),dtype=np.int64);ids={tuple(q):i for i,q in enumerate(ey)}
    ck(bits(ey,z("ey")) and bits(ori,z("orient")) and len(ey)==114,"canonical edges")
    adj=[];groups={k:[] for k in ("clamp","tip","side_minus","side_plus","interior")}
    s0=A["s"][0];s1=A["s"][-1]
    for i,(u,v) in enumerate(ey):
        ls=raw[(u,v)];p=r[[u,v]]
        if len(ls)==2:
            ck(ls[0][3]==ls[1][3] and ls[0][4]!=ls[1][4],"shared orientation and midside")
            left=next(x for x in ls if x[4]);right=next(x for x in ls if not x[4])
            adj.append([i,left[0],right[0],left[1],left[2],right[1],right[2]]);k="interior"
        else:
            ck(len(ls)==1,"manifold")
            if (p[:,0]==s0).all():k="clamp"
            elif (p[:,0]==s1).all():k="tip"
            elif (p[:,1]==r[:,1].min()).all():k="side_minus"
            elif (p[:,1]==r[:,1].max()).all():k="side_plus"
            else:raise ValueError("unknown boundary")
        groups[k].append(i)
    ck({k:len(v) for k,v in groups.items()}=={"clamp":2,"tip":2,"side_minus":16,"side_plus":16,"interior":78},"material boundary groups")
    adj=np.array(adj,dtype=np.int64);ck(bits(adj,z("adj")),"interior edge orientation")
    fe=np.array(sorted(groups["tip"]+groups["side_minus"]+groups["side_plus"]),dtype=np.int64)
    FI=(2*fe[:,None]+np.arange(2)).ravel();I=np.setdiff1d(np.arange(N),FI)
    def masktest(x):
        ck(type(x) is np.ndarray and x.dtype.kind=="i" and x.shape==(68,) and len(set(x.tolist()))==68 and np.array_equal(np.sort(x),FI),"exact free mask")
    masktest(FI)
    mask_negative=[]
    for label,x in [("short",FI[:-1]),("clamp_replace",np.r_[FI[:-1],2*groups["clamp"][0]]),("interior_replace",np.r_[FI[:-1],2*groups["interior"][0]])]:
        try:masktest(x)
        except ValueError:mask_negative.append(label)
        else:raise ValueError("bad mask accepted "+label)
    ck(I.shape==(352,),"principal mask")
    tau=r[ey[:,1]]-r[ey[:,0]];el=np.linalg.norm(tau,axis=1);tau/=el[:,None];mu=np.column_stack([-tau[:,1],tau[:,0]])
    ck(near(mu,z("mu"),1e-14) and near(el,z("el"),1e-15),"material conormal")
    ma=np.zeros((T,9,9));maps=np.zeros((T,9),dtype=np.int64)
    for t,face in enumerate(f):
        for k,(a,b) in enumerate(EDGES):
            a,b=ori[t,k];ei=ids[(int(face[a]),int(face[b]))];maps[t,2*k:2*k+2]=[2*ei,2*ei+1]
            zz=np.array([mu[ei,0]**2,mu[ei,1]**2,2*mu[ei,0]*mu[ei,1]])
            ma[t,2*k]=np.outer(np.r_[1.,(UV[a]+UV[b])/2],zz).ravel()
            ma[t,2*k+1]=np.outer(np.r_[.5,UV[a]/6+UV[b]/3],zz).ravel()
        maps[t,6:]=2*len(ey)+3*t+np.arange(3)
        for k in range(3):ma[t,6+k]=np.outer([1,1/3,1/3],np.eye(3)[k]).ravel()
    ci=np.linalg.inv(ma);ck(bits(maps,z("maps")) and near(ci,z("ci"),1e-10),"moment maps and basis")
    gram=np.array([[1,1/3,1/3],[1/3,1/6,1/12],[1/3,1/12,1/6]])
    loc=ci.transpose(0,2,1)@np.kron(gram,np.diag(1/LAW))@ci*ar[:,None,None]
    rr=np.zeros((N,N));np.add.at(rr,(maps[:,:,None],maps[:,None,:]),loc)
    M=arr(z("mass_warp"),(N,N),"frozen exact mass");err=maxabs(rr-M)/maxabs(M)
    ck(err<1e-11,"independently reconstructed mass")
    return dict(r=r,f=f,f6=f6,B=B,HH=HH,ar=ar,ci=ci,maps=maps,ey=ey,adj=adj,el=el,tau=tau,mu=mu,groups=groups,F=FI,I=I,M=M,mass_error=err,mask_negative=mask_negative)
def fact(M):
    ck(M.ndim==2 and M.shape[0]==M.shape[1] and np.isfinite(M).all(),"moment mass shape")
    ck(np.min(np.diag(M))>0,"positive mass diagonal");ds=np.sqrt(np.diag(M))
    S=M/ds[:,None]/ds[None,:];sy=maxabs(S-S.T)/max(1,maxabs(S));eig=np.linalg.eigvalsh(S)
    ck(sy<=1e-12 and eig[0]>1e-10*eig[-1],"SPD mass")
    # Fixed no shift. Symmetry limit above; no change to matrix for solve.
    return ds,S,{"scaled_min":float(eig[0]),"scaled_max":float(eig[-1]),"symmetry":sy}
def solve(c,b,which):
    ck(b.ndim==2 and b.shape[0]==N and np.isfinite(b).all(),"RHS matrix")
    ii=np.arange(N) if which=="old" else c["I"];ds,S,_=c[which+"_factor"];x=np.zeros_like(b)
    x[ii]=np.linalg.solve(S,b[ii]/ds[:,None])/ds[:,None]
    M=c["M"];res=magnitude((M@x-b)[ii])/max(magnitude(b[ii]),1e-20)
    ck(res<=1e-10,"principal solve")
    if which!="old":ck(np.all(x[c["F"]]==0),"exact essential zero")
    return x,res
def dual(c,v,j):
    M=c["M"];rhs=v+j;bb=np.column_stack([rhs,v,j]);o,ro=solve(c,bb,"old");n,rn=solve(c,bb,"new")
    mm=o[:,0];eta=n[:,0];old=.5*float(rhs@mm);new=.5*float(rhs@eta);diff=old-new;q=.5*float((mm-eta)@M@(mm-eta));tol=max(1e-20,2e-8*old)
    ck(old>=0 and new>=0 and q>=0 and diff>=-tol and abs(diff-q)<=tol,"dual identity")
    ck(abs(new-.5*float(eta@M@eta))<=tol,"principal energy identity")
    parts={}
    for k,z in [("old",o),("new",n)]:
        a=.5*float(v@z[:,1]);b=.5*float(j@z[:,2]);cross=float(v@z[:,2]);ck(abs(.5*float(rhs@z[:,0])-a-b-cross)<=tol,"energy decomposition")
        parts[k]=[a,b,cross]
    return mm,eta,{"old_J":old,"new_J":new,"decrease_J":diff,"distance_J":q,"identity_error_J":abs(diff-q),"tolerance_J":tol,"old_residual":ro,"new_residual":rn,"excluded_residual_norm":magnitude((rhs-M@eta)[c["F"]]),"parts_v_j_cross_J":parts}
def manufactured(c):
    d=np.zeros(N);r=c["r"];f=c["f"];ey=c["ey"];M=c["M"];mu=c["mu"]
    a=2*LAW[0]
    for i,(s,t) in enumerate(ey):
        x=a*(1-r[s,0]/r[:,0].max())*mu[i,0]**2;y=a*(1-r[t,0]/r[:,0].max())*mu[i,0]**2
        d[2*i]=(x+y)/2;d[2*i+1]=x/6+y/3
    d[2*len(ey)::3]=a*(1-r[f,0].mean(1)/r[:,0].max())
    ck((d[c["F"]]==0).all(),"manufactured natural trace")
    b=M@d;o,n,ev=dual(c,b,np.zeros(N));er=max(maxabs(o-d),maxabs(n-d));ck(er<=max(1e-14,1e-9*maxabs(d)),"manufactured admissible")
    d2=np.zeros(N);d2[2*c["groups"]["side_minus"][0]]=a;d2[2*c["groups"]["tip"][0]+1]=-a/3
    o2,n2,ev2=dual(c,M@d2,np.zeros(N));ck(ev2["decrease_J"]>0,"manufactured excluded projection")
    return {"admissible_error":er,"admissible":ev,"excluded":ev2}
def fields_jac(c,P,order):
    # Forward differential assembly: no displaced shape. Each local nodal
    # coordinate direction independently contributes to global Jv/Jj.
    arr(P,(NN,3),"fixed P");x,w,uv,qw=quad(order);B=c["B"];f6=c["f6"];HH=c["HH"];maps=c["maps"];ar=c["ar"]
    Gq=grad(uv,B);a=P[f6];F=np.einsum("tai,tqaj->tqij",a,Gq);H=np.einsum("tai,tajk->tijk",a,HH)
    n,jac=nfield(F);K=dvec(np.einsum("tqi,tijk->tqjk",n,H));phi=np.einsum("qp,tpcj->tqcj",poly(uv),c["ci"].reshape(T,3,3,9));wei=ar[:,None]*qw
    V0=np.einsum("tq,tqcj,tqc->tj",wei,phi,K);v=np.zeros(N);np.add.at(v,maps,V0)
    JV=np.zeros((N,DOF))
    for a0 in range(6):
        for dim in range(3):
            dF=np.zeros_like(F);dF[:,:,dim,:]=Gq[:,:,a0,:]
            dH=np.zeros_like(H);dH[:,dim,:,:]=HH[:,a0,:,:]
            dn=dnfield(F,dF,n,jac)
            dK=dvec(np.einsum("tqi,tijk->tqjk",dn,H)+np.einsum("tqi,tijk->tqjk",n,dH))
            local=np.einsum("tq,tqcj,tqc->tj",wei,phi,dK)
            np.add.at(JV,(maps,(3*f6[:,a0]+dim)[:,None]),local)
    ei,li,ri,la,lb,ra,rb=c["adj"].T;dualfunc=np.column_stack([4-6*x,-6+12*x]);sides=[];tau=c["tau"][ei];el=c["el"][ei]
    for ids,a0,b0 in [(li,la,lb),(ri,ra,rb)]:
        u=(1-x[None,:,None])*UV[a0,None,:]+x[None,:,None]*UV[b0,None,:]
        gg=grad(u,B[ids]);ff=np.einsum("eai,eqaj->eqij",P[f6[ids]],gg);nn,jj=nfield(ff)
        tt=np.einsum("eqij,ej->eqi",ff,tau);sides.append((ids,gg,ff,nn,jj,tt))
    left,right=sides;ck(maxabs(left[-1]-right[-1])<1e-10,"shared edge tangent")
    tangent=left[-1];tl=np.linalg.norm(tangent,axis=-1);ck(tl.min()>1e-12,"positive tangent")
    tt=tangent/tl[...,None];ln=left[3];rn=right[3];cr=np.cross(ln,rn);si=dot(tt,cr);co=dot(ln,rn);den=si*si+co*co
    ck(den.min()>1e-12,"angle derivative denominator")
    ang=-np.arctan2(si,co);ck(maxabs(ang)<math.radians(170),"angle admissibility")
    ei0=2*ei[:,None]+np.arange(2)
    j=np.zeros(N);j[ei0]=np.einsum("e,q,eq,qi->ei",el,w,ang,dualfunc)
    JE=np.zeros((N,DOF))
    for side,(ids,gg,ff,nn,jj,_) in enumerate(sides):
        for a0 in range(6):
            for dim in range(3):
                df=np.zeros_like(ff);df[:,:,dim,:]=gg[:,:,a0,:]
                dn=dnfield(ff,df,nn,jj)
                if side==0:
                    du=np.einsum("eqij,ej->eqi",df,tau);dt=(du-dot(du,tt)[...,None]*tt)/tl[...,None]
                    ds=dot(dt,cr)+dot(tt,np.cross(dn,rn));dc=dot(dn,rn)
                else:
                    ds=dot(tt,np.cross(ln,dn));dc=dot(ln,dn)
                da=-(co*ds-si*dc)/den
                local=np.einsum("e,q,eq,qi->ei",el,w,da,dualfunc)
                np.add.at(JE,(ei0,(3*f6[ids,a0]+dim)[:,None]),local)
    ck(np.isfinite(JV).all() and np.isfinite(JE).all() and np.isfinite(v).all() and np.isfinite(j).all(),"finite fields/Jacobians")
    return {"v":v,"j":j,"Jv":JV,"Jj":JE,"angle_max":maxabs(ang)}
def projectors(A,P):
    C=arr(A["clamp"],(19,DOF),"clamp")
    Jn=arr(A["Jsplit"],(NN,3,32),"fixed radial").reshape(DOF,32)
    Qn,_=rank_basis(Jn,32);Qo=A["Qold"];Qall=A["Qallold"];Qe=A["Qextra"]
    ck(maxabs(C@Jn)<1e-10,"radial clamp")
    # Shared angle virtual directions at exact saved rho, not an admissible update path.
    d=A["last_d"];T=A["Tsplit"];Da=np.zeros((32,2,16))
    for i in range(1,17):
        for k in [2*i-1]+([2*i] if i<16 else []):Da[k,:,i-1]=[-d[k,1],d[k,0]]
    x=np.einsum("ji,ikm->jkm",T,Da);Jang=np.zeros((NN,3,16));Jang[:,0]=np.repeat(x[:,0],5,axis=0);Jang[:,2]=np.repeat(x[:,1],5,axis=0);Jang=Jang.reshape(DOF,16)
    Qang,sv=rank_basis(Jang,16);ck(maxabs(C@Jang)<1e-10,"angle virtual clamp")
    ck(maxabs(C@P.ravel()-A["clamp_target"])<1e-12,"saved clamp geometry")
    return C,Qn,Qo,Qe,Qall,Qang,Jang,sv
def traces(c,x):
    out={}
    for name,ids in c["groups"].items():
        i=np.array(ids);p=x[2*i];q=x[2*i+1];v=np.r_[4*p-6*q,-2*p+6*q]
        out[name]={"count":len(i),"max_abs_endpoint":maxabs(v),"max_abs_mean":maxabs(p)}
    return out
def raw_receipt(out,raw,P,source_hash):
    # Persist immediately before actual aggregate. Exclusive file, fsync,
    # complete byte verification and immutable separate receipt.
    path=out/"raw.npz"
    for k,v in raw.items():
        ck(type(k) is str and type(v) is np.ndarray and v.dtype.kind in "fiu" and np.isfinite(v).all(),"raw shape/finite")
    with path.open("xb") as f:
        np.savez(f,**raw);f.flush();os.fsync(f.fileno())
    manifest={}
    with np.load(path,allow_pickle=False) as check:
        ck(set(check.files)==set(raw),"raw file set")
        for k,v in raw.items():
            ck(bits(v,check[k]),"raw bit readback "+k)
            manifest[k]={"shape":list(v.shape),"dtype":v.dtype.str,"sha256":ss(v)}
    receipt={"state":"RAW_PRESERVED_BEFORE_ACTUAL_SUMMARY","source_sha256":source_hash,"plan_sha256":PLAN_SHA,"inputs":PINS,"P_sha256":ss(P),"raw_file_sha256":sha(path),"arrays":manifest}
    write_json(out/"raw-receipt.json",receipt)
    return receipt
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--workspace",required=True,type=Path);ap.add_argument("--plan",required=True,type=Path);ap.add_argument("--source-sha",required=True);ap.add_argument("--out",required=True,type=Path);a=ap.parse_args()
    start=time.monotonic();cpu=time.process_time();out=a.out
    def budget():ck(time.monotonic()-start<25,"internal time budget")
    ck(sha(a.plan)==PLAN_SHA,"plan exact");source_hash=sha(Path(__file__));ck(source_hash==a.source_sha,"source exact")
    rt=a.workspace/"loomcloth-tear-curtain-local"/"corrected"
    for p,h in PINS.items():ck(sha(rt/p)==h,"frozen "+p)
    out.mkdir(exist_ok=False)
    state="PREFLIGHT";receipt=None
    try:
        # Complete actual-summary aggregation dummy preflight before any actual shape fields.
        dummy=dummy_summary_preflight();budget()
        with np.load(rt/"f4-g1-split-radial/actual/arrays.npz",allow_pickle=False) as aa:A={k:aa[k] for k in aa.files}
        E=json.loads((rt/"f4-g1-split-radial/actual/evidence.json").read_text());old=json.loads((rt/"f4-hhj-free-boundary/actual/evidence.json").read_text());OE=json.loads((rt/"f4-c1-strip-equilibrium/actual/evidence.json").read_text())
        ck(E["status"]=="HOLD" and E["residual"]["radial_pass"] and not E["residual"]["full_pass"] and old["status"]=="HOLD","raw old holds")
        with np.load(rt/"f4-hhj-curvature/actual/geometry.npz",allow_pickle=False) as Z:
            c=geometry_setup(Z,A);M=c["M"];I=c["I"]
            c["old_factor"]=fact(M);c["new_factor"]=fact(M[np.ix_(I,I)])
            mass_negative=[]
            for label,x in [("negative_diag",-np.eye(3)),("rank_deficient",np.ones((3,3))),("nonfinite",np.full((3,3),np.nan))]:
                try:fact(x)
                except ValueError:mass_negative.append(label)
                else:raise ValueError("bad mass accepted "+label)
            manufactured_result=manufactured(c)
            # Frozen known nonzero-edge synthetic specimen, no geometry generation.
            pre=Z["n16_alt0_sharp_fold_plus_P"];J=fields_jac(c,pre,16);m0=Z["n16_alt0_sharp_fold_plus_warp_moment"]
            ck(J["angle_max"]>.1 and near(J["v"],Z["n16_alt0_sharp_fold_plus_v16"],1e-11) and near(J["j"],Z["n16_alt0_sharp_fold_plus_j16"],1e-11),"synthetic signed edge readback")
            q=np.arange(NN*3,dtype=float)+.5;d=np.sin(q*1.37)+.27*np.cos(q*.71);d/=magnitude(d)
            work=float(m0@(J["Jv"]+J["Jj"])@d)
            se=json.loads((rt/"f4-hhj-curvature/actual/evidence.json").read_text());group=next(v for v in se["groups"] if v["n"]==16 and not v["alt"])
            fx=next(v for v in group["fixtures"] if v["name"]=="sharp_fold_plus");ref=fx["axes"]["warp"]["work_derivative"]["hhj"]["analytic"]
            ck(abs(work-ref)<=max(2e-9,1e-5*abs(ref)),"independent directional synthetic edge test")
            del J
        budget()
        write_json(out/"preflight.json",{"passed":True,"dummy":dummy,"mass_relative_error":c["mass_error"],"old_mass":c["old_factor"][2],"principal_mass":c["new_factor"][2],"free_edges":34,"F":68,"I":352,"mass_negative":mass_negative,"mask_negative":c["mask_negative"],"manufactured":manufactured_result,"stored_synthetic_nonzero_edge_work":work,"stored_synthetic_reference":ref,"source_sha256":source_hash,"plan_sha256":PLAN_SHA})
        state="ACTUAL"
        write_json(out/"actual-start.json",{"state":state,"source_sha256":source_hash,"plan_sha256":PLAN_SHA,"P_sha256":ss(A["last_P"]),"original_HOLD_preserved":True})
        # Fixed stored shape only. Integrate both orders independently.
        P=arr(A["last_P"],(NN,3),"exact fixed saved P");ph=ss(P)
        f16=fields_jac(c,P,16);f8=fields_jac(c,P,8);budget()
        for k in ("v","j"):ck(near(f16[k],A["last_"+k],1e-11,1e-6),"actual old lifted field "+k)
        # Exact saved old field is authoritative for the moment-space comparison.
        v=A["last_v"];j=A["last_j"];mm,eta,du=dual(c,v,j)
        ck(near(mm,A["last_m"],1e-14,1e-6) and abs(du["old_J"]-E["last"]["Eb"])<=max(1e-20,2e-8*du["old_J"]),"old moment/energy identity")
        mm8,eta8,du8=dual(c,f8["v"],f8["j"])
        gm=arr(A["last_g_mem"],(NN,3),"previous independently verified immutable Regge membrane gradient")
        mass=arr(A["mass"],(NN,),"consistent mass")
        grav=np.zeros_like(P);grav[:,2]=-LAM*G*mass
        ck(near(grav,A["last_g_gravity"],1e-20),"gravity equality")
        def parts(x,f):
            return {"g_mem":gm.copy(),"g_volume":(f["Jv"].T@x).reshape(NN,3),"g_edge":(f["Jj"].T@x).reshape(NN,3),"g_gravity":grav.copy()}
        o=parts(mm,f16)
        # Identity and complete independently assembled old force are mandatory before new evaluation.
        olderrs={k:maxabs(o[k]-A["last_"+k]) for k in PARTS}
        for k in PARTS:ck(near(o[k],A["last_"+k],1e-11,1e-6),"old gradient component "+k)
        ck(near(sum(o.values()),A["last_g"],1e-11,1e-6),"old complete gradient")
        n=parts(eta,f16)
        C,Qn,Qo,Qe,Qall,Qang,Jang,minang=projectors(A,P)
        # Immediately preserve raw fixed-state evidence prior to aggregate/extra checks.
        raw={k:c[k] for k in ("M","F","I","ey","adj","maps","ci","r","f","f6")}
        raw.update(P=P.copy(),rho=A["last_rho"],old_d=A["old_d"],v=v,j=j,b=v+j,m_old=mm,m_new=eta,m_saved=A["last_m"],v8=f8["v"],j8=f8["j"],v16=f16["v"],j16=f16["j"],Jv16=f16["Jv"],Jj16=f16["Jj"],Jv8=f8["Jv"],Jj8=f8["Jj"],m_old8=mm8,m_new8=eta8,clamp=C,Qradial=Qn,Qoldradial=Qo,Qextra=Qe,Qoldall=Qall,Qangle=Qang,Jangle=Jang,mass=mass)
        for tag,pa in [("old",o),("new",n)]:
            for k,x in pa.items():raw[tag+"_"+k]=x
            raw[tag+"_g"]=sum(pa.values())
        receipt=raw_receipt(out,raw,P,source_hash);state="RAW_PRESERVED";budget()
        # New numerical gates after immutable raw retention.
        tr_o=traces(c,mm);tr_n=traces(c,eta)
        ck(all(tr_n[k]["max_abs_endpoint"]==0 for k in ("tip","side_minus","side_plus")),"zero free traces")
        quadcheck={}
        for tag,pa,other,er0,er8 in [("old",o,parts(mm8,f8),du["old_J"],du8["old_J"]),("new",n,parts(eta8,f8),du["new_J"],du8["new_J"])]:
            dd=maxabs(sum(pa.values())-sum(other.values()));ee=abs(er0-er8)
            ck(dd<=max(1e-11,1e-6*maxabs(sum(pa.values()))) and ee<=max(1e-14,2e-8*abs(er0)),"order8/16 energy and force "+tag)
            quadcheck[tag]={"force_error_N":dd,"bending_energy_error_J":ee}
        # Independent virtual rigid null and support, not physical geometry transform.
        W=float(LAM*G*mass.sum());refm=float(OE["loads"][0]["reference"]["metrics"]["clamp_moment_Nm"])
        s=summary(P,o,n,C,Qn,Qo,Qe,Qall,Qang,W,refm)
        for k in ("old","new"):
            z=s[k]
            ck(z["internal_net_force_N"]<=1e-9 and z["internal_net_torque_Nm"]<=1e-9 and z["total_force_gravity_mismatch_N"]<=1e-9,"rigid virtual balance")
        ck(ss(P)==ph and bits(P,A["last_P"]),"fixed shape preserved")
        budget()
        # Current method remains fixed-state diagnostic, never general physical/stability pass.
        result={"status":"FIXED_STATE_FREE_TRACE_DIAGNOSTIC_COMPLETE__EQUILIBRIUM_HOLD","old_boundary_HOLD":True,"old_G1_HOLD":True,"source_sha256":source_hash,"plan_sha256":PLAN_SHA,"raw_receipt_sha256":sha(out/"raw-receipt.json"),"old_gradient_max_abs_error_N":olderrs,"dual":du,"old_trace":tr_o,"new_trace":tr_n,"quadrature_8_16":quadcheck,"angle_rank":16,"angle_min_singular":minang,"summary":s,"scope":"fixed-shape algebraic HHJ moment-subspace and independent analytic derivatives only; stored immutable Regge membrane verified by prior G1 audit; no new FD/geometry, dynamics, or general stability","wall_s":time.monotonic()-start,"cpu_s":time.process_time()-cpu,"rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        write_json(out/"evidence.json",result)
        print(json.dumps({"status":result["status"],"raw_sha":receipt["raw_file_sha256"],"screen":s["screen"],"old":s["old"]["full"],"new":s["new"]["full"],"dual":du,"wall_s":result["wall_s"]},allow_nan=False),flush=True)
    except Exception as ex:
        # Persist failure without touching any preceding receipt.
        write_json(out/"failure.json",{"status":"HOLD","stage":state,"error":type(ex).__name__+": "+str(ex),"raw_receipt_present":receipt is not None,"wall_s":time.monotonic()-start,"cpu_s":time.process_time()-cpu})
        raise
if __name__=="__main__":main()
