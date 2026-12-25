# Independent saved G1 fixed-angle split radial audit: no solver/runner.
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
import hashlib,json,math,time
import numpy as np
t0=time.perf_counter()
base=Path("loomcloth-tear-curtain-local/corrected/f4-g1-split-radial")
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
pins={"PLAN.md":"9d38c65668faa65489c6f7d8657baeca0ff668d89acf1c0dafbd8cb07ee38fc5","split.py":"c4f0041cda6ee61f9395b23c4afb7deb983a03ff8c2581306ae75b5523262228","actual/arrays.npz":"670dcdc4b48369f517165fe6024770fea5cd73fd73196b917c2415e7ef335c52","actual/evidence.json":"b40832cec46916d6f7a018cfa8d010b8411d10dde03ea27869521c2d3d80a658"}
assert all(sha(base/k)==v for k,v in pins.items())
E=json.loads((base/"actual/evidence.json").read_text())
assert all(sha(base.parent/k)==v for k,v in E["frozen"].items())
assert sha(Path("research-common-preflight-private-20261225/research_preflight.py"))=="524c7676c0f4e6811745a4b73d26036e043979214b35b3beec2b7797ef87d44b"
assert E["status"]=="HOLD" and E["counts"]=={"eval":3,"accepted":2} and E["optimizer_reason"]=="radial root"
ld=E
A=np.load(base/"actual/arrays.npz",allow_pickle=False)
oldbase=base.parent/"f4-c1-strip-equilibrium"
O=np.load(oldbase/"actual/arrays.npz",allow_pickle=False);OE=json.loads((oldbase/"actual/evidence.json").read_text())
assert all(np.isfinite(A[k]).all() for k in A.files)
assert OE["status"]=="HOLD" and len(OE["loads"])==1 and OE["loads"][0]["lambda_g"]==.025
close=lambda a,b,atol=1e-12,rtol=1e-9:np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
bits=lambda a,b: a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
for k in ("r","f3","f6","s","clamp","clamp_target","mass"):assert bits(A[k],O[k])
for k,ok in [("P0","last_P"),("old_d","last_d"),("old_ref_BVP","BVP"),("old_ref_shoot","shoot")]:assert bits(A[k],O["load0.025_"+ok])
r,f3,f6,s=A["r"],A["f3"],A["f6"],A["s"];P=A["last_P"];h=np.diff(s);d0=A["old_d"];bas=A["base"]
assert bits(bas,np.repeat(d0,2,axis=0)[1:-1]);assert r.shape==(165,2) and f3.shape==(64,3) and f6.shape==(64,6)
# Frozen grid and positively oriented complete rectangular triangulation, exact corner coordinates.
assert np.array_equal(r[:,0],np.repeat(r[::5,0],5)) and np.array_equal(r[:,1],np.tile(r[:5,1],33))
assert np.array_equal(s,r[::10,0]) and (h>0).all() and (np.diff(r[:5,1])>0).all()
SF=list(map(F,s)); HF=[b-a for a,b in zip(SF,SF[1:])]
R=[tuple(map(F,z)) for z in r]
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def mul(a,b):return tuple(x*b for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
areas=[]; keys=set();edgecount=Counter();group=Counter()
for i,(a,b,c) in enumerate(f3):
    tr=(R[a],R[b],R[c]); ar=cross(sub(tr[1],tr[0]),sub(tr[2],tr[0]))/2; assert ar>0;areas.append(ar)
    assert len({a,b,c})==3 and set(f6[i,:3])=={a,b,c}
    key=tuple(sorted((int(a),int(b),int(c))));assert key not in keys;keys.add(key)
    ii=min(int(a)//10,int(b)//10,int(c)//10); jj=min(int(a)%5,int(b)%5,int(c)%5)//2
    av=10*ii+2*jj; expect={tuple(sorted((av,av+10,av+12))),tuple(sorted((av,av+12,av+2)))}
    assert key in expect;group[(ii,jj)]+=1
    for x,y in [(a,b),(b,c),(c,a)]:edgecount[tuple(sorted((int(x),int(y))))]+=1
assert len(group)==32 and set(group.values())=={2} and set(edgecount.values())=={1,2}
assert len(edgecount)==114 and sum(v==1 for v in edgecount.values())==36
area0=(SF[-1]-SF[0])*(R[4][1]-R[0][1]);assert sum(areas)==area0
# Consistent P2 mass based on exact triangle area: corner integral0, midside area/3.
mass=np.zeros(len(r))
for fi,ar in enumerate(areas):
    for idx in f6[fi,3:]:mass[idx]+=float(ar)*.1618/3
close(mass,A["mass"],1e-20)
lam=.025;G=9.81;w=mass.sum()*lam*G

# 32 exact integrated speed scaling shape basis. No angle reparameterization.
T=[]
for j in range(33):
    i=min(j//2,15);u=F(j-2*i,2);v=[F(0)]*32
    for k in range(i):v[2*k]=v[2*k+1]=HF[k]/2
    v[2*i]=HF[i]*(u-u*u/2);v[2*i+1]=HF[i]*u*u/2;T.append(v)
TF=np.array(T,float);assert bits(TF,A["Tsplit"])
J=np.zeros((165,3,32));J[:,0]=np.repeat(TF*bas[:,0],5,axis=0);J[:,2]=np.repeat(TF*bas[:,1],5,axis=0)
assert bits(J,A["Jsplit"])
JJ=J.reshape(-1,32);Qn,sv,V=np.linalg.svd(JJ,full_matrices=False);assert sv[-1]>sv[0]*1e-10
oldJ=O["load0.025_last_J"].reshape(-1,33);Qo,sv0,V=np.linalg.svd(oldJ[:,:17],full_matrices=False)
Qall,sa,Va=np.linalg.svd(oldJ,full_matrices=False)
res=Qn-Qo@(Qo.T@Qn);Qe,se,Ve=np.linalg.svd(res,full_matrices=False);assert sum(se>se[0]*1e-10)==15;Qe=Qe[:,:15]
C=A["clamp"];U,ss,V=np.linalg.svd(C,full_matrices=False);rank=sum(ss>ss[0]*1e-10);Qc=V[:rank].T
assert rank==19 and np.max(abs(C@JJ))<1e-10
assert np.linalg.norm(oldJ[:,:17]-Qn@(Qn.T@oldJ[:,:17]))/np.linalg.norm(oldJ[:,:17])<1e-10
for name,b in zip(["Qnew","Qold","Qextra","Qallold"],[Qn,Qo,Qe,Qall]):
    assert np.linalg.norm(b-A[name]@(A[name].T@b))<1e-10
assert np.max(abs(C@P.ravel()-A["clamp_target"]))<1e-12
print("old preserved force diff",np.max(abs(A["baseline_g"]-O["load0.025_full_force"])),"min singular",sv[-1])
rho=A["last_rho"];d=A["last_d"];assert (rho>0).all() and bits(d,bas*rho[:,None])
assert E["initial_state"]==OE["loads"][0]["root"]
# Exact component force sum, independent projection, force and torque, radial edge null.
components=("g_mem","g_volume","g_edge","g_gravity")
def project(U,v):return U@(U.T@v)
def fre(v):return v-project(Qc,v)
def mag(v):return [np.linalg.norm(v),np.max(abs(v)),np.linalg.norm(v)/w,np.max(abs(v))/w]
def checkmag(v,rec):close(mag(v),[rec[k] for k in ("l2_N","inf_N","l2_W","inf_W")],2e-10)
def audit_force(tag,rec,P):
    comp={k:A[tag+"_"+k] for k in components}
    g=A[tag+"_g"].ravel();allg=sum(comp.values()).ravel();close(allg,g,2e-18)
    gr=np.zeros_like(P);gr[:,2]=-mass*lam*G;close(comp["g_gravity"],gr,1e-20)
    su=project(Qc,g);f=g-su;rad=project(Qn,f);old=project(Qo,f);ex=project(Qe,f)
    for k,v in zip(["support","free","radial","old_radial","extra"],[su,f,rad,old,ex]):close(v,A[tag+"_"+k],2e-17)
    F0=f.reshape(33,5,3);unif=np.broadcast_to(F0.mean(1,keepdims=True),F0.shape)
    proj=rec["projection"]
    for k,v in [("full",f),("new_radial",rad),("old_radial",old),("extra_radial",ex),("old_all",project(Qall,f)),("radial_orthogonal",f-rad),("width_uniform",unif),("width_deviation",F0-unif)]:checkmag(v,proj[k])
    close(np.linalg.norm(f.reshape(-1,3),axis=0),proj["full_axis_l2"],2e-17)
    close(F0.sum(1),proj["row_sum"],2e-17)
    fs={}
    for k,v in comp.items():
        row=proj["component"][k];v=v.ravel();q=fre(v);fs[k]=q
        for name,b in [("full_nodal",v),("clamp_free",q),("radial",project(Qn,q)),("extra",project(Qe,q))]:checkmag(b,row[name])
        # Rigid free resultant invariance of internal derivatives (not clamp reactions).
        if k!="g_gravity":
            vv=v.reshape(-1,3)
            assert np.linalg.norm(vv.sum(0))<1e-10 and np.linalg.norm(np.cross(P,vv).sum(0))<1e-10
    close(sum(fs.values()),f,2e-17)
    Fsup=su.reshape(-1,3).sum(0);Msup=np.cross(P,su.reshape(-1,3)).sum(0);Fg=-gr.sum(0);Mg=-np.cross(P,gr).sum(0)
    errF=np.linalg.norm(Fsup+Fg);errM=np.linalg.norm(Msup+Mg)
    close([Fsup,Msup,Fg,Mg],[rec[k] for k in ("force_support_N","moment_support_Nm","force_gravity_N","moment_gravity_Nm")],1e-15)
    close([errF,errM],[rec["force_error_N"],rec["moment_error_Nm"]],1e-15)
    vv=fs["g_volume"];ee=fs["g_edge"];bend=vv+ee
    out={"radial":mag(rad),"full":mag(f),"width_uniform_W":float(np.linalg.norm(unif)/w),"width_deviation_W":float(np.linalg.norm(F0-unif)/w),"axis":np.linalg.norm(f.reshape(-1,3),axis=0).tolist(),"clamp_F":Fsup.tolist(),"clamp_M":Msup.tolist(),"force_ratio_gate":errF/(1e-4*w),"moment_ratio_gate":errM/(1e-4*w*.06),"component_free_W":{k:np.linalg.norm(v)/w for k,v in fs.items()},"bend_net_W":float(np.linalg.norm(bend)/w),"bend_cancel_cos":float(vv@ee/(np.linalg.norm(vv)*np.linalg.norm(ee))),"edge_radial_W":float(np.linalg.norm(project(Qn,ee))/w),"HHJ_energy_J":float(.5*(A[tag+"_v"]+A[tag+"_j"])@A[tag+"_m"])}
    # Saved two-scale whole/partial FD compare directional analytic readback only.
    V=np.sin((np.arange(P.size).reshape(P.shape)+.5)*1.31)+.37*np.cos((np.arange(P.size).reshape(P.shape)+.5)*.77);V/=np.linalg.norm(V)
    if tag=="last":
        for row in E["root_component_FD"]:
            for k in (*components,"g"):
                data=row["components"][k];an=float(np.sum((comp[k] if k!="g" else g.reshape(P.shape))*V))
                close(an,data["analytic_N"],1e-17)
                close(abs(an-data["fd_N"]),data["error_N"],1e-17)
                assert abs(an-data["fd_N"])<=max(1e-11,1e-6*abs(an))
    return out
b=audit_force("baseline",E["baseline"],A["P0"]);zlast=audit_force("last",E["residual"],P)
assert b["full"][2]>40 and zlast["radial"][2]<=1e-4 and zlast["radial"][3]<=1e-5 and zlast["full"][2]>1e-4
assert zlast["force_ratio_gate"]>1 and zlast["moment_ratio_gate"]>1
pull=np.max(abs(JJ.T@A["last_g"].ravel()-A["last_grad"]));close(pull,E["residual"]["chart_full_pullback_error"],1e-15)
close(A["last_grad_mem"]+A["last_grad_bend"]+A["last_grad_grav"],A["last_grad"],1e-18)
for name,arr in [("mem",A["last_g_mem"]),("bend",A["last_g_volume"]+A["last_g_edge"]),("grav",A["last_g_gravity"])]:
    close(JJ.T@arr.ravel(),A["last_grad_"+name],2e-15)
print("baseline",json.dumps(b),"last",json.dumps(zlast),"pull",pull)
# Rest exact pair proof (same frozen reference) and complete exact G1/ray path guards.
# Exact dyadic rest pair gap, integer-scaled geometry for all nonincident pairs.
# Rectangular triangulation was independently proved above, so nonincident triangle intersections excluded topologically.
scale=max(z.denominator for p in R for z in p);RI=[tuple(int(z*scale) for z in p) for p in R]
def dist2_seg_point(p,a,b):
    e=sub(b,a);v=sub(p,a);den=dot(e,e);x=dot(v,e)
    if x<=0:return F(dot(v,v))
    if x>=den:return F(dot(sub(p,b),sub(p,b)))
    return F(dot(v,v)*den-x*x,den)
counts=Counter();restmin=None
for i,fi in enumerate(f3):
    a=[RI[j] for j in fi]
    for j in range(i):
        fj=f3[j];inc=len(set(fi)&set(fj));counts[inc]+=1
        if inc:continue
        b=[RI[k] for k in fj]
        box=sum(max(0,min(p[k] for p in a)-max(p[k] for p in b),min(p[k] for p in b)-max(p[k] for p in a))**2 for k in range(2))
        if restmin is not None and box>=restmin:continue
        vv=min([dist2_seg_point(p,t[k],t[(k+1)%3]) for pset,t in [(a,b),(b,a)] for p in pset for k in range(3)])
        if restmin is None or vv<restmin:restmin=vv
restmin/=scale**2;assert restmin>0
assert restmin==F(E["setup"]["previous_setup"]["reference_distance"]["min_squared"])
assert dict(counts)=={0:1771,1:167,2:78}

def normseg(a,b):
    v=sub(b,a);den=dot(v,v)
    if not den:return dot(a,a)
    x=max(F(0),min(F(1),-dot(a,v)/den));p=add(a,mul(v,x));return dot(p,p)
def bounds(p):
    return min(normseg(a,b) for i,a in enumerate(p) for b in p[i:]),max(dot(a,a) for a in p)
def sqrtbr(a):
    n=math.isqrt(a.numerator*(1<<160)**2//a.denominator)
    return F(n,1<<160),F(n+1,1<<160)
LOW=max(F(.92),F(23,25));HIGH=min(F(1.08),F(27,25));TL=max(F(.98),F(49,50));TH=min(F(1.02),F(51,50));gap0=sqrtbr(restmin)[0];thick=F(439,2000000);guard=max(F(.000440),F(44,100000));HH=sum(HF)
B=[tuple(map(F,v)) for v in bas]
def exactD(rho):
    assert np.isfinite(rho).all() and (rho>0).all()
    return [mul(v,F(a)) for v,a in zip(B,rho)]
def state_error(D,P):
    mx=F(0)
    for j,row in enumerate(T):
        z=tuple(sum(c*p[k] for c,p in zip(row,D)) for k in (0,1))
        for k in range(5):
            pp=P[5*j+k];assert F(pp[1])==R[5*j+k][1]
            mx=max(mx,abs(z[0]-F(pp[0]))+abs(z[1]-F(pp[2])))
    return 6*mx
def rguard(q0,q1,p0,p1,rec):
    ds=[exactD(q) for q in (q0,q1)]
    for D in ds:
        assert all(cross(D[2*i-1],D[2*i])==0 and dot(D[2*i-1],D[2*i])>0 for i in range(1,16))
    # Connect all four endpoint rays at each shared knot by exact common old direction.
    assert all(cross(a,b)==0 and dot(a,b)>0 for a,b in zip(*ds))
    m=min(x[0] for D in ds for x in D);mz=max(abs(x[1]) for D in ds for x in D);assert m>mz>=0
    c=(m*m-mz*mz)/(m*m+mz*mz)
    u=max(sum(abs(x) for x in sub(D[2*i+1],D[2*i]))/(HF[i]*m) for D in ds for i in range(16))
    tube=m*c-thick*u;assert tube>0
    g=gap0*min(F(1),m*c)
    pE=max(state_error(D,p) for D,p in zip(ds,[p0,p1]));assert g>=guard and g-2*thick>0 and g-2*pE>=guard
    mn=F(10);mx=F(0);lo=hi=F(0);plo=phi=F(0);pmin=F(10);pmax=F(0);pg=F(10)
    pp=[]
    for p in (p0,p1):
        assert np.array_equal(p[:,1],r[:,1])
        assert np.array_equal(p[:,0],np.repeat(p[::5,0],5)) and np.array_equal(p[:,2],np.repeat(p[::5,2],5))
        pp.append([tuple(map(F,z)) for z in p[::10][:,[0,2]]])
    for i,h in enumerate(HF):
        a,b=bounds([D[2*i+j] for D in ds for j in (0,1)])
        assert a>=LOW**2 and b<=HIGH**2
        mn=min(mn,a);mx=max(mx,b);lo+=h*sqrtbr(a)[0];hi+=h*sqrtbr(b)[1]
        vv=[mul(sub(z[i+1],z[i]),1/h) for z in pp];a,b=bounds(vv)
        assert a>=LOW**2 and b<=HIGH**2
        pmin=min(pmin,a);pmax=max(pmax,b);plo+=h*sqrtbr(a)[0];phi+=h*sqrtbr(b)[1];pg=min(pg,*[v[0] for v in vv])
    assert lo>=TL*HH and hi<=TH*HH and plo>=TL*HH and phi<=TH*HH
    pg=min(F(1),pg)*gap0;assert pg>=guard
    step2=max(sum((F(x)-F(y))**2 for x,y in zip(a,b)) for a,b in zip(p0,p1));assert step2<=min(F(.0125),F(1,80))**2
    out={"tube_margin":float(tube),"curve_min_length":float(sqrtbr(mn)[0]),"curve_max_length":float(sqrtbr(mx)[1]),"curve_total":[float(lo/HH),float(hi/HH)],"gap":float(g),"proxy_error":float(pE),"rounded_gap_lower":float(g-2*pE),"P1_gap_lower":float(pg),"P1_total":[float(plo/HH),float(phi/HH)],"P1_edge_face":[float(sqrtbr(pmin)[0]),float(sqrtbr(pmax)[1])],"step":float(sqrtbr(step2)[1])}
    for k,v in out.items():close(v,rec[k],1e-15)
    return out
# Independent Regge projection: integrate edge and cell moments analytically, one frozen
# 9x9 linear transform per triangle. No geometric nonlinear solve.
UV=np.array([[0.,0.],[1.,0.],[0.,1.]])
edges=((0,1),(1,2),(2,0))
u6=np.r_[UV,np.array([(UV[i]+UV[j])/2 for i,j in edges])]
mom=[];bmat=[]
for tri in r[f3]:
    rows=[];br=[]
    for k,(i,j) in enumerate(edges):
        t=tri[j]-tri[i];t/=np.linalg.norm(t);z=[t[0]**2,t[1]**2,2*t[0]*t[1]]
        mon0=np.r_[1.,UV[i]];mon1=np.r_[0.,UV[j]-UV[i]]
        for p in (0,1):
            w=mon0/(p+1)+mon1/(p+2);rows.append(np.outer(w,z).ravel())
            v=np.zeros(6);v[i]=1/(p+1)-3/(p+2)+2/(p+3);v[j]=-1/(p+2)+2/(p+3);v[3+k]=4/(p+2)-4/(p+3)
            br.append(np.outer(v,z).ravel())
    for z in np.eye(3):
        rows.append(np.outer([1,1/3,1/3],z).ravel());br.append(np.outer([0,0,0,1/3,1/3,1/3],z).ravel())
    mom.append(rows);bmat.append(br)
M=np.array(mom);C2=np.linalg.solve(M,np.array(bmat))
cell=np.searchsorted(s,np.min(r[f3,0],axis=1),side="right")-1
coords=(r[f3,0]-s[cell,None])/h[cell,None];us=np.r_[coords.T,np.array([(coords[:,i]+coords[:,j])/2 for i,j in edges])].T
def chart_proj(rho):
    D=bas*rho[:,None];i=2*cell
    der=(1-us[...,None])*D[i,None]+us[...,None]*D[i+1,None]
    raw=np.zeros((64,6,3));raw[...,0]=.5*(np.sum(der*der,axis=2)-1)
    return (C2@raw.reshape(64,18,1)).reshape(64,3,3)
def vertsG(rho):
    mon=np.column_stack((np.ones(3),UV))
    g=2*np.einsum("vp,tpc->tvc",mon,chart_proj(rho));g[...,:2]+=1
    return g
def projected(q0,q1,rec):
    a,b,c=[vertsG(q) for q in (q0,(q0+q1)/2,q1)]
    g=np.stack([a,2*b-.5*(a+c),c]);lo=g.min(axis=(0,2))-1e-12;hi=g.max(axis=(0,2))+1e-12
    x=np.maximum(abs(lo[:,2]),abs(hi[:,2]));det=lo[:,0]*lo[:,1]-x*x
    assert (det>0).all() and (lo[:,:2]>=float(LOW**2)).all() and (hi[:,:2]<=float(HIGH**2)).all()
    assert (x/np.sqrt(lo[:,0]*lo[:,1])<=math.sin(math.radians(8))).all()
    close([det.min(),np.sqrt(lo[:,:2].min()),np.sqrt(hi[:,:2].max())],[rec[k] for k in ("min_det","min_length","max_length")],2e-12)
    return [float(det.min()),float(np.sqrt(lo[:,:2].min())),float(np.sqrt(hi[:,:2].max()))]
# Independent GL16/12 integration of analytical projected metric, raw geometric metric and
# membrane nodal gradient on stored rounded P2 proxy using direct moment adjoint.
x,wq=np.polynomial.legendre.leggauss(16);x=(x+1)/2;wq=wq/2
uu,vv=np.meshgrid(x,x,indexing="ij");wu,wv=np.meshgrid(wq,wq,indexing="ij")
U=np.column_stack((uu.ravel(),((1-uu)*vv).ravel()));W=2*wu.ravel()*wv.ravel()*(1-uu.ravel());pol=np.column_stack((np.ones(len(U)),U))
W=W[None,:]*np.array(areas,float)[:,None]
YW=98.07/.014;YF=98.07/.049;GS=33.
def en_grad(coef):
    v=np.einsum("qp,tpc->tqc",pol,coef);dmet=2*v;dmet[...,:2]+=1
    ls=np.sqrt(dmet[...,0]);lt=np.sqrt(dmet[...,1]);c=dmet[...,2]/(ls*lt);a=np.arcsin(c)
    er=ls-1;et=lt-1;val=.5*(YW*er*er+YF*et*et+GS*a*a)
    ra=GS*a/np.sqrt(1-c*c);jac=np.stack((YW*er/ls-ra*c/dmet[...,0],YF*et/lt-ra*c/dmet[...,1],2*ra/(ls*lt)),axis=2)
    cp=np.einsum("tq,tqc,qp->tpc",W,jac,pol);return float(np.sum(W*val)),cp
DG=np.array([[-1.,-1.],[1,0],[0,1]])
def basisG(uv):
    b=np.c_[1-uv.sum(1),uv];g=(4*b-1)[...,None]*DG
    return np.concatenate((g,np.stack([4*(b[:,i,None]*DG[j]+b[:,j,None]*DG[i]) for i,j in edges],axis=1)),axis=1)
tri=r[f3];dm=np.stack((tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=2);inv=np.linalg.inv(dm)
GG=np.einsum("qak,tkl->tqal",basisG(u6),inv)
def proxy_energy_gradient(P):
    ff=np.einsum("tad,tqak->tqdk",P[f6],GG)
    a,b=ff[...,0],ff[...,1]
    eps=np.stack((.5*(np.sum(a*a,axis=2)-1),.5*(np.sum(b*b,axis=2)-1),.5*np.sum(a*b,axis=2)),axis=2)
    coef=(C2@eps.reshape(64,18,1)).reshape(64,3,3);em,cg=en_grad(coef)
    ag=(C2.transpose(0,2,1)@cg.reshape(64,9,1)).reshape(64,6,3)
    grad=np.zeros_like(P)
    for k in range(6):
        vx=GG[:,:,k,0,None];vy=GG[:,:,k,1,None]
        de=np.stack([vx*a,vy*b,.5*(vy*a+vx*b)],axis=-1)
        val=np.einsum("tqdc,tqc->td",de,ag);np.add.at(grad,f6[:,k],val)
    return em,grad
def actual_energy_area(q,P,rec,key=None):
    DD=bas*q[:,None]
    der=(1-x[None,:,None])*DD[0::2,None]+x[None,:,None]*DD[1::2,None]
    ell=np.linalg.norm(der,axis=2);area=np.sum(h[:,None]*.005*wq[None,:]*ell)
    raw=np.sum(h[:,None]*.005*wq[None,:]*.5*YW*(ell-1)**2)
    em,_=en_grad(chart_proj(q))
    close([area,raw,em],[rec[k] for k in ("area","raw_membrane","Em")],1e-19)
    if key:
        ep,g=proxy_energy_gradient(P);close(ep,em,1e-19);close(g,A[key+"_g_mem"],3e-12)
        close(-lam*G*mass@P[:,2],rec["Eg"],1e-20)
        if key=="last":close(.5*A["last_b"]@A["last_m"],rec["Eb"],1e-20)
    return [area,raw,em]
q0=np.ones(32);p0=A["P0"];prev=E["initial_state"]["E"];results=[]
rguard(q0,q0,p0,p0,E["preflight"]["initial_guard"])
projected(q0,q0,E["preflight"]["initial_guard"]["projected"])
ener=[actual_energy_area(q0,p0,E["initial_state"],"baseline")]
for i,tr in enumerate(E["trials"][1:],1):
    assert tr["accepted"] and tr["legacy_exact"]["face_status"]=="PASS" and tr["legacy_exact"]["min_rest_angle_deg"]>=20
    q1=A[f"accepted{i}_rho"];p1=A[f"accepted{i}_P"];assert bits(q1,A[f"eval{i+1}_rho"])
    assert tr["E"]<prev;prev=tr["E"]
    results.append(rguard(q0,q1,p0,p1,tr["guard"]))
    projected(q0,q1,tr["guard"]["projected"])
    ener.append(actual_energy_area(q1,p1,tr))
    q0,p0=q1,p1
assert bits(q0,rho) and bits(p0,P)
fin=rguard(rho,rho,P,P,E["last_guard"]);pg=projected(rho,rho,E["last_guard"]["projected"])
final_energy=actual_energy_area(rho,P,E["last"],"last")
# Stored reference shape/arc and reduced Hessian readback.
ss=np.linspace(0,.06,257);ix=np.clip(np.searchsorted(s,ss,side="right")-1,0,15);u=(ss-s[ix])/h[ix]
dd=bas*rho[:,None];bp=(TF@dd)[::2][ix];c=bp+h[ix,None]*(u[:,None]*dd[2*ix]+.5*u[:,None]**2*(dd[2*ix+1]-dd[2*ix]))
close(c,A["curve"],1e-16);BVP=A["old_ref_BVP"];err=np.max(np.linalg.norm(c-BVP[2:].T,axis=1))
me=abs(np.linalg.norm(zlast["clamp_M"])-abs(OE["loads"][0]["reference"]["metrics"]["clamp_moment_Nm"]))/abs(OE["loads"][0]["reference"]["metrics"]["clamp_moment_Nm"])
close([err,me,final_energy[0]/.005],[E["reference"][k] for k in ("max_curve_error_m","moment_error_rel","actual_arc_m")],1e-13)
H1,H2=A["H1"],A["H2"];sym=max(np.linalg.norm(H-H.T,2)/np.linalg.norm(H,2) for H in (H1,H2));de=np.linalg.norm(H1-H2,2);ev=np.linalg.eigvalsh((H2+H2.T)/2);lim=4*de+64*np.finfo(float).eps*np.linalg.norm(H2,2)
close([sym,de,ev[0],ev[-1],lim],[E["stability"][k] for k in ("symmetry_rel","difference","min_eig","max_eig","margin")],1e-12)
assert sym<=1e-5 and ev[0]>lim and me>.02
print("geometry",json.dumps({"rhos":[rho.min(),rho.max()],"speed_jump_max":float(np.max(abs(np.linalg.norm(dd[1:-1:2],axis=1)-np.linalg.norm(dd[2::2],axis=1)))),"chords":results,"final_projected":pg,"energies_area_raw_projected":ener,"arc_m":final_energy[0]/.005,"curve_error":err,"moment_error":me,"Hessian_min":ev[0],"Hessian_margin":lim,"wall_s":time.perf_counter()-t0}))
print("HOLD retained: conditional radial equilibrium only, no original solver.")
