# Independent stored P2 width-integral virtual-work audit, no original runner or force recomputation.
from pathlib import Path
from fractions import Fraction as Q
import hashlib,json,math,time
import numpy as np
p=Path("loomcloth-width-virtual-work-private-20261225");t0=time.perf_counter()
pins={"PLAN.md":"11f74f7d6e33a7c357ac47b9cd27f3ff0da71749346a870ee431eddd9543b7b6","diagnostic.py":"dafd77f2ed8edbaaf1b60dbe906fff82cab83758661dbb27a6c903459b83bc49","RESULT.md":"f8e5fc20a618e95f805a6cb55ce6f57ddc98bde73eb3cb9874f046585eadebae","actual/actual-start.json":"cc45204585415b2c45e35ccac26d55038c2551f33e73fbaebf3b480bfd37849e","actual/preflight.json":"5324d61cfbc9fcb54011b33b7a78369376cb5c14633395b640c1479832cecb63","actual/raw-receipt.json":"c1888617296c119da80af7709ab6f1ac22c7f1fb8d5168ed360e43ba604294d7","actual/raw.npz":"89c5b9e3494aaf1b39a0b80ebf09f60eed9ec9caf0c02543f702918cbccd9c7d","actual/evidence.json":"b8b49b2cdaeb867540fb25dfa9e801129b4c09847f6d796cbfb4eeb4870667bd"}
def sha(q):
    h=hashlib.sha256()
    with q.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()
assert all(sha(p/k)==v for k,v in pins.items())
r=json.loads((p/"actual/raw-receipt.json").read_text());e=json.loads((p/"actual/evidence.json").read_text());pf=json.loads((p/"actual/preflight.json").read_text())
assert r["raw_file_sha256"]==pins["actual/raw.npz"] and e["raw_receipt_sha256"]==pins["actual/raw-receipt.json"] and e["prior_HOLD_preserved"]
assert all(sha(p.parent/k)==v for k,v in r["inputs"].items())
assert e["status"]=="READONLY_DIAGNOSTIC_COMPLETE__FULL_EQUILIBRIUM_HOLD" and pf["passed"] and pf["summary_negatives_rejected"]==12
raw=np.load(p/"actual/raw.npz",allow_pickle=False)
assert set(raw.files)==set(r["arrays"])
for k,v in r["arrays"].items():
    z=raw[k];assert list(z.shape)==v["shape"] and z.dtype.str==v["dtype"] and hashlib.sha256(z.tobytes()).hexdigest()==v["sha256"]
    if z.dtype.kind in "fiu":assert np.isfinite(z).all()
old=np.load(p.parent/"loomcloth-free-boundary-independent-root-20261225/actual/raw.npz",allow_pickle=False)
G1=np.load(p.parent/"loomcloth-tear-curtain-local/corrected/f4-g1-split-radial/actual/arrays.npz",allow_pickle=False)
bits=lambda a,b:a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
close=lambda a,b,atol=1e-13,rtol=1e-10:np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
P=raw["P"];r=raw["r"];f3=raw["f3"];f6=raw["f6"]
assert bits(P,old["P"]) and bits(P,G1["last_P"]) and bits(r,old["r"]) and bits(f3,old["f"]) and bits(f6,old["f6"])
r3=r.reshape(33,5,2);p3=P.reshape(33,5,3);assert np.all(np.diff(r3[:,0,0])>0)
assert np.array_equal(r3[...,0],np.repeat(r3[:,0:1,0],5,axis=1)) and np.array_equal(r3[...,1],np.tile(r3[0:1,:,1],(33,1)))
assert r3[0,0,1]==-r3[0,4,1] and r3[0,2,1]==0
assert np.array_equal(p3[...,0],np.repeat(p3[:,0:1,0],5,axis=1)) and np.array_equal(p3[...,2],np.repeat(p3[:,0:1,2],5,axis=1)) and np.array_equal(P[:,1],r[:,1])
edges=((0,1),(1,2),(2,0));f=[];ff=[]
for i in range(16):
    for k in (0,2):
        a=10*i+k;b=a+10;c=b+2;d=a+2
        for v in ((a,b,c),(a,c,d)):
            f.append(v);ff.append(v+tuple((v[x]+v[y])//2 for x,y in edges))
assert np.array_equal(np.array(f),f3) and np.array_equal(np.array(ff),f6)
perm=np.arange(165).reshape(33,5)[:,::-1].ravel();assert bits(perm,raw["mirror_perm"])
def reflect(x):return x[perm]*[1,-1,1]
# Independently integrate P2 basis by analytic polynomial antiderivatives, not triangle
# intersection/Simpson algorithm of original. Two normalized half-width rectangles;
# lower triangle bary (1-x,x-w,w), upper (1-w,x,w-x) in local w.
def Lint(a,b,l,h):return a*(h-l)+b*(h*h-l*l)/2
def prod(a,b,l,h):
    return a[0]*b[0]*(h-l)+(a[0]*b[1]+a[1]*b[0])*(h*h-l*l)/2+a[1]*b[1]*(h**3-l**3)/3
def add(row,key,v):
    if v:
        z=row.get(key,Q(0))+v
        if z:row[key]=z
        else:row.pop(key,None)
def row(i,x):
    res={}
    for k in range(2):
        for idx,(ll,l,h) in enumerate([([(1-x,Q(0)),(x,Q(-1)),(Q(0),Q(1))],Q(0),x), ([(Q(1),Q(-1)),(x,Q(0)),(-x,Q(1))],x,Q(1))]):
            vs=[2*prod(v,v,l,h)-Lint(*v,l,h) for v in ll]+[4*prod(ll[a],ll[b],l,h) for a,b in edges]
            assert sum(vs)==h-l
            for key,val in zip(f6[4*i+2*k+idx],vs):add(res,int(key),val/2)
    assert sum(res.values())==1
    return res
xs=[Q(i,5) for i in range(1,5)]
A=[row(i,x) for i in range(16) for x in xs];A5=[row(i,Q(1,2)) for i in range(16)]
for i in range(15):assert row(i,Q(1))==row(i+1,Q(0))
def refl_rows(rows):return [{int(perm[k]):v for k,v in row.items()} for row in rows]
Ar=refl_rows(A);A5r=refl_rows(A5)
# Clamp ∂/∂xi upper triangles at x=0, w=0 or1; lambda derivative (0,1,-1).
Cx=[{i:Q(1)} for i in range(5)];Cz=list(Cx)
for k in range(2):
    face=f6[2*k+1]
    for w in (Q(0),Q(1)):
        ll=(1-w,Q(0),w);d=(Q(0),Q(1),Q(-1))
        values=[(4*v-1)*z for v,z in zip(ll,d)]+[4*(ll[i]*d[j]+d[i]*ll[j]) for i,j in edges]
        Cz.append({int(k):v for k,v in zip(face,values) if v})
Cxr=refl_rows(Cx);Czr=refl_rows(Cz)
def sparse(x):
    res=[]
    for row in x:
        res.append({int(j):Q(row[j]) for j in np.flatnonzero(row!="0") if Q(row[j])!=0})
    return res
def dense(rows):
    a=np.zeros((len(rows),165))
    for i,row in enumerate(rows):
        for j,v in row.items():a[i,j]=float(v)
    return a
for k,rows in [("A_rational",A),("A_ref_rational",Ar),("A_fifth_rational",A5),("Cx_rational",Cx),("Cz_rational",Cz)]:assert sparse(raw[k])==rows
for k,rows in [("A",A),("Aref",Ar),("Cx",Cx),("Cz",Cz)]:assert bits(dense(rows),raw[k])
# independent clamp space and exact null rank, including reflection.
C=np.zeros((19,495))
for k in range(5):
    for axis in range(3):C[3*k+axis,3*k+axis]=1
for i,row in enumerate(Cz[5:]):
    for k,v in row.items():C[15+i,3*k+2]=float(v)
assert bits(C,raw["C_expected"])
qu=np.linalg.qr(C.T)[0];qv=np.linalg.qr(old["clamp"].T)[0];close(qu@qu.T,qv@qv.T,1e-14)
def exact_rank(rows):
    # Eliminate only forward, pivoting over row and column, independent of original RREF.
    work=[dict(r) for r in rows];rank=0;piv=[]
    for col in range(165):
        idx=next((i for i in range(rank,len(work)) if col in work[i]),None)
        if idx is None:continue
        work[rank],work[idx]=work[idx],work[rank]
        base=work[rank];v=base[col];base={k:a/v for k,a in base.items()};work[rank]=base
        for i in range(rank+1,len(work)):
            a=work[i];c=a.get(col,Q(0))
            if c:
                for k,v in base.items():add(a,k,-c*v)
        piv.append(col);rank+=1
        if rank==len(work):break
    return piv
rowsets={"clamp_x":Cx,"clamp_z":Cz,"common_x":Cx+Cxr,"common_z":Cz+Czr,"zero_x":A+Cx,"zero_z":A+Cz,"both_x":A+Ar+Cx+Cxr,"both_z":A+Ar+Cz+Czr}
q={};ranks={};projd={}
def dot(a,b):return sum((v*b.get(k,Q(0)) for k,v in a.items()),Q(0))
for k,rows in rowsets.items():
    piv=exact_rank(rows);assert np.array_equal(np.array(piv),raw[k+"_rref_piv"])
    nf=165-len(piv);nr=sparse(raw[k+"_rational_null"]);free=[i for i in range(165) if i not in piv]
    assert len(nr)==nf and all(z.get(f,Q(0))==int(i==j) for i,z in enumerate(nr) for j,f in enumerate(free))
    assert all(dot(a,b)==0 for a in rows for b in nr)
    extra=(A5+(A5r if k.startswith("both") else [])) if k.startswith(("zero","both")) else []
    assert all(dot(a,b)==0 for a in extra for b in nr)
    X=dense(rows);u,s,vh=np.linalg.svd(X,full_matrices=True);assert np.sum(s>s[0]*1e-10)==len(piv)
    close(s,raw[k+"_svd"],1e-13,1e-10);Qn=vh[len(piv):].T
    stored=raw[k+"_Q"];assert stored.shape==(165,nf)
    close(stored.T@stored,np.eye(nf),1e-13)
    close(X@stored,0,1e-12)
    delta=np.max(abs(Qn@Qn.T-stored@stored.T));assert delta<1e-10
    q[k]=Qn;ranks[k]=nf;projd[k]=float(delta)
assert ranks==pf["null_ranks"]
# Independently specified exact bilinear axial hats and transverse odd/even profiles.
H=[]
for k in range(2,17):
    for parity in (0,1):
        val={}
        for i in range(165):
            a=max(Q(0),1-abs(Q(i//5,2)-k));z=Q(i%5,2)-1;z=z if parity==0 else abs(z)-Q(1,2);v=a*z
            if v:val[i]=v
        assert val and all(dot(r,val)==0 for r in A+Ar+Cx+Cz+Cxr+Czr)
        for axis in (0,2):
            v=np.zeros((165,3))
            for i,z in val.items():v[i,axis]=float(z)
            H.append(v.ravel()/np.linalg.norm(v))
H=np.column_stack(H);assert H.shape==(495,60) and np.linalg.matrix_rank(H,tol=1e-10)==60
close(H,raw["hats"],1e-15)
# Known uniform and non-uniform transverse loads: normalized mean of odd p^2=1/3,
# piecewise even p^2=(|eta|-.5)^2 mean1/12; integral by polynomial primitive.
assert sum(Q(1,3) for _ in [0])==Q(1,3) and Q(1,3)-Q(1,2)+Q(1,4)==Q(1,12)
assert all(sum(r.values())==1 for r in A)
def proj(U,v):return U@(U.T@v)
def byaxis(a,b,v,y=False):
    out=np.zeros_like(v)
    out[:,0]=proj(q[a],v[:,0]);out[:,2]=proj(q[b],v[:,2])
    if y:out[:,1]=proj(q[a],v[:,1])
    return out
# Saved smooth virtual samples (no actual deformed geometry), exact null projections.
xx=P[::5,0];x=np.maximum(0,(P[:,0]-xx[2])/(xx[-1]-xx[2]));eta=np.tile(np.linspace(-1.,1.,5),33)
smooth=[]
for f in (x*x,x*x*(1-x)**2):
    for t in (eta,eta**2-1/3):
        for axis in (0,2):
            v=np.zeros((165,3));v[:,axis]=f*t;smooth.append(v/np.linalg.norm(v))
smooth=np.array(smooth);close(smooth,raw["smooth"],1e-15)
sproj=np.array([byaxis("both_x","both_z",v) for v in smooth]);close(sproj,raw["smooth_projected"],1e-12)
close(smooth-sproj,raw["smooth_change"],1e-12)
close(np.einsum("ij,kja->kia",dense(A),smooth),raw["smooth_mean"],1e-14);close(np.einsum("ij,kja->kia",dense(Ar),smooth),raw["smooth_mean_ref"],1e-14)
W=1.1904435e-5;norm=lambda v:float(np.linalg.norm(np.asarray(v).ravel()))
def mm(v):return [norm(v),norm(v)/W,float(np.max(abs(v))),float(np.max(abs(v)))/W]
summary=e["summary"];result={};errmax=0
for tag in ("old","new"):
    parts={k:old[tag+"_g_"+k] for k in ("mem","volume","edge","gravity")}
    parts["bending"]=parts["volume"]+parts["edge"];parts["total"]=sum(parts[k] for k in ("mem","volume","edge","gravity"))
    close(parts["total"],old[tag+"_g"],1e-18)
    vals={}
    for k,g in parts.items():
        assert bits(g,raw[tag+"_"+k+"_input"])
        actual=byaxis("clamp_x","clamp_z",g,True);common=byaxis("common_x","common_z",g,True)
        zero=byaxis("zero_x","zero_z",g);both=byaxis("both_x","both_z",g)
        even=(both+reflect(both))/2;odd=(both-reflect(both))/2
        h=H.T@g.ravel();vsm=smooth.reshape(8,495)@g.ravel();vps=sproj.reshape(8,495)@g.ravel()
        assert abs(even.ravel()@odd.ravel())<=1e-12*max(1e-24,norm(both)**2)
        close(byaxis("both_x","both_z",reflect(g)),reflect(both),1e-13)
        assert abs(norm(common)**2-norm(both)**2-norm(common-both)**2)<=1e-9*max(1e-24,norm(common)**2)
        aa={}
        for label,v in [("actual_free",actual),("common_free",common),("zero_actual",zero),("zero_common",both),("common_residual",common-both),("even",even),("odd",odd),("hats_work",h),("smooth_work",vsm),("smooth_projected_work",vps)]:
            v0=raw[tag+"_"+k+"_"+label];close(v,v0,1e-13);errmax=max(errmax,float(np.max(abs(v-v0))))
            rec=summary[tag][k][label];close(mm(v),[rec[x] for x in ("l2_N","l2_W","maxabs_N","maxabs_W")],1e-10)
            aa[label]=norm(v)/W
        if k in ("volume","edge"):
            J=old["Jv16" if k=="volume" else "Jj16"];mo=old["m_old" if tag=="old" else "m_new"]
            hh=(H.T@J.T)@mo;close(hh,h,1e-14);close(hh,raw[tag+"_"+k+"_J_work"],1e-14)
        vals[k]=aa
    v=vals["total"];fraction=(v["zero_common"]/v["actual_free"])**2;commonfraction=(v["zero_common"]/v["common_free"])**2
    close([fraction,commonfraction],[summary[tag]["screen"]["full_squared_fraction"],summary[tag]["screen"]["common_squared_fraction"]],1e-10)
    assert fraction<.5 and commonfraction<.5 and v["zero_common"]>1e-4 and not summary[tag]["screen"]["majority_full_diagnostic"]
    result[tag]={"full_W":v["actual_free"],"common_W":v["common_free"],"actual_zero_W":v["zero_actual"],"actual_fraction":(v["zero_actual"]/v["actual_free"])**2,"common_zero_W":v["zero_common"],"common_fraction_of_full":fraction,"common_fraction_of_common":commonfraction,"complement_W":v["common_residual"],"even_W":v["even"],"odd_W":v["odd"],"component_zero_common_W":{k:a["zero_common"] for k,a in vals.items()},"hats_aggregate_W":v["hats_work"],"smooth_sample_W":v["smooth_work"],"smooth_projected_W":v["smooth_projected_work"]}
for k in ("smooth_change","smooth_mean","smooth_mean_ref"):
    close(np.linalg.norm(raw[k].reshape(8,-1),axis=1),summary[k+"_per_mode_l2"],1e-12)
print("receipt arrays",len(raw.files),"ranks",ranks,"projector_max_errors",projd,"max projection difference N",errmax)
print(json.dumps(result,indent=1))
print("smooth correction",np.linalg.norm((smooth-sproj).reshape(8,-1),axis=1).tolist(),"wall",time.perf_counter()-t0)
print("Majority screen false; discrete virtual work discrepancy only; prior equilibrium HOLD, no new shape or objective.")
