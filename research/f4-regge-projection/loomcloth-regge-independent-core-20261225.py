import pathlib,hashlib,json,math,time
from collections import Counter,defaultdict
import numpy as np
p=pathlib.Path("loomcloth-tear-curtain-local/corrected/f4-regge-projection");root=p.parent;e=json.loads((p/"actual/evidence.json").read_text());z=np.load(p/"actual/geometry.npz",allow_pickle=False)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(p/"PLAN.md")==e["plan_sha"] and sha(p/"regge.py")==e["source_sha"] and sha(p/"actual/geometry.npz")==e["geometry_sha"]
for f,h in e["frozen"].items():assert sha(root/f)==h
assert e["numerical_complete"] and e["projection_screen_pass"] and e["old_original_ruled_run_not_reclassified"] and "HOLD" in e["status"]
m=e["properties"];G=m["GS"];D=m["mixed_D_ours"];L=.06;b=.005;A0=L*b
assert (m["YW"],m["YF"],G,m["BW"],m["BF"],m["SIGMA"])==(98.07/.014,98.07/.049,33.,7.6e-6,3.9e-6,.1618)
V=np.array([[0.,0.],[1.,0.],[0.,1.]]);edges=[(0,1),(1,2),(2,0)];uv6=np.concatenate([V,np.array([(V[a]+V[b])/2 for a,b in edges])])
def local_grad(r,f):
 v=r[f];J=np.stack([v[:,1]-v[:,0],v[:,2]-v[:,0]],axis=2)
 inv=np.linalg.inv(J);B=np.concatenate([-inv.sum(axis=1)[:,None,:],inv],axis=1)
 return B,np.linalg.det(J)/2
def shape_grad(uv,B,k):
 l=np.column_stack([1-uv.sum(1),uv]);t=len(B);q=len(uv)
 if k==1:return np.broadcast_to(B[:,None,:,:],(t,q,3,2))
 v=B[:,None,:,:]*(4*l[None,:,:,None]-1)
 mid=np.stack([4*(l[None,:,a,None]*B[:,None,b,:]+l[None,:,b,None]*B[:,None,a,:]) for a,b in edges],axis=2)
 return np.concatenate([v,mid],axis=2)
def anchor_strain(P,f,B,k,uv):
 dN=shape_grad(uv,B,k);F=np.einsum("tai,tqaj->tqij",P[f],dN)
 Fs,Ft=F[:,:,:,0],F[:,:,:,1];E=np.stack([(np.sum(Fs*Fs,axis=-1)-1)/2,(np.sum(Ft*Ft,axis=-1)-1)/2,np.sum(Fs*Ft,axis=-1)/2],axis=2)
 return E,F,dN
# Independent exact polynomial moment formulas (up to represented tangent) rather than source quadrature.
def moments(r,f,k):
 nt=len(f);dim=3 if k==1 else 9;M=np.zeros((nt,dim,dim));H=np.zeros((nt,dim,9 if k==1 else 18));slot=0
 for edge_no,(a,b) in enumerate(edges):
  t=r[f[:,b]]-r[f[:,a]];t/=np.linalg.norm(t,axis=1)[:,None];d=np.column_stack([t[:,0]**2,t[:,1]**2,2*t[:,0]*t[:,1]])
  for order in range(1 if k==1 else 2):
   if k==1:
    p=np.array([1.]);weights=np.zeros(3);weights[a]=weights[b]=.5
   elif order==0:
    p=np.r_[1.,(V[a]+V[b])/2];weights=np.zeros(6);weights[a]=weights[b]=1/6;weights[3+edge_no]=2/3
   else:
    p=np.r_[.5,V[a]/6+V[b]/3];weights=np.zeros(6);weights[b]=1/6;weights[3+edge_no]=1/3
   M[:,slot,:]=(p[None,:,None]*d[:,None,:]).reshape(nt,-1);H[:,slot,:]=(weights[None,:,None]*d[:,None,:]).reshape(nt,-1);slot+=1
 if k==2:
  for j in range(3):
   d=np.eye(3)[j];M[:,slot,:]=np.outer([1,1/3,1/3],d).ravel();H[:,slot,:]=np.outer([0,0,0,1/3,1/3,1/3],d).ravel();slot+=1
 assert slot==dim and min(np.linalg.svd(M,compute_uv=False).ravel())>0
 return np.linalg.solve(M,H)
# Alternate-order Duffy quadrature, reference normalized triangular area weights.
x,w=np.polynomial.legendre.leggauss(13);x=(x+1)/2;w=w/2
uv=np.array([(u,(1-u)*v) for u in x for v in x]);qw=np.array([2*(1-u)*a*b for u,a in zip(x,w) for b in w])
pol=lambda uv,k:np.ones((len(uv),1)) if k==1 else np.column_stack([np.ones(len(uv)),uv])
def strain_grad(F,dN):
 Fs,Ft=F[:,:,:,0],F[:,:,:,1];u=dN[:,:,:,0];v=dN[:,:,:,1]
 return np.stack([u[:,:,:,None]*Fs[:,:,None,:],v[:,:,:,None]*Ft[:,:,None,:],.5*(v[:,:,:,None]*Fs[:,:,None,:]+u[:,:,:,None]*Ft[:,:,None,:])],axis=4)
def bend(P,f,B,ar,F,Bs,Bt):
 H=np.concatenate([4*np.einsum("tai,taj->taij",B,B),np.stack([4*(np.einsum("ti,tj->tij",B[:,a],B[:,b])+np.einsum("ti,tj->tij",B[:,b],B[:,a])) for a,b in edges],axis=1)],axis=1)
 d2=np.einsum("tai,tajk->tijk",P[f],H)
 cr=np.cross(F[:,:,:,0],F[:,:,:,1]);jac=np.linalg.norm(cr,axis=2);nor=cr/jac[:,:,None]
 K=np.einsum("tqi,tijk->tqjk",nor,d2)
 return .5*np.sum((ar[:,None]*qw)*(Bs*K[:,:,0,0]**2+Bt*K[:,:,1,1]**2+4*D*K[:,:,0,1]**2)),jac
def membrane(E,Ys,Yt):
 a=1+2*E[:,:,0];b=1+2*E[:,:,1];c=2*E[:,:,2];s=np.sqrt(a);t=np.sqrt(b);q=c/(s*t);th=np.arcsin(q);r=G*th/np.sqrt(1-q*q)
 assert np.all(a>0) and np.all(b>0) and np.all(a*b>c*c)
 den=.5*(Ys*(s-1)**2+Yt*(t-1)**2+G*th*th);d=np.stack([Ys*(s-1)/s-r*q/a,Yt*(t-1)/t-r*q/b,2*r/(s*t)],axis=2)
 return den,d
def metric_bound(E,k,project):
 if project:
  v=(pol(V,k)@E.reshape(len(E),-1,3)) if False else np.einsum("vi,tic->tvc",pol(V,k),E.reshape(len(E),-1,3))
 elif k==2:
  v=E.copy()
  for j,(a,b) in enumerate(edges):v[:,j+3]=2*v[:,j+3]-.5*(v[:,a]+v[:,b])
 else:v=E
 g=2*v;g[:,:,:2]+=1;l=g.min(1);h=g.max(1);c=np.maximum(abs(l[:,2]),abs(h[:,2]))
 return [np.sqrt(l[:,:2].min()),np.sqrt(h[:,:2].max()),np.max(c/np.sqrt(l[:,0]*l[:,1])),min(l[:,0]*l[:,1]-c*c)]
def edge_jumps(P,f3,f6,B):
 reg={};vals=[]
 for i,face in enumerate(f3):
  for a,b in edges:
   pos=(V[a]+V[b])/2;g=shape_grad(pos[None,:],B[i:i+1],2)[0,0];F=P[f6[i]].T@g;normal=np.cross(F[:,0],F[:,1]);normal/=np.linalg.norm(normal)
   key=tuple(sorted((int(face[a]),int(face[b]))))
   if key in reg:
    v=reg[key];vals.append(math.degrees(math.atan2(np.linalg.norm(np.cross(v,normal)),v@normal)))
   else:reg[key]=normal
 return max(vals)
count=Counter();maxE=maxGdiff=maxpoint=maxmoment=maxcoef=maxbend=maxgradfd=0.;mids=[];use=0
setups={}
for n in (4,16):
 pre=e["preflight"][str(n)];r=z[f"n{n}_r"];f3=z[f"n{n}_f3"];f6=z[f"n{n}_f6"];assert r.shape==((2*n+1)*5,2) and f3.shape==(4*n,3) and f6.shape==(4*n,6)
 B,ar=local_grad(r,f3);assert np.allclose(ar,z[f"n{n}_area"],atol=1e-20,rtol=1e-12)
 for f in f6:
  assert np.allclose(r[f[3:]],[(r[f[a]]+r[f[b]])/2 for a,b in edges],atol=1e-15,rtol=0)
 C1=moments(r,f3,1);C2=moments(r,f3,2);err=max(np.max(abs(C1-z[f"n{n}_C1"])),np.max(abs(C2-z[f"n{n}_C2"])));maxmoment=max(maxmoment,err);assert err<1e-11
 # Flat symgrad linearized nodal map both raw and projection, in plane only; use analytic barycentric gradients directly.
 dN=shape_grad(uv6,B,2);Dloc=np.zeros((len(f6),6,3,6,2));Dloc[:,:,0,:,0]=dN[:,:,:,0];Dloc[:,:,1,:,1]=dN[:,:,:,1];Dloc[:,:,2,:,0]=.5*dN[:,:,:,1];Dloc[:,:,2,:,1]=.5*dN[:,:,:,0]
 flat=Dloc.reshape(len(f6),18,12);cf=C2@flat;raw=np.stack([Dloc[:,0],Dloc[:,1]-Dloc[:,0],Dloc[:,2]-Dloc[:,0]],axis=1).reshape(len(f6),9,12)
 assert abs(cf-raw).max()/max(1,abs(raw).max())<=1e-11
 H=np.zeros((9*len(f6),2*len(r)))
 for i,f in enumerate(f6):H[i*9:(i+1)*9,(2*f[:,None]+np.arange(2)).ravel()]=raw[i]
 sv=np.linalg.svd(H,compute_uv=False);rank=int((sv>sv[0]*1e-10).sum());assert rank==2*len(r)-3==pre["linearized_inplane_rank"]["rank"]
 print("rank",n,rank,"of",2*len(r),"raw min positive",sv[rank-1],"null",sv[rank])
 setups[n]=(r,f3,f6,B,ar,C1,C2)
for group in e["groups"]:
 axis=group["axis"];n=group["n"];r,f3,f6,B,ar,C1,C2=setups[n]
 Ys,Yt=(m["YW"],m["YF"]) if axis=="warp" else (m["YF"],m["YW"]);Bs,Bt=(m["BW"],m["BF"]) if axis=="warp" else (m["BF"],m["BW"])
 for rec in group["fixtures"]:
  name=rec["name"];key=f"{axis}_n{n}_{name}";P=z[key+"_P"];assert np.isfinite(P).all()
  E2,F2,dN2=anchor_strain(P,f6,B,2,uv6);cp=np.einsum('tij,tj->ti',C2,E2.reshape(len(f6),-1))
  assert np.max(abs(E2-z[key+"_raw_E6"]))<1e-12 and np.max(abs(cp-z[key+"_projected_Ecoeff"]))<1e-11
  maxcoef=max(maxcoef,np.max(abs(cp-z[key+"_projected_Ecoeff"])))
  for v,project,q in [(E2,False,rec["raw_p2_metric_bounds"]),(cp,True,rec["projected_p2_metric_bounds"])]:
   v0,v1,c,d=metric_bound(v,2,project);assert d>0 and v0>=.92-1e-12 and v1<=1.08+1e-12 and c<=math.sin(math.radians(8))+1e-12
   assert np.allclose([v0,v1,c,d],[q["min_length_bound"],q["max_length_bound"],q["max_abs_cos_bound"],q["det_lower_bound"]],rtol=1e-8,atol=1e-12)
  armenergy={}
  for label,k,f,C in [("p1_raw",1,f3,C1),("p1_regge0",1,f3,C1),("p2_raw",2,f6,C2),("p2_regge1",2,f6,C2)]:
   q=rec["arms"][label]; E,F,dN=anchor_strain(P,f,B,k,uv);project="regge" in label
   if project:
    Ea,Fa,dNa=anchor_strain(P,f,B,k,uv6 if k==2 else V);coef=np.einsum('tij,tj->ti',C,Ea.reshape(len(f),-1));E0=np.einsum("qi,tic->tqc",pol(uv,k),coef.reshape(len(f),-1,3))
   else:E0=E
   den,j=membrane(E0,Ys,Yt);weights=ar[:,None]*qw;energy=float(np.sum(weights*den));armenergy[label]=energy
   assert abs(energy-q["energy_J"])<=max(1e-14,2e-8*abs(q["energy_J"]))
   if project:
    cg=np.einsum("tq,tqc,qi->tic",weights,j,pol(uv,k)).reshape(len(f),-1)
    ag=np.einsum("tij,ti->tj",C,cg).reshape(len(f),len(Fa[0]),3);dl=np.einsum("tqc,tqadc->tad",ag,strain_grad(Fa,dNa))
   else:dl=np.einsum("tq,tqc,tqadc->tad",weights,j,strain_grad(F,dN))
   grad=np.zeros_like(P);np.add.at(grad,f.ravel(),dl.reshape(-1,3))
   cr=np.cross(F[:,:,:,0],F[:,:,:,1]);jac=np.linalg.norm(cr,axis=2)
   assert abs(np.sum(weights*jac)-q["area_m2"])<1e-12
   if k==2:
    eb,_=bend(P,f,B,ar,F,Bs,Bt);assert abs(eb-q["bend_actual_J"])<=max(1e-14,2e-8*abs(q["bend_actual_J"]));maxbend=max(maxbend,abs(eb-q["bend_actual_J"]))
   else:assert q["bend_actual_J"]==0
   allx=np.arange(P.size,dtype=float).reshape(P.shape)+.5;vsel=z[f"n{n}_p1_vertices"] if k==1 else np.arange(len(P));Vd=np.zeros_like(P);Vd[vsel]=np.sin(allx[vsel]*1.37)+.27*np.cos(allx[vsel]*.71);Vd/=np.linalg.norm(Vd);dval=float(np.sum(Vd*grad))
   assert abs(dval-q["analytic_directional_N"])<=1e-9 and abs(dval-q["fd_directional_N"])<=max(2e-7,1e-5*abs(dval))
   assert np.linalg.norm(grad.sum(0))<=1e-8 and np.linalg.norm(np.cross(P,grad).sum(0))<=1e-8
   maxGdiff=max(maxGdiff,abs(dval-q["analytic_directional_N"]));maxgradfd=max(maxgradfd,abs(dval-q["fd_directional_N"]));maxE=max(maxE,abs(energy-q["energy_J"]))
   if "source_work_per_area" in q:
    disp=np.zeros_like(P)
    if name=="long_source_stretch":disp[:,0]=r[:,0]
    elif name=="cross_source_stretch":disp[:,1]=r[:,1]
    else:disp[:,0]=r[:,1]*math.cos(rec["parameters"][2]);disp[:,1]=-r[:,1]*math.sin(rec["parameters"][2])
    assert abs(np.sum(grad*disp)/A0-q["expected_source_work_per_area"])<=1e-6
   count["arm"]+=1
  count["fixture"]+=1
  if rec["diagnostic_holds"]:count["holds"]+=1
  if "legacy P1 endpoint/aspect geometry" in rec["diagnostic_holds"]:count["P1_hold"]+=1
  if "actual P2 total area outside existing gate" in rec["diagnostic_holds"]:count["P2_area_hold"]+=1
  if name=="cylinder_plus":
   print(axis,n,"cylinder energies",armenergy,"P2 ratio",armenergy["p2_regge1"]/armenergy["p2_raw"],"normal-jump max deg at shared-edge midpoint",edge_jumps(P,f3,f6,B))
  if name=="midside":mids.append(armenergy["p2_regge1"]/armenergy["p2_raw"]);assert armenergy["p2_regge1"]>=.9*armenergy["p2_raw"]>0
  if n==16 and name in ("cylinder_plus","cylinder_minus","rigid_cylinder"):
   assert armenergy["p2_regge1"]<=.8*armenergy["p2_raw"] and armenergy["p2_raw"]>0;use+=1
  if n==16 and name in ("stretched_cylinder","curved_shear"):
   ref=rec["analytic_reference"]["membrane"];v=armenergy["p2_regge1"];assert ref>0 and abs(v-ref)<=.05*ref;use+=1
   print(axis,n,name,"membrane retention ref",ref,"projected",v,"rel",abs(v-ref)/ref)
assert count["fixture"]==48 and count["arm"]==192 and use==10
print("readback",count,"utility",use,"C maxerr",maxmoment,"coeff maxerr",maxcoef,"energy maxerr",maxE,"bend maxerr",maxbend,"grad projected/raw analytic maxerr",maxGdiff,"FD maxerr",maxgradfd,"midside ratio",min(mids),max(mids))
