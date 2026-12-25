"""F4 C0 P2 distributional curvature: fixed-geometry HHJ1 diagnostic only."""
import hashlib,json,math,resource,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.linalg import cho_factor,cho_solve
import regge as RG
import ruled as RU
from f4_unit import YW,YF,GS,BW,BF,SIGMA
from research_preflight import compare_numeric,PreflightError
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
L=.06;W=.005;A0=L*W;D=.5*math.sqrt(BW*BF)
U=RG.U6;EDGES=RG.EDGES
PLAN='8d18688149beac1f3a11273bd3bb2e503498ff63e03a6f59eaf7bd985d060ae2'
FROZEN={
'f4-hhj-curvature/PLAN.md':PLAN,
'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'material-f4-surrogate/f4_gradient.py':'1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f',
'f4-ruled-patch/ruled.py':'9d0b32669124c14105328898c3f09e07bffc31aec6156cd4c7e6dc5d12cccb61',
'f4-ruled-patch/actual/evidence.json':'d64b4bb9f1c802668be5bad7213b3de618171d4ed13b65212c117eb2b33dfda5',
'f4-regge-projection/PLAN.md':'8e61caaf3f319209af6595e5a5c209e5d2bf36c1a92386717fe78fd5f484761b',
'f4-regge-projection/regge.py':'d41dea5e67a395260fbbe14cf7dd881ac6e77983592696206eb75d4c8f7c133f',
'f4-regge-projection/actual/evidence.json':'e2b89fb37a750ed241446f2c3b3f4e51d3cedb32d8701eb053bbb9e485bcc158',
'f4-regge-projection/actual/geometry.npz':'b5fc5b1ff0e467b503aead358e9645918e883139bf6156df3ce00009eee9cfa0',
'f4-regge-projection/RESULT.md':'9381ebbc662eb4d655e08ff6e7510b6bea3a30829f9fc55a7451bd471226b9ad'}
COMMON=HERE.parents[2]/'research-common-preflight-private-20261225'/'research_preflight.py'
COMMON_HASH='524c7676c0f4e6811745a4b73d26036e043979214b35b3beec2b7797ef87d44b'
PROPS={'warp':(YW,YF,BW,BF),'weft':(YF,YW,BF,BW)}
def chk(p,m):
 if not bool(p):raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dot(x,y):return np.sum(x*y,axis=-1)
def norm(x):return np.linalg.norm(x,axis=-1)
def scaled_error(x,y):return float(np.max(np.abs(x-y)))/max(1.,float(np.max(np.abs(y))))
def same(a,b,shape=(),atol=1e-14,rtol=2e-8,msg='compare'):
 z=compare_numeric(a,b,shape=shape,atol=atol,rtol=rtol)
 chk(z.passed,msg+': '+str(z))
 return z.error
def compare_record(a,b,n):
 for z in (a,b):
  chk(type(z) is dict and set(z)=={'label','energy','vector'} and z['label']=='HHJ','record schema')
  zc=compare_numeric(z['energy'],0.,shape=(),atol=1e100,rtol=0.)
  chk(float(z['energy'])>=0,'negative energy')
 return dict(energy=same(a['energy'],b['energy']),vector=same(a['vector'],b['vector'],(n,),1e-12,2e-8))
def comparator_preflight():
 a={'label':'HHJ','energy':.1,'vector':[1.,2.]};b={**a,'vector':np.array([1.,2.])};compare_record(a,b,2)
 bad=[{**a,'energy':-1.},{**a,'energy':True},{**a,'energy':float('nan')},{**a,'energy':float('inf')},
      {**a,'vector':np.array([1.,2.],complex)},{**a,'vector':np.ma.array([1.,2.])},{**a,'vector':[False,2.]},{**a,'vector':[[1.,2.]]},{**a,'vector':[1.,np.nan]},
      {**a,'vector':[1.]},{**a,'vector':['1',2.]},{**a,'vector':np.array([1.,2.],object)},{**a,'vector':[1.,2.1]},{**a,'energy':.2},
      {**a,'label':'wrong'},{**a,'extra':1},{'label':'HHJ','vector':[1.,2.]}]
 rejects=[]
 for i,z in enumerate(bad):
  try:compare_record(z,a,2)
  except (ValueError,TypeError,PreflightError) as exc:rejects.append((i,str(exc)))
  else:raise ValueError('bad comparator accepted '+str(i))
 for name,kwargs in [('negative_atol',dict(atol=-1.,rtol=0.)),('negative_rtol',dict(atol=0.,rtol=-1.)),('nan_atol',dict(atol=float('nan'),rtol=0.))]:
  try:compare_numeric(1.,1.,shape=(),**kwargs)
  except (ValueError,TypeError,PreflightError) as exc:rejects.append((name,str(exc)))
  else:raise ValueError('tolerance accepted')
 return {'good_controls':1,'negative_controls':rejects}
def mesh(n,alt=False):
 r,f3,f6,vertices,inv,ar=RG.geometry_mesh(n)
 if alt:
  f3=[];f6=[]
  for i in range(0,2*n,2):
   for j in range(0,4,2):
    for tri in [((i,j),(i+2,j),(i,j+2)),((i+2,j),(i+2,j+2),(i,j+2))]:
     idx=lambda z:z[0]*5+z[1]
     v=[idx(z) for z in tri];f3.append(v);f6.append(v+[idx(((tri[a][0]+tri[b][0])//2,(tri[a][1]+tri[b][1])//2)) for a,b in EDGES])
  f3=np.asarray(f3,int);f6=np.asarray(f6,int);v=r[f3];dm=np.stack((v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=-1);inv=np.linalg.inv(dm);ar=np.linalg.det(dm)/2
 return r,f3,f6,vertices,inv,ar
def topology(r,f3,f6):
 chk(r.ndim==2 and r.shape[1]==2 and np.isfinite(r).all() and f3.ndim==2 and f3.shape[1]==3 and f6.shape==(len(f3),6),'topology shape')
 chk(f3.dtype.kind in 'iu' and f6.dtype.kind in 'iu' and np.all(f6>=0) and np.all(f6<len(r)) and np.array_equal(f6[:,:3],f3),'indices and material IDs')
 v=r[f3];D1=v[:,1]-v[:,0];D2=v[:,2]-v[:,0];area2=D1[:,0]*D2[:,1]-D1[:,1]*D2[:,0];chk(np.all(area2>0),'winding/collapsed triangle')
 chk(len({tuple(sorted(row)) for row in f3})==len(f3),'duplicate triangles')
 d=defaultdict(list)
 for t,face in enumerate(f3):
  chk(len(set(f6[t]))==6,'duplicate local node')
  for k,(a,b) in enumerate(EDGES):
   i,j=sorted((int(face[a]),int(face[b])));aa,bb=(a,b) if int(face[a])==i else (b,a)
   mid=int(f6[t,3+k]);chk(np.max(np.abs(r[mid]-.5*(r[i]+r[j])))<=1e-15,'wrong shared midside location')
   side=1 if aa==a else -1
   d[(i,j)].append((t,aa,bb,mid,side,k))
 keys=sorted(d);mapp={e:i for i,e in enumerate(keys)};adj=[];maps=np.empty((len(f3),9),int);orient=np.empty((len(f3),3,2),int)
 for e in keys:
  rows=d[e];ei=mapp[e];chk(1<=len(rows)<=2,'nonmanifold incidence')
  for t,a,b,mid,side,k in rows:
   maps[t,2*k:2*k+2]=2*ei+np.arange(2);orient[t,k]=[a,b]
  if len(rows)==2:
   chk(rows[0][3]==rows[1][3] and rows[0][4]==-rows[1][4],'shared midside/edge orientation mismatch')
   l=rows[0] if rows[0][4]==1 else rows[1];rr=rows[1] if rows[0][4]==1 else rows[0]
   adj.append((ei,l[0],rr[0],l[1],l[2],rr[1],rr[2]))
 for t in range(len(f3)):maps[t,6:9]=2*len(keys)+3*t+np.arange(3)
 ey=np.asarray(keys,int);delta=r[ey[:,1]]-r[ey[:,0]];el=norm(delta);chk(np.all(el>0),'collapsed edge')
 tau=delta/el[:,None];mu=np.stack((-tau[:,1],tau[:,0]),axis=-1)
 return ey,np.asarray(adj,int),maps,orient,el,tau,mu
def mom_matrix(r,f3,orient,order):
 x,w=RG.gauss(order);m=np.zeros((len(f3),9,9));uv,wt=RG.triangle_quad(order);pp=wt@RG.pol(uv,2)
 for k in range(3):
  a,b=orient[:,k,0],orient[:,k,1];uv=(1-x[None,:,None])*U[a,None,:]+x[None,:,None]*U[b,None,:]
  p=np.concatenate((np.ones((*uv.shape[:2],1)),uv),axis=-1)
  t=r[f3[np.arange(len(f3)),b]]-r[f3[np.arange(len(f3)),a]];t=t/norm(t)[:,None];mu=np.stack((-t[:,1],t[:,0]),axis=-1)
  z=np.stack((mu[:,0]**2,mu[:,1]**2,2*mu[:,0]*mu[:,1]),axis=-1)
  for j in range(2):m[:,2*k+j]=np.einsum('q,tqp,tc->tpc',w*x**j,p,z).reshape(len(f3),9)
 for c in range(3):m[:,6+c]=np.tile(np.outer(pp,np.eye(3)[c]).ravel(),(len(f3),1))
 return m
def setup(n,alt):
 r,f3,f6,vertices,inv,ar=mesh(n,alt);ey,a,maps,orient,el,tau,mu=topology(r,f3,f6);N=2*len(ey)+3*len(f3)
 chk(len(r)==(2*n+1)*5 and len(f3)==4*n and N==26*n+4,'frozen counts')
 ma=mom_matrix(r,f3,orient,4);mb=mom_matrix(r,f3,orient,7);err=float(np.max(np.abs(ma-mb)));chk(err<=1e-11,'moment order')
 sv=np.linalg.svd(ma,compute_uv=False);chk(np.all(sv[:,-1]>sv[:,0]*1e-10),'moment rank')
 ci=np.linalg.inv(ma);chk(np.max(np.abs(ma@ci-np.eye(9)))<=1e-10,'moment inverse')
 HH=np.einsum('tij,aik,tkl->tajl',inv,RG.basis(U,2)[2],inv)
 e,aL,aR,la,lb,ra,rb=a.T
 ctx=dict(n=n,alt=alt,r=r,f3=f3,f6=f6,vertices=vertices,inv=inv,ar=ar,ey=ey,adj=a,maps=maps,orient=orient,el=el,tau=tau,mu=mu,N=N,ma=ma,ci=ci,HH=HH,quad={},law={})
 for order in (8,16):
  uv,w=RG.triangle_quad(order);p=RG.pol(uv,2);N2,G,_=RG.basis(uv,2);G=np.einsum('qai,tij->tqaj',G,inv)
  phi=np.einsum('qp,tpcj->tqcj',p,ci.reshape(len(f3),3,3,9))
  x,we=RG.gauss(order)
  edge={}
  for side,ids,aa,bb in [('L',aL,la,lb),('R',aR,ra,rb)]:
   q=(1-x[None,:,None])*U[aa,None,:]+x[None,:,None]*U[bb,None,:];z,g,_=RG.basis(q.reshape(-1,2),2)
   z=z.reshape(len(e),order,6);g=g.reshape(len(e),order,6,2);g=np.einsum('eqai,eij->eqaj',g,inv[ids])
   ep=RG.pol(q.reshape(-1,2),2).reshape(len(e),order,3)
   em=np.einsum('eqp,epcj->eqcj',ep,ci[ids].reshape(len(e),3,3,9))
   edge[side]=(ids,z,g,em)
  ctx['quad'][order]=dict(w=w,phi=phi,G=G,x=x,we=we,edge=edge)
 # Global HHJ mass, same reference basis both directional assignments.
 for axis,props in PROPS.items():
  cv=np.array([props[2],props[3],D]);qq=ctx['quad'][8];phi=qq['phi'];mat=np.einsum('tq,tqcj,tqck,c->tjk',ar[:,None]*qq['w'],phi,phi,1/cv)
  qq16=ctx['quad'][16];mat16=np.einsum('tq,tqcj,tqck,c->tjk',ar[:,None]*qq16['w'],qq16['phi'],qq16['phi'],1/cv)
  chk(scaled_error(mat,mat16)<=1e-11,'mass quadrature')
  M=np.zeros((N,N))
  np.add.at(M,(maps[:,:,None],maps[:,None,:]),mat)
  normdiag=np.sqrt(np.diag(M));chk(np.all(normdiag>0),'mass diag')
  MN=M/normdiag[:,None]/normdiag[None,:]
  sym=scaled_error(MN,MN.T);chk(sym<=1e-12,'mass symmetry')
  ev=np.linalg.eigvalsh(MN);chk(ev[0]>ev[-1]*1e-10,'mass SPD rank')
  cf=cho_factor(M,lower=True,check_finite=True);ctx['law'][axis]=dict(C=cv,M=M,cf=cf,scaled_eigen_range=[float(ev[0]),float(ev[-1])],symmetry_error=sym)
 # Independent old Regge fixed basis for raw/projected physical membrane checks.
 ctx['C2']=RG.matrices(r,f3,2,4)[2]
 return ctx,dict(moment_quad_difference=err,minimum_moment_singular=float(sv[:,-1].min()),maximum_moment_condition=float(np.max(sv[:,0]/sv[:,-1])),actual_counts=[len(r),len(f3),N],mass={a:{'scaled_eigen_range':z['scaled_eigen_range'],'symmetry_error':z['symmetry_error']} for a,z in ctx['law'].items()})
def assemble_local(ctx,local):
 ret=np.zeros(ctx['N']);np.add.at(ret,ctx['maps'].ravel(),local.ravel());return ret
def edge_dual(ctx,vals,order):
 e=ctx['adj'][:,0];q=ctx['quad'][order];x=q['x'];weights=ctx['el'][e,None]*q['we'];N=np.stack((4-6*x,-6+12*x),axis=-1)
 ret=np.zeros(ctx['N']);ret[(2*e[:,None]+np.arange(2)).ravel()]=np.einsum('eq,eq,qi->ei',weights,vals,N).ravel()
 return ret
def solve(ctx,axis,b):
 z=ctx['law'][axis];m=cho_solve(z['cf'],b,check_finite=True);res=float(np.linalg.norm(z['M']@m-b)/max(np.linalg.norm(b),1e-20));chk(res<=1e-10,'mass solve residual')
 return m,res
def shared_moment_preflight(ctx):
 # Arbitrary moment DOFs, continuous co-normal trace independent of geometry.
 g=np.sin(np.arange(ctx['N'])+.31);q=ctx['quad'][8];e=ctx['adj'][:,0];mu=ctx['mu'][e];z=np.stack((mu[:,0]**2,mu[:,1]**2,2*mu[:,0]*mu[:,1]),axis=-1);se=[]
 for side in ('L','R'):
  fi,N,G,em=q['edge'][side];v=np.einsum('eqcj,ej,ec->eq',em,g[ctx['maps'][fi]],z);se.append(v)
 target=(4-6*q['x'])[None,:]*g[2*e,None]+(-6+12*q['x'])[None,:]*g[2*e+1,None]
 er=max(float(np.max(np.abs(se[0]-se[1]))),float(np.max(np.abs(se[0]-target))),float(np.max(np.abs(se[1]-target))))
 chk(er<=1e-10,'common moment trace');return er
def linear_map(ctx):
 # scalar z DOFs -> linearized curvature functional, not full nonlinear shell.
 q=ctx['quad'][8];hh=ctx['HH'];k=np.stack([hh[:,:,0,0],hh[:,:,1,1],2*hh[:,:,0,1]],-1);w=ctx['ar'][:,None]*q['w']
 local=np.einsum('tq,tqcj,tac->tja',w,q['phi'],k)
 J=np.zeros((ctx['N'],len(ctx['r'])))
 np.add.at(J,(ctx['maps'][:,:,None],ctx['f6'][:,None,:]),local)
 JV=J.copy()
 e=ctx['adj'][:,0];muR=-ctx['mu'][e];x=q['x'];Nd=np.stack((4-6*x,-6+12*x),-1);we=ctx['el'][e,None]*q['we']
 for side,sign in [('L',-1),('R',1)]:
  fi,N,G,phi=q['edge'][side];g=np.einsum('eqai,ei->eqa',G,muR)*sign
  loc=np.einsum('eq,qi,eqa->eia',we,Nd,g);rows=2*e[:,None]+np.arange(2)
  np.add.at(J,(rows[:,:,None],ctx['f6'][fi,None,:]),loc)
 sv=np.linalg.svd(J,compute_uv=False);rank=int(np.sum(sv>sv[0]*1e-10));sv0=np.linalg.svd(JV,compute_uv=False)
 chk(rank==len(ctx['r'])-3,'linear bending rank')
 rig=np.column_stack((np.ones(len(ctx['r'])),ctx['r']));err=float(np.max(np.linalg.norm(J@rig,axis=0)/(sv[0]*np.linalg.norm(rig,axis=0))))
 chk(err<=1e-10,'linear rigid modes')
 rows=[]
 for axis in PROPS:
  C=ctx['law'][axis]['C']
  for a,b,c in [(0,0,0),(2,0,0),(-2,0,0),(0,2,0),(0,-2,0),(0,0,2),(0,0,-2),(2,-1,.5)]:
   r=ctx['r'];z=.5*(a*r[:,0]**2+b*r[:,1]**2)+c*r[:,0]*r[:,1];bvec=J@z;k0=np.array([a,b,2*c]);mref=C*k0
   dof=np.zeros(ctx['N']);mu=ctx['mu'];tr=mu[:,0]**2*mref[0]+mu[:,1]**2*mref[1]+2*mu[:,0]*mu[:,1]*mref[2];dof[:2*len(mu):2]=tr;dof[1:2*len(mu):2]=tr/2;dof[2*len(mu):]=np.tile(mref,len(ctx['f3']))
   mm,res=solve(ctx,axis,bvec);en=float(.5*bvec@mm);expected=float(.5*A0*k0@mref)
   chk(abs(en-expected)<=max(1e-16,1e-9*abs(expected)),'constant curvature energy')
   chk(np.max(np.abs(mm-dof))<=max(1e-14,1e-9*float(np.max(np.abs(dof)))),'constant moment coefficient')
   rows.append(dict(axis=axis,k=k0.tolist(),energy=en,analytic=expected,moment_coefficient_error=float(np.max(np.abs(mm-dof))),solve_residual=res))
 return J,dict(rank=rank,dof=len(ctx['r']),volume_rank=int(np.sum(sv0>sv0[0]*1e-10)),rigid_error=err,constant_curvature=rows)
def unit_normal(F,dF=None):
 c=np.cross(F[...,0],F[...,1]);lab=norm(c)
 chk(np.isfinite(c).all() and np.all(lab>1e-12),'degenerate/nonfinite normal')
 n=c/lab[...,None]
 if dF is None:return n,lab,None
 dc=np.cross(dF[...,0],F[...,1])+np.cross(F[...,0],dF[...,1]);dn=(dc-n*dot(n,dc)[...,None])/lab[...,None]
 return n,lab,dn
def edge_angle(ctx,P,order,V=None):
 q=ctx['quad'][order];e=ctx['adj'][:,0];tau0=ctx['tau'][e];pp=[]
 for side in ('L','R'):
  f,N,G,em=q['edge'][side];p=P[ctx['f6'][f]];F=np.einsum('ead,eqai->eqdi',p,G);s=np.einsum('ead,eqa->eqd',p,N)
  dF=None if V is None else np.einsum('ead,eqai->eqdi',V[ctx['f6'][f]],G)
  n,lab,dn=unit_normal(F,dF);t=np.einsum('eqdi,ei->eqd',F,tau0);tl=norm(t);chk(np.all(tl>1e-12),'collapsed edge tangent')
  tv=t/tl[...,None];dtv=None
  if V is not None:
   dt=np.einsum('eqdi,ei->eqd',dF,tau0);dtv=(dt-tv*dot(tv,dt)[...,None])/tl[...,None]
  chk(np.max(np.abs(dot(n,tv)))<=1e-10,'normal tangent perpendicular')
  pp.append((s,t,tv,n,dn,dtv))
 l,r=pp;chk(np.max(np.abs(l[0]-r[0]))<=1e-11 and np.max(np.abs(l[1]-r[1]))<=1e-10,'common edge position/tangent')
 t,n,m=l[2],l[3],r[3];cc=dot(n,m);ss=dot(t,np.cross(n,m));ang=-np.arctan2(ss,cc)
 chk(np.isfinite(ang).all() and np.max(np.abs(ang))<math.radians(170),'angle branch')
 rev=-np.arctan2(dot(-t,np.cross(m,n)),dot(m,n));rev_err=float(np.max(np.abs(rev-ang)));chk(rev_err<=1e-12,'signed edge reversal')
 deriv=None
 if V is not None:
  ds=dot(l[5],np.cross(n,m))+dot(t,np.cross(l[4],m)+np.cross(n,r[4]));dc=dot(l[4],m)+dot(n,r[4]);deriv=-(cc*ds-ss*dc)/(cc*cc+ss*ss)
 return ang,deriv,dict(max_edge_position_mismatch=float(np.max(np.abs(l[0]-r[0]))),max_common_tangent_mismatch=float(np.max(np.abs(l[1]-r[1]))),reverse_angle_error=rev_err)
def fields(ctx,P,order,V=None):
 chk(type(P) is np.ndarray and P.shape==(len(ctx['r']),3) and P.dtype==np.float64 and np.isfinite(P).all(),'actual P2 shape')
 q=ctx['quad'][order];p=P[ctx['f6']];F=np.einsum('tad,tqai->tqdi',p,q['G']);H=np.einsum('tad,taij->tdij',p,ctx['HH'])
 DF=DH=None
 if V is not None:
  vp=V[ctx['f6']];DF=np.einsum('tad,tqai->tqdi',vp,q['G']);DH=np.einsum('tad,taij->tdij',vp,ctx['HH'])
 n,area,dn=unit_normal(F,DF);K=np.einsum('tqd,tdij->tqij',n,H);k=np.stack((K[:,:,0,0],K[:,:,1,1],2*K[:,:,0,1]),-1)
 w=ctx['ar'][:,None]*q['w'];v=assemble_local(ctx,np.einsum('tq,tqcj,tqc->tj',w,q['phi'],k))
 ang,da,edge_info=edge_angle(ctx,P,order,V);j=edge_dual(ctx,ang,order);dk=dv=dj=None
 if V is not None:
  DK=np.einsum('tqd,tdij->tqij',dn,H)+np.einsum('tqd,tdij->tqij',n,DH)
  dk=np.stack((DK[:,:,0,0],DK[:,:,1,1],2*DK[:,:,0,1]),-1)
  dv=assemble_local(ctx,np.einsum('tq,tqcj,tqc->tj',w,q['phi'],dk));dj=edge_dual(ctx,da,order)
 return dict(k=k,v=v,j=j,area=float(np.sum(w*area)),ang=ang,edge_info=edge_info,dk=dk,dv=dv,dj=dj,da=da,w=w,order=order)
def arm_energy(ctx,axis,d):
 law=ctx['law'][axis];C=law['C'];M=law['M'];v=d['v'];j=d['j'];b=v+j;m,res=solve(ctx,axis,b);mv,rv=solve(ctx,axis,v);mj,rj=solve(ctx,axis,j)
 hh=float(.5*b@m);vonly=float(.5*v@mv);jonly=float(.5*j@mj);cross=float(v@mj);du=float(.5*m@M@m)
 chk(hh>=0 and np.isfinite(hh),'positive HHJ')
 same(hh,vonly+jonly+cross,msg='cross decomposition')
 same(hh,du,msg='dual energy')
 Eraw=float(.5*np.sum(d['w'][...,None]*d['k']**2*C))
 e=ctx['adj'][:,0];tL,tR=ctx['adj'][:,1:3].T;mu=ctx['mu'][e];el=ctx['el'][e];span=(ctx['ar'][tL]+ctx['ar'][tR])/(3*el)
 Bmu=C[0]*mu[:,0]**4+C[1]*mu[:,1]**4+4*C[2]*(mu[:,0]*mu[:,1])**2;we=ctx['quad'][d['order']]['we'];weigh=Bmu[:,None]/span[:,None]*el[:,None]*we
 Eedge=float(.5*np.sum(weigh*d['ang']**2))
 der={}
 if d['dv'] is not None:
  dr=float(np.sum(d['w'][...,None]*d['k']*d['dk']*C));de=float(np.sum(weigh*d['ang']*d['da']));dh=float(m@(d['dv']+d['dj']))
  der=dict(raw=dr,ddg_plus=dr+de,hhj=dh)
 return dict(raw=Eraw,ddg_edge=Eedge,ddg_plus=Eraw+Eedge,hhj=hh,hhj_v=vonly,hhj_j=jonly,hhj_cross=cross,hhj_dual=du,moment=m,residual=max(res,rv,rj),derivative=der)
def fold(r,theta,sharp=False):
 s=r[:,0];t=r[:,1];z=np.zeros_like(s);a=.03 if sharp else .015;end=a if sharp else .030
 if sharp:
  x=np.minimum(s,a)+np.maximum(s-a,0)*math.cos(theta);z=np.maximum(s-a,0)*math.sin(theta)
 else:
  w=end-a;u=np.clip(s-a,0,w);k=theta/w
  phi=k*u;arc=u*np.sinc(phi/(2*math.pi));x=np.minimum(s,a)+arc*np.cos(phi/2)+np.maximum(s-end,0)*math.cos(theta);z=arc*np.sin(phi/2)+np.maximum(s-end,0)*math.sin(theta)
 return np.stack((x,t,z),-1)
def cylinder(r,k,alpha=0):
 p=np.array([math.cos(alpha),math.sin(alpha)]);q=np.array([-math.sin(alpha),math.cos(alpha)]);u=r@p;v=r@q;h=k*u;ar=u*np.sinc(h/(2*math.pi));xy=(ar*np.cos(h/2))[:,None]*p+v[:,None]*q
 return np.column_stack((xy,ar*np.sin(h/2)))
def sharp_preflight(ctx):
 rows=[]
 for th in (.3,-.3):
  P=fold(ctx['r'],th,True);d=fields(ctx,P,8);e=ctx['adj'][:,0];edge_ids=ctx['ey'][e];mask=np.all(np.abs(ctx['r'][edge_ids,0]-.03)<=1e-14,axis=1);chk(np.count_nonzero(mask)==2,'crease adjacency')
  err=float(max(np.max(np.abs(d['ang'][mask]-th)),np.max(np.abs(d['ang'][~mask]))));chk(err<=1e-10 and np.max(np.abs(d['k']))<=1e-8,'sharp signed exact')
  rows.append(dict(theta=th,signed_angle_error=err,volume_curvature_max=float(np.max(np.abs(d['k'])))))
 return rows
def affine_rigid_preflight(ctx):
 r=ctx['r'];p=flat_shape(r);rows=[]
 for ax,es,et in [('warp',.014,.049),('weft',.049,.014)]:
  for name,P in [('flat',p),('rigid_flat',transform(p)),('source_extension',RU.geom(np.array([1+es,1+et,0.,0.]),r[:,0],r[:,1])),
                 ('shear',RU.geom(np.array([1.,1.,math.radians(4),0.]),r[:,0],r[:,1]))]:
   d=fields(ctx,P,8);a=arm_energy(ctx,ax,d)
   chk(max(a['raw'],a['ddg_plus'],a['hhj'])<=1e-16,'preflight affine/rigid zero bending')
   rows.append(dict(axis=ax,name=name,raw_J=a['raw'],hhj_J=a['hhj'],max_angle_rad=float(np.max(np.abs(d['ang'])))))
  P=cylinder(r,20.);a=fields(ctx,P,8);b=fields(ctx,transform(P),8);ea=arm_energy(ctx,ax,a);eb=arm_energy(ctx,ax,b)
  de=same(ea['hhj'],eb['hhj'],msg='preflight proper rigid covariance')
  chk(np.max(np.abs(a['ang']-b['ang']))<=1e-10,'preflight proper rigid angle')
  rows.append(dict(axis=ax,name='nonplanar rigid',energy_error=de,max_angle_error=float(np.max(np.abs(a['ang']-b['ang'])))))
 return rows
def malformed(ctx):
 r=ctx['r'];f3=ctx['f3'];f6=ctx['f6'];p=np.column_stack((r,np.zeros(len(r))));bad=[]
 w3=f3.copy();w3[0]=w3[0][::-1];w6=f6.copy();w6[0,:3]=w3[0]
 mid=f6.copy();mid[0,3]=mid[0,4]
 Pbad=p.copy();Pbad[0,0]=np.nan
 cases=[('winding',lambda:topology(r,w3,w6)),('nonmanifold_duplicate',lambda:topology(r,np.concatenate((f3,f3[:1],f3[:1])),np.concatenate((f6,f6[:1],f6[:1])))),
 ('midside',lambda:topology(r,f3,mid)),('flat_collapse',lambda:fields(ctx,np.zeros_like(p),8)),('nonfinite',lambda:fields(ctx,Pbad,8)),('branch',lambda:fields(ctx,fold(r,math.radians(175),True),8))]
 for name,fn in cases:
  try:fn()
  except (ValueError,TypeError) as exc:bad.append([name,str(exc)])
  else:raise ValueError('invalid '+name+' accepted')
 return bad
def flat_shape(r):return np.column_stack((r,np.zeros(len(r))))
def transform(P):return P@RU.ROT.T+RU.TRANS
def build_fixture(name,axis_scope,kind,arg):
 return dict(name=name,axes=axis_scope,kind=kind,arg=arg)
BOTH=('warp','weft')
def fixtures(alt):
 if alt:
  return [build_fixture('cylinder_plus',BOTH,'cyl',(20.,0.)),build_fixture('cylinder_minus',BOTH,'cyl',(-20.,0.)),
          build_fixture('diagonal_cylinder',BOTH,'cyl',(20.,math.pi/4)),
          build_fixture('finite_fold_plus',BOTH,'finite',(.3,)),build_fixture('finite_fold_minus',BOTH,'finite',(-.3,))]
 out=[build_fixture('flat',BOTH,'flat',()),build_fixture('rigid_flat',BOTH,'rigid_flat',())]
 for axis,es,et in [('warp',.014,.049),('weft',.049,.014)]:
  out.extend((build_fixture('source_s_'+axis,(axis,),'ruled',(1+es,1.,0.,0.)),
       build_fixture('source_t_'+axis,(axis,),'ruled',(1.,1+et,0.,0.)),
       build_fixture('stretched_curve_'+axis,(axis,),'ruled',(1+es,1+et,0.,20.))))
 out+= [build_fixture('flat_shear_plus',BOTH,'ruled',(1.,1.,math.radians(4),0.)),build_fixture('flat_shear_minus',BOTH,'ruled',(1.,1.,-math.radians(4),0.)),
  build_fixture('cylinder_plus',BOTH,'cyl',(20.,0.)),build_fixture('cylinder_minus',BOTH,'cyl',(-20.,0.)),
  build_fixture('diagonal_cylinder',BOTH,'cyl',(20.,math.pi/4)),build_fixture('rigid_cylinder',BOTH,'rigid_cyl',(20.,0.)),build_fixture('rigid_diagonal',BOTH,'rigid_cyl',(20.,math.pi/4)),
  build_fixture('curved_shear',BOTH,'ruled',(1.,1.,math.radians(4),20.)),
  build_fixture('finite_fold_plus',BOTH,'finite',(.3,)),build_fixture('finite_fold_minus',BOTH,'finite',(-.3,)),
  build_fixture('sharp_fold_plus',BOTH,'sharp',(.3,)),build_fixture('sharp_fold_minus',BOTH,'sharp',(-.3,))]
 return out
def patch(ctx,fx,shift=0.):
 r=ctx['r'];kind=fx['kind'];arg=list(fx['arg'])
 if kind=='flat':return flat_shape(r)
 if kind=='rigid_flat':return transform(flat_shape(r))
 if kind in ('cyl','rigid_cyl'):
  P=cylinder(r,arg[0]+shift,arg[1]);return transform(P) if kind=='rigid_cyl' else P
 if kind in ('finite','sharp'):return fold(r,arg[0]+shift,kind=='sharp')
 if kind=='ruled':
  arg[3]+=shift;return RU.geom(np.array(arg),r[:,0],r[:,1])
 raise ValueError('fixture')
def reference(ctx,fx,axis):
 name,kind,arg=fx['name'],fx['kind'],fx['arg'];_,_,Bs,Bt=PROPS[axis]
 if kind in ('flat','rigid_flat'):return dict(energy_J=0.,moment=None,membrane_J=0.)
 if kind in ('cyl','rigid_cyl'):
  k,a=arg;c=math.cos(a);s=math.sin(a);be=Bs*c**4+Bt*s**4+4*D*c*c*s*s;return dict(energy_J=.5*A0*be*k*k,moment=A0*be*k,membrane_J=0.)
 if kind=='finite':
  v=arg[0];w=.015;return dict(energy_J=.5*Bs*W*v*v/w,moment=Bs*W*v/w,membrane_J=0.)
 if kind=='sharp':return dict(energy_J=None,moment=None,membrane_J=0.)
 if kind=='ruled':
  p=np.array(arg);ref=RU.actual_integrate(p,ctx['n'],16,PROPS[axis]);m=None
  if p[3]!=0:
   if p[2]==0:m=A0*Bs*p[0]**2*p[3]
   else:
    pm=p.copy();pp=p.copy();pm[3]-=1e-6;pp[3]+=1e-6
    m=(RU.actual_integrate(pp,ctx['n'],16,PROPS[axis])[1]-RU.actual_integrate(pm,ctx['n'],16,PROPS[axis])[1])/(2e-6)
  return dict(energy_J=ref[1],moment=m,membrane_J=ref[0])
 raise ValueError('reference')
def geometry_guard(ctx,P,d):
 r,f3,f6,inv,ar=ctx['r'],ctx['f3'],ctx['f6'],ctx['inv'],ctx['ar'];E,*_=RG.anchored(P,f6,inv,2);Cp=RG.projection(E,ctx['C2'])
 rb=RG.bounds(E,2);pb=RG.bounds(Cp,2,True)
 # Conservative double interval for local area ratio, using quadratic Bernstein.
 B=E.copy()
 for k,(a,b) in enumerate(EDGES):B[:,3+k]=2*E[:,3+k]-.5*(E[:,a]+E[:,b])
 G=2*B;G[:,:,:2]+=1;lo=G.min(axis=1);hi=G.max(axis=1);mx=np.maximum(abs(lo[:,2]),abs(hi[:,2]));mn=np.where(lo[:,2]*hi[:,2]<=0,0,np.minimum(abs(lo[:,2]),abs(hi[:,2])))
 dl=lo[:,0]*lo[:,1]-mx*mx;dh=hi[:,0]*hi[:,1]-mn*mn
 chk(np.all(dl>0),'actual area interval SPD')
 lower,upper=float(np.sqrt(dl.min())),float(np.sqrt(dh.max()))
 old=RU.old_geometry(np.column_stack((r,np.zeros(len(r)))),P,f3,ctx['ey'])
 total=float(d['area']/A0);local=bool(lower>=.92-1e-12 and upper<=1.08+1e-12);totalpass=bool(.98<=total<=1.02)
 return dict(raw_p2_metric=rb,regge1_metric=pb,raw_curved_local_area_ratio_bound=[lower,upper],raw_curved_local_area_gate=local,raw_curved_total_area_ratio=total,raw_curved_total_area_gate=totalpass,old_p1=old,
             physical_holds=['curved finite shell thickness/contact/CCD unproved']+
             ([] if rb['physical_domain_bound_pass'] else ['raw metric domain unresolved'])+
             ([] if pb['physical_domain_bound_pass'] else ['projected metric domain unresolved'])+
             ([] if local else ['local area interval unresolved'])+
             ([] if totalpass else ['raw P2 total area threshold'])+
             ([] if old['total_area']=='PASS' and not old['edge_failures'] and not old['face_failures'] and old['old_aspect_pass'] else ['legacy P1 geometry threshold'])),E,Cp
def public_arm(a):
 return {k:v for k,v in a.items() if k!='moment'}
def eval_fixture(ctx,fx):
 P=patch(ctx,fx);before=hashlib.sha256(P.tobytes()).hexdigest();x=np.arange(P.size,dtype=float).reshape(P.shape)+.5;V=np.sin(x*1.37)+.27*np.cos(x*.71);V/=np.linalg.norm(V);h=1e-8
 d8=fields(ctx,P,8,V);d16=fields(ctx,P,16,V);fp=fields(ctx,P+h*V,8);fm=fields(ctx,P-h*V,8)
 # Rigid directional work on fixed actual geometry, independent derivative (not force reconstruction).
 T=np.tile([.4,-.3,.2],(len(P),1));T/=np.linalg.norm(T);R=np.cross(np.array([.3,.5,-.4]),P-P.mean(0));R/=np.linalg.norm(R)
 dt=fields(ctx,P,8,T);dr=fields(ctx,P,8,R)
 mparam=fx['kind'] in ('cyl','rigid_cyl','finite','sharp') or fx['name'].startswith('stretched_curve') or fx['name']=='curved_shear'
 if mparam:
  pp=fields(ctx,patch(ctx,fx,1e-6),8);pm=fields(ctx,patch(ctx,fx,-1e-6),8)
 gg,E,Cp=geometry_guard(ctx,P,d16);record=dict(name=fx['name'],kind=fx['kind'],arg=list(fx['arg']),geometry_sha=before,num_nodes=len(P),geometry=gg,
  angle_max_abs_rad=float(np.max(np.abs(d16['ang']))),angle_min_rad=float(np.min(d16['ang'])),angle_max_rad=float(np.max(d16['ang'])),edge=d16['edge_info'],axes={})
 raw=dict(P=P,v8=d8['v'],j8=d8['j'],v16=d16['v'],j16=d16['j'],delta16=d16['ang'],raw_E6=E,projected_Ecoeff=Cp)
 for axis in fx['axes']:
  a8=arm_energy(ctx,axis,d8);a16=arm_energy(ctx,axis,d16);plus=arm_energy(ctx,axis,fp);minus=arm_energy(ctx,axis,fm);rt=arm_energy(ctx,axis,dt);rr=arm_energy(ctx,axis,dr)
  errs={};der={}
  for name in ('raw','ddg_edge','ddg_plus','hhj','hhj_v','hhj_j'):
   errs[name]=same(a8[name],a16[name],msg='bending quadrature '+name)
  errs['hhj_cross']=same(a8['hhj_cross'],a16['hhj_cross'],msg='cross quadrature')
  cmp=compare_record(dict(label='HHJ',energy=a8['hhj'],vector=d8['v']+d8['j']),dict(label='HHJ',energy=a16['hhj'],vector=d16['v']+d16['j']),ctx['N'])
  for k in ('raw','ddg_plus','hhj'):
   fd=(plus[k]-minus[k])/(2*h);vv=a8['derivative'][k];err=same(fd,vv,(),2e-9,1e-5,'energy derivative '+k)
   rigid=max(abs(rt['derivative'][k]),abs(rr['derivative'][k]));chk(rigid<=1e-9,'rigid work '+k);der[k]=dict(fd=fd,analytic=vv,error=err,rigid_translation=rt['derivative'][k],rigid_rotation=rr['derivative'][k])
  moment={}
  if mparam:
   ap=arm_energy(ctx,axis,pp);am=arm_energy(ctx,axis,pm)
   moment={k:(ap[k]-am[k])/(2e-6) for k in ('raw','ddg_plus','hhj')}
  ref=reference(ctx,fx,axis)
  # Material response independently on unchanged P2 geometry, previous Regge implementation.
  mr,mrr=RG.integrate(P,ctx['f6'],ctx['inv'],ctx['ar'],2,ctx['C2'],PROPS[axis],8,False,True,False)
  mp,mpr=RG.integrate(P,ctx['f6'],ctx['inv'],ctx['ar'],2,ctx['C2'],PROPS[axis],8,True,True,False)
  material=dict(raw_J=mr['energy'],projected_J=mp['energy'])
  if fx['name'].startswith('source_') or fx['name'].startswith('flat_shear'):
   disp=np.zeros_like(P)
   if fx['name'].startswith('source_s'):disp[:,0]=ctx['r'][:,0];want=98.07
   elif fx['name'].startswith('source_t'):disp[:,1]=ctx['r'][:,1];want=98.07
   else:
    gam=fx['arg'][2];disp[:,0]=ctx['r'][:,1]*math.cos(gam);disp[:,1]=-ctx['r'][:,1]*math.sin(gam);want=GS*gam
   work0=float(np.sum(mr['gradient']*disp)/A0);work1=float(np.sum(mp['gradient']*disp)/A0)
   chk(max(abs(work0-want),abs(work1-want))<=1e-6,'affine material work')
   material.update(dict(expected_work=want,raw_work=work0,projected_work=work1))
  if fx['kind'] in ('flat','rigid_flat') or (fx['kind']=='ruled' and fx['arg'][3]==0):
   chk(max(a16['raw'],a16['hhj'],a16['ddg_plus'])<=1e-16,'flat affine bending zero')
   chk(abs(mp['energy']-ref['membrane_J'])<=max(1e-14,2e-8*abs(ref['membrane_J'])),'affine membrane retention')
  if fx['kind']=='sharp':
   chk(a16['raw']<=1e-16 and a16['hhj']>0 and a16['ddg_plus']>0,'sharp crease response')
  if hashlib.sha256(P.tobytes()).hexdigest()!=before:raise ValueError('geometry mutated')
  record['axes'][axis]=dict(ref=ref,energy=public_arm(a16),quad_error=errs,actual_comparator=cmp,work_derivative=der,conjugate_moment=moment,membrane=material)
  raw[axis+'_moment']=a16['moment']
 return record,raw
def select(groups):
 lookup={}
 for g in groups:
  for fx in g['fixtures']:
   for ax,a in fx['axes'].items():lookup[g['n'],g['alt'],fx['name'],ax]=a
 rows=[]
 def check(n,alt,fx,ax,limit):
  a=lookup[n,alt,fx,ax];ref=a['ref'];en=a['energy']['hhj'];m=a['conjugate_moment']['hhj'];ee=abs(en/ref['energy_J']-1);me=abs(m/ref['moment']-1)
  r=dict(fixture=fx,axis=ax,n=n,alt=alt,error_rel_energy=ee,error_rel_moment=me,limit=limit,passed=bool(ee<=limit and me<=limit));rows.append(r)
 for ax in BOTH:
  for fx in ('cylinder_plus','cylinder_minus','diagonal_cylinder','rigid_cylinder','rigid_diagonal'):
   check(16,False,fx,ax,.01)
  for fx in ('finite_fold_plus','finite_fold_minus'):check(16,False,fx,ax,.05)
  for fx in ('cylinder_plus','cylinder_minus','diagonal_cylinder','finite_fold_plus','finite_fold_minus'):
   a=lookup[16,False,fx,ax];b=lookup[16,True,fx,ax];en=a['energy']['hhj'];eb=b['energy']['hhj'];err=abs(eb/en-1);limit=.05 if fx.startswith('finite') else .01
   rows.append(dict(fixture=fx,axis=ax,check='diagonal comparison',relative_error=err,limit=limit,passed=bool(err<=limit)))
  for plus,minus in [('cylinder_plus','cylinder_minus'),('finite_fold_plus','finite_fold_minus'),('sharp_fold_plus','sharp_fold_minus'),('cylinder_plus','rigid_cylinder'),('diagonal_cylinder','rigid_diagonal')]:
   for n in (4,8,16):
    a=lookup[n,False,plus,ax]['energy']['hhj'];b=lookup[n,False,minus,ax]['energy']['hhj'];err=abs(a-b);tol=max(1e-14,2e-8*abs(a));rows.append(dict(fixture=[plus,minus],axis=ax,n=n,check='signed or rigid symmetry',error=err,limit=tol,passed=bool(err<=tol)))
  for fx in ('sharp_fold_plus','sharp_fold_minus'):
   e4=lookup[4,False,fx,ax]['energy']['hhj'];e16=lookup[16,False,fx,ax]['energy']['hhj'];rows.append(dict(fixture=fx,axis=ax,check='sharp crease no finite continuum',coarse=e4,fine=e16,passed=bool(e4>0 and e16>e4)))
 return rows
def run():
 start=time.monotonic();c0=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False)
 ev=dict(scope='fixed-geometry restricted F4 HHJ1 diagnostic only',source_sha=sha(HERE/'hhj.py'),plan_sha=sha(HERE/'PLAN.md'),status='HOLD',preflight={},groups=[],numerical_complete=False)
 raw={}
 try:
  ev['frozen']={k:sha(ROOT/k) for k in FROZEN};chk(ev['frozen']==FROZEN,'frozen source hashes')
  chk(sha(COMMON)==COMMON_HASH,'shared comparator SHA');ev['common_comparator_sha']=sha(COMMON)
  ev['preflight']['comparator']=comparator_preflight();ev['F4']=dict(YW=YW,YF=YF,GS=GS,BW=BW,BF=BF,SIGMA=SIGMA,D_ours=D)
  ctxs=[]
  for n,alt in [(4,False),(8,False),(16,False),(16,True)]:
   chk(time.monotonic()-start<27.,'preflight deadline');ctx,d=setup(n,alt);d['shared_trace_error']=shared_moment_preflight(ctx);J,lin=linear_map(ctx);d['linearized']=lin;d['sharp']=sharp_preflight(ctx);d['affine_rigid']=affine_rigid_preflight(ctx);d['malformed']=malformed(ctx);key=f'n{n}_alt{int(alt)}';ev['preflight'][key]=d
   ctxs.append((key,ctx))
   for k in ('r','f3','f6','ey','adj','maps','orient','el','tau','mu','ma','ci','HH','ar','inv'):raw[key+'_'+k]=ctx[k]
   raw[key+'_J_linear']=J
   for ax in BOTH:raw[key+'_mass_'+ax]=ctx['law'][ax]['M']
  ev['preflight_passed']=True
  print('PRE_FLIGHT_PASS',flush=True)
  for key,ctx in ctxs:
   g=dict(n=ctx['n'],alt=ctx['alt'],fixtures=[]);ev['groups'].append(g)
   for fx in fixtures(ctx['alt']):
    chk(time.monotonic()-start<27.,'deadline')
    q,r=eval_fixture(ctx,fx);g['fixtures'].append(q)
    for k,v in r.items():raw[key+'_'+fx['name']+'_'+k]=v
    print(key,fx['name'],[q['axes'][ax]['energy']['hhj'] for ax in fx['axes']],flush=True)
  chk(time.monotonic()-start<27.,'deadline')
  ev['selection']=select(ev['groups']);ev['selection_pass']=all(z['passed'] for z in ev['selection'])
  ev['numerical_complete']=True;ev['status']='restricted unit complete, physical HOLD retained' if ev['selection_pass'] else 'numerical/usefulness HOLD'
 except Exception as exc:
  ev['error']=type(exc).__name__+': '+str(exc)
 ev['seconds_wall']=time.monotonic()-start;ev['seconds_cpu']=time.process_time()-c0;ev['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 np.savez(out/'geometry.npz',**raw);ev['geometry_sha']=sha(out/'geometry.npz')
 (out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n');print(ev['status'],ev.get('error'),ev['seconds_wall'],flush=True)
if __name__=='__main__':run()
