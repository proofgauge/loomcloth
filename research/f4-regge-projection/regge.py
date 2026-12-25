"""Restricted F4 P1/P2 Green metric projection numerical diagnostic (no solver)."""
from pathlib import Path
import hashlib,json,math,time,resource
import numpy as np
from f4_unit import YW,YF,GS,BW,BF,SIGMA
import f4_gradient as FG
import ruled as RU
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
L=.06; W=.005; A0=L*W; D=.5*math.sqrt(BW*BF)
FROZEN={'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'material-f4-surrogate/f4_gradient.py':'1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f',
'f4-ruled-patch/ruled.py':'9d0b32669124c14105328898c3f09e07bffc31aec6156cd4c7e6dc5d12cccb61',
'f4-ruled-patch/actual/evidence.json':'d64b4bb9f1c802668be5bad7213b3de618171d4ed13b65212c117eb2b33dfda5'}
U6=np.array([[0.,0.],[1.,0.],[0.,1.],[.5,0.],[.5,.5],[0.,.5]])
DG=np.array([[-1.,-1.],[1.,0.],[0.,1.]])
EDGES=((0,1),(1,2),(2,0))
def chk(x,m):
 if not bool(x):raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gd(x):return np.sum(x*x,axis=-1)
def dot(x,y):return np.sum(x*y,axis=-1)
def typed(v,shape,name):
 if type(v) is np.ndarray:
  chk(v.dtype.kind in 'fiu' and not v.dtype.hasobject,name+' dtype')
 elif type(v) in (list,tuple):
  def leaves(x):
   if type(x) in (list,tuple):return all(leaves(y) for y in x)
   return type(x) in (int,float)
  chk(leaves(v),name+' bad container value')
 elif shape==():
  chk(type(v) in (int,float),name+' scalar')
 else:raise ValueError(name+' type')
 a=np.asarray(v,dtype=float)
 chk(a.shape==shape and np.isfinite(a).all(),name+' shape/finite')
 return a
def comparator(a,b,n):
 keys={'label','energy','area','gradient'}
 for z in (a,b):
  chk(type(z) is dict and set(z)==keys and type(z['label']) is str and z['label']=='comparison','record shape/label')
  chk(float(typed(z['energy'],(),'energy'))>=0,'negative energy')
  chk(float(typed(z['area'],(),'area'))>0,'nonpositive area')
  typed(z['gradient'],(n,3),'gradient')
 err={};lim={}
 for k,sh,floor,rel in [('energy',(),1e-14,2e-8),('area',(),1e-14,2e-8),('gradient',(n,3),1e-7,2e-7)]:
  aa,bb=typed(a[k],sh,k),typed(b[k],sh,k);err[k]=float(np.max(np.abs(aa-bb)));lim[k]=max(floor,rel*float(np.max(np.abs(bb))))
  chk(err[k]<=lim[k],'quadrature mismatch '+k)
 return {'absolute_error':err,'limits':lim}
def preflight_comparator():
 rec=dict(label='comparison',energy=.02,area=.03,gradient=[[0.,1.,-1.],[1.,2.,3.]])
 alt={**rec,'gradient':np.array(rec['gradient'],float)}
 chk(comparator(rec,alt,2)['absolute_error']==dict(energy=0.,area=0.,gradient=0.),'valid list, ndarray')
 bad=[{**rec,'energy':-1.},{**rec,'area':0.},{**rec,'energy':True},{**rec,'label':'other'},
      {k:v for k,v in rec.items() if k!='area'},{**rec,'extra':1},
      {**rec,'energy':'0.02'},{**rec,'gradient':[[0.,1.,-1.]]},{**rec,'gradient':[[0.,1.,-1.],[1.,2.,float('nan')]]},
      {**rec,'gradient':np.array(rec['gradient'],complex)},{**rec,'gradient':np.array(rec['gradient'],object)},
      {**rec,'gradient':np.ma.array(rec['gradient'])},{**rec,'gradient':[[False,1.,-1.],[1.,2.,3.]]},
      {**rec,'energy':math.inf},{**rec,'energy':.021},{**rec,'gradient':[[0.,1.,-1.],[1.,2.,3.01]]},
      {**rec,'area':-.001},{**rec,'gradient':np.array(rec['gradient']).reshape(6)}]
 rejected=[]
 for i,z in enumerate(bad):
  try:comparator(z,rec,2)
  except (ValueError,TypeError) as exc:rejected.append([i,str(exc)])
  else:raise ValueError('bad harness negative '+str(i))
 return dict(good_controls=2,negative_controls=rejected)
def basis(uv,k):
 u,v=uv.T; l=np.stack((1-u-v,u,v),axis=-1)
 if k==1:return l,np.broadcast_to(DG,(len(uv),3,2)).copy(),np.zeros((3,2,2))
 N=np.concatenate((l*(2*l-1),np.stack([4*l[:,i]*l[:,j] for i,j in EDGES],-1)),axis=-1)
 B=np.concatenate(((4*l-1)[:,:,None]*DG[None],np.stack([4*(l[:,i,None]*DG[j]+l[:,j,None]*DG[i]) for i,j in EDGES],axis=1)),axis=1)
 H=np.concatenate((4*np.einsum('ai,aj->aij',DG,DG),np.array([4*(np.outer(DG[i],DG[j])+np.outer(DG[j],DG[i])) for i,j in EDGES])))
 return N,B,H
def pol(uv,k):
 return np.ones((len(uv),1)) if k==1 else np.column_stack((np.ones(len(uv)),uv))
def gauss(n):
 x,w=np.polynomial.legendre.leggauss(n);return (x+1)/2,w/2
def triangle_quad(n):
 x,w=gauss(n);u,v=np.meshgrid(x,x,indexing='ij');wu,wv=np.meshgrid(w,w,indexing='ij')
 return np.column_stack((u.ravel(),((1-u)*v).ravel())),(2*wu*wv*(1-u)).ravel()
def geometry_mesh(n):
 # Half-grid exact node IDs; P1 vertex array uses full grid only.
 r=np.array([(L*i/(2*n),-W/2+W*j/4) for i in range(2*n+1) for j in range(5)])
 idx=lambda i,j:i*5+j
 vertices=np.array([idx(i,j) for i in range(0,2*n+1,2) for j in range(0,5,2)],int)
 f3=[];f6=[]
 for i in range(0,2*n,2):
  for j in range(0,4,2):
   for ij in [((i,j),(i+2,j),(i+2,j+2)),((i,j),(i+2,j+2),(i,j+2))]:
    f3.append([idx(*v) for v in ij])
    f6.append(f3[-1]+[idx((ij[a][0]+ij[b][0])//2,(ij[a][1]+ij[b][1])//2) for a,b in EDGES])
 f3=np.array(f3);f6=np.array(f6)
 U=r[f3];dm=np.stack((U[:,1]-U[:,0],U[:,2]-U[:,0]),axis=-1);inv=np.linalg.inv(dm);ar=np.linalg.det(dm)/2;chk(np.all(ar>0),'rest orientation')
 return r,f3,f6,vertices,inv,ar
def matrices(r,f3,k,order):
 T=len(f3);P=1 if k==1 else 3;A=3 if k==1 else 6;dim=3*P;M=np.zeros((T,dim,dim));B=np.zeros((T,dim,3*A));x,w=gauss(order);slot=0
 for a,b in EDGES:
  pos=(1-x[:,None])*U6[a]+x[:,None]*U6[b];p=pol(pos,k);N=basis(pos,k)[0]
  t=r[f3[:,b]]-r[f3[:,a]];t/=np.linalg.norm(t,axis=-1)[:,None];z=np.stack((t[:,0]**2,t[:,1]**2,2*t[:,0]*t[:,1]),axis=-1)
  for power in range(P if k==1 else 2):
   wp=w*x**power
   M[:,slot,:]=np.einsum('p,tc->tpc',wp@p,z).reshape(T,-1);B[:,slot,:]=np.einsum('p,tc->tpc',wp@N,z).reshape(T,-1)
   slot+=1
 if k==2:
  uv,w=triangle_quad(order);pp=w@pol(uv,k);nn=w@basis(uv,k)[0]
  for c in range(3):
   z=np.eye(3)[c];M[:,slot,:]=np.tile(np.outer(pp,z).ravel(),(T,1));B[:,slot,:]=np.tile(np.outer(nn,z).ravel(),(T,1));slot+=1
 chk(slot==dim,'moment count')
 sv=np.linalg.svd(M,compute_uv=False);rank=np.sum(sv>sv[:,:1]*1e-10,axis=1);chk(np.all(rank==dim),'unisolvence')
 return M,B,np.linalg.solve(M,B),sv
def Evec(F):
 u,v=F[:,:,:,0],F[:,:,:,1]
 return np.stack(((gd(u)-1)/2,(gd(v)-1)/2,dot(u,v)/2),-1)
def Ffield(P,faces,inv,uv,k):
 b=basis(uv,k)[1];G=np.einsum('qai,tij->tqaj',b,inv)
 F=np.einsum('tad,tqaj->tqdj',P[faces],G)
 return F,G
def anchored(P,f,inv,k):
 uv=U6[:3] if k==1 else U6
 F,G=Ffield(P,f,inv,uv,k)
 return Evec(F),F,G
def projection(E,C):return np.einsum('tij,tj->ti',C,E.reshape(len(E),-1))
def evaluate_poly(coef,uv,k):
 return np.einsum('qp,tpc->tqc',pol(uv,k),coef.reshape(len(coef),-1,3))
def shared_error(r,f3,E,k,coef=None):
 x,w=gauss(7);registry={};err=0.;cnt=0
 for i,face in enumerate(f3):
  for a,b in EDGES:
   u,v=sorted((int(face[a]),int(face[b])));ii,jj=(a,b) if u==int(face[a]) else (b,a);uv=(1-x[:,None])*U6[ii]+x[:,None]*U6[jj]
   t=r[v]-r[u];t=t/np.linalg.norm(t);z=np.array([t[0]**2,t[1]**2,2*t[0]*t[1]])
   val=(basis(uv,k)[0]@E[i] if coef is None else pol(uv,k)@coef[i].reshape(-1,3))@z
   moments=np.array([w@val,w@(x*val)])
   if (u,v) in registry:
    cnt+=1;err=max(err,float(np.max(np.abs(registry[(u,v)]-moments))))
   else:registry[u,v]=moments
 chk(cnt>0,'no interior edges');return err,cnt
def bounds(E,k,projected=False):
 if projected:
  vals=evaluate_poly(E,U6[:3],k)
 elif k==1:
  vals=E
 else:
  vals=E.copy()
  for l,(a,b) in enumerate(EDGES):vals[:,3+l]=2*E[:,3+l]-.5*(E[:,a]+E[:,b])
 G=2*vals.copy();G[:,:,:2]+=1
 lo=np.min(G,axis=1);hi=np.max(G,axis=1)
 cross=np.maximum(np.abs(lo[:,2]),np.abs(hi[:,2]));det=lo[:,0]*lo[:,1]-cross**2
 chk(np.isfinite(G).all() and np.all(lo[:,:2]>0) and np.all(det>0),'SPD interval diagnostic')
 minlen=float(np.sqrt(np.min(lo[:,:2])));maxlen=float(np.sqrt(np.max(hi[:,:2])));q=float(np.max(cross/np.sqrt(lo[:,0]*lo[:,1])))
 return {'min_length_bound':minlen,'max_length_bound':maxlen,'max_abs_cos_bound':q,'det_lower_bound':float(det.min()),'physical_domain_bound_pass':bool(minlen>=.92-1e-12 and maxlen<=1.08+1e-12 and q<=math.sin(math.radians(8))+1e-12)}
def energy_der(E,props):
 ys,yt,bs,bt=props;d=2*E.copy();d[:,:,:2]+=1;ls=np.sqrt(d[:,:,0]);lt=np.sqrt(d[:,:,1]);q=d[:,:,2]/(ls*lt);chk(np.isfinite(d).all() and np.all(ls>0) and np.all(lt>0) and np.all(np.abs(q)<.98),'energy metric valid')
 a=np.arcsin(q);er=ls-1;et=lt-1
 v=.5*(ys*er**2+yt*et**2+GS*a**2)
 ra=GS*a/np.sqrt(1-q*q)
 j=np.stack((ys*er/ls-ra*q/d[:,:,0],yt*et/lt-ra*q/d[:,:,1],2*ra/(ls*lt)),-1)
 return v,j,np.stack((er,et,a),-1),np.sqrt(d[:,:,0]*d[:,:,1]-d[:,:,2]**2)
def d_edp(F,G):
 u,v=F[:,:,:,0],F[:,:,:,1];s,t=G[:,:,:,0],G[:,:,:,1]
 return np.stack((s[:,:,:,None]*u[:,:,None,:],t[:,:,:,None]*v[:,:,None,:],.5*(t[:,:,:,None]*u[:,:,None,:]+s[:,:,:,None]*v[:,:,None,:])),-1)
def integrate(P,f,inv,ar,k,C,props,order,proj,grad=True,calc_bend=True):
 uv,w=triangle_quad(order);N,b,H=basis(uv,k);F,G=Ffield(P,f,inv,uv,k);E=Evec(F);weights=ar[:,None]*w
 if proj:
  anch,Fa,Ga=anchored(P,f,inv,k);coef=projection(anch,C);e=evaluate_poly(coef,uv,k)
 else:e=E
 den,j,st,jac=energy_der(e,props);en=float(np.sum(weights*den));g=np.zeros_like(P);bend=0.
 cross=np.cross(F[:,:,:,0],F[:,:,:,1]);actual_jac=np.linalg.norm(cross,axis=-1);chk(np.all(actual_jac>0),'actual P2 map rank')
 if grad:
  if proj:
   cg=np.einsum('tq,tqc,qp->tpc',weights,j,pol(uv,k)).reshape(len(f),-1)
   ag=np.einsum('tij,ti->tj',C,cg).reshape(len(f),len(Fa[0]),3)
   local=np.einsum('tqc,tqadc->tad',ag,d_edp(Fa,Ga))
  else:local=np.einsum('tq,tqc,tqadc->tad',weights,j,d_edp(F,G))
  for idx in range(f.shape[1]):np.add.at(g,f[:,idx],local[:,idx])
 if calc_bend and k==2:
  HH=np.einsum('tij,aik,tkl->tajl',inv,H,inv) # inv^T H inv
  S=np.einsum('tad,taij->tdij',P[f],HH)
  nor=cross/actual_jac[:,:,None];K=np.einsum('tqd,tdij->tqij',nor,S)
  bs,bt=props[2:];bend=float(np.sum(weights*.5*(bs*K[:,:,0,0]**2+bt*K[:,:,1,1]**2+4*D*K[:,:,0,1]**2)))
 rec=dict(label='comparison',energy=en,area=float(np.sum(weights*actual_jac)),gradient=g)
 return rec,dict(bend_actual_J=bend,strain_min=st.min(axis=(0,1)).tolist(),strain_max=st.max(axis=(0,1)).tolist(),sample_metric_jac_min=float(jac.min()),actual_area_ratio=rec['area']/A0)
def mesh_setup(n):
 r,f3,f6,v,inv,ar=geometry_mesh(n);M1,B1,C1,sv1=matrices(r,f3,1,4);M2,B2,C2,sv2=matrices(r,f3,2,4)
 M1b,B1b,C1b,_=matrices(r,f3,1,7);M2b,B2b,C2b,_=matrices(r,f3,2,7)
 err=max(float(np.max(np.abs(a-b))) for a,b in [(M1,M1b),(B1,B1b),(C1,C1b),(M2,M2b),(B2,B2b),(C2,C2b)])
 chk(err<=1e-11,'moment matrix independent quadrature')
 # Test arbitrary continuous non-affine geometry prior to actual test: P1/P2 raw
 # tangent-tangent continuity, preserved moments after projection.
 P=np.column_stack((r[:,0]+.001*np.sin(24*r[:,0]+8*r[:,1]),r[:,1]+.0001*np.cos(19*r[:,0]),.002*np.sin(20*r[:,0])*np.cos(3*r[:,1])))
 shared=[];eq=[]
 for k,f,M,B,C in [(1,f3,M1,B1,C1),(2,f6,M2,B2,C2)]:
  z,*_=anchored(P,f,inv,k);cp=projection(z,C);me=float(np.max(np.abs(np.einsum('tij,tj->ti',M,cp)-np.einsum('tij,tj->ti',B,z.reshape(len(f),-1)))))
  rr,count=shared_error(r,f3,z,k);pp,count2=shared_error(r,f3,z,k,cp);chk(max(me,rr,pp)<=1e-10 and count==count2,'shared edge continuity/moment')
  if k==1:chk(np.max(np.abs(evaluate_poly(cp,U6[:3],1)-z))<=1e-11,'P1 Regge0 identity')
  shared.append(dict(k=k,moment_error=me,raw_shared=rr,projected_shared=pp,count=count))
 return (r,f3,f6,v,inv,ar,C1,C2),dict(n=n,min_singular_regge0=float(sv1[:,-1].min()),min_singular_regge1=float(sv2[:,-1].min()),max_condition_regge1=float(np.max(sv2[:,0]/sv2[:,-1])),rank_regge0=3,rank_regge1=9,independent_moment_matrix_error=err,shared_edge=shared)
def linear_rank(mesh):
 r,f3,f6,v,inv,ar,C1,C2=mesh
 P=np.column_stack((r,np.zeros(len(r))));Ea,F,G=anchored(P,f6,inv,2)
 # vertex-level analytic strain derivative at flat rest, in-plane only.
 d=d_edp(F,G)[:,:,:,:2,:]
 # shape t, six strain anchors, 3 comps, six local vertices, 2 dims.
 local=np.transpose(d,(0,1,4,2,3)).reshape(len(f6),18,12)
 cc=np.einsum('tij,tjd->tid',C2,local)
 invP=np.linalg.inv(pol(U6[:3],2))
 true=np.einsum('ij,tjcd->ticd',invP,local.reshape(len(f6),6,3,12)[:,:3]).reshape(len(f6),9,12)
 differ=float(np.max(np.abs(cc-true)))/max(1.,float(np.max(np.abs(true))))
 chk(differ<=1e-11,'linearized raw/projected in-plane identity')
 a=np.zeros((len(f6)*9,len(r)*2))
 for i,ff in enumerate(f6):
  dof=(2*ff[:,None]+np.arange(2)).ravel();a[i*9:(i+1)*9,dof]=cc[i]
 sv=np.linalg.svd(a,compute_uv=False);rank=int(np.sum(sv>sv[0]*1e-10))
 chk(rank==len(r)*2-3,'planar modes unexpected')
 return dict(node_count=len(r),rank=rank,dof=2*len(r),expected=2*len(r)-3,linearized_map_rel_difference=differ,minimum_nonzero_singular=float(sv[rank-1]),maximum_null_singular=float(sv[rank]),scope='in-plane flat only')
def invalid_check(mesh):
 r,f3,f6,v,inv,ar,C1,C2=mesh;bad=[]
 # Deliberately degenerate zero stretch and NaN tensor, fail SPD/bounds.
 for name,arr in [('zero_metric',np.full((len(f6),6,3),[-.5,-.5,0.])),('nan',np.full((len(f6),6,3),np.nan)),('negative_metric',np.full((len(f6),6,3),[-.6,0.,0.])),('singular_shear',np.full((len(f6),6,3),[0.,0.,.5]))]:
  try:bounds(arr,2)
  except ValueError as ex:bad.append([name,str(ex)])
  else:raise ValueError('invalid metric accepted: '+name)
 return bad
def analytic_ref(p,props,n,R,o):
 z=RU.actual_integrate(p,n,16,props,R,o)
 return dict(membrane=float(z[0]),bend=float(z[1]),area=float(z[2]),actual_continuum=True)
def nodes(p,r,R,o):return RU.geom(p,r[:,0],r[:,1],R,o)
def one(mesh,p,name,n,props,axis,es,et):
 r,f3,f6,v,inv,ar,C1,C2=mesh;R,o=(RU.ROT,RU.TRANS) if name.startswith('rigid_') else (RU.I,RU.O)
 P=nodes(p,r,R,o)
 if name=='midside':
  # Actual internal edge midpoint 1,2 of half-grid, material node shared.
  P[7,0]+=.01*min(L/n,W/2)
  ref=None
 else:ref=analytic_ref(p,props,n,R,o)
 record=dict(name=name,axis=axis,n=n,parameters=p.tolist(),analytic_reference=ref,arms={},old_p1={},diagnostic_holds=[])
 # Old chord mesh independent guard. Use correct material axis but shape coords same.
 edges=np.unique(np.sort(np.concatenate([f3[:,[a,b]] for a,b in EDGES],axis=0),axis=1),axis=0)
 rr=np.column_stack((r,np.zeros(len(r))))
 # Existing checker only needs triangle and edge sets, unused half-grid points irrelevant.
 old=RU.old_geometry(rr,P,f3,edges);record['old_p1']=old
 if old['edge_failures'] or old['face_failures'] or old['total_area']!='PASS' or not old['old_aspect_pass']:record['diagnostic_holds'].append('legacy P1 endpoint/aspect geometry')
 ea2,F2,G2=anchored(P,f6,inv,2);raw_phys=bounds(ea2,2);record['raw_p2_metric_bounds']=raw_phys
 if not raw_phys['physical_domain_bound_pass']:record['diagnostic_holds'].append('actual P2 raw material interval bound unresolved')
 eac,Fc,Gc=anchored(P,f3,inv,1);cp1=projection(eac,C1);cp2=projection(ea2,C2)
 record['regge0_identity_metric_max_error']=float(np.max(np.abs(evaluate_poly(cp1,U6[:3],1)-eac)));chk(record['regge0_identity_metric_max_error']<=1e-11,'P1 identity actual')
 record['projected_p2_metric_bounds']=bounds(cp2,2,True)
 if not record['projected_p2_metric_bounds']['physical_domain_bound_pass']:record['diagnostic_holds'].append('projected metric domain bound unresolved')
 # Independent matrix/shared moments for actual geometry.
 for k,e,c in [(1,eac,cp1),(2,ea2,cp2)]:
  er,count=shared_error(r,f3,e,k);ep,_=shared_error(r,f3,e,k,c);chk(max(er,ep)<=1e-10,'actual edge moments')
  record[f'p{k}_shared_edge_error']=[er,ep]
 # FD direction fixed deterministic and normalized, restricted to actual nodes.
 x=np.arange(P.size,dtype=float).reshape(P.shape)+.5
 for arm,k,faces,C,project,vsel in [
  ('p1_raw',1,f3,C1,False,v),('p1_regge0',1,f3,C1,True,v),
  ('p2_raw',2,f6,C2,False,np.arange(len(P))),('p2_regge1',2,f6,C2,True,np.arange(len(P)))]:
  a,ad=integrate(P,faces,inv,ar,k,C,props,8,project);b,bd=integrate(P,faces,inv,ar,k,C,props,16,project)
  cmp=comparator(a,b,len(P));chk(abs(ad['bend_actual_J']-bd['bend_actual_J'])<=max(1e-14,2e-8*abs(bd['bend_actual_J'])),'actual bending quadrature')
  G=b['gradient'];force=float(np.linalg.norm(G.sum(axis=0)));torque=float(np.linalg.norm(np.cross(P,G).sum(axis=0)));chk(force<=1e-8 and torque<=1e-8,'rigid force torque')
  V=np.zeros_like(P);V[vsel]=np.sin(x[vsel]*1.37)+.27*np.cos(x[vsel]*.71);V/=np.linalg.norm(V)
  h=1e-8;fplus=integrate(P+h*V,faces,inv,ar,k,C,props,8,project,False,False)[0]['energy'];fminus=integrate(P-h*V,faces,inv,ar,k,C,props,8,project,False,False)[0]['energy'];fd=(fplus-fminus)/(2*h);df=float(np.sum(G*V));err=abs(fd-df);chk(err<=max(2e-7,1e-5*abs(df)),'membrane force FD direction')
  q=dict(energy_J=b['energy'],area_m2=b['area'],quadrature=cmp,fd_directional_N=fd,analytic_directional_N=df,fd_error_N=err,net_force_N=force,net_torque_Nm=torque,**bd)
  if ref is not None:
   q['membrane_error_vs_exact_ruled_J']=b['energy']-ref['membrane']
   q['bending_error_vs_exact_ruled_J']=None if k==1 else bd['bend_actual_J']-ref['bend']
  if name in ('long_source_stretch','cross_source_stretch','flat_shear_plus','flat_shear_minus'):
   disp=np.zeros_like(P)
   if name=='long_source_stretch':disp[:,0]=r[:,0];want=98.07
   elif name=='cross_source_stretch':disp[:,1]=r[:,1];want=98.07
   else:disp[:,0]=r[:,1]*math.cos(p[2]);disp[:,1]=-r[:,1]*math.sin(p[2]);want=GS*p[2]
   work=float(np.sum(G*disp)/A0);chk(abs(work-want)<=1e-6,'measured affine work');q['source_work_per_area']=work;q['expected_source_work_per_area']=want
  if name in ('flat','rigid_flat','long_source_stretch','cross_source_stretch','flat_shear_plus','flat_shear_minus'):
   chk(abs(b['energy']-ref['membrane'])<=max(1e-14,2e-8*ref['membrane']),'affine energy exact')
  record['arms'][arm]=q
  # Retain sufficient result arrays for independent readback? returned below.
 a=record['arms'];p1=a['p1_raw'];p1r=a['p1_regge0'];p2=a['p2_raw'];p2r=a['p2_regge1']
 chk(abs(p1['energy_J']-p1r['energy_J'])<=max(1e-14,2e-8*p1['energy_J']),'P1 energy identity')
 chk(p2['bend_actual_J']==p2r['bend_actual_J'] and p2['area_m2']==p2r['area_m2'],'P2 geometry/bend differed')
 record['p2_energy_ratio_regge1_raw']=None if p2['energy_J']<=1e-28 else p2r['energy_J']/p2['energy_J']
 record['p2_area_gate']=bool(.98<=p2['actual_area_ratio']<=1.02)
 if not record['p2_area_gate']:record['diagnostic_holds'].append('actual P2 total area outside existing gate')
 if name=='midside':
  chk(p2['energy_J']>0 and p2r['energy_J']>0,'midside zero energy')
  if p2r['energy_J']<.9*p2['energy_J']:record['diagnostic_holds'].append('midside strain suppression below 90%')
 return record,P,ea2,cp2
def run():
 t0=time.monotonic();cpu=time.process_time();cap=27;out=HERE/'actual';out.mkdir(exist_ok=False)
 ev=dict(scope='restricted F4 P1/P2 material metric projection, no shell solve',source_sha=sha(HERE/'regge.py'),plan_sha=sha(HERE/'PLAN.md'),frozen={},preflight={},groups=[],status='HOLD',numerical_complete=False,old_original_ruled_run_not_reclassified=True)
 raw={}
 try:
  ev['frozen']={k:sha(ROOT/k) for k in FROZEN};chk(ev['frozen']==FROZEN,'frozen source hashes')
  ev['preflight']['comparator']=preflight_comparator();ev['properties']=dict(YW=YW,YF=YF,GS=GS,BW=BW,BF=BF,SIGMA=SIGMA,mixed_D_ours=D)
  setups={}
  for n in (4,16):
   setup,qa=mesh_setup(n);qa['linearized_inplane_rank']=linear_rank(setup);qa['invalid_metrics']=invalid_check(setup);setups[n]=setup;ev['preflight'][str(n)]=qa
   r,f3,f6,v,inv,ar,C1,C2=setup
   for k,z in [('r',r),('f3',f3),('f6',f6),('p1_vertices',v),('inv',inv),('area',ar),('C1',C1),('C2',C2)]:raw[f'n{n}_{k}']=z
  print('Preflight accepted',flush=True)
  for axis,props,es,et in [('warp',(YW,YF,BW,BF),.014,.049),('weft',(YF,YW,BF,BW),.049,.014)]:
   fixtures=[('flat',1,1,0,0),('rigid_flat',1,1,0,0),('long_source_stretch',1+es,1,0,0),('cross_source_stretch',1,1+et,0,0),('flat_shear_plus',1,1,math.radians(4),0),('flat_shear_minus',1,1,-math.radians(4),0),('cylinder_plus',1,1,0,20),('cylinder_minus',1,1,0,-20),('rigid_cylinder',1,1,0,20),('stretched_cylinder',1+es,1+et,0,20),('curved_shear',1,1,math.radians(4),20),('midside',1,1,0,0)]
   for n in (4,16):
    g=dict(axis=axis,n=n,fixtures=[]);ev['groups'].append(g)
    for name,*par in fixtures:
     chk(time.monotonic()-t0<cap,'time cap')
     q,P,ea2,cp2=one(setups[n],np.array(par,float),name,n,props,axis,es,et);g['fixtures'].append(q)
     for k,z in [('P',P),('raw_E6',ea2),('projected_Ecoeff',cp2)]:raw[f'{axis}_n{n}_{name}_{k}']=z
     print(axis,n,name,q['p2_energy_ratio_regge1_raw'],flush=True)
  chk(time.monotonic()-t0<cap,'time cap')
  ev['numerical_complete']=True
  holds=[];screen=[]
  for g in ev['groups']:
   for q in g['fixtures']:
    a=q['arms'];name=q['name'];n=q['n'];axis=q['axis']
    for h in q['diagnostic_holds']:holds.append([axis,n,name,h])
    if n==16 and name in ('cylinder_plus','cylinder_minus','rigid_cylinder'):
     ra=a['p2_raw']['energy_J'];pr=a['p2_regge1']['energy_J'];passed=ra>0 and pr<=.8*ra;screen.append(dict(axis=axis,name=name,criterion='projected membrane <=.8 raw',raw_J=ra,projected_J=pr,pass_screen=passed))
    if n==16 and name in ('stretched_cylinder','curved_shear'):
     ref=q['analytic_reference']['membrane'];pr=a['p2_regge1']['energy_J'];passed=ref>0 and abs(pr-ref)<=.05*ref;screen.append(dict(axis=axis,name=name,criterion='true analytic membrane energy retained within5%',reference_J=ref,projected_J=pr,pass_screen=passed))
  ev['diagnostic_holds']=holds;ev['usefulness']=screen
  ev['projection_screen_pass']=all(x['pass_screen'] for x in screen)
  # Old geometry violations always distinguish from metric projection numeric result.
  ev['status']='restricted unit complete with HOLD limitations' if holds or not ev['projection_screen_pass'] else 'restricted numeric unit only'
 except Exception as exc:
  ev['error']=type(exc).__name__+': '+str(exc)
 ev['seconds_wall']=time.monotonic()-t0;ev['seconds_cpu']=time.process_time()-cpu;ev['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 np.savez(out/'geometry.npz',**raw)
 ev['geometry_sha']=sha(out/'geometry.npz')
 (out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n')
 print(ev['status'],ev.get('error'),ev['seconds_wall'],flush=True)
if __name__=='__main__':run()
