"""Restricted constant-curvature ruled material patch, static numeric unit only."""
from pathlib import Path
from fractions import Fraction as Q
import numpy as np
import hashlib,json,time,resource,math
from functools import lru_cache
from f4_unit import YW,YF,GS,BW,BF,SIGMA
import face_exact as FX
ROOT=Path(__file__).resolve().parent;REF=ROOT.parent
PLAN='195529ec4b320cc6a281f5a233cb933b3b8225ef8ce16c2e1203e9b0864e7eaa'
FROZEN={'f4-ruled-patch/PLAN.md':PLAN,
'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'cusick-n10/energy.py':'8e66ba5e90f2fc89ffa20bf35c0eaf117e6e23823a8410ff2c58a31799a40d0e',
'face-invariant-certificate/face_exact.py':'0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57',
'f4-curved-element/PLAN.md':'67c188523f8cd050b09fb3999f507cc9292369305ac3cd6c97ec32f18ea9d617',
'f4-curved-element/curved.py':'0c3154ad598edf1a3e6cb0dc3244d59c08eb8421079b8056527c9d2335b3169e',
'f4-curved-element/actual/geometry.npz':'e3f08e9e9ab7b974ada959d8af0e4bb3e77c7f65f0e3384c0b15e0698c5e5b7b',
'f4-curved-element/actual/evidence.json':'32b13c9e7b2179ca9c76610cabccb7299605681265b16bcbf3799c48fe388267',
'f4-curved-element/RESULT.md':'04b4e17daa824275f858962a547e9e56842d8f37c8919bfc9326aca733baadb8',
'f4-isometry-chords/actual/evidence.json':'5a4a1d70a6d3fc2e0dfb26924c4072918e0df84bf56106924ff423fe8c92b872'}
L=.06;B=.005;AR=L*B;D=.5*np.sqrt(BW*BF);NS=(4,16);CAP=27.;GMAX=math.radians(8)
I=np.eye(3);O=np.zeros(3);ax=.42;az=.61;RX=np.array([[1,0,0],[0,math.cos(ax),-math.sin(ax)],[0,math.sin(ax),math.cos(ax)]]);RZ=np.array([[math.cos(az),-math.sin(az),0],[math.sin(az),math.cos(az),0],[0,0,1]]);ROT=RZ@RX;TRANS=np.array([.021,-.017,.03])
def ck(p,msg):
 if not bool(p):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dot(a,b):return np.sum(a*b,axis=-1)
def check(p,n):
 ck(p.shape==(4,) and np.isfinite(p).all(),'finite source parameters');l,m,g,k=p
 ck(.92<=l<=1.08 and .92<=m<=1.08 and abs(g)<=GMAX,'stretch/shear domain')
 ck(abs(k)*L/n<=math.pi/2,'limited constant arc cell angle')
 ck(l*m*math.cos(g)>0,'metric nondegenerate')
@lru_cache(None)
def grid(n,order):
 u,w=np.polynomial.legendre.leggauss(order);h=L/n;cross=B/2
 ss=(np.arange(n)[:,None]+(1+u)[None,:]/2)*h;tt=-B/2+(np.arange(2)[:,None]+(1+u)[None,:]/2)*cross
 sa=ss.ravel();ta=tt.ravel();S,T=np.meshgrid(sa,ta,indexing='ij');WS,WT=np.meshgrid(np.tile(w*h/2,n),np.tile(w*cross/2,2),indexing='ij')
 return S.ravel(),T.ravel(),(WS*WT).ravel()
def geom(p,s,t,R=I,o=O,all_derivs=False):
 l,m,g,k=p;s=np.asarray(s);t=np.asarray(t);A=m*np.sin(g);C=m*np.cos(g);a=k*s;z=np.zeros_like(s)
 d=np.stack((np.cos(a),z,np.sin(a)),-1);nr=np.stack((-np.sin(a),z,np.cos(a)),-1);e=np.array([0.,1.,0.]);h=.5*a
 ctr=(l*s*np.sinc(h/math.pi))[:,None]*np.stack((np.cos(h),z,np.sin(h)),-1)
 X=ctr+t[:,None]*(A*d+C*e);X=X@R.T+o
 if not all_derivs:return X
 ds=l*d+(t*A*k)[:,None]*nr;dt=A*d+C*e;dss=l*k*nr-(t*A*k*k)[:,None]*d;dst=A*k*nr;dtt=np.zeros_like(dss)
 return X,ds@R.T,dt@R.T,dss@R.T,dst@R.T,dtt@R.T

def actual_fields(p,s,t,R=I,o=O):
 x,ds,dt,dss,dst,dtt=geom(p,s,t,R,o,True);v=np.cross(ds,dt);norm=np.linalg.norm(v,axis=-1);ck(np.all(norm>0) and np.isfinite(norm).all(),'actual surface rank');normal=v/norm[:,None]
 G=np.stack([dot(ds,ds),dot(dt,dt),dot(ds,dt)],axis=-1);K=np.stack([dot(normal,dss),dot(normal,dtt),dot(normal,dst)],axis=-1)
 return G,K,norm

def energy_density(G,K,props):
 Ys,Yt,Bs,Bt=props;ls=np.sqrt(G[:,0]);lt=np.sqrt(G[:,1]);q=G[:,2]/(ls*lt);ck(np.all(abs(q)<.98),'actual yarn angle rank');sh=np.arcsin(q)
 m=.5*(Ys*(ls-1)**2+Yt*(lt-1)**2+GS*sh*sh);b=.5*(Bs*K[:,0]**2+Bt*K[:,1]**2+4*D*K[:,2]**2)
 return m,b,ls-1,lt-1,sh

def actual_integrate(p,n,order,props,R=I,o=O):
 s,t,w=grid(n,order);G,K,jac=actual_fields(p,s,t,R,o);m,b,es,et,sh=energy_density(G,K,props)
 return float(w@m),float(w@b),float(w@jac),G,K,jac,es,et,sh

def closed_fields(p,t):
 l,m,g,k=p;A=m*math.sin(g);C=m*math.cos(g);u=t*A*k;gss=l*l+u*u;gtt=np.full_like(t,m*m);gst=np.full_like(t,l*A);det=l*l*C*C+u*u*m*m;N=np.sqrt(det);ks=C*k*gss/N;km=A*k*l*C/N
 return np.stack((gss,gtt,gst),-1),np.stack((ks,np.zeros_like(ks),km),-1),N

def closed_gradient(p,t,props):
 l,m,g,k=p;Ys,Yt,Bs,Bt=props;A=m*math.sin(g);C=m*math.cos(g);u=t*A*k
 dl=np.array([1.,0.,0.,0.]);dm=np.array([0.,1.,0.,0.]);dk=np.array([0.,0.,0.,1.]);dA=np.array([0.,math.sin(g),C,0.]);dC=np.array([0.,math.cos(g),-A,0.]);du=t[:,None]*(k*dA+A*dk)
 gss=l*l+u*u;dss=2*l*dl[None]+2*u[:,None]*du;gst=l*A;dst=A*dl+l*dA
 ls=np.sqrt(gss);dls=dss/(2*ls[:,None]);q=gst/(ls*m);dq=dst/(ls*m)[:,None]-q[:,None]*(dls/ls[:,None]+dm/m);gamma=np.arcsin(q);dg=dq/np.sqrt(1-q*q)[:,None]
 det=l*l*C*C+u*u*m*m;N=np.sqrt(det);dN=(2*l*C*C*dl+2*l*l*C*dC+2*u[:,None]*m*m*du+2*u[:,None]**2*m*dm)/(2*N[:,None]);ks=C*k*gss/N;km=A*k*l*C/N
 dks=((k*dC+C*dk)[None]*gss[:,None]+C*k*dss)/N[:,None]-ks[:,None]*dN/N[:,None]
 dkm=(k*l*C*dA+A*l*C*dk+A*k*C*dl+A*k*l*dC)[None]/N[:,None]-km[:,None]*dN/N[:,None]
 gradm=Ys*(ls-1)[:,None]*dls+Yt*(m-1)*dm+GS*gamma[:,None]*dg;gradb=Bs*ks[:,None]*dks+4*D*km[:,None]*dkm
 return gradm+gradb

def old_grid(p,n,axis,R,o):
 ss=np.linspace(0,L,n+1);tt=np.linspace(-B/2,B/2,3);S,T=np.meshgrid(ss,tt,indexing='ij');s=S.ravel();t=T.ravel();P=geom(p,s,t,R,o);ref=np.stack((s,t,np.zeros_like(s)),-1) if axis==0 else np.stack((t,s,np.zeros_like(s)),-1)
 # Orientation of rest coordinates reverses winding on weft-axis case.
 F=[]
 for i in range(n):
  for j in range(2):
   a=i*3+j;b=a+3;c=b+1;d=a+1;F.extend([(a,b,c),(a,c,d)] if axis==0 else [(a,c,b),(a,d,c)])
 F=np.asarray(F,dtype=np.int64);E=np.unique(np.sort(np.concatenate((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]])),axis=1),axis=0);return ref,P,F,E

def old_geometry(ref,P,F,E):
 low=max(Q(.92),Q(23,25))**2;hi=min(Q(1.08),Q(27,25))**2
 q=[FX.norm2(FX.sub(FX.vec(P[i]),FX.vec(P[j])))/FX.norm2(FX.sub(FX.vec(ref[i]),FX.vec(ref[j]))) for i,j in E]
 nfail=sum(not(low<=v<=hi) for v in q);fs=[FX.certify_face(ref[f],P[f],P[f]) for f in F];total,lo,up=FX.certify_total_endpoint(ref,P,F);a=[];x=ref[F]
 for i in range(3):
  u=x[:,(i+1)%3]-x[:,i];v=x[:,(i+2)%3]-x[:,i];a.extend(np.degrees(np.arccos(np.clip(dot(u,v)/(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)),-1,1))).tolist())
 return dict(edge_count=len(q),edge_failures=nfail,edge_min_ratio=math.sqrt(float(min(q))),edge_max_ratio=math.sqrt(float(max(q))),face_count=len(fs),face_failures=sum(z.status!='PASS' for z in fs),total_area=total,total_ratio_lo=None if lo is None else float(lo),total_ratio_hi=None if up is None else float(up),min_rest_angle_deg=min(a),old_aspect_pass=min(a)>=20,scope='old straight static endpoint subset only, no actual curved collision')

def geom_FD(p,n,R,o):
 s,t,_=grid(n,8);hs=L/n/256;ht=B/2/256;X,ds,dt,dss,dst,dtt=geom(p,s,t,R,o,True)
 ss=[geom(p,s+j*hs,t,R,o) for j in (-2,-1,1,2)];ts=[geom(p,s,t+j*ht,R,o) for j in (-2,-1,1,2)]
 fds=(ss[0]-8*ss[1]+8*ss[2]-ss[3])/(12*hs);fdt=(ts[0]-8*ts[1]+8*ts[2]-ts[3])/(12*ht)
 fdss=(-ss[0]+16*ss[1]-30*X+16*ss[2]-ss[3])/(12*hs*hs);fdtt=(-ts[0]+16*ts[1]-30*X+16*ts[2]-ts[3])/(12*ht*ht)
 fdst=(geom(p,s+hs,t+ht,R,o)-geom(p,s+hs,t-ht,R,o)-geom(p,s-hs,t+ht,R,o)+geom(p,s-hs,t-ht,R,o))/(4*hs*ht)
 normal=np.cross(ds,dt);normal/=np.linalg.norm(normal,axis=-1)[:,None];fn=np.cross(fds,fdt);fn/=np.linalg.norm(fn,axis=-1)[:,None]
 first=max(float(np.max(np.linalg.norm(fds-ds,axis=-1)/np.linalg.norm(ds,axis=-1))),float(np.max(np.linalg.norm(fdt-dt,axis=-1)/np.linalg.norm(dt,axis=-1))))
 ce=np.stack([dot(normal,dss),dot(normal,dtt),dot(normal,dst)],-1);cf=np.stack([dot(fn,fdss),dot(fn,fdtt),dot(fn,fdst)],-1);second=float(np.max(abs(cf-ce)/np.maximum(1.,abs(ce))))
 return first,second

def compare(p,n,axis,props,R=I,o=O):
 check(p,n);l,m,g,k=p;Ys,Yt,Bs,Bt=props;rows=[]
 for order in (8,16,32):
  s,t,w=grid(n,order);em,eb,area,G,K,jac,es,et,sh=actual_integrate(p,n,order,props,R,o);CG,CK,N=closed_fields(p,t);eg=float(np.max(abs(G-CG)));ek=float(np.max(abs(K-CK)));metricmin=float(np.min(jac));lower=l*m*math.cos(g);ck(np.all(np.isfinite(G)) and np.all(np.isfinite(K)) and em>=0 and eb>=0,'nonnegative finite actual energy');ck(eg<=max(1e-10,1e-8*float(np.max(abs(CG)))) and ek<=max(1e-10,1e-8*float(np.max(abs(CK)))),'closed and actual metric/curvature consistency');ck(metricmin>=lower-1e-12 and lower>0,'actual metric rank lower failed');ck(max(np.max(abs(es)),np.max(abs(et)))<=.08 and np.max(abs(sh))<=GMAX+1e-14,'actual material domain')
  cm,cb,*_=energy_density(CG,CK,props);err=max(abs(em-float(w@cm)),abs(eb-float(w@cb)));ck(err<=max(1e-16,1e-8*max(em,eb)),'closed and actual energy')
  grad=np.sum(w[:,None]*closed_gradient(p,t,props),axis=0);rows.append(dict(order=order,membrane_J=em,bend_J=eb,total_J=em+eb,area_m2=area,area_ratio=area/AR,metric_error=eg,curvature_error_m_inv=ek,closed_energy_error_J=err,area_jac_min=metricmin,expected_rank_lower=lower,max_long_strain=float(np.max(abs(es))),max_cross_strain=float(np.max(abs(et))),max_shear_angle_rad=float(np.max(abs(sh))),curvature_max=np.max(abs(K),axis=0).tolist(),parameter_gradient=grad.tolist()))
 high=rows[-1];gtrue=np.array(high['parameter_gradient']);fd=np.empty(4);e=1e-6
 for j in range(4):
  pp=p.copy();pm=p.copy();pp[j]+=e;pm[j]-=e;ep=actual_integrate(pp,n,16,props,R,o);en=actual_integrate(pm,n,16,props,R,o);fd[j]=((ep[0]+ep[1])-(en[0]+en[1]))/(2*e)
 ge=float(np.max(abs(fd-gtrue)));ck(ge<=max(1e-10,1e-6*float(np.max(abs(gtrue)))),'independent energy derivative')
 for q in rows[:2]:
  for name in ('membrane_J','bend_J','area_m2'):
   ck(abs(q[name]-high[name])<=max(1e-16,1e-8*abs(high[name])),'quadrature variant difference '+name)
 first,second=geom_FD(p,n,R,o);ck(first<=1e-6 and second<=1e-5,'actual position derivative FD')
 ref,P,F,E=old_grid(p,n,axis,R,o);old=old_geometry(ref,P,F,E)
 A=m*math.sin(g);a=abs(k)*L/n
 if k==0:sag=0.
 else:sag=math.hypot(l/k,.5*B*A)*(1-math.cos(a/2))
 twist=.5*B*abs(A)*math.sin(a/2)
 return dict(quad=rows,energy_gradient_FD=fd.tolist(),energy_gradient_error=ge,actual_position_first_derivative_FD_rel=first,actual_position_curvature_FD_rel=second,actual_curved_area_gate=.98<=high['area_ratio']<=1.02,old_straight_geometry=old,curved_to_bilinear_sagitta_bound_m=sag,bilinear_to_tri_twist_bound_m=twist,static_midsurface_proxy_bound_m=sag+twist,scope='restricted constant parameter patch only; no collision/CCD/general 2D stiffness proof'),ref,P,F

def negative():
 cases=[('zero_lambda',[0,1,0,0]),('negative_mu',[1,-1,0,0]),('lambda_low',[.919,1,0,0]),('mu_high',[1,1.081,0,0]),('gamma_out',[1,1,math.radians(8.1),0]),('nan',[1,1,np.nan,0]),('nonfinite',[1,1,0,np.inf]),('excess_turn',[1,1,0,200])];ret=[]
 for name,v in cases:
  try:check(np.array(v,float),4);ret.append(dict(name=name,rejected=False))
  except ValueError as e:ret.append(dict(name=name,rejected=True,reason=str(e)))
 ck(all(x['rejected'] for x in ret),'invalid patch negative');return ret

def run(out):
 start=time.monotonic();cp0=time.process_time();deadline=start+CAP;out.mkdir(exist_ok=False);ev=dict(scope='restricted 2D constant-curvature ruled numerical patch only',plan_sha=sha(ROOT/'PLAN.md'),source_sha=sha(__file__),groups=[],passed=False,stop_reason=None);raw={}
 try:
  hashes={k:sha(REF/k) for k in FROZEN};ev['frozen']=hashes;ck(hashes==FROZEN,'source/hash check');ck((SIGMA,BW,BF)==(.1618,7.6e-6,3.9e-6),'F4 constants');ev['negative_controls']=negative();ev['physical']=dict(L_m=L,width_m=B,sigma=SIGMA,YW=YW,YF=YF,GS=GS,BW=BW,BF=BF,D_mixed_ours=D)
  for direction,axis,props,es,et in [('warp',0,(YW,YF,BW,BF),.014,.049),('weft',1,(YF,YW,BF,BW),.049,.014)]:
   Ys,Yt,Bs,Bt=props
   fixtures=[('flat',1,1,0,0,False),('rigid_flat',1,1,0,0,True),('long_source_stretch',1+es,1,0,0,False),('cross_source_stretch',1,1+et,0,0,False),('both_source_stretch',1+es,1+et,0,0,False),('flat_shear_plus',1,1,math.radians(4),0,False),('flat_shear_minus',1,1,-math.radians(4),0,False),('pure_cylinder_plus',1,1,0,20,False),('pure_cylinder_minus',1,1,0,-20,False),('stretched_cylinder',1+es,1+et,0,20,False),('rigid_cylinder',1,1,0,20,True),('curved_shear_fixture_only',1,1,math.radians(4),20,False)]
   for n in NS:
    ck(time.monotonic()<deadline,'deadline');group=dict(direction=direction,n=n,fixtures=[]);ev['groups'].append(group)
    for name,l,m,g,k,rig in fixtures:
     ck(time.monotonic()<deadline,'fixture deadline');p=np.array([l,m,g,k],float);R=ROT if rig else I;o=TRANS if rig else O;rec,ref,P,F=compare(p,n,axis,props,R,o);rec.update(name=name,parameters=p.tolist());group['fixtures'].append(rec);hi=rec['quad'][-1];work=np.array(hi['parameter_gradient']);fwork=np.array(rec['energy_gradient_FD']);key=f'{direction}_{n}_{name}';raw[key+'_uv']=ref;raw[key+'_positions']=P;raw[key+'_faces']=F;raw[key+'_params']=p
     if g==0 or k==0:
      em=.5*AR*(Ys*(l-1)**2+Yt*(m-1)**2+GS*g*g);eb=.5*AR*Bs*l*l*k*k;expected=AR*np.array([Ys*(l-1)+Bs*l*k*k,Yt*(m-1),GS*g,Bs*l*l*k]);ck(abs(hi['membrane_J']-em)<=max(1e-16,1e-8*abs(em)) and abs(hi['bend_J']-eb)<=max(1e-16,1e-8*abs(eb)),'independent known analytic patch energy');err=float(np.max(abs(fwork-expected)));ck(err<=max(1e-10,1e-6*float(np.max(abs(expected)))),'independent known patch work');rec['analytic_known']=dict(membrane_J=em,bend_J=eb,gradient=expected.tolist(),FD_gradient_abs_error=err)
     if name in ('long_source_stretch','both_source_stretch'):ck(abs(fwork[0]/AR-98.07)<=98.07e-6,'long source patch force');rec['long_resultant_N_m']=float(fwork[0]/AR)
     if name in ('cross_source_stretch','both_source_stretch'):ck(abs(fwork[1]/AR-98.07)<=98.07e-6,'cross source patch force');rec['cross_resultant_N_m']=float(fwork[1]/AR)
     if name.startswith('flat_shear'):rec['shear_work_resultant_N_m']=float(fwork[2]/AR);ck(abs(fwork[2]/AR-GS*g)<=abs(GS*g)*1e-6,'shear work')
     if k!=0 and g==0:rec['generalized_bend_moment_Nm']=float(fwork[3]/L)
     if rig:
      compare_P=old_grid(p,n,axis,I,O)[1];err=float(np.max(abs(compare_P@R.T+o-P)));ck(err<=1e-10,'rigid actual geometry');rec['rigid_geometry_error_m']=err
     if name in ('flat','rigid_flat'):ck(hi['total_J']<=1e-20,'rigid zero energy')
     if name=='curved_shear_fixture_only':ck(max(hi['curvature_max'][0],hi['curvature_max'][2])>0 and hi['membrane_J']>0,'curved shear not trivial')
    # Four material parameter flat Hessian only; translations rotations excluded by coordinates.
    p0=np.array([1.,1.,0.,0.]);s,t,w=grid(n,16);H=np.empty((4,4));e=1e-6
    for j in range(4):
     u=p0.copy();v=p0.copy();u[j]+=e;v[j]-=e;H[:,j]=np.sum(w[:,None]*(closed_gradient(u,t,props)-closed_gradient(v,t,props)),axis=0)/(2*e)
    hh=AR*np.diag([Ys,Yt,GS,Bs]);he=float(np.max(abs(H-hh)));mine=float(np.min(np.linalg.eigvalsh(.5*(H+H.T))));ck(he<=max(1e-12,1e-6*float(np.max(abs(hh)))) and mine>0,'flat four material modes');group['flat_material_Hessian']=dict(computed=H.tolist(),expected=hh.tolist(),max_difference=he,min_eig=mine,scope='four global material params only, no arbitrary nodal modes')
    print('PATCH',direction,n,'all',len(group['fixtures']),'controls pass',flush=True)
  ev['refinement_consistency']={}
  for direction in ('warp','weft'):
   a,b=[g for g in ev['groups'] if g['direction']==direction];rows=[]
   for x,y in zip(a['fixtures'],b['fixtures']):
    ck(x['name']==y['name'],'fixture consistency');q=x['quad'][-1];r=y['quad'][-1]
    err={k:abs(q[k]-r[k]) for k in ('membrane_J','bend_J','area_m2')};ck(all(v<=max(1e-16,1e-8*abs(q[k])) for k,v in err.items()),'cell division energy/area invariance');gg=float(np.max(abs(np.array(q['parameter_gradient'])-np.array(r['parameter_gradient']))));ck(gg<=max(1e-10,1e-8*float(np.max(abs(q['parameter_gradient'])))),'parameter work resolution consistency');rows.append(dict(name=x['name'],**err,param_gradient_abs_error=gg))
   ev['refinement_consistency'][direction]=rows
  ck(time.monotonic()<deadline,'overall deadline');ev['passed']=True
 except Exception as ex:ev['stop_reason']=str(ex);ev['exception_type']=type(ex).__name__
 finally:
  ev.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cp0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  np.savez(out/'patches.npz',**raw);ev['patches_sha']=sha(out/'patches.npz');(out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n');print(json.dumps({k:ev[k] for k in ('passed','stop_reason','wall_s','cpu_s','maxrss_KiB')}),flush=True)
if __name__=='__main__':run(ROOT/'actual')
