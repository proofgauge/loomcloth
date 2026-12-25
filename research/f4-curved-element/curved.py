"""Material-coordinate circular elements. Independent unit/geometric reference only."""
from pathlib import Path
from fractions import Fraction as Q
import hashlib,json,time,resource,math
import numpy as np
from f4_unit import SIGMA,YW,YF,BW,BF
ROOT=Path(__file__).resolve().parent; REF=ROOT.parent
PLAN='67c188523f8cd050b09fb3999f507cc9292369305ac3cd6c97ec32f18ea9d617'
FROZEN={'f4-curved-element/PLAN.md':PLAN,
'f4-isometry-chords/PLAN.md':'ccf2f12f85044abec5a1eb251ada1e3e1c1d994b43722579725f14d8b1651359',
'f4-isometry-chords/isometry.py':'e47e0bc1f9714b812cc27d958010e51df291acd90973433e1af6b45d758aa509',
'f4-isometry-chords/actual/evidence.json':'5a4a1d70a6d3fc2e0dfb26924c4072918e0df84bf56106924ff423fe8c92b872',
'f4-isometry-chords/actual/geometry.npz':'efc539c28a2599206e1914bde479d0df25aaeb73965e6eea05eb195df657b373',
'f4-isometry-chords/RESULT.md':'991694daa1d194425e07d40ee1e711f53c56df86134dfa5a45ed1c64ad7a359f',
'f4-elastica-strip/PLAN.md':'36574c4cd0ace434f5cd9889c407db35738a3d3c19865b921c2e4bcb336a3c41',
'f4-elastica-strip/elastica.py':'7d9ffe7584ea47039fd2f566e97ed2339a52d3ffa8ae9516c3d4464256dae086',
'f4-elastica-strip/actual/curves.npz':'8bff6772093c90d790a54cb664461aa66e7357191e946633926af2efaa3f73f9',
'f4-elastica-strip/actual/evidence.json':'e5ff8ccdc56cd7a33043b3c1c147a712c2304ef0e2385f63b10b87df0b5e4234',
'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'cusick-n10/energy.py':'8e66ba5e90f2fc89ffa20bf35c0eaf117e6e23823a8410ff2c58a31799a40d0e'}
L=.06;B=.005;COUNTS=(2,4,8,16);CAP=27.;EPS=np.finfo(float).eps
U,W=np.polynomial.legendre.leggauss(32);U=(1+U)/2;W=W/2
FU,FW=np.polynomial.legendre.leggauss(8);FU=(1+FU)/2;FW=FW/2

def ck(q,msg):
 if not bool(q):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(lam,theta,origin):
 ck(lam.ndim==theta.ndim==1 and len(theta)==len(lam)+1 and len(lam)>0 and np.asarray(origin).shape==(2,),'shape')
 ck(np.isfinite(lam).all() and np.isfinite(theta).all() and np.isfinite(origin).all(),'nonfinite')
 ck(np.all((lam>=.92)&(lam<=1.08)),'stretch outside source surrogate domain')
 ck(np.max(abs(np.diff(theta)))<=math.pi/2,'limited local angle branch')
def pos_local(lam,theta,u):
 """Analytic integration of actual position, u is material fraction."""
 n=len(lam);h=L/n;delta=np.diff(theta)[:,None];uu=np.array(u)[None,:];phase=theta[:-1,None]+.5*uu*delta;s=lam[:,None]*h*uu*np.sinc(uu*delta/(2*math.pi));return np.stack([s*np.cos(phase),s*np.sin(phase)],axis=-1)
def nodes(lam,theta,origin=(0.,0.),external=None):
 check(lam,theta,origin);q=np.r_[np.array(origin,float)[None],np.array(origin)[None]+np.cumsum(pos_local(lam,theta,[1.])[:,0],axis=0)]
 if external is not None:ck(external.shape==q.shape and np.isfinite(external).all() and np.max(abs(external-q))<=1e-10,'endpoints inconsistent with fixed material director/stretch integration')
 return q

def energy(lam,theta,EA,EI):
 h=L/len(lam);d=np.diff(theta);m=.5*EA*h*np.sum((lam-1)**2);b=.5*EI/h*np.sum((lam*d)**2);gL=EA*h*(lam-1)+EI/h*lam*d*d;gT=np.zeros(len(theta));v=EI/h*lam*lam*d;gT[:-1]-=v;gT[1:]+=v
 n=len(lam);H=np.zeros((2*n+1,2*n+1));
 for j in range(n):
  ids=[j,n+j,n+j+1];cross=2*EI/h*lam[j]*d[j];angle=EI/h*lam[j]**2
  H[np.ix_(ids,ids)]+=np.array([[EA*h+EI/h*d[j]**2,-cross,cross],[-cross,angle,-angle],[cross,-angle,angle]])
 return float(m),float(b),np.r_[gL,gT],H

def actual_derivatives(lam,theta,u):
 h=L/len(lam);v=np.diff(theta)[:,None]/h;phase=theta[:-1,None]+np.array(u)[None,:]*np.diff(theta)[:,None];c=np.cos(phase);s=np.sin(phase);t=np.stack((c,s),-1);normal=np.stack((-s,c),-1);return lam[:,None,None]*t,lam[:,None,None]*v[:,:,None]*normal

def integrate_energy(lam,theta,EA,EI):
 d1,d2=actual_derivatives(lam,theta,U);speed=np.linalg.norm(d1,axis=-1);norm=np.stack((-d1[...,1],d1[...,0]),-1)/speed[...,None];k=np.sum(norm*d2,axis=-1);h=L/len(lam)
 return .5*h*float(np.sum(W*(EA*(speed-1)**2+EI*k*k)))

def gradient_FD(lam,theta,EA,EI):
 z=np.r_[lam,theta];n=len(lam);fd=np.empty_like(z);step=1e-6
 for j in range(len(z)):
  p=z.copy();q=z.copy();p[j]+=step;q[j]-=step
  fd[j]=(integrate_energy(p[:n],p[n:],EA,EI)-integrate_energy(q[:n],q[n:],EA,EI))/(2*step)
 return fd

def sample_metrics(lam,theta,EA,EI,origin=(0.,0.)):
 n=len(lam);h=L/n;P=nodes(lam,theta,origin);Em,Eb,g,H=energy(lam,theta,EA,EI);total=Em+Eb;quad=integrate_energy(lam,theta,EA,EI);ck(Em>=0 and Eb>=0 and abs(total-quad)<=max(1e-16,1e-8*abs(total)),'independent energy or sign')
 fd=gradient_FD(lam,theta,EA,EI);fderr=float(np.max(abs(fd-g)));glim=max(1e-10,1e-6*float(np.max(abs(g))));ck(fderr<=glim,'independent energy finite difference gradient')
 z=np.r_[lam,theta];v=np.sin(np.arange(len(z))*1.31+.23);v/=np.linalg.norm(v);e=1e-6;p=z+e*v;q=z-e*v;gp=energy(p[:n],p[n:],EA,EI)[2];gm=energy(q[:n],q[n:],EA,EI)[2];hf=(gp-gm)/(2*e);hv=H@v;herr=float(np.max(abs(hf-hv)));ck(herr<=max(1e-10,1e-6*float(np.max(abs(hv)))),'Hessian directional derivative')
 # Include root translation explicitly: two exact translation and one common-angle null modes.
 Hfull=np.zeros((2*n+3,2*n+3));Hfull[2:,2:]=H;vals=np.linalg.eigvalsh(Hfull);tol=64*EPS*len(vals)*max(1e-30,float(vals[-1]));free_rank=int(np.sum(vals>tol));clampidx=np.r_[np.arange(n),np.arange(n+1,2*n+1)];clamp=np.linalg.eigvalsh(H[np.ix_(clampidx,clampidx)]);ck(free_rank==2*n and vals[0]>=-tol and len(clamp)==2*n and clamp[0]>tol,'unexpected zero/negative mode after clamp')
 # Independent numerical derivatives of actual analytic partial coordinates, not theta or lambda formulas.
 d=1/256;fm2=pos_local(lam,theta,FU-2*d);fm1=pos_local(lam,theta,FU-d);f=pos_local(lam,theta,FU);fp1=pos_local(lam,theta,FU+d);fp2=pos_local(lam,theta,FU+2*d)
 fd1=(fm2-8*fm1+8*fp1-fp2)/(12*d*h);fd2=(-fm2+16*fm1-30*f+16*fp1-fp2)/(12*d*d*h*h)
 d1,d2=actual_derivatives(lam,theta,FU);sp=np.linalg.norm(fd1,axis=-1);na=np.stack((-fd1[...,1],fd1[...,0]),-1)/sp[...,None];kd=np.sum(na*fd2,axis=-1);sp1=np.linalg.norm(d1,axis=-1);n1=np.stack((-d1[...,1],d1[...,0]),-1)/sp1[...,None];k1=np.sum(n1*d2,axis=-1);err1=float(np.max(np.linalg.norm(fd1-d1,axis=-1)/sp1));err2=float(np.max(abs(kd-k1)/np.maximum(1.,abs(k1))));arc=h*np.sum(sp*FW,axis=1);expected=h*lam;arcerr=float(np.max(abs(arc-expected)));total_arcerr=abs(float(np.sum(arc)-np.sum(expected)))
 ck(err1<=1e-6 and err2<=1e-5 and arcerr<=1e-10 and total_arcerr<=1e-10,'actual geometry derivative/arc agreement')
 # Binary64 endpoint chord guard independently retained; material curved arc is separate.
 lower=max(Q(.92)**2,Q(23,25)**2);upper=min(Q(1.08)**2,Q(27,25)**2);resth=Q(float(h));c2=[]
 for i in range(n):
  v=[Q(float(b))-Q(float(a)) for a,b in zip(P[i],P[i+1])];c2.append(sum(x*x for x in v)/(resth*resth))
 nfail=sum(not(lower<=x<=upper) for x in c2);ar=float(np.sum(expected)/L);oldtotal=bool(max(.98,float(Q(49,50)))<=ar<=min(1.02,float(Q(51,50))))
 return dict(membrane_J=Em,bending_J=Eb,total_J=total,quadrature_J=quad,quadrature_difference_J=abs(total-quad),gradient_max_fd_error=fderr,gradient_limit=glim,hessian_direction_error=herr,free_rank=free_rank,free_dof=len(vals),expected_rigid_modes=3,free_min_eigen=float(vals[0]),zero_threshold=float(tol),clamped_min_eigen=float(clamp[0]),actual_fd_derivative_rel=err1,actual_fd_material_curvature_rel=err2,actual_arc_element_max_error_m=arcerr,actual_arc_total_error_m=total_arcerr,actual_arc_m=float(np.sum(arc)),expected_fixed_rest_times_stretch_arc_m=float(np.sum(expected)),area_from_curve_ratio=ar,old_total_area_gate=oldtotal,old_straight_chord_count_failed=nfail,old_straight_chord_min_ratio=math.sqrt(float(min(c2))),old_straight_chord_max_ratio=math.sqrt(float(max(c2))),scope='actual planar circular geometric element; old chord/area diagnostic, no full shell/contact'),P,g

def known_fixture(n,name,lam,theta,Y,BD,k=None,uniform=None,origin=(0.,0.)):
 EA=Y*B;EI=BD*B;row,P,g=sample_metrics(lam,theta,EA,EI,origin=origin);n=len(lam);s=np.linspace(0,L,n+1);out=dict(name=name,**row)
 if uniform is not None:
  exactm=.5*EA*L*(uniform-1)**2;exactb=0. if k is None else .5*EI*L*uniform**2*k*k
  ck(abs(out['membrane_J']-exactm)<=max(1e-16,1e-8*abs(exactm)) and abs(out['bending_J']-exactb)<=max(1e-16,1e-8*abs(exactb)),'known material energy')
  expected=EA*(uniform-1)+(0. if k is None else EI*uniform*k*k);v=1e-6;N=float((integrate_energy(lam+v,theta,EA,EI)-integrate_energy(lam-v,theta,EA,EI))/(2*v*L));Nga=float(np.sum(g[:n])/L);tol=max(1e-10,1e-6*abs(expected));ck(abs(N-expected)<=tol and abs(Nga-expected)<=tol,'uniform work-conjugate axial test');out.update(expected_axial_work_force_N=expected,actual_axial_work_force_N=N,analytic_axial_work_force_N=Nga,axial_resultant_N_m=N/B)
  if k is not None:
   exact=np.stack((uniform*np.sin(k*s)/k,uniform*(1-np.cos(k*s))/k),axis=-1);ang0=float(theta[0]);rot=np.array([[math.cos(ang0),-math.sin(ang0)],[math.sin(ang0),math.cos(ang0)]]);exact=exact@rot.T+np.array(origin);geomerr=float(np.max(abs(P-exact)));ck(geomerr<=1e-10,'independent circular position')
   # end-angle generalized work for prescribed linear angle field, not equilibrium reaction.
   angle_weights=s/L;expectedM=EI*uniform**2*k;M=float((integrate_energy(lam,theta+v*angle_weights,EA,EI)-integrate_energy(lam,theta-v*angle_weights,EA,EI))/(2*v));Ma=float(g[n:]@angle_weights);ck(max(abs(M-expectedM),abs(Ma-expectedM))<=max(1e-12,1e-6*abs(expectedM)),'bending generalized moment work')
   out.update(circle_geometry_error_m=geomerr,expected_bend_work_moment_Nm=expectedM,actual_bend_work_moment_Nm=M,closed_bend_work_moment_Nm=Ma)
 return out,P

def negative():
 l=np.ones(2);t=np.zeros(3);base=nodes(l,t);bad=[]
 for name,ll,tt,ex in [('zero_lambda',np.array([0.,1.]),t,None),('below_domain',np.array([.919,1.]),t,None),('above_domain',np.array([1.081,1.]),t,None),('nan_lambda',np.array([np.nan,1.]),t,None),('inf_theta',l,np.array([0.,np.inf,0.]),None),('excess_angle',l,np.array([0.,2.,2.]),None),('inconsistent_endpoint',l,t,base+np.array([[0.,0.],[0.,0.],[.001,0.]]))]:
  try:nodes(ll,tt,external=ex);bad.append(dict(name=name,rejected=False))
  except ValueError as e:bad.append(dict(name=name,rejected=True,reason=str(e)))
 ck(all(a['rejected'] for a in bad),'negative invalid geometry/control');return bad

def run(out):
 start=time.monotonic();cp0=time.process_time();deadline=start+CAP;out.mkdir(exist_ok=False);ev=dict(scope='F4 one-dimensional material-coordinate curved-element numeric unit only',plan_sha=sha(ROOT/'PLAN.md'),source_sha=sha(__file__),passed=False,stop_reason=None,groups=[],refinement={});raw={}
 try:
  hashes={k:sha(REF/k) for k in FROZEN};ev['frozen']=hashes;ck(hashes==FROZEN,'frozen hashes differ')
  ck((SIGMA,BW,BF)==(.1618,7.6e-6,3.9e-6),'F4 exact constants');old=np.load(REF/'f4-elastica-strip/actual/curves.npz',allow_pickle=False);t=old['t'];cc=old['curves'];names=old['names'].tolist();ck(np.array_equal(t,np.linspace(0.,1.,257)) and cc.shape==(6,4,257),'curve data contract');last=json.loads((REF/'f4-isometry-chords/actual/evidence.json').read_text());ck(last['passed'],'old separate diagnostic exact status')
  ev['negative_controls']=negative();ev['physical']=dict(L_m=L,width_m=B,sigma=SIGMA,YW=YW,YF=YF,BW=BW,BF=BF)
  for direction,Y,BD,stretch in [('warp',YW,BW,.014),('weft',YF,BF,.049)]:
   prevref=last['reference'][direction]['bend_reference_J'];ev['refinement'][direction]={}
   for n in COUNTS:
    ck(time.monotonic()<deadline,'time cap');s=np.linspace(0,L,n+1);ones=np.ones(n);flat=np.zeros(n+1);group=dict(direction=direction,n=n,h_m=L/n,fixtures=[]);ev['groups'].append(group)
    def case(name,lambda_val,ang,k=None,uniform=None,origin=(0.,0.)):
     ck(time.monotonic()<deadline,'case deadline');r,P=known_fixture(n,name,np.full(n,lambda_val),ang,Y,BD,k,uniform,origin);group['fixtures'].append(r);raw[f'{direction}_{n}_{name}_nodes']=P;raw[f'{direction}_{n}_{name}_lambda']=np.full(n,lambda_val);raw[f'{direction}_{n}_{name}_theta']=ang.copy();return r,P
    f,fp=case('flat',1.,flat,uniform=1.);rig,rp=case('rigid_flat',1.,flat+.7,uniform=1.,origin=(.03,-.02));rot=np.array([[math.cos(.7),-math.sin(.7)],[math.sin(.7),math.cos(.7)]]);err=float(np.max(abs(fp@rot.T+np.array([.03,-.02])-rp)));ck(err<=1e-10 and max(f['total_J'],rig['total_J'])<=1e-20,'rigid flat zero energy geometry');group['rigid_flat_error_m']=err
    st,_=case('uniform_source_extension',1+stretch,flat,uniform=1+stretch);ck(abs(st['axial_resultant_N_m']-98.07)<=98.07e-6,'measured secant patch force/width')
    case('uniform_mirrored_compression_ours',.995,flat,uniform=.995)
    bp,bpp=case('circle_positive',1.,20*s,k=20,uniform=1.);case('circle_negative',1.,-20*s,k=-20,uniform=1.);br,brp=case('rigid_bent',1.,20*s+.7,k=20,uniform=1.,origin=(.03,-.02));be=float(np.max(abs(bpp@rot.T+np.array([.03,-.02])-brp)));ck(be<=1e-10 and abs(bp['total_J']-br['total_J'])<=1e-16,'bent rigid transformation');group['bent_rigid_error_m']=be
    case('mixed_extension_bend_positive',1+stretch,20*s,k=20,uniform=1+stretch);case('mixed_extension_bend_negative',1+stretch,-20*s,k=-20,uniform=1+stretch)
    ix=np.arange(0,257,256//n)
    for kind in ('collocation','shooting'):
     q=cc[names.index(direction+'_'+kind)];ang=q[0,ix].copy();row,P=case('elastica_'+kind,1.,ang,origin=(float(q[2,0]),float(q[3,0])));target=q[2:,ix].T;shapeerr=float(np.max(np.linalg.norm(P-target,axis=1)));row.update(saved_original_node_max_difference_m=shapeerr,reference_1D_bending_J=prevref,bend_over_reference=row['bending_J']/prevref,old_original_triangle_membrane_J=[z for z in last['cases'] if z['direction']==direction and z['n']==n][0]['bvp_membrane' if kind=='collocation' else 'shoot_membrane']['frozen_membrane_J']);ck(row['membrane_J']<=1e-20 and row['bending_J']<=prevref+1e-11,'saved isometry energy upper/reference');raw[f'{direction}_{n}_{kind}_target']=target
    print('PASS unit group',direction,n,'saved bend',group['fixtures'][-2]['bending_J'],'endpoints delta',group['fixtures'][-2]['saved_original_node_max_difference_m'],flush=True)
   for kind in ('collocation','shooting'):
    rows=[q for g in ev['groups'] if g['direction']==direction for q in g['fixtures'] if q['name']=='elastica_'+kind];en=[x['bending_J'] for x in rows];errs=[x['saved_original_node_max_difference_m'] for x in rows];ck(all(b>=a-1e-12 for a,b in zip(en[:-1],en[1:])), 'nested angle bending energy monotonicity');ev['refinement'][direction][kind]=dict(bend_J=en,bend_reference_J=prevref,bend_relative_error=[abs(v-prevref)/prevref for v in en],max_position_error_m=errs,endpoint_error_slope=[float(math.log(a/b)/math.log(2)) for a,b in zip(errs[:-1],errs[1:])],energy_monotone=True)
  ck(time.monotonic()<deadline,'overall deadline');ev['passed']=True
 except Exception as ex:ev['stop_reason']=str(ex);ev['exception_type']=type(ex).__name__
 finally:
  ev.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cp0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  np.savez(out/'geometry.npz',**raw);ev['geometry_sha']=sha(out/'geometry.npz');(out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n');print(json.dumps({k:ev[k] for k in ('passed','stop_reason','wall_s','cpu_s','maxrss_KiB')}),flush=True)
if __name__=='__main__':run(ROOT/'actual')
