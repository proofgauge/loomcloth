"""Free-edge HHJ moment-space comparison on exact saved G1 geometry only."""
from pathlib import Path
import math,json,hashlib,time,resource
import numpy as np
from scipy.linalg import cho_factor,cho_solve
import split as SP
import strip as ST
import hhj as HJ
import regge as RG
from f4_unit import BW
from research_preflight import compare_numeric
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'f4-g1-split-radial';C1=ROOT/'f4-c1-strip-equilibrium'
ck=ST.ck;norm=ST.norm;dot=ST.dot;sha=ST.sha;LAM=.025;W=ST.W0*LAM
PLAN='587bf0eafc010a54858ad9f5c91729f0d2b4e267f614c7cda0ab29a0e570d2ad'
FROZEN={
'f4-hhj-free-boundary/PLAN.md':PLAN,
'f4-g1-split-radial/PLAN.md':'9d38c65668faa65489c6f7d8657baeca0ff668d89acf1c0dafbd8cb07ee38fc5',
'f4-g1-split-radial/split.py':'c4f0041cda6ee61f9395b23c4afb7deb983a03ff8c2581306ae75b5523262228',
'f4-g1-split-radial/actual/arrays.npz':'670dcdc4b48369f517165fe6024770fea5cd73fd73196b917c2415e7ef335c52',
'f4-g1-split-radial/actual/evidence.json':'b40832cec46916d6f7a018cfa8d010b8411d10dde03ea27869521c2d3d80a658',
'f4-g1-split-radial/RESULT.md':'3f15ebd139851b1c5bc3e84d1e4a991477be8ee22d8d6333dec08c4ea8f4f870',
'f4-c1-strip-equilibrium/strip.py':'cd5b1b227b4200a761d8a5133fe778392953165586dd75f7c00150c3a4ebab72',
'f4-c1-strip-equilibrium/actual/arrays.npz':'2eab5523af9d0d7559c3f0889ca867e4cf65e2843769d158f2cedea01d28797b',
'f4-hhj-curvature/hhj.py':'70a3779e57b42473ec2135c7214d2c5d63b976090d8e5d0c7d89b220fb378662',
'f4-hhj-curvature/actual/geometry.npz':'eca29b4998f628082aa9ae3fc326134b8c4c240cf78415e75302a398cc0a12ce',
'f4-regge-projection/regge.py':'d41dea5e67a395260fbbe14cf7dd881ac6e77983592696206eb75d4c8f7c133f',
'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'face-invariant-certificate/face_exact.py':'0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57'}
COMMON=HERE.parents[2]/'research-common-preflight-private-20261225'/'research_preflight.py'
def mask_validate(ctx,F,required):
 ck(type(F) is np.ndarray and F.dtype.kind in 'iu' and F.shape==(68,) and np.array_equal(np.sort(F),required),'free-edge exact indices')
 ck(np.all((F>=0)&(F<ctx['N'])) and len(set(F.tolist()))==68,'free edge count')
def mat_check(M):
 ck(type(M) is np.ndarray and M.ndim==2 and M.shape[0]==M.shape[1] and np.isfinite(M).all(),'moment matrix')
 ds=np.sqrt(np.diag(M));ck(np.all(ds>0) and np.isfinite(ds).all(),'mass diagonal')
 A=M/ds[:,None]/ds[None,:];sym=np.max(abs(A-A.T))/max(1.,np.max(abs(A)));ee=np.linalg.eigvalsh(A)
 ck(sym<=1e-12 and ee[0]>ee[-1]*1e-10,'mass positive rank/symmetry')
 return dict(symmetry=float(sym),scaled_min=float(ee[0]),scaled_max=float(ee[-1]))
def setup(old,z):
 ctx,_=SP.setup(old);r,f=ctx['r'],ctx['f3'];M=ctx['law']['warp']['M']
 ck(M.shape==(420,420),'old HHJ dimension')
 saved=np.load(ROOT/'f4-hhj-curvature/actual/geometry.npz',allow_pickle=False)['n16_alt0_mass_warp']
 md=float(np.max(abs(M-saved)));ck(np.array_equal(M,saved) or md<=1e-12*max(1.,float(np.max(abs(saved)))),'old full M match')
 for k in ('r','f3','f6','s','base','P0','Tsplit','Jsplit','clamp','mass'):ck(np.array_equal(ctx[k],z[k]),'saved G1 fixture exact '+k)
 groups={k:[] for k in ('clamp','side_minus','side_plus','tip','interior')};counts={}
 for i,(a,b) in enumerate(ctx['ey']):counts[tuple((int(a),int(b)))]=i
 ec=np.zeros(len(ctx['ey']),int)
 for row in f:
  for u,v in [(row[0],row[1]),(row[1],row[2]),(row[2],row[0])]:
   ec[counts[tuple(sorted((int(u),int(v))))]]+=1
 ck(np.all((ec==1)|(ec==2)),'manifold edge count')
 for i,edge in enumerate(ctx['ey']):
  a=r[edge]
  if ec[i]==2:k='interior'
  elif np.all(a[:,0]==ctx['s'][0]):k='clamp'
  elif np.all(a[:,0]==ctx['s'][-1]):k='tip'
  elif np.all(a[:,1]==r[:,1].min()):k='side_minus'
  elif np.all(a[:,1]==r[:,1].max()):k='side_plus'
  else:raise ValueError('unknown material boundary')
  groups[k].append(i)
 ck({k:len(v) for k,v in groups.items()}==dict(clamp=2,side_minus=16,side_plus=16,tip=2,interior=78),'expected boundary counts')
 free=np.sort(np.concatenate([groups[k] for k in ('side_minus','side_plus','tip')]))
 F=(2*free[:,None]+np.arange(2)).ravel();I=np.setdiff1d(np.arange(420),F);mask_validate(ctx,F,F);ck(len(I)==352,'principal mass size')
 MI=M[np.ix_(I,I)];desc=dict(old_M_error=md,M_shape=list(M.shape),groups={k:len(v) for k,v in groups.items()},F=len(F),I=len(I),old_mass=mat_check(M),restricted_mass=mat_check(MI))
 ctx.update(Mfull=M,MI=MI,free=free,groups=groups,F=F,I=I,cfI=cho_factor(MI,lower=True,check_finite=True))
 return ctx,desc
def solve(ctx,b,restricted):
 ck(type(b) is np.ndarray and b.shape==(420,) and np.isfinite(b).all(),'moment RHS')
 M=ctx['Mfull'];I=ctx['I']
 if restricted:
  m=np.zeros(420);m[I]=cho_solve(ctx['cfI'],b[I],check_finite=True);res=float(np.linalg.norm(M[np.ix_(I,I)]@m[I]-b[I])/max(np.linalg.norm(b[I]),1e-20));ck(np.all(m[ctx['F']]==0),'free trace coeff zero')
 else:m,res=HJ.solve(ctx,'warp',b)
 ck(res<=1e-10,'moment solve residual')
 return m,res
def dual_check(ctx,b):
 M=ctx['Mfull'];m,r0=solve(ctx,b,False);eta,r1=solve(ctx,b,True);e0=float(.5*b@m);e1=float(.5*b@eta);diff=float(e0-e1);dm=m-eta;q=float(.5*dm@M@dm);tol=max(1e-20,2e-8*e0)
 ck(e0>=0 and e1>=0 and diff>=-tol and q>=0 and abs(diff-q)<=tol,'dual projection inequality identity')
 er=float(np.linalg.norm((b-M@eta)[ctx['I']])/max(np.linalg.norm(b[ctx['I']]),1e-20));ck(er<=1e-10,'actual principal residual')
 return m,eta,dict(old_energy=e0,new_energy=e1,energy_decrease=diff,dual_distance_energy=q,identity_error=abs(diff-q),tolerance=tol,old_residual=r0,new_residual=r1,constrained_residual_force_space_norm=float(np.linalg.norm((b-M@eta)[ctx['F']])),principal_residual=er)
def trace(ctx,m):
 rows={}
 for k,ids in ctx['groups'].items():
  i=np.asarray(ids,int);p=m[2*i];q=m[2*i+1];a=4*p-6*q;b=-2*p+6*q
  rows[k]=dict(count=len(i),max_abs_mean=float(np.max(abs(p))),max_abs_endpoint=float(np.max(abs(np.r_[a,b]))),rms_mean=float(np.sqrt(np.mean(p*p))))
 return rows
def manufactured(ctx):
 r=ctx['r'];f=ctx['f3'];ey=ctx['ey'];mu=ctx['mu'];M=ctx['Mfull'];c0=BW*2;d=np.zeros(420)
 for i,(a,b) in enumerate(ey):
  x=c0*(1-r[a,0]/ctx['s'][-1])*mu[i,0]**2;y=c0*(1-r[b,0]/ctx['s'][-1])*mu[i,0]**2
  d[2*i]=(x+y)/2;d[2*i+1]=x/6+y/3
 d[2*len(ey)::3]=c0*(1-r[f,0].mean(1)/ctx['s'][-1])
 ck(np.all(d[ctx['F']]==0),'exact manufactured stress satisfies free BC')
 b=M@d;m,eta,z=dual_check(ctx,b);tol=max(1e-14,1e-9*np.max(abs(d)));err=max(np.max(abs(m-d)),np.max(abs(eta-d)));ck(err<=tol,'manufactured allowable stress reproduction')
 auth=np.zeros(420);auth[2*ctx['groups']['side_minus'][0]]=c0;auth[2*ctx['groups']['tip'][0]+1]=-c0/3
 b2=M@auth;m2,e2,r2=dual_check(ctx,b2);ck(np.max(abs(e2[ctx['F']]))==0 and r2['energy_decrease']>0,'manufactured excluded stress')
 bad=[]
 for tag,F0 in [('short',ctx['F'][:-1]),('clamp_replace',np.r_[ctx['F'][:-1],2*ctx['groups']['clamp'][0]]),('interior_replace',np.r_[ctx['F'][:-1],2*ctx['groups']['interior'][0]])]:
  try:mask_validate(ctx,F0,ctx['F'])
  except ValueError as e:bad.append([tag,str(e)])
  else:raise ValueError('invalid boundary mask accepted')
 for tag,M0 in [('degenerate',np.zeros((3,3))),('nonfinite',np.full((3,3),np.nan))]:
  try:mat_check(M0)
  except ValueError as e:bad.append([tag,str(e)])
  else:raise ValueError('invalid M accepted')
 return dict(allowable=z,allowable_coefficient_max_error=float(err),excluded=r2,negative=bad),dict(m_ref=d,m_ref_b=b,m_excluded=auth,m_excluded_b=b2)
def hadjoint(ctx,P,m,order=16):
 # Unified moment m supplied by old full or correctly constrained solve.
 q=ctx['quad'][order];f6=ctx['f6'];p=P[f6];FV=np.einsum('tad,tqai->tqdi',p,q['G']);HH=ctx['HH'];H=np.einsum('tad,taij->tdij',p,HH);n,lab,_=HJ.unit_normal(FV);w=ctx['ar'][:,None]*q['w']
 Mf=np.einsum('tqcj,tj->tqc',q['phi'],m[ctx['maps']]);hh=np.stack((HH[...,0,0],HH[...,1,1],2*HH[...,0,1]),-1);z=np.einsum('tqc,tac->tqa',Mf,hh)[...,None]*n[:,:,None,:]
 hs=np.stack((H[...,0,0],H[...,1,1],2*H[...,0,1]),-1);gn=np.einsum('tqc,tdc->tqd',Mf,hs)
 local=np.sum(w[:,:,None,None]*(z+ST.normal_pull(FV,n,lab,q['G'],gn)),axis=1)
 gv=np.zeros_like(P);ST.assemble_full(ctx,local,f6,gv);ge=np.zeros_like(P)
 e=ctx['adj'][:,0];tau0=ctx['tau'][e];sides=[]
 for side in ('L','R'):
  ids,NN,GG,em=q['edge'][side];F0=np.einsum('ead,eqai->eqdi',P[f6[ids]],GG);n0,lab0,_=HJ.unit_normal(F0);sides.append((ids,GG,F0,n0,lab0))
 li,LG,LF,ln,ll=sides[0];ri,RD,RF,rn,rl=sides[1];tv=np.einsum('eqdi,ei->eqd',LF,tau0);tl=norm(tv);tv/=tl[...,None];cs=dot(ln,rn);si=dot(tv,np.cross(ln,rn));de=cs**2+si**2
 gt=-cs[...,None]*np.cross(ln,rn)/de[...,None];gl=-(cs[...,None]*np.cross(rn,tv)-si[...,None]*rn)/de[...,None];gr=-(cs[...,None]*np.cross(tv,ln)-si[...,None]*ln)/de[...,None];gtv=(gt-tv*dot(gt,tv)[...,None])/tl[...,None]
 dl=ST.normal_pull(LF,ln,ll,LG,gl)+np.einsum('eqai,ei,eqd->eqad',LG,tau0,gtv);dr=ST.normal_pull(RF,rn,rl,RD,gr)
 x=q['x'];trace=(4-6*x)[None,:]*m[2*e,None]+(-6+12*x)[None,:]*m[2*e+1,None];ew=(ctx['el'][e,None]*q['we']*trace)[...,None,None]
 ST.assemble_full(ctx,np.sum(ew*dl,axis=1),f6[li],ge);ST.assemble_full(ctx,np.sum(ew*dr,axis=1),f6[ri],ge)
 return gv,ge
def actual(ctx,P,restricted,order=16,grad=True,fields=None):
 d=HJ.fields(ctx,P,order) if fields is None else fields
 v=d['v'];j=d['j'];b=v+j;m,res=solve(ctx,b,restricted);mv,_=solve(ctx,v,restricted);mj,_=solve(ctx,j,restricted)
 eb=float(.5*b@m);bv=float(.5*v@mv);bj=float(.5*j@mj);cross=float(v@mj);ck(abs(eb-bv-bj-cross)<=max(1e-20,2e-8*eb),'unified HHJ decomposition')
 r,_=RG.integrate(P,ctx['f6'],ctx['inv'],ctx['ar'],2,ctx['C2'],ST.PROP,order,True,grad,False)
 eg=-LAM*ST.G*float(ctx['mass']@P[:,2]);ggrav=np.zeros_like(P);ggrav[:,2]=-LAM*ST.G*ctx['mass']
 ans=dict(E=r['energy']+eb+eg,Em=r['energy'],Eb=eb,Eg=eg,volume_energy=bv,edge_energy=bj,cross_energy=cross,v=v,j=j,b=b,m=m,residual=res,angle_max=float(np.max(abs(d['ang']))))
 if grad:
  gv,ge=hadjoint(ctx,P,m,order);gm=r['gradient'];gg=ggrav;ans.update(g_mem=gm,g_volume=gv,g_edge=ge,g_gravity=gg,g=gm+gv+ge+gg)
 return ans
def scalar(a):return {k:v for k,v in a.items() if not isinstance(v,np.ndarray)}
def same(a,b,tol,rel=0.):
 return float(np.max(abs(a-b)))<=max(tol,rel*float(np.max(abs(b))))
def work_fd(ctx,P,a,dirs,restricted,h,preflight=False):
 m=a['m'];out=[]
 for name,V in dirs:
  V=np.asarray(V,float).reshape(P.shape);V=V/norm(V.ravel());d=[]
  for h0 in (h,h/2):
   pp=P+h0*V;pm=P-h0*V
   ap=actual(ctx,pp,restricted,grad=False);am=actual(ctx,pm,restricted,grad=False)
   q={'g':(ap['E']-am['E'])/(2*h0),'g_mem':(ap['Em']-am['Em'])/(2*h0),'g_volume':float(m@(ap['v']-am['v'])/(2*h0)),'g_edge':float(m@(ap['j']-am['j'])/(2*h0)),'g_gravity':(ap['Eg']-am['Eg'])/(2*h0)}
   errs={}
   for k,fd in q.items():
    ex=float(np.sum(a[k]*V));er=abs(fd-ex);ck(er<=max(1e-9 if preflight else 1e-11,1e-6*abs(ex)),'component FD '+name+' '+k)
    errs[k]=dict(analytic_N=ex,fd_N=fd,error_N=er)
   d.append(dict(h=h0,errors=errs))
  out.append(dict(name=name,direction=d))
 return out
def rigid(ctx,P,a,restricted):
 b=actual(ctx,P@ST.RG.RU.ROT.T+ST.RG.RU.TRANS,restricted)
 # compare material energy only; independent internal forces and torque on both states.
 p2=P@ST.RG.RU.ROT.T+ST.RG.RU.TRANS
 er=max(abs(a['Eb']-b['Eb']),abs(a['Em']-b['Em']));ck(er<=max(1e-14,2e-8*max(a['Eb'],a['Em'])),'proper rigid energy')
 ans=[]
 for label,x,A in [('original',P,a),('rigid',p2,b)]:
  g=A['g_mem']+A['g_volume']+A['g_edge'];f=float(norm(g.sum(0)));t=float(norm(np.cross(x,g).sum(0)));ck(f<=1e-9 and t<=1e-9,'internal rigid balance')
  gtot=A['g'];wref=A['g_gravity'].sum(0);neterr=float(norm(gtot.sum(0)-wref));ck(neterr<=1e-9,'total force gravity')
  ans.append(dict(label=label,internal_net_force_N=f,internal_net_torque_Nm=t,total_force_gravity_mismatch=neterr))
 return dict(rigid_energy_error=er,balance=ans)
def angles(ctx,rho):
 d=SP.d_numeric(ctx,rho);D=np.zeros((32,2,16))
 for i in range(1,17):
  for j in [2*i-1]+([2*i] if i<16 else []):D[j,:,i-1]=[-d[j,1],d[j,0]]
 V=np.einsum('ji,ikm->jkm',ctx['Tsplit'],D);J=np.zeros((165,3,16));J[:,0]=np.repeat(V[:,0],5,axis=0);J[:,2]=np.repeat(V[:,1],5,axis=0);J=J.reshape(-1,16);u,s,v=np.linalg.svd(J,full_matrices=False)
 ck(np.sum(s>s[0]*1e-10)==16 and np.max(abs(ctx['clamp']@J))<=1e-10,'shared angle virtual subspace')
 return u,J,float(s[-1])
def residual(ctx,a,P,Qang,refm):
 p,raw=SP.projection_summary(ctx,a);sup=raw['support'].reshape(-1,3);fg=-a['g_gravity'];force=sup.sum(0);moment=np.cross(P,sup).sum(0);mg=np.cross(P,fg).sum(0);f=raw['free'];width=f.reshape(33,5,3);d=width-width.mean(1,keepdims=True);even=(d+d[:,::-1])/2;odd=(d-d[:,::-1])/2
 err=float(norm(force+fg.sum(0)));me=float(norm(moment+mg));re=float(abs(norm(moment)-abs(refm))/abs(refm))
 p.update(dict(angle_l2_W=float(norm(Qang@(Qang.T@f))/W),width_even_l2_W=float(norm(even)/W),width_odd_l2_W=float(norm(odd)/W)))
 return dict(projection=p,force_support_N=force.tolist(),force_gravity_N=fg.sum(0).tolist(),moment_support_Nm=moment.tolist(),moment_gravity_Nm=mg.tolist(),force_imbalance_N=err,moment_imbalance_Nm=me,reference_moment_rel_error=re,full_pass=bool(p['full']['l2_W']<=1e-4 and p['full']['inf_W']<=1e-5),support_pass=bool(err<=1e-4*W and me<=1e-4*W*ST.L),reference_moment_pass=bool(re<=.02)),raw
def baseline_pretest(ctx,z,e):
 P=z['last_P'];rho=z['last_rho'];ck(np.array_equal(P,SP.positions(ctx,rho)),'exact saved shape, no fallback')
 guard=SP.guard(ctx,rho,rho,P,P);oldguard=ST.exact_p1_readback(ctx,P,P)
 a=actual(ctx,P,False);errors={}
 for k in ('g','g_mem','g_volume','g_edge','g_gravity','v','j','m'):
  old=z['last_'+k];val=a[k];er=float(np.max(abs(old-val)));ck(same(val,old,1e-11),'old baseline component '+k);errors[k]=er
 ck(abs(a['E']-e['last']['E'])<=max(1e-14,2e-8*abs(e['last']['E'])),'old objective readback')
 direct=SP.direct(ctx,rho);ck(same(a['b'],direct['b'],1e-11,1e-6),'slope chart moment RHS equivalence');ck(abs(a['E']-direct['E'])<=max(1e-14,2e-8*abs(a['E'])),'slope chart energy')
 return P,rho,a,direct,dict(old_component_differences=errors,old_exact=oldguard,curve_guard=guard,old_shape_byte_sha=hashlib.sha256(P.tobytes()).hexdigest(),direct_RHS_error=float(np.max(abs(a['b']-direct['b']))))
def run():
 start=time.monotonic();cpu=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False);raw={}
 ev=dict(scope='same fixed saved G1 shape; free moment trace restricted diagnostic only',status='HOLD',source_sha=sha(HERE/'boundary.py'),plan_sha=sha(HERE/'PLAN.md'),actual_comparison_started=False,preflight={})
 try:
  ev['frozen']={k:sha(ROOT/k) for k in FROZEN};ck(ev['frozen']==FROZEN,'pinned source hashes')
  ck(sha(COMMON)=='524c7676c0f4e6811745a4b73d26036e043979214b35b3beec2b7797ef87d44b','common comparator')
  o=np.load(C1/'actual/arrays.npz',allow_pickle=False);z=np.load(OLD/'actual/arrays.npz',allow_pickle=False);e=json.loads((OLD/'actual/evidence.json').read_text())
  ck(e['preflight_passed'] and e['residual']['radial_pass'] and not e['residual']['full_pass'] and e['status']=='HOLD','last G1 scope')
  ctx,desc=setup(o,z);ev['preflight']['setup']=desc;ev['preflight']['comparator']=ST.cmp_preflight();mtest,ma=manufactured(ctx);ev['preflight']['manufactured']=mtest;raw.update(ma)
  P,rho,a0,direct,base=baseline_pretest(ctx,z,e);ev['preflight']['baseline']=base
  # Synthetic nonzero edge angle, numerical adjoints only, no state update.
  sharp=HJ.fold(ctx['r'],.3,True);s=actual(ctx,sharp,True);vv=np.cos((np.arange(sharp.size)+.5)*.87).reshape(sharp.shape);ev['preflight']['synthetic_edge_work']=work_fd(ctx,sharp,s,[('sharp',vv)],True,1e-8,True)
  ev['preflight_passed']=True;print('PRE_FLIGHT_PASS',flush=True)
  ck(time.monotonic()-start<27.,'deadline preflight')
  ev['actual_comparison_started']=True
  m,et,du=dual_check(ctx,a0['b']);a1=actual(ctx,P,True)
  ck(same(et,a1['m'],1e-12),'restricted m identity')
  tr0=trace(ctx,m);tr1=trace(ctx,et)
  ck(all(tr1[k]['max_abs_endpoint']==0 for k in ('tip','side_minus','side_plus')),'free trace exactly zero')
  mdirect,_=solve(ctx,direct['b'],True);ed=.5*float(direct['b']@mdirect);ck(abs(ed-a1['Eb'])<=max(1e-14,2e-8*a1['Eb']),'new direct chart energy equivalent')
  Qang,Jang,minang=angles(ctx,rho);ev['angle_rank']=16;ev['angle_min_singular']=minang
  refm=json.loads((C1/'actual/evidence.json').read_text())['loads'][0]['reference']['metrics']['clamp_moment_Nm']
  r0,rr0=residual(ctx,a0,P,Qang,refm);r1,rr1=residual(ctx,a1,P,Qang,refm)
  ev['actual']={'old':scalar(a0),'new':scalar(a1),'dual':du,'old_trace':tr0,'new_trace':tr1,'old_residual':r0,'new_residual':r1,'new_direct_energy_error':abs(ed-a1['Eb'])}
  instr=np.arange(P.size,dtype=float)+.5;V=np.sin(instr*1.31)+.37*np.cos(instr*.77);Q=ctx['Qc'];free=V-Q@(Q.T@V);width=rr0['free'].reshape(33,5,3);dev=width-width.mean(1,keepdims=True)
  dirs=[('arbitrary',V),('clamp_free',free),('fixed_radial',ctx['Qnew'][:,0]),('shared_angle',Qang[:,0]),('width_deviation',dev.ravel())]
  ck(time.monotonic()-start<27.,'deadline after comparison')
  ev['actual']['old_FD']=work_fd(ctx,P,a0,dirs,False,1e-9);ev['actual']['new_FD']=work_fd(ctx,P,a1,dirs,True,1e-9)
  for name,flag,a in [('old',False,a0),('new',True,a1)]:
   small=actual(ctx,P,flag,8);ge=float(np.max(abs(a['g']-small['g'])));ee=abs(a['E']-small['E']);ck(ge<=max(1e-11,1e-6*np.max(abs(a['g']))) and ee<=max(1e-14,2e-8*abs(a['E'])),'quad '+name)
   ev['actual'][name+'_quad']=dict(force_error_N=ge,energy_error_J=ee);ev['actual'][name+'_rigid']=rigid(ctx,P,a,flag)
  ck(np.array_equal(P,z['last_P']),'geometry unchanged')
  for k in ('Mfull','MI','F','I','free','ey','r','f3','f6','base','P0','Tsplit','Jsplit','clamp','clamp_target','mass','Qc'):raw[k]=ctx[k]
  raw['actual_P']=P;raw['rho']=rho;raw['old_d']=ctx['d0'];raw['J_angle']=Jang
  for name,a,r in [('old',a0,rr0),('new',a1,rr1)]:
   for k,v in a.items():
    if isinstance(v,np.ndarray):raw[name+'_'+k]=v
   for k,v in r.items():raw[name+'_'+k]=v
  old=r0['projection']['full']['l2_W'];new=r1['projection']['full']['l2_W'];improve=1-new/old;good=improve>=.25 and r1['force_imbalance_N']<=r0['force_imbalance_N'] and r1['moment_imbalance_Nm']<=r0['moment_imbalance_Nm']
  ev['screen']=dict(full_residual_improvement=improve,support_force_nonworse=r1['force_imbalance_N']<=r0['force_imbalance_N'],support_moment_nonworse=r1['moment_imbalance_Nm']<=r0['moment_imbalance_Nm'],future_solve_motivation=bool(good),full_gates_pass=bool(r1['full_pass'] and r1['support_pass'] and r1['reference_moment_pass']))
  ev['status']='fixed-shape boundary diagnostic complete; equilibrium HOLD' if not ev['screen']['full_gates_pass'] else 'fixed-shape full residual screen PASS; no stability/actual solver claim'
  print('FULL_RESIDUAL',old,new,'screen',good,flush=True)
 except Exception as ex:
  ev['error']=type(ex).__name__+': '+str(ex)
 ev['wall_s']=time.monotonic()-start;ev['cpu_s']=time.process_time()-cpu;ev['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 np.savez(out/'arrays.npz',**raw);ev['arrays_sha']=sha(out/'arrays.npz');(out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n');print(ev['status'],ev.get('error'),ev['wall_s'],flush=True)
if __name__=='__main__':run()
