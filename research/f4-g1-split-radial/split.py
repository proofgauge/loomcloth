"""Fixed-angle G1 radial-only equilibrium diagnostic, exact saved C1 initial."""
from pathlib import Path
from fractions import Fraction as Q
import hashlib,json,math,time,resource
import numpy as np
from scipy.linalg import cholesky,solve_triangular
import strip as ST
import hhj as HJ
import regge as RG
from f4_unit import YW,YF,BW,BF,GS,SIGMA
from research_preflight import compare_numeric
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'f4-c1-strip-equilibrium';N=16;LAM=.025;W=ST.W0*LAM;E0=ST.E0
PLAN='9d38c65668faa65489c6f7d8657baeca0ff668d89acf1c0dafbd8cb07ee38fc5'
FROZEN={
'f4-g1-split-radial/PLAN.md':PLAN,
'f4-c1-strip-equilibrium/PLAN.md':'fb59d8e9aa7894f6d09605d5a59a98fb5b922e6ceaccb5dcf01c4cb9a7da9247',
'f4-c1-strip-equilibrium/strip.py':'cd5b1b227b4200a761d8a5133fe778392953165586dd75f7c00150c3a4ebab72',
'f4-c1-strip-equilibrium/actual/arrays.npz':'2eab5523af9d0d7559c3f0889ca867e4cf65e2843769d158f2cedea01d28797b',
'f4-c1-strip-equilibrium/actual/evidence.json':'7b5f084b436e53e941f31f8e0bd90953ee4fb12092d2dd7109455eebcc685d3b',
'f4-c1-strip-equilibrium/RESULT.md':'bb5233edbe105bac9897ee05694da0495ec8da9d53f9fe16918dbfa3a660fa99',
'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'f4-regge-projection/regge.py':'d41dea5e67a395260fbbe14cf7dd881ac6e77983592696206eb75d4c8f7c133f',
'f4-hhj-curvature/hhj.py':'70a3779e57b42473ec2135c7214d2c5d63b976090d8e5d0c7d89b220fb378662',
'face-invariant-certificate/face_exact.py':'0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57'}
COMMON=HERE.parents[2]/'research-common-preflight-private-20261225'/'research_preflight.py'
ck=ST.ck;sha=ST.sha;dot=ST.dot;norm=ST.norm;ff=ST.ff;vec=ST.vec
def setup(old):
 ctx,desc=ST.setup()
 for k in ('r','f3','f6','s','T','clamp','mass'):
  ck(np.array_equal(ctx[k],old[k]),'old fixture bytes '+k)
 d0=old['load0.025_last_d'];P0=old['load0.025_last_P'];base=np.repeat(d0,2,axis=0)[1:-1];bQ=[vec(x) for x in base]
 TQ=[];T=np.zeros((33,32))
 for j in range(33):
  i=min(N-1,j//2);u=Q(j-2*i,2);a=[Q(0)]*32
  for k in range(i):a[2*k]=a[2*k+1]=ctx['hQ'][k]/2
  a[2*i]=ctx['hQ'][i]*(u-u*u/2);a[2*i+1]=ctx['hQ'][i]*u*u/2
  TQ.append(a);T[j]=[float(x) for x in a]
 J=np.zeros((len(P0),3,32));J[:,0]=np.repeat(T*base[:,0],5,axis=0);J[:,2]=np.repeat(T*base[:,1],5,axis=0);Jf=J.reshape(-1,32)
 U,S,_=np.linalg.svd(Jf,full_matrices=False);ck(np.sum(S>S[0]*1e-10)==32,'radial Jacobian rank')
 oldJ=old['load0.025_last_J'].reshape(-1,33);oldrad=oldJ[:,:17];Qold=np.linalg.qr(oldrad)[0];Qallold=np.linalg.qr(oldJ)[0]
 incl=float(np.linalg.norm(oldrad-U@(U.T@oldrad))/np.linalg.norm(oldrad));cj=float(np.max(abs(ctx['clamp']@Jf)));ck(incl<=1e-10 and cj<=1e-10,'old radial containment and clamp')
 A=U-Qold@(Qold.T@U);extra,esv,_=np.linalg.svd(A,full_matrices=False);ck(np.sum(esv>esv[0]*1e-10)==15,'extra radial rank');Qextra=extra[:,:15]
 K=np.zeros((32,32))
 for i,h in enumerate(ctx['h']):
  l,r=norm(base[2*i]),norm(base[2*i+1]);K[2*i:2*i+2,2*i:2*i+2]=YW*ST.B*h*np.array([[2*l*l,l*r],[l*r,2*r*r]])/6
 K/=E0;L=cholesky(K,lower=True)
 ctx.update(base=base,baseQ=bQ,P0=P0,d0=d0,Tsplit=T,TsplitQ=TQ,Jsplit=J,Jf=Jf,Qnew=U,Qold=Qold,Qallold=Qallold,Qextra=Qextra,split_chol=L)
 return ctx,dict(previous_setup=desc,rank=32,min_J_singular=float(S[-1]),old_radial_span_rel=incl,clamp_J_max=cj,extra_rank=15,scale_cond=float(np.linalg.cond(K)))
def exact_d(ctx,rho):
 ck(type(rho) is np.ndarray and rho.shape==(32,) and rho.dtype==np.float64 and np.isfinite(rho).all() and np.all(rho>0),'positive radial scale')
 return [ST.mul(b,ff(a)) for b,a in zip(ctx['baseQ'],rho)]
def d_numeric(ctx,rho):return ctx['base']*rho[:,None]
def positions(ctx,rho):
 if np.array_equal(rho,np.ones(32)):return ctx['P0'].copy()
 d=d_numeric(ctx,rho);x=ctx['Tsplit']@d
 return np.column_stack((np.repeat(x[:,0],5),ctx['r'][:,1],np.repeat(x[:,1],5)))
def round_error(ctx,rho,P):
 ds=exact_d(ctx,rho);mx=Q(0)
 for j,coeff in enumerate(ctx['TsplitQ']):
  qx=sum((q*d[0] for q,d in zip(coeff,ds)),Q(0));qz=sum((q*d[1] for q,d in zip(coeff,ds)),Q(0))
  for k in range(5):
   v=P[j*5+k];ck(ff(v[1])==ff(ctx['r'][j*5+k,1]),'transverse samples')
   mx=max(mx,abs(qx-ff(v[0]))+abs(qz-ff(v[2])))
 return mx*6
def g1_check(ds):
 for i in range(1,N):
  ck(ST.cross(ds[2*i-1],ds[2*i])==0 and ST.dotq(ds[2*i-1],ds[2*i])>0,'authority G1 fixed common direction')
def projection_bounds(ctx,r0,r1):
 a=ctx['aux'][8];ci=a['ci'];u=a['ua'];B=[]
 for t in (0.,.5,1.):
  d=d_numeric(ctx,(1-t)*r0+t*r1);sl=(1-u[...,None])*d[2*ci,None]+u[...,None]*d[2*ci+1,None];E=np.zeros((*u.shape,3));E[...,0]=.5*(dot(sl,sl)-1)
  c=RG.projection(E,ctx['C2']);B.append(RG.evaluate_poly(c,RG.U6[:3],2))
 a=np.stack((B[0],2*B[1]-.5*(B[0]+B[2]),B[2]))*2;a[...,:2]+=1.;lo=a.min(axis=(0,2))-1e-12;hi=a.max(axis=(0,2))+1e-12;mx=np.maximum(abs(lo[:,2]),abs(hi[:,2]));det=lo[:,0]*lo[:,1]-mx**2
 ck(np.all(det>0) and np.all(lo[:,:2]>=float(ST.LOW**2)) and np.all(hi[:,:2]<=float(ST.HIGH**2)) and np.all(mx/np.sqrt(lo[:,0]*lo[:,1])<=math.sin(math.radians(8))),'projected metric temporal')
 return dict(min_det=float(det.min()),min_length=float(np.sqrt(lo[:,:2].min())),max_length=float(np.sqrt(hi[:,:2].max())))
def guard(ctx,r0,r1,p0,p1):
 D0,D1=[exact_d(ctx,r) for r in (r0,r1)];g1_check(D0);g1_check(D1)
 # Verify same exact ray across states at each cell end: all intermediate chords G1.
 ck(all(ST.cross(x,y)==0 and ST.dotq(x,y)>0 for x,y in zip(D0,D1)),'fixed angle temporal collinearity')
 h=ctx['hQ'];ell=sum(h);m=min(x[0] for x in D0+D1);dz=max(abs(x[1]) for x in D0+D1);ck(m>dz>=0,'exact tangent cone')
 c=(m*m-dz*dz)/(m*m+dz*dz);u=max(sum(abs(y) for y in ST.sub(D[2*i+1],D[2*i]))/(h[i]*m) for D in [D0,D1] for i in range(N));tc=m*c-ST.A*u;ck(tc>0,'tube injectivity')
 lo=Q(0);hi=Q(0);mn=Q(10);mx=Q(0)
 for i in range(N):
  aa,bb=ST.convex_minmax([D0[2*i],D0[2*i+1],D1[2*i],D1[2*i+1]])
  ck(aa>=ST.LOW**2 and bb<=ST.HIGH**2,'actual curved metric')
  lo+=h[i]*ST.nsqrt(aa)[0];hi+=h[i]*ST.nsqrt(bb)[1];mn=min(mn,aa);mx=max(mx,bb)
 ck(lo>=ST.TLO*ell and hi<=ST.THI*ell,'actual curved total area')
 pe=max(round_error(ctx,r,p) for r,p in ((r0,p0),(r1,p1)))
 gap=ST.nsqrt(ctx['minq'])[0]*min(Q(1),m*c);ck(gap>=ST.MARGIN and gap-2*ST.A>0 and gap-2*pe>=ST.MARGIN,'curved and rounded midsurface margin')
 Z=[]
 for p in (p0,p1):
  pp=p.reshape(33,5,3);rr=ctx['r'].reshape(33,5,2)
  ck(np.array_equal(pp[:,:,0],np.broadcast_to(pp[:,0:1,0],pp[:,:,0].shape)) and np.array_equal(pp[:,:,2],np.broadcast_to(pp[:,0:1,2],pp[:,:,2].shape)) and np.array_equal(pp[:,:,1],rr[:,:,1]),'old P1 separability')
  Z.append([vec([p[10*i,0],p[10*i,2]]) for i in range(N+1)])
 pl=Q(0);pu=Q(0);mincx=Q(10);emin=Q(10);emax=Q(0)
 for i in range(N):
  a=ST.mul(ST.sub(Z[0][i+1],Z[0][i]),1/h[i]);b=ST.mul(ST.sub(Z[1][i+1],Z[1][i]),1/h[i]);aa,bb=ST.convex_minmax([a,b]);ck(aa>=ST.LOW**2 and bb<=ST.HIGH**2,'old P1 exact chord edge/face')
  pl+=h[i]*ST.nsqrt(aa)[0];pu+=h[i]*ST.nsqrt(bb)[1];mincx=min(mincx,a[0],b[0]);emin=min(emin,aa);emax=max(emax,bb)
 ck(pl>=ST.TLO*ell and pu<=ST.THI*ell,'old P1 exact total area')
 p1gap=ST.nsqrt(ctx['minq'])[0]*min(Q(1),mincx);ck(p1gap>=ST.MARGIN,'old P1 finite nonincident graph bound')
 step=max(ST.normq(ST.sub(vec(x),vec(y))) for x,y in zip(p0,p1));ck(step<=ST.STEP**2,'old max step')
 pr=projection_bounds(ctx,r0,r1)
 return dict(m=float(m),Dp=float(dz),c=float(c),Utheta=float(u),tube_margin=float(tc),curve_min_length=float(ST.nsqrt(mn)[0]),curve_max_length=float(ST.nsqrt(mx)[1]),curve_total=[float(lo/ell),float(hi/ell)],proxy_error=float(pe),gap=float(gap),rounded_gap_lower=float(gap-2*pe),P1_gap_lower=float(p1gap),P1_total=[float(pl/ell),float(pu/ell)],P1_edge_face=[float(ST.nsqrt(emin)[0]),float(ST.nsqrt(emax)[1])],step=float(ST.nsqrt(step)[1]),projected=pr)
def direct(ctx,rho,order=16):
 d=d_numeric(ctx,rho);P=positions(ctx,rho);a=ctx['aux'][order];ci=a['ci'];u=a['u'];ua=a['ua'];w=a['w'];c2=ctx['C2'];cp=ctx['quad'][order]
 da=(1-ua[...,None])*d[2*ci,None]+ua[...,None]*d[2*ci+1,None];E=np.zeros((*ua.shape,3));E[...,0]=.5*(dot(da,da)-1)
 coef=RG.projection(E,c2);e=np.einsum('qp,tpc->tqc',a['p'],coef.reshape(len(ci),3,3));den,j,strn,jac=RG.energy_der(e,ST.PROP);em=float(np.sum(w*den))
 cg=np.einsum('tq,tqc,qp->tpc',w,j,a['p']).reshape(len(ci),-1);ag=np.einsum('tij,ti->tj',c2,cg).reshape(len(ci),6,3)
 gv=np.zeros_like(d)
 for i,f in enumerate((1-ua,ua)):np.add.at(gv,2*ci+i,np.sum(ag[...,0,None]*da*f[...,None],axis=1))
 gm=dot(gv,ctx['base']);dr=(1-u[...,None])*d[2*ci,None]+u[...,None]*d[2*ci+1,None];dp=(d[2*ci+1]-d[2*ci])/ctx['h'][ci,None];dl=norm(dr);ck(np.all(dl>0),'positive tangent')
 cr=dr[...,0]*dp[:,None,1]-dr[...,1]*dp[:,None,0];ks=cr/dl;local=np.einsum('tq,tqj,tq->tj',w,cp['phi'][:,:,0,:],ks);b=HJ.assemble_local(ctx,local);m,res=HJ.solve(ctx,'warp',b);eb=float(.5*b@m)
 ms=np.einsum('tqj,tj->tq',cp['phi'][:,:,0,:],m[ctx['maps']])
 kd=np.stack((np.broadcast_to(dp[:,1,None],dl.shape),np.broadcast_to(-dp[:,0,None],dl.shape)),-1)/dl[...,None]-cr[...,None]*dr/dl[...,None]**3
 kp=np.stack((-dr[...,1],dr[...,0]),-1)/dl[...,None];gb=np.zeros_like(d)
 for i,f in enumerate((1-u,u)):
  g=kd*f[...,None]+kp*((-1 if i==0 else 1)/ctx['h'][ci])[:,None,None]
  np.add.at(gb,2*ci+i,np.sum(w[...,None]*ms[...,None]*g,axis=1))
 gr_b=dot(gb,ctx['base'])
 eg=-LAM*ST.G*float(ctx['mass']@P[:,2]);gg=-LAM*ST.G*ctx['mass'].reshape(-1,5).sum(1);gr_g=ctx['Tsplit'].T@gg*ctx['base'][:,1]
 return dict(E=em+eb+eg,Em=em,Eb=eb,Eg=eg,raw_membrane=float(np.sum(w*.5*YW*(dl-1)**2)),area=float(np.sum(w*dl)),rho=rho.copy(),d=d,P=P,grad=gm+gr_b+gr_g,grad_mem=gm,grad_bend=gr_b,grad_grav=gr_g,b=b,m=m,mass_residual=res)
def hcomponents(ctx,P,order=16):
 # Separate adjoints of v and j with the same total HHJ moment m (not separate energies).
 q=ctx['quad'][order];f6=ctx['f6'];p=P[f6];F=np.einsum('tad,tqai->tqdi',p,q['G']);HH=ctx['HH'];H=np.einsum('tad,taij->tdij',p,HH)
 n,lab,_=HJ.unit_normal(F);K=np.einsum('tqd,tdij->tqij',n,H);k=np.stack((K[...,0,0],K[...,1,1],2*K[...,0,1]),-1);w=ctx['ar'][:,None]*q['w']
 v=HJ.assemble_local(ctx,np.einsum('tq,tqcj,tqc->tj',w,q['phi'],k));ang,_,_=HJ.edge_angle(ctx,P,order);j=HJ.edge_dual(ctx,ang,order);b=v+j;m,res=HJ.solve(ctx,'warp',b);eb=float(.5*b@m);Mfield=np.einsum('tqcj,tj->tqc',q['phi'],m[ctx['maps']])
 hh=np.stack((HH[...,0,0],HH[...,1,1],2*HH[...,0,1]),-1);z=np.einsum('tqc,tac->tqa',Mfield,hh)[...,None]*n[:,:,None,:]
 Hs=np.stack((H[...,0,0],H[...,1,1],2*H[...,0,1]),-1);gn=np.einsum('tqc,tdc->tqd',Mfield,Hs);local=np.sum(w[:,:,None,None]*(z+ST.normal_pull(F,n,lab,q['G'],gn)),axis=1)
 gv=np.zeros_like(P);ST.assemble_full(ctx,local,f6,gv);ge=np.zeros_like(P)
 e=ctx['adj'][:,0];tau0=ctx['tau'][e];sides=[]
 for side in ('L','R'):
  ids,NN,GG,em=q['edge'][side];F0=np.einsum('ead,eqai->eqdi',P[f6[ids]],GG);n0,lab0,_=HJ.unit_normal(F0);sides.append((ids,GG,F0,n0,lab0))
 li,LG,LF,ln,ll=sides[0];ri,RGG,RF,rn,rl=sides[1]
 t=np.einsum('eqdi,ei->eqd',LF,tau0);tl=norm(t);t/=tl[...,None];cs=dot(ln,rn);si=dot(t,np.cross(ln,rn));de=cs**2+si**2
 gt=-cs[...,None]*np.cross(ln,rn)/de[...,None];gl=-(cs[...,None]*np.cross(rn,t)-si[...,None]*rn)/de[...,None];gr=-(cs[...,None]*np.cross(t,ln)-si[...,None]*ln)/de[...,None]
 gtv=(gt-t*dot(gt,t)[...,None])/tl[...,None];dl=ST.normal_pull(LF,ln,ll,LG,gl)+np.einsum('eqai,ei,eqd->eqad',LG,tau0,gtv);dr=ST.normal_pull(RF,rn,rl,RGG,gr)
 xx=q['x'];trace=(4-6*xx)[None,:]*m[2*e,None]+(-6+12*xx)[None,:]*m[2*e+1,None];ew=(ctx['el'][e,None]*q['we']*trace)[...,None,None]
 ST.assemble_full(ctx,np.sum(ew*dl,axis=1),f6[li],ge);ST.assemble_full(ctx,np.sum(ew*dr,axis=1),f6[ri],ge)
 return dict(energy=eb,g_volume=gv,g_edge=ge,bv=v,bj=j,m=m,angle_max=float(np.max(abs(ang))),mass_residual=res)
def components(ctx,P,order=16):
 rec,_=RG.integrate(P,ctx['f6'],ctx['inv'],ctx['ar'],2,ctx['C2'],ST.PROP,order,True,True,False)
 b=hcomponents(ctx,P,order);gg=np.zeros_like(P);gg[:,2]=-LAM*ST.G*ctx['mass']
 eg=-LAM*ST.G*float(ctx['mass']@P[:,2]);total=rec['gradient']+b['g_volume']+b['g_edge']+gg
 f=ST.full_energy(ctx,P,LAM,order)
 err=float(np.max(abs(total-f['g'])));ck(err<=1e-11,'independent complete gradient sum')
 ck(abs(f['E']-(rec['energy']+b['energy']+eg))<=1e-14,'independent total energy')
 return dict(E=f['E'],Em=rec['energy'],Eb=b['energy'],Eg=eg,g=total,g_mem=rec['gradient'],g_volume=b['g_volume'],g_edge=b['g_edge'],g_gravity=gg,v=b['bv'],j=b['bj'],m=b['m'],angle_max=b['angle_max'],sum_difference=err)
def component_fd(ctx,P,h,root=False):
 a=components(ctx,P);x=np.arange(P.size,dtype=float).reshape(P.shape)+.5;V=np.sin(x*1.31)+.37*np.cos(x*.77);V/=np.linalg.norm(V);out=[]
 for h0 in (h,h/2):
  plus=P+h0*V;minus=P-h0*V;bp=HJ.fields(ctx,plus,16);bm=HJ.fields(ctx,minus,16)
  ep=RG.integrate(plus,ctx['f6'],ctx['inv'],ctx['ar'],2,ctx['C2'],ST.PROP,16,True,False,False)[0]['energy'];en=RG.integrate(minus,ctx['f6'],ctx['inv'],ctx['ar'],2,ctx['C2'],ST.PROP,16,True,False,False)[0]['energy']
  vals={'g_mem':(ep-en)/(2*h0),'g_volume':float(a['m']@(bp['v']-bm['v'])/(2*h0)),'g_edge':float(a['m']@(bp['j']-bm['j'])/(2*h0)),'g_gravity':-LAM*ST.G*float(ctx['mass']@(plus[:,2]-minus[:,2])/(2*h0))}
  vals['g']=(ST.full_energy(ctx,plus,LAM,grad=False)['E']-ST.full_energy(ctx,minus,LAM,grad=False)['E'])/(2*h0)
  errs={}
  for k,v in vals.items():
   an=float(np.sum(a[k]*V));err=abs(an-v);ck(err<=max(1e-11 if root else 1e-9,1e-6*abs(an)),'component FD '+k);errs[k]=dict(analytic_N=an,fd_N=v,error_N=err)
  out.append(dict(h=h0,components=errs))
 return out
def projection_summary(ctx,a):
 g=a['g'].ravel();Qc=ctx['Qc'];support=Qc@(Qc.T@g);r=g-support;Qn,Qo,Qe,Qao=ctx['Qnew'],ctx['Qold'],ctx['Qextra'],ctx['Qallold']
 def p(U):return U@(U.T@r)
 radial,old,extra,oldall=p(Qn),p(Qo),p(Qe),p(Qao)
 r3=r.reshape(33,5,3);uniform=np.broadcast_to(r3.mean(1,keepdims=True),r3.shape)
 def mag(x):return dict(l2_N=float(np.linalg.norm(x)),inf_N=float(np.max(abs(x))),l2_W=float(np.linalg.norm(x)/W),inf_W=float(np.max(abs(x))/W))
 z=dict(full=mag(r),new_radial=mag(radial),old_radial=mag(old),extra_radial=mag(extra),old_all=mag(oldall),radial_orthogonal=mag(r-radial),width_uniform=mag(uniform),width_deviation=mag(r3-uniform),full_axis_l2=np.linalg.norm(r.reshape(-1,3),axis=0).tolist(),row_sum=r3.sum(1).tolist(),component={})
 for k in ('g_mem','g_volume','g_edge','g_gravity'):
  q=a[k].ravel();free=q-Qc@(Qc.T@q);z['component'][k]={'full_nodal':mag(q),'clamp_free':mag(free),'radial':mag(Qn@(Qn.T@free)),'extra':mag(Qe@(Qe.T@free)),'axis_l2':np.linalg.norm(free.reshape(-1,3),axis=0).tolist()}
 return z,dict(free=r,radial=radial,old_radial=old,extra=extra,support=support)
def root_summary(ctx,a,z):
 proj,raw=projection_summary(ctx,a);sup=raw['support'].reshape(-1,3);fg=np.zeros_like(sup);fg[:,2]=LAM*ST.G*ctx['mass'];force=sup.sum(0);moment=np.cross(z['P'],sup).sum(0);mg=np.cross(z['P'],fg).sum(0)
 err=float(np.linalg.norm(force+fg.sum(0)));me=float(np.linalg.norm(moment+mg));direct_g=z['grad'];pull=ctx['Jf'].T@a['g'].ravel();ge=float(np.max(abs(direct_g-pull)));ee=abs(z['E']-a['E'])
 res=dict(projection=proj,total_weight_N=W,force_support_N=force.tolist(),moment_support_Nm=moment.tolist(),force_gravity_N=fg.sum(0).tolist(),moment_gravity_Nm=mg.tolist(),force_error_N=err,moment_error_Nm=me,
          chart_full_pullback_error=ge,chart_full_energy_error=ee,proxy_angle_rad=a['angle_max'],chart_full_pass=bool(ge<=max(1e-11,1e-6*float(np.max(abs(direct_g)))) and ee<=max(1e-14,2e-8*abs(z['E']))))
 res['radial_pass']=bool(proj['new_radial']['l2_W']<=1e-4 and proj['new_radial']['inf_W']<=1e-5 and res['chart_full_pass'])
 res['full_pass']=bool(proj['full']['l2_W']<=1e-4 and proj['full']['inf_W']<=1e-5)
 res['support_pass']=bool(err<=1e-4*W and me<=1e-4*W*ST.L)
 return res,raw
def q_projected(ctx,z):
 # J constant, use singular inverse in actual represented-node virtual space.
 _,R=np.linalg.qr(ctx['Jf'],mode='reduced');Qm=np.linalg.qr(ctx['Jf'],mode='reduced')[0]
 return Qm@solve_triangular(R.T,z['grad'],lower=True)
def preflight(ctx,old,e,desc):
 r=np.ones(32);P=positions(ctx,r);ck(np.array_equal(P,old['load0.025_last_P']),'old rounded P exact')
 D=exact_d(ctx,r);ck(all(x==y for x,y in zip(D,[vec(z) for z in ctx['base']])),'old exact authoritative directions')
 b=direct(ctx,r);a=components(ctx,P);baseline=e['loads'][0]['root'];ck(abs(b['E']-baseline['E'])<=max(1e-14,2e-8*abs(baseline['E'])),'old actual energy')
 saved=old['load0.025_full_force'];fe=float(np.max(abs(a['g']-saved)));ck(fe<=1e-11,'old complete force byte readback')
 qerr=float(np.max(abs(b['grad']-ctx['Jf'].T@a['g'].ravel())));ck(qerr<=max(1e-11,1e-6*np.max(abs(b['grad']))),'direct radial pullback')
 pr,raw=projection_summary(ctx,a);ck(abs(pr['new_radial']['l2_W']-37.9542316)<=37.9542316e-6,'saved projected force')
 g0=guard(ctx,r,r,P,P);legacy=ST.exact_p1_readback(ctx,P,P)
 # One small G1 positive mode for derivative consistency only, not a solve or accepted state.
 rr=r.copy();rr[1::2]+=np.linspace(-.0001,.0001,N);rr[::2]-=np.linspace(-.0001,.0001,N);p=positions(ctx,rr);gd=guard(ctx,r,rr,P,p);g1_check(exact_d(ctx,rr))
 test=direct(ctx,rr);c=components(ctx,p);err=float(np.max(abs(test['grad']-ctx['Jf'].T@c['g'].ravel())));ck(err<=max(1e-11,1e-6*np.max(abs(test['grad']))),'split-only analytic force')
 # Fixed-angle path even for distinct speeds (exact rational); negative mixed angle chords rejected by G1 predicate.
 neg=[]
 bad=r.copy();bad[3]=0.
 try:guard(ctx,r,bad,P,P)
 except ValueError as ex:neg.append(str(ex))
 else:raise ValueError('invalid nonpositive rho')
 for label,factor in [('short',.90),('long',1.10)]:
  bad=np.full(32,factor)
  try:guard(ctx,r,bad,P,positions(ctx,bad))
  except ValueError as ex:neg.append(label+': '+str(ex))
  else:raise ValueError('invalid radial metric accepted')
 # Parent plan also requires the finite-thickness inequality negative control,
 # even though fixed-angle valid directions cannot realize arbitrary cone flips.
 m=Q(1);Dp=Q(19,20);c=(m*m-Dp*Dp)/(m*m+Dp*Dp);ut=2*Dp/(Q(3,800)*m)
 ck(m*c<=ST.A*ut,'synthetic focal bound rejects (not intersection assertion)')
 neg.append('synthetic focal inequality fails')
 dd=exact_d(ctx,rr);broken=dd.copy();x=broken[2];broken[2]=(x[0],x[1]+Q(1,100))
 try:g1_check(broken)
 except ValueError as ex:neg.append(str(ex))
 else:raise ValueError('invalid angle split')
 # Exact G1 endpoint but mixed angle/speed path violates interior tangent constraint (analytic fixture).
 oldL=(Q(1),Q(0));oldR=(Q(2),Q(0));newL=(Q(0),Q(1));newR=(Q(0),Q(3))
 ck(ST.cross(oldL,oldR)==0 and ST.cross(newL,newR)==0 and ST.cross(ST.mul(ST.add(oldL,newL),Q(1,2)),ST.mul(ST.add(oldR,newR),Q(1,2)))!=0,'mixed-angle chord negative')
 # Width/angle invariant preflight work including nonzero actual edge derivative in an off-G1 perturbation.
 comps=component_fd(ctx,P,1e-8);sharp=component_fd(ctx,HJ.fold(ctx['r'],.3,True),1e-8)
 q16=direct(ctx,r,16);q8=direct(ctx,r,8);ck(abs(q16['E']-q8['E'])<=max(1e-14,2e-8*abs(q16['E'])) and np.max(abs(q16['grad']-q8['grad']))<=max(1e-11,1e-6*np.max(abs(q16['grad']))),'direct order')
 # Verify exact common basis and stored clamp configuration.
 ck(np.max(abs(ctx['clamp']@P.ravel()-ctx['clamp_target']))<=1e-12,'start clamp')
 cmp=ST.cmp_preflight()
 return dict(old_geometry_exact=True,baseline_energy_error=abs(b['E']-baseline['E']),full_force_max_difference=fe,pullback_error=qerr,old_projection=pr,initial_guard=g0,old_exact=legacy,positive_G1_test=gd,split_test_pullback_error=err,negative=neg,component_FD_C1=comps,component_FD_nonzero_edge=sharp,comparator_controls=cmp),b,a
def scale(ctx,r):return ctx['split_chol'].T@(r-1.)
def unscale(ctx,z):return 1+solve_triangular(ctx['split_chol'].T,z,lower=False)
def scaled_g(ctx,g):return solve_triangular(ctx['split_chol'],g/E0,lower=True)
def scalar_summary(a):return {k:v for k,v in a.items() if k not in ('rho','d','P','grad','grad_mem','grad_bend','grad_grav','b','m')}
def opt(ctx,cur,deadline,counts,raw,records):
 z=scale(ctx,cur['rho']);hist=[];counts['eval']=1;records.append(dict(kind='start',**scalar_summary(cur)))
 while True:
  rr=q_projected(ctx,cur)
  if norm(rr)<=1e-4*W and np.max(abs(rr))<=1e-5*W:return cur,'radial root'
  if counts['accepted']>=32 or counts['eval']>=64 or time.monotonic()>=deadline:return cur,'cap'
  gz=scaled_g(ctx,cur['grad']);p=ST.two_loop(gz,hist);dp=float(gz@p)
  if not np.isfinite(dp) or dp>=0:return cur,'non-descent'
  accepted=False
  for cut in range(13):
   if counts['eval']>=64 or time.monotonic()>=deadline:return cur,'cap'
   a=2.**(-cut);zn=z+a*p;rn=unscale(ctx,zn);counts['eval']+=1;rec=dict(kind='trial',step=a,eval=counts['eval'],accepted=False);raw[f"eval{counts['eval']}_rho"]=rn.copy()
   try:
    pp=positions(ctx,rn);rec['guard']=guard(ctx,cur['rho'],rn,cur['P'],pp);nxt=direct(ctx,rn);rec.update(scalar_summary(nxt));rec['radial_l2_W']=float(norm(q_projected(ctx,nxt))/W)
   except ValueError as ex:rec['why']=str(ex);records.append(rec);continue
   if not nxt['E']/E0<=cur['E']/E0+1e-4*a*dp or not nxt['E']<cur['E']:
    rec['why']='Armijo/no representable decrease';records.append(rec);continue
   try:rec['legacy_exact']=ST.exact_p1_readback(ctx,cur['P'],nxt['P'])
   except ValueError as ex:rec['why']=str(ex);records.append(rec);continue
   ss=zn-z;yy=scaled_g(ctx,nxt['grad'])-gz;sy=float(ss@yy);pair=sy>64*np.finfo(float).eps*np.linalg.norm(ss)*np.linalg.norm(yy)
   if pair:hist.append((ss,yy,1/sy));hist=hist[-5:]
   rec['secant_pair']=bool(pair);rec['accepted']=True;records.append(rec);counts['accepted']+=1
   raw[f"accepted{counts['accepted']}_rho"]=rn.copy();raw[f"accepted{counts['accepted']}_P"]=nxt['P'];cur=nxt;z=zn;accepted=True;break
  if not accepted:return cur,'line search exhausted'
def curve(ctx,rho):
 d=d_numeric(ctx,rho);ss=np.linspace(0.,ST.L,257);i=np.minimum(N-1,np.searchsorted(ctx['s'],ss,side='right')-1);h=ctx['h'][i];u=(ss-ctx['s'][i])/h
 base=(ctx['Tsplit']@d)[::2][i];p=base+h[:,None]*(u[:,None]*d[2*i]+.5*u[:,None]**2*(d[2*i+1]-d[2*i]));dv=(1-u[:,None])*d[2*i]+u[:,None]*d[2*i+1]
 return p,np.arctan2(dv[:,1],dv[:,0])
def refcompare(ctx,z,rr,old,e):
 ca=old['load0.025_BVP'];cb=old['load0.025_shoot'];ck(np.max(abs(ca[2:]-cb[2:]))<=1e-8,'old reference agreement')
 ref=e['loads'][0]['reference']['metrics'];p,th=curve(ctx,z['rho']);truth=ca[2:].T;err=float(np.max(norm(p-truth)));tiperr=abs(p[-1,1]-truth[-1,1]);moment=norm(np.array(rr['moment_support_Nm']));me=abs(moment-abs(ref['clamp_moment_Nm']))/abs(ref['clamp_moment_Nm'])
 arc=z['area']/ST.B
 return dict(max_curve_error_m=err,tip_sag_error_m=float(tiperr),actual_tip=p[-1].tolist(),reference_tip=truth[-1].tolist(),actual_arc_m=arc,reference_arc_m=ref['arc_m'],moment_error_rel=float(me),curve_pass=bool(err<=.005*ST.L and tiperr<=max(.0001,.02*abs(truth[-1,1])) and abs(arc-ref['arc_m'])<=.02*ST.L),moment_pass=bool(me<=.02)),p,th
def stable(ctx,z,deadline):
 zz=scale(ctx,z['rho']);Hs=[];count=0
 for h in (2**-17,2**-18):
  A=np.empty((32,32))
  for i in range(32):
   ck(time.monotonic()<deadline,'radial stability cap')
   a=np.zeros(32);a[i]=h;r=[]
   for sign in (1,-1):
    rn=unscale(ctx,zz+sign*a);p=positions(ctx,rn);guard(ctx,z['rho'],rn,z['P'],p);r.append(scaled_g(ctx,direct(ctx,rn)['grad']));count+=1
   A[:,i]=(r[0]-r[1])/(2*h)
  Hs.append(A)
 sym=max(np.linalg.norm(A-A.T,2)/max(1e-30,np.linalg.norm(A,2)) for A in Hs);sv=np.linalg.eigvalsh((Hs[1]+Hs[1].T)/2);er=np.linalg.norm(Hs[0]-Hs[1],2);lim=4*er+64*np.finfo(float).eps*np.linalg.norm(Hs[1],2)
 return dict(count=count,symmetry_rel=float(sym),min_eig=float(sv[0]),max_eig=float(sv[-1]),difference=float(er),margin=float(lim),passed=bool(sym<=1e-5 and sv[0]>lim)),Hs
def dump_comps(raw,key,a,rr):
 for k in ('g','g_mem','g_volume','g_edge','g_gravity','v','j','m'):raw[key+'_'+k]=a[k]
 for k,v in rr.items():raw[key+'_'+k]=v
def run():
 start=time.monotonic();deadline=start+56.;cpu=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False);ev=dict(scope='fixed-angle G1 split radial at old lambda .025 only',source_sha=sha(HERE/'split.py'),plan_sha=sha(HERE/'PLAN.md'),status='HOLD',actual_solve_started=False,trials=[]);raw={};count={'eval':0,'accepted':0}
 try:
  ev['frozen']={k:sha(ROOT/k) for k in FROZEN};ck(ev['frozen']==FROZEN,'frozen source')
  ck(sha(COMMON)=='524c7676c0f4e6811745a4b73d26036e043979214b35b3beec2b7797ef87d44b','common comparator')
  old=np.load(OLD/'actual/arrays.npz',allow_pickle=False);e=json.loads((OLD/'actual/evidence.json').read_text());ck(e['preflight_passed'] and e['loads'][0]['lambda_g']==LAM and len(e['loads'])==1 and e['loads'][0]['residual']['reduced_pass'] and not e['loads'][0]['residual']['full_clamp_pass'],'old state scope')
  ctx,desc=setup(old);ev['setup']=desc;print('SETUP_READY',flush=True)
  check,b0,a0=preflight(ctx,old,e,desc);ev['preflight']=check;ev['preflight_passed']=True;ev['initial_state']=scalar_summary(b0)
  r0,j0=root_summary(ctx,a0,b0);ev['baseline']=r0;dump_comps(raw,'baseline',a0,j0)
  for k in ('r','f3','f6','s','base','P0','Tsplit','Jsplit','Qnew','Qold','Qextra','Qallold','clamp','clamp_target','mass'):raw[k]=ctx[k]
  raw['old_d']=ctx['d0'];raw['old_ref_BVP']=old['load0.025_BVP'];raw['old_ref_shoot']=old['load0.025_shoot']
  print('PREFLIGHT_PASS',flush=True);ev['actual_solve_started']=True
  final,why=opt(ctx,b0,deadline,count,raw,ev['trials']);ev['optimizer_reason']=why;ev['last']=scalar_summary(final)
  for k in ('rho','d','P','grad','grad_mem','grad_bend','grad_grav','b','m'):raw['last_'+k]=final[k]
  ev['last_guard']=guard(ctx,final['rho'],final['rho'],final['P'],final['P'])
  a=components(ctx,final['P']);rr,ra=root_summary(ctx,a,final);ev['residual']=rr;dump_comps(raw,'last',a,ra)
  ref,p,th=refcompare(ctx,final,rr,old,e);ev['reference']=ref;raw['curve']=p;raw['theta']=th
  print('FINAL',why,rr['projection']['new_radial']['l2_W'],rr['projection']['full']['l2_W'],flush=True)
  if why=='radial root' and rr['radial_pass']:
   ev['root_component_FD']=component_fd(ctx,final['P'],1e-9,True)
   q8=components(ctx,final['P'],8);ge=float(np.max(abs(q8['g']-a['g'])));ee=abs(q8['E']-a['E']);ck(ge<=max(1e-11,1e-6*np.max(abs(a['g']))) and ee<=max(1e-14,2e-8*abs(a['E'])),'root quad comparison')
   ev['root_quad']=dict(force_error_N=ge,energy_error_J=ee)
   stab,Hs=stable(ctx,final,deadline);ev['stability']=stab;raw['H1']=Hs[0];raw['H2']=Hs[1]
   passes=rr['full_pass'] and rr['support_pass'] and ref['curve_pass'] and ref['moment_pass'] and stab['passed'] and final['E']<b0['E']
   if passes:ev['status']='conditional fixed-angle numerical pass; general free stability HOLD'
   else:ev['stop_reason']='full residual/support/reference/stability HOLD'
  else:ev['stop_reason']='radial restricted root HOLD'
 except Exception as ex:
  ev['error']=type(ex).__name__+': '+str(ex)
 ev['counts']=count;ev['wall_s']=time.monotonic()-start;ev['cpu_s']=time.process_time()-cpu;ev['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 np.savez(out/'arrays.npz',**raw);ev['arrays_sha']=sha(out/'arrays.npz');(out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n');print(ev['status'],ev.get('error'),ev.get('stop_reason'),ev['wall_s'],flush=True)
if __name__=='__main__':run()
