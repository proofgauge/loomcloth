"""One restricted C1 P2 strip equilibrium test. No general cloth solver."""
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
import math,time,json,hashlib,resource
import numpy as np
from scipy.linalg import cholesky,solve_triangular
import regge as RG
import hhj as HJ
import face_exact as FX
import elastica as EL
from f4_unit import YW,YF,GS,BW,BF,SIGMA
from research_preflight import compare_numeric
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;COMMON=HERE.parents[2]/'research-common-preflight-private-20261225'/'research_preflight.py'
PLAN='fb59d8e9aa7894f6d09605d5a59a98fb5b922e6ceaccb5dcf01c4cb9a7da9247'
FROZEN={
'f4-c1-strip-equilibrium/PLAN.md':PLAN,
'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'material-f4-surrogate/f4_gradient.py':'1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f',
'f4-elastica-strip/elastica.py':'7d9ffe7584ea47039fd2f566e97ed2339a52d3ffa8ae9516c3d4464256dae086',
'f4-elastica-strip/actual/curves.npz':'8bff6772093c90d790a54cb664461aa66e7357191e946633926af2efaa3f73f9',
'f4-regge-projection/regge.py':'d41dea5e67a395260fbbe14cf7dd881ac6e77983592696206eb75d4c8f7c133f',
'f4-regge-projection/actual/evidence.json':'e2b89fb37a750ed241446f2c3b3f4e51d3cedb32d8701eb053bbb9e485bcc158',
'f4-hhj-curvature/hhj.py':'70a3779e57b42473ec2135c7214d2c5d63b976090d8e5d0c7d89b220fb378662',
'f4-hhj-curvature/actual/evidence.json':'0202e9aa0901390096b56863201be15fe1b45e646c9d9a0b678c75f5739d1509',
'face-invariant-certificate/face_exact.py':'0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57',
'cusick-ptc/actual-n5/evidence.json':'34432ad915dd4217dd46bd4d9ce2c8bc7ad34712ad40a8436c6a5327ec92938c'}
N=16;L=.06;B=.005;A0=L*B;G=9.81;D=.5*math.sqrt(BW*BF);PROP=(YW,YF,BW,BF);W0=SIGMA*A0*G;E0=BW*B/L
LOW=max(Q(.92),Q(23,25));HIGH=min(Q(1.08),Q(27,25));TLO=max(Q(.98),Q(49,50));THI=min(Q(1.02),Q(51,50));A=Q(439,2_000_000);MARGIN=max(Q(.000440),Q(44,100000));STEP=min(Q(.0125),Q(1,80))
def ck(x,m):
 if not bool(x):raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dot(a,b):return np.sum(a*b,axis=-1)
def norm(a):return np.linalg.norm(a,axis=-1)
def ff(a):return Q(float(a))
def vec(a):return tuple(ff(v) for v in a)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def add(a,b):return tuple(x+y for x,y in zip(a,b))
def mul(a,t):return tuple(x*t for x in a)
def dotq(a,b):return sum((x*y for x,y in zip(a,b)),Q(0))
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def normq(a):return dotq(a,a)
def orient(a,b,c):return cross(sub(b,a),sub(c,a))
def segdist(p,a,b):
 ab=sub(b,a);den=normq(ab)
 if den==0:return normq(sub(p,a))
 t=min(Q(1),max(Q(0),dotq(sub(p,a),ab)/den));return normq(sub(p,add(a,mul(ab,t))))
def onseg(a,b,p):return orient(a,b,p)==0 and all(min(x,y)<=z<=max(x,y) for x,y,z in zip(a,b,p))
def hit(a,b,c,d):
 o=[orient(a,b,c),orient(a,b,d),orient(c,d,a),orient(c,d,b)]
 if o[0]*o[1]<0 and o[2]*o[3]<0:return True
 return any((onseg(a,b,c),onseg(a,b,d),onseg(c,d,a),onseg(c,d,b)))
def inside(p,t):
 z=[orient(t[i],t[(i+1)%3],p) for i in range(3)]
 return min(z)>=0 or max(z)<=0
def tridist(a,b):
 if any(inside(p,b) for p in a) or any(inside(p,a) for p in b):return Q(0)
 if any(hit(a[i],a[(i+1)%3],b[j],b[(j+1)%3]) for i in range(3) for j in range(3)):return Q(0)
 return min([segdist(p,b[i],b[(i+1)%3]) for p in a for i in range(3)]+[segdist(p,a[i],a[(i+1)%3]) for p in b for i in range(3)])
def convex_minmax(points):
 p=sorted(set(points))
 if len(p)==1:return normq(p[0]),normq(p[0])
 def half(x):
  h=[]
  for t in x:
   while len(h)>1 and orient(h[-2],h[-1],t)<=0:h.pop()
   h.append(t)
  return h
 hull=half(p)[:-1]+half(p[::-1])[:-1];o=(Q(0),Q(0))
 mn=Q(0) if len(hull)>2 and all(orient(hull[i],hull[(i+1)%len(hull)],o)>=0 for i in range(len(hull))) else min(segdist(o,hull[i],hull[(i+1)%len(hull)]) for i in range(len(hull)))
 return mn,max(normq(z) for z in p)
def nsqrt(q):return FX.sqrt_enclosure(q,bits=160)
def recordcmp(a,b,n):
 for z in (a,b):
  ck(type(z) is dict and set(z)=={'label','energy','gradient'} and type(z['label']) is str and z['label']=='strip','record schema')
  compare_numeric(z['energy'],0.,shape=(),atol=1e10,rtol=0.)
  ck(float(z['energy'])>=0,'negative component energy')
 e=compare_numeric(a['energy'],b['energy'],shape=(),atol=1e-14,rtol=2e-8)
 g=compare_numeric(a['gradient'],b['gradient'],shape=(n,),atol=1e-11,rtol=1e-6)
 ck(e.passed and g.passed,'independent component compare');return e.error,g.error
def cmp_preflight():
 a=dict(label='strip',energy=.02,gradient=[1.,2.]);b={**a,'gradient':np.array([1.,2.])};recordcmp(a,b,2);bad=[]
 for z in [{**a,'energy':True},{**a,'energy':-1.},{**a,'energy':math.inf},{**a,'energy':math.nan},{**a,'label':0},{**a,'extra':1},{'label':'strip','energy':.02},
           {**a,'gradient':[[1.,2.]]},{**a,'gradient':[True,2.]},{**a,'gradient':np.array([1.,2.],complex)},{**a,'gradient':np.ma.array([1.,2.])},
           {**a,'gradient':[1.,np.nan]},{**a,'gradient':[1.]},{**a,'gradient':[1.,2.1]},{**a,'energy':.021}]:
  try:recordcmp(a,z,2)
  except ValueError as e:bad.append(str(e))
  else:raise ValueError('bad comparator accepted')
 return len(bad)
def ref_pair_gap(ctx):
 f=ctx['f3'];r=[vec(v) for v in ctx['r']];tri=[[r[i] for i in z] for z in f];counts=Counter();minsq=None;pair=None
 for i in range(len(f)):
  for j in range(i):
   k=len(set(f[i])&set(f[j]));counts[k]+=1
   if k:continue
   x=tridist(tri[i],tri[j]);ck(x>0,'nonincident reference overlap')
   if minsq is None or x<minsq:minsq=x;pair=(i,j)
 ck(counts[0]>0 and sum(counts.values())==len(f)*(len(f)-1)//2,'reference pair count')
 return minsq,dict(counts={str(k):v for k,v in counts.items()},min_squared=str(minsq),minimum_m=float(nsqrt(minsq)[0]),pair=pair)
def setup():
 ctx,desc=HJ.setup(N,False);r=ctx['r'];s=r[0::10,0]; # actual 17 longitudinal corner rows
 ck(len(s)==N+1 and np.all(np.diff(s)>0),'fixed knot count')
 h=np.diff(s);sQ=list(map(ff,s));hQ=[b-a for a,b in zip(sQ,sQ[1:])]
 ck(np.array_equal(r[:,0].reshape(-1,5)[:,0],r[0::5,0]),'row grid')
 # Integrated derivative basis at each of the 33 longitudinal half-grid nodes.
 T=np.zeros((2*N+1,N+1));TQ=[]
 for j in range(2*N+1):
  i=min(N-1,j//2);u=Q(j-2*i,2);coeff=[Q(0)]*(N+1)
  for k in range(i):coeff[k]+=hQ[k]/2;coeff[k+1]+=hQ[k]/2
  coeff[i]+=hQ[i]*(u-u*u/2);coeff[i+1]+=hQ[i]*u*u/2
  TQ.append(coeff);T[j]=[float(a) for a in coeff]
 # exact area weights for static consistent P2 basis.
 mass=np.zeros(len(r));np.add.at(mass,ctx['f6'][:,3:].ravel(),np.repeat(ctx['ar']*SIGMA/3,3))
 ck(abs(mass.sum()-SIGMA*A0)<=1e-16,'area mass')
 # Clamp rows: boundary 5 nodes xyz and z_s at two endpoints of each incident boundary face.
 rows=[];target=[]
 for i in np.flatnonzero(r[:,0]==s[0]):
  for z in range(3):
   a=np.zeros((len(r),3));a[i,z]=1.;rows.append(a.ravel());target.append(r[i,z] if z<2 else 0.)
 for t,face in enumerate(ctx['f3']):
  local=np.flatnonzero(r[face,0]==s[0])
  if len(local)==2:
   for v in local:
    g=RG.basis(RG.U6[v:v+1],2)[1][0]@ctx['inv'][t];a=np.zeros((len(r),3));a[ctx['f6'][t],2]=g[:,0];rows.append(a.ravel());target.append(0.)
 C=np.asarray(rows);tar=np.array(target);rowscale=np.linalg.norm(C,axis=1);C=C/rowscale[:,None];tar=tar/rowscale
 _,sv,V=np.linalg.svd(C,full_matrices=False);rank=int(np.sum(sv>sv[0]*1e-10));ck(C.shape[0]==19 and 17<=rank<=19,'clamp rank');Qc=V[:rank].T;ck(np.max(np.abs(C-(C@Qc)@Qc.T))<=1e-10,'full clamp row space')
 Kr=np.zeros((17,17));Kt=np.zeros((17,17))
 for i,hi in enumerate(h):
  Kr[i:i+2,i:i+2]+=YW*B*hi*np.array([[2,1],[1,2]])/6
  Kt[i:i+2,i:i+2]+=BW*B/hi*np.array([[1,-1],[-1,1]])
 K=np.zeros((33,33));K[:17,:17]=Kr;K[17:,17:]=Kt[1:,1:];K/=E0;chol=cholesky(K,lower=True)
 # Direct analytic chart field material interpolation weights per triangle/quadrature.
 aux={}
 f3=ctx['f3'];f=ctx['f6'];ci=np.searchsorted(s,np.min(r[f3,0],axis=1),side='right')-1;ck(np.all((ci>=0)&(ci<N)),'cell labels')
 for order in (8,16):
  uv,w=RG.triangle_quad(order);l=RG.basis(uv,1)[0];ss=np.einsum('qa,ta->tq',l,r[f3,0]);u=(ss-s[ci,None])/h[ci,None]
  anc=np.einsum('qa,ta->tq',RG.basis(RG.U6,1)[0],r[f3,0]);ua=(anc-s[ci,None])/h[ci,None]
  aux[order]=dict(u=u,ua=ua,p=RG.pol(uv,2),w=ctx['ar'][:,None]*w,ci=ci)
 minq,dist=ref_pair_gap(ctx)
 ref=np.column_stack((r,np.zeros(len(r))));ctx.update(s=s,sQ=sQ,h=h,hQ=hQ,T=T,TQ=TQ,mass=mass,clamp=C,clamp_target=tar,Qc=Qc,chol=chol,aux=aux,minq=minq,dist=dist,ref=ref)
 return ctx,dict(hhj=desc,clamp_rank=rank,reference_distance=dist,static_mass_kg=float(mass.sum()),weight_full_N=W0,scaling_cond=float(np.linalg.cond(K)))
def d_from_q(q):
 ck(type(q) is np.ndarray and q.shape==(33,) and np.isfinite(q).all() and np.all(q[:17]>0),'polar shape')
 th=np.r_[0.,q[17:]];d=q[:17,None]*np.stack((np.cos(th),np.sin(th)),axis=-1)
 return d
def nodes(ctx,d):
 v=ctx['T']@d;P=np.column_stack((np.repeat(v[:,0],5),ctx['r'][:,1],np.repeat(v[:,1],5)))
 return P
def q_jac(ctx,q):
 th=np.r_[0.,q[17:]];dJ=np.zeros((17,2,33))
 for i in range(17):
  dJ[i,:,i]=[math.cos(th[i]),math.sin(th[i])]
  if i:dJ[i,:,16+i]=q[i]*np.array([-math.sin(th[i]),math.cos(th[i])])
 V=np.einsum('ji,ikn->jkn',ctx['T'],dJ);P=np.zeros((len(ctx['r']),3,33));P[:,0]=np.repeat(V[:,0],5,axis=0);P[:,2]=np.repeat(V[:,1],5,axis=0)
 return P,dJ
def exact_error(ctx,d,P):
 D=[vec(x) for x in d];mx=Q(0)
 for j,c in enumerate(ctx['TQ']):
  x=(sum((q*t[0] for q,t in zip(c,D)),Q(0)),sum((q*t[1] for q,t in zip(c,D)),Q(0)))
  for k in range(5):
   p=P[5*j+k];ck(ff(p[1])==ff(ctx['r'][5*j+k,1]),'transverse coordinate')
   mx=max(mx,abs(x[0]-ff(p[0]))+abs(x[1]-ff(p[2])))
 return mx*6
def projected_temporal_bound(ctx,D0,D1):
 # exact shape polynomial in alpha; conservative double field interval as prior Regge diagnostic.
 ee=[];s=ctx['aux'][8];ci=s['ci'];u=s['ua']
 for a in (0.,.5,1.):
  d=(1-a)*D0+a*D1;da=(1-u[...,None])*d[ci,None]+u[...,None]*d[ci+1,None];E=np.zeros((*u.shape,3));E[:,:,0]=.5*(dot(da,da)-1)
  co=RG.projection(E,ctx['C2']);ee.append(RG.evaluate_poly(co,RG.U6[:3],2))
 B=[ee[0],2*ee[1]-.5*(ee[0]+ee[2]),ee[2]];B=2*np.stack(B);B[...,:2]+=1.;lo=B.min(axis=(0,2))-1e-12;hi=B.max(axis=(0,2))+1e-12;mx=np.maximum(abs(lo[:,2]),abs(hi[:,2]));det=lo[:,0]*lo[:,1]-mx*mx
 ck(np.all(det>0) and np.all(lo[:,:2]>=float(LOW**2)) and np.all(hi[:,:2]<=float(HIGH**2)) and np.all(mx/np.sqrt(lo[:,0]*lo[:,1])<=math.sin(math.radians(8))), 'projected temporal metric interval')
 return dict(min_det=float(det.min()),min_length=float(np.sqrt(lo[:,:2].min())),max_length=float(np.sqrt(hi[:,:2].max())))
def guard(ctx,d0,d1,p0,p1):
 D0,D1=[list(map(vec,d)) for d in [d0,d1]];h=ctx['hQ'];ell=sum(h);m=min(x[0] for x in D0+D1);dz=max(abs(x[1]) for x in D0+D1);ck(m>dz>=0,'exact tangent cone')
 c=(m*m-dz*dz)/(m*m+dz*dz);u=max(sum(abs(y) for y in sub(D[i+1],D[i]))/(h[i]*m) for D in [D0,D1] for i in range(N));tc=m*c-A*u;ck(tc>0,'finite thickness tube injectivity')
 clo=Q(0);chi=Q(0);mn=Q(10);mx=Q(0)
 for i in range(N):
  lo,hi=convex_minmax([D0[i],D0[i+1],D1[i],D1[i+1]])
  ck(lo>=LOW**2 and hi<=HIGH**2,'curved convex metric')
  clo+=h[i]*nsqrt(lo)[0];chi+=h[i]*nsqrt(hi)[1];mn=min(mn,lo);mx=max(mx,hi)
 ck(clo>=TLO*ell and chi<=THI*ell,'curved continuous total area')
 pE=[exact_error(ctx,d,p) for d,p in ((d0,p0),(d1,p1))]
 gap=nsqrt(ctx['minq'])[0]*min(Q(1),m*c)
 ck(gap>=MARGIN and gap-2*A>0 and gap-2*max(pE)>=MARGIN,'curved/rounded midsurface nonincident distance')
 # Actual binary P1 node separability verified, including original exact t coordinates.
 Z=[]
 for p in (p0,p1):
  pp=p.reshape(2*N+1,5,3);rr=ctx['r'].reshape(2*N+1,5,2)
  ck(np.array_equal(pp[:,:,0],np.broadcast_to(pp[:,0:1,0],pp[:,:,0].shape)) and np.array_equal(pp[:,:,2],np.broadcast_to(pp[:,0:1,2],pp[:,:,2].shape)) and np.array_equal(pp[:,:,1],rr[:,:,1]),'rounded P1 separability')
  Z.append([vec([p[10*i,0],p[10*i,2]]) for i in range(N+1)])
 pl=Q(0);pu=Q(0);mincx=Q(10);edge_min=Q(10);edge_max=Q(0)
 for i in range(N):
  x=mul(sub(Z[0][i+1],Z[0][i]),1/h[i]);y=mul(sub(Z[1][i+1],Z[1][i]),1/h[i]);a,b=convex_minmax([x,y])
  ck(a>=LOW**2 and b<=HIGH**2,'actual P1 exact chord edge/face')
  edge_min=min(edge_min,a);edge_max=max(edge_max,b);pl+=h[i]*nsqrt(a)[0];pu+=h[i]*nsqrt(b)[1];mincx=min(mincx,x[0],y[0])
 ck(pl>=TLO*ell and pu<=THI*ell,'actual P1 chord total area')
 p1gap=nsqrt(ctx['minq'])[0]*min(Q(1),mincx);ck(p1gap>=MARGIN,'actual P1 graph/clearance')
 step=max(normq(sub(vec(x),vec(y))) for x,y in zip(p0,p1));ck(step<=STEP**2,'legacy step')
 proj=projected_temporal_bound(ctx,d0,d1)
 return dict(tube_margin=float(tc),m=float(m),Dp=float(dz),c=float(c),Utheta=float(u),curve_min_length=float(nsqrt(mn)[0]),curve_max_length=float(nsqrt(mx)[1]),curve_total=[float(clo/ell),float(chi/ell)],nonincident_lower=float(gap),rounded_proxy_error=float(max(pE)),rounded_proxy_gap_lower=float(gap-2*max(pE)),p1_gap_lower=float(p1gap),p1_total=[float(pl/ell),float(pu/ell)],p1_edge_face=[float(nsqrt(edge_min)[0]),float(nsqrt(edge_max)[1])],step_m=float(nsqrt(step)[1]),projected=proj)
def exact_p1_readback(ctx,p0,p1):
 # Independent exact legacy verifier at accepted roots.
 fs=[FX.certify_face(ctx['ref'][f],p0[f],p1[f]) for f in ctx['f3']];ck(all(x.status=='PASS' for x in fs),'legacy face certificate readback')
 lo,hi=None,None
 st,lo,hi=FX.certify_total_endpoint(ctx['ref'],p1,ctx['f3']);ck(st=='PASS','legacy total endpoint')
 rr=ctx['ref'][ctx['f3']];a=[]
 for k in range(3):
  u=rr[:,(k+1)%3]-rr[:,k];v=rr[:,(k+2)%3]-rr[:,k];a.extend(np.degrees(np.arccos(np.clip(dot(u,v)/(norm(u)*norm(v)),-1,1))).tolist())
 ck(min(a)>=20,'old aspect')
 return dict(face_status='PASS',count=len(fs),total_bounds=[float(lo),float(hi)],min_rest_angle_deg=min(a))
def direct(ctx,q,lam,order=16):
 d=d_from_q(q);P=nodes(ctx,d);aux=ctx['aux'][order];ci=aux['ci'];u=aux['u'];ua=aux['ua'];w=aux['w'];cp=ctx['quad'][order];C2=ctx['C2']
 # Exact slope-authoritative geometry evaluated in float arithmetic (not fitted P2 positions).
 da=(1-ua[...,None])*d[ci,None]+ua[...,None]*d[ci+1,None];E=np.zeros((*ua.shape,3));E[...,0]=.5*(dot(da,da)-1)
 coef=RG.projection(E,C2);e=np.einsum('qp,tpc->tqc',aux['p'],coef.reshape(len(ci),3,3))
 den,j,strn,jac=RG.energy_der(e,PROP);em=float(np.sum(w*den));cg=np.einsum('tq,tqc,qp->tpc',w,j,aux['p']).reshape(len(ci),-1)
 ag=np.einsum('tij,ti->tj',C2,cg).reshape(len(ci),6,3)
 gv=np.zeros_like(d)
 for i,f in enumerate((1-ua,ua)):
  local=np.sum(ag[...,0,None]*da*f[...,None],axis=1);np.add.at(gv,ci+i,local)
 dr=(1-u[...,None])*d[ci,None]+u[...,None]*d[ci+1,None];dp=(d[ci+1]-d[ci])/ctx['h'][ci,None];dl=norm(dr);ck(np.all(dl>0),'actual chart tangent')
 cr=dr[...,0]*dp[:,None,1]-dr[...,1]*dp[:,None,0];ks=cr/dl
 # Volume-only b for exact C1 chart. Full derivative below independently includes edge angle.
 local=np.einsum('tq,tqj,tq->tj',w,cp['phi'][:,:,0,:],ks);b=HJ.assemble_local(ctx,local);m,res=HJ.solve(ctx,'warp',b);eb=float(.5*b@m)
 ms=np.einsum('tqj,tj->tq',cp['phi'][:,:,0,:],m[ctx['maps']])
 dK_d=np.stack((np.broadcast_to(dp[:,1,None],dl.shape),np.broadcast_to(-dp[:,0,None],dl.shape)),-1)/dl[...,None]-cr[...,None]*dr/dl[...,None]**3
 dK_dp=np.stack((-dr[...,1],dr[...,0]),-1)/dl[...,None]
 for i,f in enumerate((1-u,u)):
  gg=dK_d*f[...,None]+dK_dp*((-1 if i==0 else 1)/ctx['h'][ci])[:,None,None]
  np.add.at(gv,ci+i,np.sum(w[...,None]*ms[...,None]*gg,axis=1))
 gg=np.zeros_like(P);gg[:,2]=-lam*G*ctx['mass'];eg=-lam*G*float(ctx['mass']@P[:,2]);gv[:,1]+=ctx['T'].T@(-lam*G*ctx['mass'].reshape(-1,5).sum(1))
 J,dJ=q_jac(ctx,q);grad=np.einsum('ik,ikn->n',gv,dJ);rawden=.5*YW*(dl-1)**2;raw=float(np.sum(w*rawden));area=float(np.sum(w*dl))
 return dict(E=em+eb+eg,Em=em,Eb=eb,Eg=eg,raw_membrane=raw,area=area,q=q.copy(),d=d,P=P,grad=grad,J=J,coeff=m,b=b,mass_residual=res)
def normal_pull(F,n,lab,G,gn):
 co=(gn-n*dot(n,gn)[...,None])/lab[...,None]
 gs=np.cross(F[...,1],co);gt=np.cross(co,F[...,0])
 return G[...,0,None]*gs[...,None,:]+G[...,1,None]*gt[...,None,:]
def assemble_full(ctx,local,ids,dst):
 for a in range(ids.shape[1]):np.add.at(dst,ids[:,a],local[:,a])
def full_hhj(ctx,P,order):
 q=ctx['quad'][order];f6=ctx['f6'];p=P[f6];F=np.einsum('tad,tqai->tqdi',p,q['G']);HH=ctx['HH'];H=np.einsum('tad,taij->tdij',p,HH)
 n,lab,_=HJ.unit_normal(F);K=np.einsum('tqd,tdij->tqij',n,H);k=np.stack((K[...,0,0],K[...,1,1],2*K[...,0,1]),-1);w=ctx['ar'][:,None]*q['w']
 v=HJ.assemble_local(ctx,np.einsum('tq,tqcj,tqc->tj',w,q['phi'],k));ang,_,info=HJ.edge_angle(ctx,P,order);j=HJ.edge_dual(ctx,ang,order);b=v+j;m,res=HJ.solve(ctx,'warp',b);eng=float(.5*b@m)
 Mfield=np.einsum('tqcj,tj->tqc',q['phi'],m[ctx['maps']]);hh=np.stack((HH[...,0,0],HH[...,1,1],2*HH[...,0,1]),-1)
 gz=np.einsum('tqc,tac->tqa',Mfield,hh)[...,None]*n[:,:,None,:]
 uH=np.stack((H[...,0,0],H[...,1,1],2*H[...,0,1]),-1);gn=np.einsum('tqc,tdc->tqd',Mfield,uH)
 local=np.sum(w[:,:,None,None]*(gz+normal_pull(F,n,lab,q['G'],gn)),axis=1);out=np.zeros_like(P);assemble_full(ctx,local,f6,out)
 # Full off-C1 edge adjoint, including n_L/n_R and common tangent derivatives.
 e=ctx['adj'][:,0];tau0=ctx['tau'][e];sides=[]
 for side in ('L','R'):
  ids,NN,GG,em=q['edge'][side];F0=np.einsum('ead,eqai->eqdi',P[f6[ids]],GG);n0,lab0,_=HJ.unit_normal(F0);sides.append((ids,GG,F0,n0,lab0))
 li,LG,LF,ln,ll=sides[0];ri,RGG,RF,rn,rl=sides[1]
 tv=np.einsum('eqdi,ei->eqd',LF,tau0);tl=norm(tv);tv/=tl[...,None];cs=dot(ln,rn);si=dot(tv,np.cross(ln,rn));den=cs**2+si**2
 gt=-cs[...,None]*np.cross(ln,rn)/den[...,None]
 gl=-(cs[...,None]*np.cross(rn,tv)-si[...,None]*rn)/den[...,None]
 gr=-(cs[...,None]*np.cross(tv,ln)-si[...,None]*ln)/den[...,None]
 gtv=(gt-tv*dot(gt,tv)[...,None])/tl[...,None]
 dl=normal_pull(LF,ln,ll,LG,gl)+np.einsum('eqai,ei,eqd->eqad',LG,tau0,gtv);derr=normal_pull(RF,rn,rl,RGG,gr)
 x=q['x'];mtrace=(4-6*x)[None,:]*m[2*e,None]+(-6+12*x)[None,:]*m[2*e+1,None]
 ew=(ctx['el'][e,None]*q['we']*mtrace)[...,None,None]
 assemble_full(ctx,np.sum(ew*dl,axis=1),f6[li],out);assemble_full(ctx,np.sum(ew*derr,axis=1),f6[ri],out)
 return eng,out,dict(v=v,j=j,m=m,delta=ang,max_angle=float(np.max(np.abs(ang))),residual=res)
def full_energy(ctx,P,lam,order=16,grad=True):
 # P2 actual sampled representation, independent readback of direct chart.
 rec,de=RG.integrate(P,ctx['f6'],ctx['inv'],ctx['ar'],2,ctx['C2'],PROP,order,True,grad,False)
 if grad:eb,gb,det=full_hhj(ctx,P,order)
 else:
  z=HJ.fields(ctx,P,order);a=HJ.arm_energy(ctx,'warp',z);eb=a['hhj'];gb=np.zeros_like(P);det={}
 eg=-lam*G*float(ctx['mass']@P[:,2]);gg=np.zeros_like(P);gg[:,2]=-lam*G*ctx['mass']
 return dict(E=rec['energy']+eb+eg,Em=rec['energy'],Eb=eb,Eg=eg,g=rec['gradient']+gb+gg,gb=gb,det=det)
def preflight(ctx,desc):
 q0=np.r_[np.ones(17),np.zeros(16)];d0=d_from_q(q0);p0=nodes(ctx,d0);g0=guard(ctx,d0,d0,p0,p0)
 ck(np.max(np.abs(p0-ctx['ref']))<=1e-16,'initial flat exact chart')
 legacy=exact_p1_readback(ctx,p0,p0)
 J,_=q_jac(ctx,q0);J=J.reshape(-1,33);S=np.linalg.svd(J,compute_uv=False);ck(S[-1]>S[0]*1e-10,'reduced rank')
 ck(np.max(np.abs(ctx['clamp']@p0.ravel()-ctx['clamp_target']))<=1e-12 and np.max(np.abs(ctx['clamp']@J))<=1e-12,'clamp shape/J rank')
 checks=[('zero_hull',convex_minmax([(Q(-1),Q(0)),(Q(1),Q(0))])[0]==0),
         ('squared_extrema',convex_minmax([(Q(1),Q(0)),(Q(1),Q(1))])==(Q(1),Q(2))),
         ('edge_intersection',hit((Q(0),Q(0)),(Q(1),Q(1)),(Q(0),Q(1)),(Q(1),Q(0))))]
 ck(all(z[1] for z in checks),'exact geometry fixture')
 # Deliberate invalid physical thickness/metric and shape, guarded before actual objective.
 negatives=[]
 focal=d0.copy();focal[:,1]=.95*(-1.)**np.arange(17)
 for name,d in [('metric_short',d0*.90),('cone',d0[:,::-1].copy()),('focal_bound',focal),('metric_long',d0*1.10)]:
  try:guard(ctx,d0,d,nodes(ctx,d0),nodes(ctx,d))
  except ValueError as e:negatives.append([name,str(e)])
  else:raise ValueError('invalid geometry passed '+name)
 # Show polar interpolation is not the permitted chord path.
 q1=q0.copy();q1[17:]=np.linspace(.02,.16,16);d1=d_from_q(q1);ck(np.max(np.abs(d_from_q((q1+q0)*.5)-(d1+d0)*.5))>1e-5,'distinguish polar vs slope chord')
 pre=[]
 for name,q in [('flat',q0),('smooth_C1',q1)]:
  a=direct(ctx,q,.025);b=full_energy(ctx,a['P'],.025);c=direct(ctx,q,.025,8);J=a['J'].reshape(-1,33)
  ck(np.max(np.abs(ctx['clamp']@a['P'].ravel()-ctx['clamp_target']))<=1e-12,'clamp preflight')
  e=abs(a['E']-b['E']);ga=J.T@b['g'].ravel()
  ck(e<=max(1e-14,2e-8*abs(a['E'])) and np.max(abs(ga-a['grad']))<=max(1e-11,1e-6*float(np.max(abs(a['grad'])))),'direct chart versus independent full P2')
  ck(abs(a['E']-c['E'])<=max(1e-14,2e-8*abs(a['E'])) and np.max(abs(a['grad']-c['grad']))<=max(1e-11,1e-6*float(np.max(abs(a['grad'])))),'quadrature preflight')
  pre.append(dict(case=name,direct_full_energy_error=e,chart_pullback_error=float(np.max(abs(ga-a['grad']))),max_angle_round_proxy=b['det']['max_angle']))
 # Full perturbation directions including edge angle derivative at C1 and a previously accepted sharp crease fixture.
 for name,P in [('C1',nodes(ctx,d1)),('C0_edge',HJ.fold(ctx['r'],.3,True))]:
  z=full_energy(ctx,P,.025);v=np.sin((np.arange(P.size).reshape(P.shape)+.5)*1.37);v/=np.linalg.norm(v);h=1e-8
  p=full_energy(ctx,P+h*v,.025,grad=False)['E'];m=full_energy(ctx,P-h*v,.025,grad=False)['E'];fd=(p-m)/(2*h);an=float(np.sum(z['g']*v));err=abs(fd-an)
  ck(err<=max(1e-9,1e-6*abs(an)),'complete independent full force FD')
  hbp=full_energy(ctx,P+h*v,.025,grad=False)['Eb'];hbm=full_energy(ctx,P-h*v,.025,grad=False)['Eb'];hbfd=(hbp-hbm)/(2*h);hb=float(np.sum(z['gb']*v));ck(abs(hbfd-hb)<=max(1e-9,1e-6*abs(hb)),'HHJ full edge derivative FD')
  pre.append(dict(case=name,full_directional_error_N=err,bending_directional_error_N=abs(hbfd-hb),angle=z['det']['max_angle']))
 # Independent gravity integration in actual chart and exact source consistent static mass.
 g=-G*ctx['mass'];ck(abs(g.sum()+W0)<=1e-16,'gravity resultant')
 # Clamp support reaction independent at zero exact flat: no internal force.
 f=full_energy(ctx,p0,0.);ck(np.max(abs(f['g']))<=1e-9,'flat full zero-load equilibrium')
 return q0,dict(comparator_negative=cmp_preflight(),checks=checks,geometry_negatives=negatives,root_flat_guard=g0,legacy=legacy,rank=33,minimum_J_singular=float(S[-1]),preflight_derivatives=pre,gravity_resultant_N=float(g.sum()))
def scale_q(ctx,q,q0):return ctx['chol'].T@(q-q0)
def unscale(ctx,z,q0):return q0+solve_triangular(ctx['chol'].T,z,lower=False)
def scale_grad(ctx,g):return solve_triangular(ctx['chol'],g/E0,lower=True)
def projected_red(result):
 J=result['J'].reshape(-1,33);U,R=np.linalg.qr(J,mode='reduced');y=solve_triangular(R.T,result['grad'],lower=True)
 return U@y,U
def residual(ctx,z,lam):
 full=full_energy(ctx,z['P'],lam);J=z['J'].reshape(-1,33);g=full['g'].ravel();U,R=np.linalg.qr(J,mode='reduced');red=U@(U.T@g);Qc=ctx['Qc'];support=Qc@(Qc.T@g);free=g-support
 w=W0*lam;ck(w>0,'positive load')
 rf=np.max(abs(J.T@g-z['grad']));conv=float(np.max(abs(red-projected_red(z)[0])));check=rf<=max(1e-11,1e-6*float(np.max(abs(z['grad']))))
 force=support.reshape(-1,3);fgrav=np.zeros_like(force);fgrav[:,2]=ctx['mass']*G*lam;ferr=norm(force.sum(0)+fgrav.sum(0));moment=np.cross(z['P'],force).sum(0);momentg=np.cross(z['P'],fgrav).sum(0);merr=norm(moment+momentg)
 rr=dict(reduced_l2_N=float(norm(red)),reduced_inf_N=float(np.max(abs(red))),full_clamp_free_l2_N=float(norm(free)),full_clamp_free_inf_N=float(np.max(abs(free))),weight_N=w,
  reduced_l2_rel=float(norm(red)/w),reduced_inf_rel=float(np.max(abs(red))/w),full_l2_rel=float(norm(free)/w),full_inf_rel=float(np.max(abs(free))/w),gravity_force_N=fgrav.sum(0).tolist(),
  support_force_N=force.sum(0).tolist(),force_imbalance_N=float(ferr),gravity_moment_Nm=momentg.tolist(),support_moment_Nm=moment.tolist(),moment_imbalance_Nm=float(merr),
  chart_full_gradient_work_error=float(rf),chart_direct_projected_residual_error=conv,full_energy_error=abs(full['E']-z['E']),proxy_edge_angle_rad=full['det']['max_angle'])
 rr['independent_chart_full_pass']=bool(check and rr['full_energy_error']<=max(1e-14,2e-8*abs(z['E'])))
 rr['reduced_pass']=bool(rr['reduced_l2_rel']<=1e-4 and rr['reduced_inf_rel']<=1e-5 and rr['independent_chart_full_pass'])
 rr['full_clamp_pass']=bool(rr['full_l2_rel']<=1e-4 and rr['full_inf_rel']<=1e-5)
 rr['support_pass']=bool(ferr<=1e-4*w and merr<=1e-4*w*L)
 return rr,full,red,free,support
def root_gradient_checks(ctx,z,lam):
 P=z['P'];a=full_energy(ctx,P,lam,16);b=full_energy(ctx,P,lam,8);ge=float(np.max(abs(a['g']-b['g'])));ee=abs(a['E']-b['E']);ck(ee<=max(1e-14,2e-8*abs(a['E'])) and ge<=max(1e-11,1e-6*float(np.max(abs(a['g'])))),'root full quadrature')
 d8=direct(ctx,z['q'],lam,8);ck(abs(d8['E']-z['E'])<=max(1e-14,2e-8*abs(z['E'])),'root chart quad')
 v=np.sin((np.arange(P.size).reshape(P.shape)+.5)*1.37);v/=np.linalg.norm(v);U=ctx['Qc'];free=v.ravel()-U@(U.T@v.ravel());free/=np.linalg.norm(free);cases=[]
 for vv in (v,free.reshape(P.shape)):
  an=float(np.sum(a['g']*vv));vals=[]
  for h in (1e-9,.5e-9):
   plus=full_energy(ctx,P+h*vv,lam,grad=False)['E'];minus=full_energy(ctx,P-h*vv,lam,grad=False)['E'];fd=(plus-minus)/(2*h);er=abs(fd-an);ck(er<=max(1e-11,1e-6*abs(an)),'root independent full FD')
   vals.append(dict(h=h,fd=fd,error_N=er))
  cases.append(dict(analytic_N=an,fd=vals))
 return dict(full_quad_force_error_N=ge,full_quad_energy_error_J=ee,FD=cases)
def reference(ctx,lam,deadline):
 beta=lam*SIGMA*G*L**3/BW;ei=BW*B;w=SIGMA*G*B*lam
 f,a=EL.bvp(beta,deadline);g,b=EL.shoot(beta,deadline);af,ca=EL.metrics(f,beta,ei,w);bf,cb=EL.metrics(g,beta,ei,w)
 ck(np.max(abs(ca[0]-cb[0]))<=1e-7 and np.max(abs(ca[2:]-cb[2:]))<=1e-8,'independent BVP/shoot')
 ck(abs(af['clamp_moment_Nm']-bf['clamp_moment_Nm'])<=1e-6*abs(af['clamp_moment_Nm']) and abs(af['energy_J']-bf['energy_J'])<=1e-6*abs(af['energy_J']),'reference energy/moment')
 return dict(beta=beta,bvp_solver=a,shoot_solver=b,metrics=af,shoot_metrics=bf),ca,cb
def curve_samples(ctx,d):
 ss=np.linspace(0.,L,257);i=np.minimum(N-1,np.searchsorted(ctx['s'],ss,side='right')-1);h=ctx['h'][i];u=(ss-ctx['s'][i])/h
 pbase=(ctx['T']@d)[::2][i];x=pbase+h[:,None]*(u[:,None]*d[i]+.5*u[:,None]**2*(d[i+1]-d[i]));vel=(1-u[:,None])*d[i]+u[:,None]*d[i+1]
 return x,np.arctan2(vel[:,1],vel[:,0])
def compare_reference(ctx,z,ref,ca,rr):
 x,th=curve_samples(ctx,z['d']);truth=ca[2:,:].T;err=float(np.max(norm(x-truth)));tip=abs(x[-1,1]-truth[-1,1]);tiplim=max(.0001,.02*abs(truth[-1,1]));arc=z['area']/B;refm=ref['metrics']['clamp_moment_Nm'];merr=abs(norm(np.array(rr['support_moment_Nm']))-abs(refm))/max(abs(refm),1e-30)
 a=dict(max_curve_error_m=err,tip_actual=x[-1].tolist(),tip_ref=truth[-1].tolist(),tip_sag_error_m=tip,tip_sag_limit_m=tiplim,tip_angle_error_rad=float(abs(th[-1]-ca[0,-1])),
 actual_area_arc_m=arc,reference_arc_m=ref['metrics']['arc_m'],clamp_moment_error_rel=float(merr),curve_pass=bool(err<=.005*L and tip<=tiplim and abs(arc-ref['metrics']['arc_m'])<=.02*L),moment_pass=bool(merr<=.02))
 return a,x,th
def two_loop(grad,history):
 q=grad.copy();alpha=[]
 for s,y,rho in history[::-1]:
  a=rho*float(s@q);alpha.append(a);q-=a*y
 r=q.copy() # fixed identity in scaled coordinates per PLAN
 for (s,y,rho),a in zip(history,alpha[::-1]):r+=s*(a-rho*float(y@r))
 return -r
def stability(ctx,z,q0,lam,deadline):
 zz=scale_q(ctx,z['q'],q0);Hs=[];n=len(zz);count=0
 for step in (2**-17,2**-18):
  mat=np.empty((n,n))
  for i in range(n):
   ck(time.monotonic()<deadline,'stability time cap')
   e=np.zeros(n);e[i]=step;gr=[]
   for sign in (1,-1):
    qq=unscale(ctx,zz+sign*e,q0);d=d_from_q(qq);P=nodes(ctx,d);guard(ctx,z['d'],d,z['P'],P)
    y=direct(ctx,qq,lam);gr.append(scale_grad(ctx,y['grad']));count+=1
   mat[:,i]=(gr[0]-gr[1])/(2*step)
  Hs.append(mat)
 symerr=max(np.linalg.norm(H-H.T,2)/max(1e-30,np.linalg.norm(H,2)) for H in Hs);S=(Hs[1]+Hs[1].T)/2;ev=np.linalg.eigvalsh(S);err=np.linalg.norm(Hs[0]-Hs[1],2);lim=4*err+64*np.finfo(float).eps*np.linalg.norm(Hs[1],2)
 return dict(count=count,symmetry_rel=float(symerr),lambda_min=float(ev[0]),lambda_max=float(ev[-1]),two_scale_difference=float(err),required_margin=float(lim),passed=bool(symerr<=1e-5 and ev[0]>lim)),Hs
def scalar_summary(z):
 return {k:v for k,v in z.items() if k not in ('q','d','P','grad','J','coeff','b')}
def optimizer(ctx,qstart,qflat,lam,counters,deadline,records,raw,key):
 z=scale_q(ctx,qstart,qflat);cur=direct(ctx,qstart,lam);hist=[];counters['eval']+=1
 records.append({'kind':'load_start',**scalar_summary(cur)});raw[key+'_start_q']=qstart.copy()
 while True:
  rr,_=projected_red(cur);wr=W0*lam
  if np.linalg.norm(rr)<=1e-4*wr and np.max(abs(rr))<=1e-5*wr:return cur,'reduced root'
  if counters['accepted']>=32 or counters['eval']>=64 or time.monotonic()>=deadline:return cur,'optimizer cap'
  gz=scale_grad(ctx,cur['grad']);p=two_loop(gz,hist);des=float(gz@p)
  if not np.isfinite(des) or des>=0:return cur,'non-descent'
  accepted=False
  for cut in range(13):
   if counters['eval']>=64 or time.monotonic()>=deadline:return cur,'optimizer cap'
   a=2.**(-cut);zn=z+a*p;qn=unscale(ctx,zn,qflat);counters['eval']+=1
   rec=dict(kind='trial',a=a,global_eval=counters['eval'],accepted=False)
   raw[f"{key}_eval{counters['eval']}_q"]=qn.copy()
   try:
    dn=d_from_q(qn);Pn=nodes(ctx,dn);g=guard(ctx,cur['d'],dn,cur['P'],Pn);rec['guard']=g
    nxt=direct(ctx,qn,lam);rec.update(scalar_summary(nxt));rtest,_=projected_red(nxt);rec['reduced_l2_rel']=float(norm(rtest)/wr)
   except ValueError as ex:
    rec['reject_reason']=str(ex);records.append(rec);continue
   if not nxt['E']/E0<=cur['E']/E0+1e-4*a*des or not nxt['E']<cur['E']:
    rec['reject_reason']='Armijo or no representable decrease';records.append(rec);continue
   # Keep every accepted continuous chart + old exact rounded face/chord independent certificate.
   try:rec['old_exact']=exact_p1_readback(ctx,cur['P'],nxt['P'])
   except ValueError as ex:
    rec['reject_reason']=str(ex);records.append(rec);continue
   ss=zn-z;yy=scale_grad(ctx,nxt['grad'])-gz;sy=float(ss@yy)
   retain=sy>64*np.finfo(float).eps*np.linalg.norm(ss)*np.linalg.norm(yy)
   if retain:hist.append((ss,yy,1/sy));hist=hist[-5:]
   rec['secant_retained']=bool(retain);rec['accepted']=True;records.append(rec)
   counters['accepted']+=1;cur=nxt;z=zn;raw[f'{key}_accepted{counters["accepted"]}_P']=cur['P'];raw[f'{key}_accepted{counters["accepted"]}_d']=cur['d']
   accepted=True;break
  if not accepted:return cur,'line search exhausted'
def run():
 t0=time.monotonic();deadline=t0+56.;cpu=time.process_time();out=HERE/'actual';out.mkdir(exist_ok=False);ev=dict(scope='F4 C1 width restricted P2, partial gravity, no unrestricted cloth/preview',source_sha=sha(HERE/'strip.py'),plan_sha=sha(HERE/'PLAN.md'),status='HOLD',preflight={},loads=[],actual_solve_started=False);raw={};counters={'eval':0,'accepted':0}
 try:
  ev['frozen']={k:sha(ROOT/k) for k in FROZEN};ck(ev['frozen']==FROZEN,'frozen source SHA')
  ck(sha(COMMON)=='524c7676c0f4e6811745a4b73d26036e043979214b35b3beec2b7797ef87d44b','common comparator source')
  ctx,desc=setup();ev['preflight']['setup']=desc;print('SETUP_READY',flush=True)
  qflat,detail=preflight(ctx,desc);ev['preflight']['details']=detail;ev['preflight_passed']=True
  for k in ('r','f3','f6','s','T','clamp','clamp_target','mass','chol'):raw[k]=ctx[k]
  print('PREFLIGHT_PASS',flush=True);q=qflat.copy()
  for lam in (.025,.05):
   ck(time.monotonic()<deadline,'load deadline');tag='load'+str(lam);load=dict(lambda_g=lam,trials=[]);ev['loads'].append(load)
   ref,ca,cb=reference(ctx,lam,deadline);load['reference']=ref;raw[tag+'_BVP']=ca;raw[tag+'_shoot']=cb
   ev['actual_solve_started']=True;root,why=optimizer(ctx,q,qflat,lam,counters,deadline,load['trials'],raw,tag);load['optimizer_reason']=why;load['root']=scalar_summary(root)
   for k in ('q','d','P','grad','J','coeff','b'):raw[tag+'_last_'+k]=root[k]
   load['guard_final']=guard(ctx,root['d'],root['d'],root['P'],root['P'])
   rr,full,red,free,supp=residual(ctx,root,lam);load['residual']=rr
   raw[tag+'_full_force']=full['g'];raw[tag+'_reduced_residual']=red;raw[tag+'_clamp_free_residual']=free;raw[tag+'_support']=supp
   refc,x,th=compare_reference(ctx,root,ref,ca,rr);load['reference_comparison']=refc;raw[tag+'_curve']=x;raw[tag+'_theta']=th
   print(tag,why,'red',rr['reduced_l2_rel'],'full',rr['full_l2_rel'],'tip',refc['tip_actual'],flush=True)
   if not(rr['reduced_pass'] and why=='reduced root'):
    load['passed']=False;ev['stop_reason']='restricted residual/optimizer HOLD';break
   # Root independent gradients and stability even if full force subsequently fails; caps unchanged.
   load['independent_gradient']=root_gradient_checks(ctx,root,lam)
   stab,Hs=stability(ctx,root,qflat,lam,deadline);load['stability']=stab;raw[tag+'_H1']=Hs[0];raw[tag+'_H2']=Hs[1]
   good=rr['full_clamp_pass'] and rr['support_pass'] and refc['curve_pass'] and refc['moment_pass'] and stab['passed'] and root['E']<direct(ctx,qflat,lam)['E']
   load['passed']=bool(good);q=root['q'].copy()
   if not good:ev['stop_reason']='full clamp/reference/stability gate HOLD';break
  if len(ev['loads'])==2 and all(z.get('passed',False) for z in ev['loads']):ev['status']='restricted two-load numeric PASS, unrestricted dynamic HOLD'
 except Exception as e:
  ev['error']=type(e).__name__+': '+str(e)
 ev['optimizer_counters']=counters;ev['wall_s']=time.monotonic()-t0;ev['cpu_s']=time.process_time()-cpu;ev['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 np.savez(out/'arrays.npz',**raw);ev['arrays_sha']=sha(out/'arrays.npz')
 (out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n');print(ev['status'],ev.get('error'),ev.get('stop_reason'),ev['wall_s'],flush=True)
if __name__=='__main__':run()
