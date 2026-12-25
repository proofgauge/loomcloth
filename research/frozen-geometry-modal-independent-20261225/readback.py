"""Independent saved-only curved static F4 geometry/modal audit. No original solver/assembler imports."""
from pathlib import Path
from fractions import Fraction as Q
from hashlib import sha256
from collections import Counter
import math,time,json,bisect
import numpy as np
from numpy.polynomial import Polynomial as P,Legendre
from numpy.polynomial.legendre import leggauss
t0=time.monotonic();p=Path("loomcloth-frozen-geometry-modal-private-20261225");prev=Path("loomcloth-moment-readback-private-20261225");mom=Path("loomcloth-moment-primary-strip-private-20261225");orig=Path("loomcloth-raw-extensible-strip-private-20261225")
sha=lambda f:sha256(f.read_bytes()).hexdigest()
pins={p/"PLAN.md":"248baa7a9db89c2c8a09787e8bdfc47725ed3321680c6e83b16b2895002ab22b",p/"audit.py":"7f352661d188e2313127bf0851e98a1e4b5e41db31d45577b57613d24c95c329",p/"actual/evidence.json":"de32430574a2fe2e501bca8d6525805b9410e788d0f3f7a4cdd94ef2943709c6",p/"actual/full-weak-raw.npz":"dd0ba1ed9c7274f1a019c805ca87af0059355c9e9550504bb3fac9d9d14ccf86",p/"actual/geometry-raw.npz":"3fb663e23964c2d085eaedcea5eb0d1d552c14b382ac7e748d2d8f78b9eb5ead",p/"actual/full-weak-raw-receipt.json":"6da11d8bc74768f8c6a91f8821a275e55c8cb81c12ae00e67ba51865f3dbe5a2",p/"actual/geometry-raw-receipt.json":"b25761be716e38adc2ae7ea4853536836e8f64db0076170255d9676926c02816",p/"actual/geometry-diagnostics.json":"130319836170c87b85e94171b421ad277f4a089be66c035fcf9d119935dae5ce",p/"actual/input-readback-raw.npz":"b57ea0321733a0d124a1780c78be79ca338ee6f2f0256d316975643ec75d6af9",prev/"PLAN.md":"646305f9d01e78c12cd6ed53083f9f60b9f2981c81b5ea818ccb65cf8cd39ada",prev/"readback.py":"db4bd8c40ae61866bf8c1ca43248b8fbec6e50438facf953c16ed6f7a1b7ea6d",prev/"actual/theta-cache-raw.npz":"574764b8be845552f7bbf374d5d4b0f919350fc8879fc335c6406aab0c77b4f9",prev/"actual/correction-certificate-raw.npz":"65353926196f62ae7e0280ab9ca7d8c90261d8499ce44b3082a260f0af32c498",prev/"actual/root-raw.npz":"ca8563c1862305a8cf556f09f0d98f20174ea924a3f4393650ca583169917382",prev/"actual/geometry-nodes-raw.npz":"c43405a5e8307bdac471874108e2837f64e9a1bafe97664b7ebe38c54d60b37a",mom/"actual/mu-raw.npz":"26ffef286371e2e2f1d0325dba0f1a126ff0b882733391c7839336149171ed0c",mom/"actual/strong-raw.npz":"44762698882ce0b8b1421dc3e3535c9c8b5aacbda29f76061394f26c2536afa7",orig/"reference.py":"fa60a5bc296560357009cd732d65efaae649752b9da59603efd51a7a6a418ede",Path("loomcloth-tear-curtain-local/corrected/f4-c1-strip-equilibrium/actual/arrays.npz"):"2eab5523af9d0d7559c3f0889ca867e4cf65e2843769d158f2cedea01d28797b"}
for a,h in pins.items():assert sha(a)==h,a
ev=json.loads((p/"actual/evidence.json").read_text());gd=json.loads((p/"actual/geometry-diagnostics.json").read_text());assert ev["status"]=="HOLD" and ev["old_trials_HOLD_unchanged"] and gd==ev["geometry"] and gd["passed"]
arraycount=0;rawhash={}
def read(root,name):
 global arraycount
 a=root/"actual"/(name+".npz");r=json.loads((root/"actual"/(name+"-receipt.json")).read_text());h=sha(a)
 assert h==r["raw_sha256"] and r["plan_sha256"]==sha(root/"PLAN.md")
 assert r["source_sha256"]==sha(root/({p:"audit.py",prev:"readback.py",mom:"moment.py"}[root]))
 with np.load(a,allow_pickle=False) as n:x={k:n[k] for k in n.files}
 assert x.keys()==r["arrays"].keys()
 for k,b in x.items():
  v=r["arrays"][k];assert list(b.shape)==v["shape"] and b.dtype.str==v["dtype"] and sha256(b.tobytes()).hexdigest()==v["sha256"]
  if b.dtype.kind=="f":assert np.isfinite(b).all()
 rawhash[str(a)]=h;arraycount+=len(x);return x
G=read(p,"geometry-raw");A=read(p,"full-weak-raw");IR=read(p,"input-readback-raw")
cache=read(prev,"theta-cache-raw");corr=read(prev,"correction-certificate-raw");root=read(prev,"root-raw");nodes=read(prev,"geometry-nodes-raw");mu=read(mom,"mu-raw")
L=.06;w=.005;Ys=98.07/.014;Yt=98.07/.049;Bs=7.6e-6;Bt=3.9e-6;Gs=33.;MIX=.5*math.sqrt(Bs*Bt);q=.025*.1618*9.81;W=q*L*w;beta=q*L**3/Bs;gamma=Bs/(Ys*L**2);BQ=Q(beta);GA=Q(gamma);LQ=Q(L);TH=Q(439,2_000_000)
ma=lambda a:float(np.max(np.abs(a)))
# Strict frozen mu and cumulative primitive via Bernstein controls.
x=list(map(Q,mu["x"].tolist()));yy=list(map(Q,mu["mu_y"].tolist()));yp=list(map(Q,mu["mu_yp"].tolist()))
bcs=[];dcs=[];ddcs=[];ics=[];cum=[Q(0)]
for i,(a,b) in enumerate(zip(x[:-1],x[1:])):
 h=b-a;B=[yy[i],yy[i]+h*yp[i]/3,yy[i+1]-h*yp[i+1]/3,yy[i+1]]
 C=[B[0],3*(B[1]-B[0]),3*(B[2]-2*B[1]+B[0]),B[3]-3*B[2]+3*B[1]-B[0]]
 assert C==list(map(Q,mu["mu_coeff_rational"][i]))
 d=[3*(v-u)/h for u,v in zip(B[:-1],B[1:])];dd=[2*(v-u)/h for u,v in zip(d[:-1],d[1:])]
 I=[cum[-1]]
 for z in B:I.append(I[-1]+h*z/4)
 cum.append(I[-1]);bcs.append(B);dcs.append(d);ddcs.append(dd);ics.append(I)
assert cum==list(map(Q,mu["theta0_cumulative_rational"]))
def bez(c,t):
 n=len(c)-1;return sum(math.comb(n,j)*v*t**j*(1-t)**(n-j) for j,v in enumerate(c))
def val(u):
 i=max(0,min(len(x)-2,bisect.bisect_right(x,u)-1));t=(u-x[i])/(x[i+1]-x[i]);return bez(bcs[i],t),bez(ics[i],t)
m0=min(map(min,bcs));M=max(map(max,bcs));M1=max(max(map(abs,a)) for a in dcs);M2=max(max(map(abs,a)) for a in ddcs)
elo=1-GA*M*M/Q(.999)**3;ehi=1+GA*BQ*Q(189,1000);theta_max=cum[-1]/elo**2;Fell=1-3*GA*M*M/elo**4
assert m0>=0 and theta_max<Q(189,1000) and Fell>0
th1=M/elo**2;ep=GA*(2*M*M1/elo**3+BQ*(theta_max+th1))/Fell;th2=M1/elo**2+2*M*ep/elo**3
Fuu=GA*(2*(M1*M1+M*M2)/elo**3+BQ*(2*th1+theta_max*th1**2+th2));fule=6*GA*M*M1/elo**4;felle=12*GA*M*M/elo**5
epp=(Fuu+2*fule*ep+felle*ep**2)/Fell;D2=epp+2*ep*th1+ehi*(th2+th1**2)
Kl=2*M*GA*BQ/(elo**3*Fell);pic=Kl*max(cum[-1]/elo**2-cum[-1],cum[-1]-cum[-1]/ehi**2)
Emx=max(abs(elo**-2-1),abs(ehi**-2-1));cp=M1*Emx+2*M*ep/elo**3;cpp=M2*Emx+4*M1*ep/elo**3+M*(6*ep**2/elo**4+2*epp/elo**3)
th3=M2/elo**2+4*M1*ep/elo**3+2*M*epp/elo**3+6*M*ep**2/elo**4
assert list(map(Q,corr["derivative_bounds_rational"]))==[cp,cpp,th3]
part=list(map(Q,corr["partition"]));cl=list(map(Q,corr["integral_lower"]));ch=list(map(Q,corr["integral_upper"]))
assert part[0]==0 and part[-1]==1 and len(part)==4172 and all(a<b for a,b in zip(part[:-1],part[1:])) and all(a<=b for a,b in zip(cl,ch))
def bracket(u):
 m,th=val(u)
 if u==0:return Q(0),Q(0)
 j=max(0,min(len(part)-2,bisect.bisect_right(part,u)-1));a,b=part[j:j+2];h=b-a;v=(u-a)/h;eb=cp*h*h/8+pic
 return max(Q(0),th+(1-v)*cl[j]+v*cl[j+1]-eb),th+(1-v)*ch[j]+v*ch[j+1]+eb
# Read all stored angle sample evidence and confirm containment at actual fixed sample query nodes; no IVP.
assert cache["u"].shape==cache["theta"].shape==(26319,) and np.all(np.diff(cache["u"])>0) and np.all(cache["inside_certificate"]) and np.all(cache["theta_bounds"][:,0]<=cache["theta"]) and np.all(cache["theta"]<=cache["theta_bounds"][:,1])
assert int(IR["source_cache_count"])==26319 and Q(str(IR["frozen_strong_upper"].item()))==Q(str(corr["prior_strong_upper_rational"].item()))<=Q(1,10**7)
for u,stored in zip(IR["sample_u"],IR["sample_angle_bounds"]):
 lo,hi=bracket(Q(float(u)));assert [lo,hi]==list(map(Q,stored));i=np.searchsorted(cache["u"],u);assert cache["u"][i]==u and lo<=Q(float(cache["theta"][i]))<=hi
# Material nodes/immutable rounded mesh.
r=G["r"];F=G["faces"];flat=G["flat"];act=G["actual"]
with np.load("loomcloth-tear-curtain-local/corrected/f4-c1-strip-equilibrium/actual/arrays.npz",allow_pickle=False) as f:assert np.array_equal(r,f["r"]) and np.array_equal(F,f["f3"])
assert r.shape==(165,2) and F.shape==(64,3) and np.array_equal(flat,np.c_[r,np.zeros(len(r))])
assert np.array_equal(act[:,1],r[:,1]) and np.array_equal(act[:,0],np.repeat(nodes["xy"][:,0],5)) and np.array_equal(act[:,2],np.repeat(nodes["xy"][:,1],5)) and np.array_equal(act[:5],flat[:5])
nu=[Q(float(v))/LQ for v in r[::5,0]];assert np.array_equal(nodes["u"],np.array([float(v) for v in nu]))
# Exact independent coordinate enclosure by the frozen correction intervals, not a new angle/geometry solve.
def dy(v,up):
 a=v*(1<<80);k=-((-a.numerator)//a.denominator) if up else a.numerator//a.denominator
 return Q(k,1<<80)
def trig(v):
 a=v;b=Q(1);ss=a;cc=b;vv=v*v
 for i in range(1,6):
  a=-a*vv/((2*i)*(2*i+1));b=-b*vv/((2*i-1)*(2*i));ss+=a;cc+=b
 erra=abs(a*vv/156);errb=abs(b*vv/132)
 return (ss-erra,ss+erra),(cc-errb,cc+errb)
grid=sorted(set([Q(j,2048) for j in range(2049)]+part+x+nu));assert len(grid)-1==G["geom_interval_count"]
lo=[Q(0),Q(0)];hi=lo.copy();want={nu[i]:i for i in range(len(nu))};proxy=Q(0)
for i,(a,b) in enumerate(zip(grid[:-1],grid[1:])):
 u=(a+b)/2;th=bracket(u);thlo,thhi=dy(th[0],False),dy(th[1],True);assert 0<=thlo<=thhi<Q(1,2)
 s0,c0=trig(thlo);s1,c1=trig(thhi);si=(s0[0],s1[1]);co=(c1[0],c0[1]);m,th0=val(u)
 e=(max(elo,1+GA*(BQ*(1-u)*si[0]-m*m/elo**3)),min(ehi,1+GA*(BQ*(1-u)*si[1]-m*m/ehi**3)));assert e[0]<=e[1]
 h=b-a;err=LQ*D2*h**3/24
 for k,z in enumerate((co,si)):
  vs=[e0*x0 for e0 in e for x0 in z];lo[k]+=dy(LQ*h*min(vs)-err,False);hi[k]+=dy(LQ*h*max(vs)+err,True)
 if b in want:
  j=want[b];bo=[lo[0],hi[0],lo[1],hi[1]];assert bo==list(map(Q,G["node_bounds"][j]))
  u0,v0=map(lambda z:Q(float(z)),nodes["xy"][j]);assert bo[0]<=u0<=bo[1] and bo[2]<=v0<=bo[3]
  err=max(u0-bo[0],bo[1]-u0)+max(v0-bo[2],bo[3]-v0);assert err==Q(G["node_error"][j]);proxy=max(proxy,err)
assert all(G["node_inside"]) and proxy<=Q(1,10000)
# Independent exact planar reference pair distance: strict SAT separation plus finite vertex-to-edge.
def qv(a):return tuple(Q(float(x)) for x in a)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cross2(a,b):return a[0]*b[1]-a[1]*b[0]
RR=list(map(qv,r));ff=list(map(qv,flat));aa=list(map(qv,act))
assert all(cross2(sub(RR[j],RR[i]),sub(RR[k],RR[i]))>0 for i,j,k in F)
def ed(tr):return list(zip(tr,tr[1:]+tr[:1]))
def separate(a,b):
 for c,d in ed(a)+ed(b):
  v=sub(d,c);axis=(-v[1],v[0]);A=[dot(v,axis) for v in a];B=[dot(v,axis) for v in b]
  if max(A)<min(B) or max(B)<min(A):return True
 return False
def dist2(x,a,b):
 ab=sub(b,a);t=min(Q(1),max(Q(0),dot(sub(x,a),ab)/dot(ab,ab)))
 d=tuple(x0-a0-t*b0 for x0,a0,b0 in zip(x,a,ab));return dot(d,d)
pairs=[];dist=[];counts=Counter()
for i in range(len(F)):
 for j in range(i):
  n=len(set(F[i])&set(F[j]));counts[n]+=1
  if n:continue
  a=[RR[k] for k in F[i]];b=[RR[k] for k in F[j]];assert separate(a,b)
  d=min([dist2(z,i0,i1) for z in a for i0,i1 in ed(b)]+[dist2(z,i0,i1) for z in b for i0,i1 in ed(a)])
  pairs.append([i,j]);dist.append(d)
assert np.array_equal(pairs,G["ref_pairs"]) and dist==list(map(Q,G["ref_d2"])) and [counts[i] for i in (0,1,2)]==G["ref_counts"].tolist()==[1771,167,78]
def sqrt(q,bits=160):
 n,d=q.numerator,q.denominator;v=math.isqrt((n<<(2*bits))//d);a=Q(v,1<<bits);return a,a if a*a==q else Q(v+1,1<<bits)
refgap=sqrt(min(dist))[0]
# Exact per-edge and row line segment squared norms min/max via projection onto delta.
def chord(a,b):
 c=sub(b,a);den=dot(c,c);v=min(Q(1),max(Q(0),-dot(a,c)/den)) if den else Q(0)
 lo=dot(a,a)+2*v*dot(a,c)+v*v*den;return lo,max(dot(a,a),dot(b,b))
edges=sorted({tuple(sorted([int(f[i]),int(f[(i+1)%3])])) for f in F for i in range(3)})
assert np.array_equal(edges,G["edge_pairs"])
for (i,j),bounds in zip(edges,G["edge_bounds"]):
 a=sub(ff[i],ff[j]);b=sub(aa[i],aa[j]);base=dot(a,a)
 assert [z/base for z in chord(a,b)]==list(map(Q,bounds))
row=[];totlo=tothi=Q(0);mins=Q(1);ds=[Q(float(v)) for v in r[::10,0]]
for i in range(16):
 h=ds[i+1]-ds[i];u=tuple((aa[10*(i+1)][k]-aa[10*i][k])/h for k in (0,2));l,k=chord((Q(1),Q(0)),u);row.append([l,k]);totlo+=h*sqrt(l)[0];tothi+=h*sqrt(k)[1];mins=min(mins,u[0])
assert row==[list(map(Q,e)) for e in G["row_bounds"]]
totlo/=ds[-1]-ds[0];tothi/=ds[-1]-ds[0]
def cr3(a,b):return tuple(a[i]*b[j]-a[j]*b[i] for i,j in ((1,2),(2,0),(0,1)))
def area(tr):return cr3(sub(tr[1],tr[0]),sub(tr[2],tr[0]))
fl=[];fn=[];actual_faces=[]
for f,br in zip(F,G["face_bounds"]):
 a=area([ff[i] for i in f]);b=area([aa[i] for i in f]);base=dot(a,a)
 # Area vector affine exactly: width axis stays fixed, hence cross(delta edges)=0.
 e0=sub(sub(aa[f[1]],aa[f[0]]),sub(ff[f[1]],ff[f[0]]));e1=sub(sub(aa[f[2]],aa[f[0]]),sub(ff[f[2]],ff[f[0]]));assert cr3(e0,e1)==(0,0,0)
 lo,hi=[z/base for z in chord(a,b)];slo,shi=map(Q,br);assert slo<=lo<=hi<=shi
 assert lo>=max(Q(.92),Q(23,25))**2 and hi<=min(Q(1.08),Q(27,25))**2
 actual_faces.append([lo,hi]);fl.append(sqrt(base,96));fn.append(sqrt(dot(b,b),96))
face_total_lo=sum(a[0] for a in fn)/sum(a[1] for a in fl);face_total_hi=sum(a[1] for a in fn)/sum(a[0] for a in fl)
S={k:Q(a) for k,a in zip(("m","D","c","Utheta","tube","curve_lo","curve_hi","proxy","ref_gap","curve_gap","curve_gap_minus_thickness","proxy_gap","p1_gap","p1_total_lo","p1_total_hi","step_sq","face_total_lo","face_total_hi"),G["scalars"])}
m=min(Q(1),elo*(1-theta_max*theta_max/2));D=ehi*theta_max;c=(m*m-D*D)/(m*m+D*D);U=(ep+ehi*th1)/(LQ*m);tube=m*c-TH*U;cg=refgap*min(Q(1),m*c);pg=refgap*min(Q(1),mins)
step=max(dot(sub(a,b),sub(a,b)) for a,b in zip(aa,ff))
assert [m,D,c,U,tube,m,ehi,proxy,refgap,cg,cg-2*TH,cg-2*proxy,pg,totlo,tothi,step,face_total_lo,face_total_hi]==list(S.values())
assert m>D and tube>0 and m>=max(Q(.98),Q(49,50)) and ehi<=min(Q(1.02),Q(51,50)) and all(z>=Q(.00044) for z in [cg,cg-2*proxy,pg]) and cg-2*TH>0
assert step<=min(Q(.0125),Q(1,80))**2 and totlo>=max(Q(.98),Q(49,50)) and tothi<=min(Q(1.02),Q(51,50))
# Actual P1 triangle affine map singular values are row axial stretch and 1 (width orthogonal).
# Thus angle bound via area min/max stretch ratios, stronger than stored rest-angle check.
lo=min(Q(1),min(a[0] for a in row));hi=max(Q(1),max(a[1] for a in row))
angle_lower=math.degrees(math.asin(math.sqrt(float(lo))/float(hi)*math.sin(math.radians(float(G["rest_angle"])))))
assert angle_lower>20
# Independent modal raw direct gradient/Hessian from local physical triad; 15 virtual derivative slots.
HP=[P([1,0,-3,2]),P([0,1,-2,1]),P([0,0,3,-2]),P([0,0,-1,1])]
def herm(u,h,k):return np.stack([p.deriv(k)(u)/h**k for p in HP],axis=1)
def fvalues(u):
 idx=np.searchsorted(cache["u"],u);assert np.array_equal(cache["u"][idx],u)
 theta=cache["theta"][idx];kn=mu["x"];i=np.minimum(np.searchsorted(kn,u,side="right")-1,len(kn)-2);h=kn[i+1]-kn[i];z=(u-kn[i])/h
 b=np.asarray(bcs,float)[i];d=np.asarray(dcs,float)[i];m=b[:,0]*(1-z)**3+3*b[:,1]*z*(1-z)**2+3*b[:,2]*z*z*(1-z)+b[:,3]*z**3
 m1=d[:,0]*(1-z)**2+2*d[:,1]*z*(1-z)+d[:,2]*z*z
 e=1-gamma*(m*m-beta*(1-u)*np.sin(theta));e-=(e-1+gamma*(m*m/e**3-beta*(1-u)*np.sin(theta)))/(1-3*gamma*m*m/e**4)
 th1=m/e**2;eu=gamma*(beta*((1-u)*np.cos(theta)*th1-np.sin(theta))-2*m*m1/e**3)/(1-3*gamma*m*m/e**4)
 th2=m1/e**2-2*m*eu/e**3;es=eu/L;K=e*th1/L
 tau=np.stack([np.cos(theta),np.zeros_like(theta),np.sin(theta)],axis=1);norm=np.stack([-np.sin(theta),np.zeros_like(theta),np.cos(theta)],axis=1);ey=np.broadcast_to([0.,1.,0.],tau.shape)
 Ce=Ys*(e-1)+Bs*e*(th1/L)**2-q*L*(1-u)*np.sin(theta)
 Rt=-(Bs/L**2*(2*e*eu*th1+e**2*th2))-q*L*(1-u)*e*np.cos(theta)
 return e,es,K,tau,norm,ey,Ce,Rt
def tslot(k,v):
 z=np.zeros((len(v),5,3));z[:,k,:]=v;return z.reshape(-1,15)
def assemble(n,p,o):
 nd=2*(n+1)*(p+1)*3;K=np.zeros((nd,nd));g=np.zeros(nd);red=np.zeros(nd);en=np.zeros(3)
 # Exact width Gram numerical integral at independent order 10 (polynomial degree <=8).
 wt,ww=leggauss(10);Wpoly=np.array([[Legendre.basis(k).deriv(i)(wt)*(2/w)**i for k in range(p+1)] for i in range(3)])
 grams=np.einsum("ipq,jrq,q->ijpr",Wpoly,Wpoly,ww)*w/2
 q0,w0=leggauss(o);q0=(q0+1)/2;w0/=2;sord=[0+1,0,2,1,0];tord=[0,1,0,1,2]
 for i in range(n):
  lo=i/n;hi=(i+1)/n;seq=np.unique(np.r_[lo,mu["x"][(mu["x"]>lo)&(mu["x"]<hi)],hi]);h=np.diff(seq)
  u=(seq[:-1,None]+h[:,None]*q0).ravel();wt=(h[:,None]*w0).ravel()*L
  e,es,C,tau,nrm,ey,ce,rt=fvalues(u);B=[herm((u-lo)*n,L/n,k) for k in range(3)]
  a,b,c=tslot(0,tau),tslot(0,ey),tslot(0,nrm);d,f,g1=tslot(1,tau),tslot(1,nrm),tslot(1,ey)
  vA,vB,vC=tslot(2,tau),tslot(2,ey),tslot(2,nrm);ST,TT=tslot(3,nrm),tslot(4,nrm)
  dk=vC-c*(es/e)[:,None]
  outer=lambda a,b:np.einsum("ni,nj->nij",a,b)
  cross=lambda a,b:outer(a,b)+outer(b,a)
  T=Ys*outer(a,a)+Yt*outer(g1,g1)+Gs*outer(d+b/e[:,None],d+b/e[:,None])
  T+=(Ys*(e-1)/e)[:,None,None]*(outer(b,b)+outer(c,c))
  T+=Bs*outer(dk,dk)+4*MIX*outer(ST,ST)+Bt*outer(TT,TT)
  curvature2=(es/e)[:,None,None]*cross(b,f)+(es/e**2)[:,None,None]*cross(c,a)-C[:,None,None]*(outer(c,c)/e[:,None,None]**2+outer(f,f))-cross(c,vA)/e[:,None,None]-cross(f,vB)
  T+=(Bs*C)[:,None,None]*curvature2
  gg=Ys*(e-1)[:,None]*a+(Bs*C)[:,None]*dk
  Kloc=np.zeros((4,p+1,3,4,p+1,3));gloc=np.zeros((4,p+1,3));rloc=np.zeros_like(gloc)
  for v in range(5):
   sv=sord[v];tv=tord[v]
   for ax in range(3):
    j=3*v+ax
    if tv==0:gloc[:,0,ax]+=w*(B[sv].T@(wt*gg[:,j]))
    for u1 in range(5):
     su=sord[u1];tu=tord[u1]
     for bx in range(3):
      k=3*u1+bx;sm=B[sv].T@((wt*T[:,j,k])[:,None]*B[su]);Kloc[:,:,ax,:,:,bx]+=np.einsum("ij,kl->ikjl",sm,grams[tv,tu])
  gloc[:,0,2]-=q*w*(B[0].T@wt)
  rp=ce[:,None]*tau+rt[:,None]*nrm/e[:,None]
  rloc[:,0,:]=w*(B[1].T@(wt[:,None]*rp))
  for end,sgn in ((0,-1),(1,1)):
   if (i==0 and end==0) or (i==n-1 and end==1):
    e0,es0,C0,t0,n0,_,_,_=fvalues(np.array([lo if end==0 else hi]))
    rloc[:,0]+=w*sgn*Bs*C0[0]*herm(np.array([end]),L/n,1)[0,:,None]*n0
  ids=np.arange(nd).reshape(2*(n+1),p+1,3)[2*i:2*i+4].ravel();K[np.ix_(ids,ids)]+=Kloc.reshape(len(ids),len(ids));g[ids]+=gloc.ravel();red[ids]+=rloc.ravel()
  en+=w*np.array([np.sum(wt*.5*Ys*(e-1)**2),np.sum(wt*.5*Bs*C*C),-np.sum(wt*q*L*(1-u)*e*tau[:,2])])
 return g,red,K,en
modal={};support={};WT=W
for n,k in ((8,2),(16,2),(8,4)):
 pre=f"n{n}_p{k}";nd=2*(n+1)*(k+1)*3;f=np.ones((2*(n+1),k+1,3),bool);f[0]=False;f[1,:,2]=False;free=f.ravel()
 mats=[];gs=[];ens=[]
 for o in (8,16,32):
  key=f"{pre}_q{o}";ar=read(p,key+"-raw")
  assert len(ar)==6 and all(np.array_equal(v,A[name]) for name,v in ar.items())
  g,red,H,en,F0,eq=[ar[key+"_"+a] for a in ("g","g_reduced","H","energy","free","eqerr")]
  assert g.shape==red.shape==(nd,) and H.shape==(nd,nd) and np.array_equal(F0,free)
  diff=g-red;assert np.argmax(abs(diff))==2 and not free[2]
  # No original output change: analytical missing nonhomogeneous z(0) gravity term.
  aug=red.copy();aug[2]-=W;assert ma(g-aug)<1e-11
  l2=float(np.linalg.norm(g[free])/W);assert l2<=1e-4 and ma(g[free])/W<=1e-5 and ma(eq)<=1e-7
  assert ma(diff)>max(1e-11,1e-6*ma(g))
  # New independent direct formula/Hessian on frozen angles only.
  gi,ri,Hi,ei=assemble(n,k,o)
  assert ma(gi-g)<1e-11 and ma(ri-red)<1e-11 and ma(Hi-H)/ma(H)<1e-10 and ma(ei-en)<1e-14
  modal[key]={"weakL2_W":l2,"original_IBP_error_N":ma(diff),"missing_boundary_index":2,"free_IBP_error_N":ma(diff[free]),"corrected_formula_diff_N":ma(g-aug),"independent_direct_g_N":ma(gi-g),"independent_reduced_g_N":ma(ri-red),"independent_H_relative":ma(Hi-H)/ma(H),"energy_error_J":ma(ei-en)}
  mats.append(H[np.ix_(free,free)]);gs.append(g);ens.append(en)
 scale=1/np.sqrt(np.diag(mats[-1]));Hs=[z*scale[:,None]*scale[None,:] for z in mats];sym=max(ma(z-z.T) for z in Hs);Hs=[(H+H.T)/2 for H in Hs]
 mine=float(np.linalg.eigvalsh(Hs[-1])[0]);hd=[ma(np.linalg.eigvalsh(b-a)) for a,b in zip(Hs[:-1],Hs[1:])]
 gdif=max(ma(b-a) for a,b in zip(gs[:-1],gs[1:]));edif=max(ma(b-a) for a,b in zip(ens[:-1],ens[1:]))
 assert mine>max(1e-8,8*max(hd)) and sym<=1e-8 and gdif<=max(1e-11,1e-6*ma(gs[-1])) and edif<=max(1e-14,2e-8*ma(ens[-1]))
 assert ev["modal"][pre]["stability_pass"] and ev["modal"][pre]["quadrature_pass"] and not ev["modal"][pre]["weak_pass"]
 g=gs[-1].reshape(2*(n+1),k+1,3);ell0=fvalues(np.array([0.]))[0][0]
 force=g[0,0];net=g[::2,0].sum(axis=0);torque=np.array([g[0,1,2]*w/2,-g[1,0,2]*(L/n)*ell0,-g[0,1,0]*w/2])
 target=np.array([0.,ev["root_readback"]["gravity_moment_Nm"],0.])
 assert np.linalg.norm(force-[0,0,-W])<=1e-4*W and np.linalg.norm(net-[0,0,-W])<=1e-4*W and np.linalg.norm(torque-target)<=1e-4*W*L
 support[pre]={"min_scaled_eig":mine,"actual_scaled_quad_diff":hd,"force_N":force.tolist(),"net_N":net.tolist(),"moment_Nm":torque.tolist(),"force_quad_diff_N":gdif,"energy_quad_diff_J":edif}
print(json.dumps(dict(scope="geometry and finite modal diagnostics PASS, unchanged original all-DOF IBP gate HOLD; no solver",raw_array_receipts=arraycount,raw_hashes=rawhash,geometry={"intervals":len(grid)-1,"ref_pairs":len(dist),"edges":len(edges),"exact_faces":len(actual_faces),"proxy_bound_m":float(proxy),"tube_margin":float(tube),"ref_min_gap_m":float(refgap),"curve_gap_m":float(cg),"surface_gap_minus_thickness_m":float(cg-2*TH),"P1_gap_m":float(pg),"P1_angle_lower_deg":angle_lower,"step_m":math.sqrt(float(step)),"exact_metrics_match":True},modal=modal,support=support,source_W=WT,elapsed_s=time.monotonic()-t0),indent=2,allow_nan=False))
