"""Independent saved-state vertical F4 coupon readback: no original producer, solver/time integration, geometry generation, or render."""
from pathlib import Path
from fractions import Fraction as Qr
import hashlib,time,json,math
import numpy as np
from numpy.polynomial import Polynomial as P,Legendre
from numpy.polynomial.legendre import leggauss
t0=time.monotonic();p=Path("loomcloth-vertical-gravity-mode-private-20261225")
def sha(f):
 with f.open("rb") as r:return hashlib.file_digest(r,"sha256").hexdigest()
assert sha(p/"MANIFEST.sha256")=="5ecbb676ac98350a38a0fea4326c27dd4ab6aab4d259824f7010f832042b6ef2"
pins={}
for line in (p/"MANIFEST.sha256").read_text().splitlines():
 h,n=line.split();assert n not in pins and sha(p/n)==h,n;pins[n]=h
assert sha(p/"RESULT.md")=="2b0e7bd85fa92b8ab4e0e66f691f9ca8901dc1dc67ab619440caea01e6edb89d"
for n,h in {"loomcloth-raw-extensible-strip-private-20261225/PLAN.md":"2ec0a8ad4ed374572648e5442f1fb522ed3d2e2504e8b355a2adb29e0c0d6c79","loomcloth-raw-extensible-strip-private-20261225/reference.py":"fa60a5bc296560357009cd732d65efaae649752b9da59603efd51a7a6a418ede","loomcloth-tear-curtain-local/corrected/material-f4-surrogate/f4_unit.py":"17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba","loomcloth-tear-curtain-local/corrected/material-f4-surrogate/f4_gradient.py":"1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f"}.items():assert sha(Path(n))==h
ev=json.loads((p/"actual/evidence.json").read_text());v0=json.loads((p/"actual/V0.json").read_text());v1=json.loads((p/"actual/V1-modes.json").read_text())
assert ev["status"]=="PASS_SCOPED_LINEAR_VERTICAL_COUPON" and ev["old_hold_unchanged"] and ev["full_curtain"]=="NOT_PROVEN" and ev["self_collision_response"]=="NOT_TESTED" and ev["historical_heavy_textile"]=="NOT_MEASURED"
arrays=0
def read(n):
 global arrays
 f=p/"actual"/(n+".npz");r=json.loads((p/"actual"/(n+"-receipt.json")).read_text())
 assert r["source_sha256"]==sha(p/"vertical.py") and r["plan_sha256"]==sha(p/"PLAN.md") and r["state"]=="RAW_BEFORE_SUMMARY" and r["sha256"]==sha(f)
 with np.load(f,allow_pickle=False) as d:z={k:d[k] for k in d.files}
 assert z.keys()==r["arrays"].keys()
 for k,a in z.items():
  d=r["arrays"][k]
  assert a.dtype.str==d["dtype"] and list(a.shape)==d["shape"] and hashlib.sha256(a.tobytes()).hexdigest()==d["data_sha256"] and np.isfinite(a).all()
 arrays+=len(z);return z
st=read("V0-raw");md=read("V1-modes-raw")
L=.6;w=.05;sig=.1618;g=9.81;q=sig*g;Ys=98.07/.014;Yt=98.07/.049;G=33.;Bs=7.6e-6;Bt=3.9e-6;D=.5*math.sqrt(Bs*Bt);mass=sig*L*w;wt=q*L*w;A=60e-6;thick=.0002195
assert abs(v0["mass_kg"]-mass)<1e-15 and abs(v0["reaction_N"]-wt)<1e-15
ma=lambda x:float(np.max(np.abs(x)))
def basis(n):
 f=np.ones((2*(n+1),3,3),bool);f[0]=False;f[1,:,0]=False;return f.ravel()
# Independent polynomial basis evaluation from monomial coefficients (not original Hermite evaluator).
hpoly=[P([1,0,-3,2]),P([0,1,-2,1]),P([0,0,3,-2]),P([0,0,-1,1])]
wpoly=[P([1]),P([0,1]),P([-.5,0,1.5])]
def evalH(x,h,k):return np.stack([z.deriv(k)(x)/h**k for z in hpoly],axis=-1)
def evalW(t,k):return np.stack([z.deriv(k)(t)*(2/w)**k for z in wpoly],axis=-1)
# Independently assemble full symmetric raw tangent from the manifest's source law.
# At H=(0,t,z), d length_s=Vs_z; prestress N/e times (Vs_x²+Vs_y²).
# dKss=-Vss_x+ell'/ell Vs_x, dKst=-Vst_x,dKtt=-Vtt_x; shear=Vs_y/e+Vt_z.
def analytic_mats(n):
 h=L/n;nd=2*(n+1)*9;K=np.zeros((nd,nd));M=np.zeros_like(K);gg=np.zeros(nd)
 x,wx=leggauss(20);x=(x+1)/2;wx=wx*h/2; r,wr=leggauss(6);wr=wr*w/2
 V=[evalH(x,h,k) for k in range(3)];B=[evalW(r,k) for k in range(3)]
 # Use tensor basis shape nq x 12, then full xyz vector shape nq x36.
 def T(a,b):return np.einsum("ij,kl->ikjl",V[a],B[b]).reshape(len(x)*len(r),12)
 tt={ab:T(*ab) for ab in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))}
 Wgt=np.outer(wx,wr).ravel()
 def axis(a,k):
  z=np.zeros((a.shape[0],12,3));z[:,:,k]=a;return z.reshape(-1,36)
 U0=tt[0,0];Us=tt[1,0];Ut=tt[0,1];Uss=tt[2,0];Ust=tt[1,1];Utt=tt[0,2]
 masslocal=sig*np.kron(U0.T@(Wgt[:,None]*U0),np.eye(3))
 for i in range(n):
  e=1+q*(L-(i+x)*h)/Ys;N=q*(L-(i+x)*h);e=np.repeat(e,len(r));N=np.repeat(N,len(r))
  cols=[(axis(Us,2),Ys),(axis(Ut,1),Yt),(axis(Us,1)/e[:,None]+axis(Ut,2),G),(axis(Us,0),N/e),(axis(Us,1),N/e),(axis(Uss,0)+(q/Ys/e)[:,None]*axis(Us,0),Bs),(axis(Ust,0),4*D),(axis(Utt,0),Bt)]
  k=np.zeros((36,36))
  for d,a in cols:k+=d.T@((Wgt*a)[:,None]*d)
  grad=axis(Us,2).T@(Wgt*N)-q*axis(U0,2).T@Wgt
  ids=np.arange(nd).reshape(2*(n+1),3,3)[2*i:2*i+4].ravel()
  K[np.ix_(ids,ids)]+=k;M[np.ix_(ids,ids)]+=masslocal;gg[ids]+=grad
 return K,M,gg
static={};base_cert={}
for n in (8,16):
 h=L/n;f=basis(n);K0,M0,g0=analytic_mats(n);nd=len(f);maxH=maxM=maxg=0;ener=[];mats=[]
 for o in (8,16,32):
  pref=f"n{n}_q{o}_";K=st[pref+"H"];M=st[pref+"M"];gg=st[pref+"g"];rd=st[pref+"red"];b=st[pref+"base"]
  assert K.shape==M.shape==(nd,nd) and gg.shape==rd.shape==(nd,) and b.shape==(2*(n+1),3,3)
  assert np.array_equal(f,st[pref+"free"]) and np.count_nonzero(~f)==12
  assert np.array_equal(b[:,[0,1,2],:],st[f"n{n}_q32_base"])
  maxH=max(maxH,ma(K-K0)/ma(K0));maxM=max(maxM,ma(M-M0)/ma(M0));maxg=max(maxg,ma(gg-g0))
  assert ma(K-K.T)<=1e-10*ma(K) and ma(M-M.T)<=1e-10*ma(M)
  assert ma(K-K0)<=1e-10*ma(K0) and ma(M-M0)<=1e-12*ma(M0) and ma(gg-g0)<1e-11
  forced=np.zeros_like(b);forced[0,0,2]=-wt;assert ma(rd-forced.ravel())<1e-14 and ma(gg-rd)<1e-11
  assert np.linalg.norm(gg[f])/wt<=1e-4 and ma(gg[f])/wt<=1e-5
  rigid=[];mom=[]
  for k in range(3):
   v=np.zeros_like(b);v[::2,0,k]=1;v=v.ravel();rigid.append([float(v@M@v),float(v@gg)])
   mom.append(float(np.cross(np.eye(3)[k],b).ravel()@gg))
  assert ma(np.array(rigid)-st[pref+"rigid"])<1e-15 and ma(np.array(mom)-st[pref+"moments"])<1e-15
  assert ma(np.array(rigid)[:,0]-mass)<mass*1e-10 and ma(np.array(rigid)[:,1]-[0,0,-wt])<wt*1e-6 and ma(mom)<wt*L*1e-4
  mats.append(K[np.ix_(f,f)])
  # Stored base actual coefficients: independent full 2D geometry, absolute static energy.
  u,wu=leggauss(12);u=(u+1)/2;wu*=h/2
  z=u;V=evalH(z,h,0);dV=evalH(z,h,1)
  Em=Eg=0.
  for i in range(n):
   co=b[2*i:2*i+4,0,2];pos=V@co;stretch=dV@co
   assert ma(pos-((i+z)*h+q*(L*(i+z)*h-((i+z)*h)**2/2)/Ys))<1e-10
   assert ma(stretch-(1+q*(L-(i+z)*h)/Ys))<1e-10
   Em+=w*.5*Ys*np.dot(wu,(stretch-1)**2);Eg-=w*q*np.dot(wu,pos)
  enexact=[w*q*q*L**3/(6*Ys),-q*w*(L**2/2+q*L**3/(3*Ys))]
  assert abs(Em-enexact[0])<1e-15 and abs(Eg-enexact[1])<1e-14;ener.append([float(Em),float(Eg)])
  # base y exact width, x zero; enforce all other modal coefficients vanish.
  expected=np.zeros_like(b);expected[:,0,2]=b[:,0,2];expected[::2,1,1]=w/2
  assert np.array_equal(b,expected)
 # Independent Cholesky on actual free K/M and scaled eig margins.
 K=st[f"n{n}_q32_H"][np.ix_(f,f)];M=st[f"n{n}_q32_M"][np.ix_(f,f)]
 np.linalg.cholesky((K+K.T)/2);np.linalg.cholesky((M+M.T)/2)
 scale=1/np.sqrt(np.diag(K));scaled=[a*scale[:,None]*scale[None,:] for a in mats]
 mine=float(np.linalg.eigvalsh((scaled[2]+scaled[2].T)/2)[0]);delta=max(ma(np.linalg.eigvalsh((b1-a+b1.T-a.T)/2)) for a,b1 in zip(scaled[:-1],scaled[1:]))
 assert mine>max(1e-8,8*delta)
 # Exact stored base polynomial derivative maxima check. The source 1e-12 allowance covers
 # rounding of the ACTUAL binary z and slope values relative to analytic static law.
 bb=st[f"n{n}_q32_base"];hQ=Qr(L)/n;qe=Qr(sig)*Qr(g);ys=Qr(Ys);e0=qe*Qr(L)/ys;e1=qe/ys
 e_err=Qr(0);ee_err=Qr(0)
 for i in range(n):
  aa,sa,zz,sb=map(lambda z:Qr(float(z)),bb[2*i:2*i+4,0,2])
  c0,c1,c2,c3=aa,sa,3*(zz-aa)-2*sa-sb,2*(aa-zz)+sa+sb
  d0=c1/hQ;d1=(c1+c2)/hQ;d2=(c1+2*c2+3*c3)/hQ
  dref=[1+e0-e1*hQ*(i+Qr(k,2)) for k in range(3)]
  e_err=max(e_err,*[abs(a-b) for a,b in zip([d0,d1,d2],dref)])
  ee_err=max(ee_err,abs(2*c2/hQ**2+e1),abs((2*c2+6*c3)/hQ**2+e1))
 assert e_err<Qr(1,10**12) and ee_err<Qr(1,10**12)
 base_cert[n]=(e_err,ee_err)
 static[n]={"relative_K":maxH,"relative_M":maxM,"force_diff_N":maxg,"absolute_energy":[float(ener[-1][0]),float(ener[-1][1])],"analytic_energy":enexact,"scaled_K_min":mine,"scaled_quadrature_difference":delta,"base_derivative_exact_error":[float(e_err),float(ee_err)]}
# Verify all saved eigensystems, not solve them. Vector-relative residual stricter than producer Frobenius norm scale.
modal={};free=basis(16)
for key in ("fe8","fe16","fe32","ritz16","ritz24","full8","full16"):
 K,M,la,V,re=[md[key+"_"+z] for z in ("K","M","lam","phi","residual")]
 assert K.shape==M.shape==V.shape==(len(la),len(la)) and np.all(la>0) and np.all(np.diff(la)>=0)
 np.linalg.cholesky((K+K.T)/2);np.linalg.cholesky((M+M.T)/2)
 kv=K@V;mv=(M@V)*la;res=np.linalg.norm(kv-mv,axis=0)/(np.linalg.norm(kv,axis=0)+np.linalg.norm(mv,axis=0))
 fro=np.linalg.norm(kv-mv,axis=0)/(np.linalg.norm(K)*np.linalg.norm(V,axis=0)+la*np.linalg.norm(M)*np.linalg.norm(V,axis=0))
 ortho=ma(V.T@M@V-np.eye(len(la)));assert ortho<=1e-9 and ma(fro-re)<1e-14 and ma(fro)<=1e-7
 if key.startswith("full"):
  n=int(key[4:]);f=basis(n)
  assert np.array_equal(K,st[f"n{n}_q32_H"][np.ix_(f,f)]) and np.array_equal(M,st[f"n{n}_q32_M"][np.ix_(f,f)])
 modal[key]={"min_eigenvalue":float(la[0]),"max_eigenvalue":float(la[-1]),"frequency_Hz":float(np.sqrt(la[0])/(2*np.pi)),"mass_orth_error":ortho,"vector_rel_resid_max":ma(res),"first_vector_rel_resid":float(res[0]),"producer_fro_rel_resid_max":ma(fro)}
# Independent material-space MAC using fixed uniform dense Gauss rule and polynomial evaluation.
xx,ww=leggauss(128);ss=(xx+1)*L/2;ww*=L/2
def eval1(n,b,s):
 h=L/n;i=np.minimum((s/h).astype(int),n-1);u=s/h-i
 if len(b)==2*n:b=np.r_[0.,0.,b]
 return np.sum(evalH(u,h,0)*b[2*i[:,None]+np.arange(4)],axis=1)
fine=eval1(32,md["fe32_phi"][:,0],ss);f32=modal["fe32"]["frequency_Hz"]
def MAC(a,b):return float(np.dot(a*ww,b)**2/(np.dot(a*ww,a)*np.dot(b*ww,b)))
for n in (8,16,32):
 key=f"fe{n}";m=MAC(eval1(n,md[key+"_phi"][:,0],ss),fine);modal[key]["MAC"]=m
 assert abs(m-v1[key]["MAC_vs_fe32"])<1e-12
for n in (16,24):
 key=f"ritz{n}";x=2*ss/L-1;z=np.stack([Legendre.basis(i).integ(lbnd=-1).integ(lbnd=-1)(x) for i in range(n)],axis=1)@md[key+"_phi"][:,0]
 modal[key]["MAC"]=MAC(z,fine)
 assert abs(modal[key]["MAC"]-v1[key]["MAC_vs_fe32"])<1e-12
assert modal["fe16"]["MAC"]>=.995 and modal["ritz24"]["MAC"]>=.995 and abs(modal["fe16"]["frequency_Hz"]/f32-1)<=.01 and abs(modal["ritz24"]["frequency_Hz"]/f32-1)<=.01
for n in (8,16):
 key=f"full{n}";K,M,la,V=[md[key+"_"+z] for z in ("K","M","lam","phi")];f=basis(n)
 flags=np.zeros((2*(n+1),3,3),bool);flags[:,0,0]=True;side=flags.ravel()[f];uu=np.zeros(len(K));uu[side]=md[f"fe{n}_phi"][:,0]
 # Mass projection subspace and target mode.
 ov=V.T@M@uu;j=int(np.argmax(abs(ov)));cl=np.flatnonzero(abs(la-la[j])<=1e-5*la[j]);vec=V[:,cl]@ov[cl];vec/=np.sqrt(vec@M@vec)
 oth=vec.copy();oth[side]=0;frac=float(oth@M@oth);exp=np.zeros(len(f));exp[f]=vec
 mac=MAC(eval1(n,exp.reshape(2*(n+1),3,3)[:,0,0],ss),fine);ft=float(np.sqrt(vec@K@vec)/(2*np.pi))
 assert cl.tolist()==v1[key]["cluster"] and j==v1[key]["target_index"] and float(np.sum(ov[cl]**2))>=.995 and 0<=frac<=1e-4 and mac>=.995 and abs(ft/f32-1)<=.01
 kv=K@vec;mv=(M@vec)*(vec@K@vec);assert np.linalg.norm(kv-mv)/(np.linalg.norm(kv)+np.linalg.norm(mv))<=1e-7
 modal[key].update(target_index=j,cluster=cl.tolist(),out_of_subspace_mass=frac,MAC=mac,target_Hz=ft)
 if n==16:mode=vec;spanflags=side
# Build common exact physical probes, independently use polynomial basis; no geometry output.
n=16;f=free;K,M,la,V=[md["full16_"+z] for z in ("K","M","lam","phi")];rr=st["n16_q32_g"][f];tf=np.arange(145)/24;shift=-(V.T@rr)/la;omega=np.sqrt(la)
tipglobal=np.arange(len(f)).reshape(34,3,3)[-2,0,0];tip=int(np.flatnonzero(np.flatnonzero(f)==tipglobal)[0]);mode/=mode[tip]
Eprobe=np.zeros((65*5*3,len(f)));us=np.linspace(0,L,65);ts=np.linspace(-w/2,w/2,5);ids=np.arange(len(f)).reshape(34,3,3)
for a,s in enumerate(us):
 i=min(int(s/(L/n)),n-1);u=s/(L/n)-i
 for j,t in enumerate(ts):
  h=evalH(np.array([u]),L/n,0)[0];l=evalW(np.array([2*t/w]),0)[0]
  for k in range(4):
   for a1 in range(3):Eprobe[(a*5+j)*3:(a*5+j+1)*3,ids[2*i+k,a1]]+=np.eye(3)*h[k]*l[a1]
Eprobe=Eprobe[:,f]
# Independent actual binary coefficient maxima and exact polynomial analytic basis suprema.
def geom(X):
 ex=np.zeros((len(X),len(f)));ex[:,f]=X;assert ma(ex[:,~f])==0
 C=np.max(abs(ex),axis=0).reshape(34,3,3);hQ=Qr(L)/16;wQ=Qr(w)
 hs=[[Qr(1)]*4,[Qr(3,2)/hQ,1/hQ,Qr(3,2)/hQ,1/hQ],[6/hQ**2,4/hQ**2,6/hQ**2,4/hQ**2]]
 wp=[[Qr(1)]*3,[Qr(0),2/wQ,6/wQ],[Qr(0),Qr(0),12/wQ**2]]
 ee=[]
 for a,b in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2)):
  ee.append(max(sum(Qr(float(C[2*i+j,k,z]))*hs[a][j]*wp[b][k] for j in range(4) for k in range(3) for z in range(3)) for i in range(16)))
 # At actual represented base use exact independent rational derivative deviations, included
 # in 1e-12 per bound as source. Verify full tube and P1 including stronger actual angle bound.
 p0,ds,dt,dss,dst,dtt=[z+Qr(1,10**12) for z in ee]
 qQ=Qr(sig)*Qr(g);e0=qQ*Qr(L)/Qr(Ys);e1=qQ/Qr(Ys);E=ds+e0;T=dt;er=E+T+E*T;assert er<1
 cs=(e1+dss)*(1+T)+(1+E)*dst;ct=dst*(1+T)+(1+E)*dtt
 J=E+T+2*er/(1-er)+Qr(thick)*(cs+ct)/(1-er)
 lo=1-E-T;hi=1+E+T;gap=lo*min(Qr(L)/32,Qr(w)/2)/2
 assert J<1 and lo>=max(Qr(.92),Qr(23,25)) and hi<=min(Qr(1.08),Qr(27,25)) and lo**2>=max(Qr(.98),Qr(49,50)) and hi**2<=min(Qr(1.02),Qr(51,50))
 assert gap>=max(Qr(.000440),Qr(44,100000)) and gap>2*Qr(thick) and 2*p0<=min(Qr(.0125),Qr(1,80))
 # Area lower / edge stretch upper bounds actual P1 sine of EACH triangle angle.
 restangle=math.atan(min((L/32)/(w/2),(w/2)/(L/32)))
 anglelo=math.degrees(math.asin(float((lo/hi)**2)*math.sin(restangle)));assert anglelo>=20
 return float(J),[float(k) for k in ee],float(lo),float(hi),float(gap),anglelo,float(2*p0)
runs={};steps=0;history={};errs={}
for hz in (96,192,384):
 h=1/hz;steps0=6*hz
 for tag,amp in (("zero",0.),("pos",A),("neg",-A),("half",A/2)):
  data=read(f"time-{hz}-{tag}");X,U,Acc,E=[data[k] for k in ("X","V","Acc","E")];rec=ev["runs"][f"{hz}_{tag}"]
  assert X.shape==U.shape==Acc.shape==(steps0+1,len(K)) and E.shape==(steps0+1,) and data["hz"].tolist()==[hz] and data["amp"].tolist()==[amp] and np.array_equal(data["common_index"],np.arange(145)*(hz//24))
  assert ma(X[0]-mode*amp)<1e-15 and ma(U[0])==0
  # All stored rows check velocity/displacement Newmark identities and full physical force residual.
  eq=ma(Acc@M+X@K+rr)
  xp=ma(X[1:]-X[:-1]-h*U[:-1]-h*h/4*(Acc[:-1]+Acc[1:]))
  vp=ma(U[1:]-U[:-1]-h/2*(Acc[:-1]+Acc[1:]))
  energy=.5*np.einsum("ij,ij->i",X@K,X)+.5*np.einsum("ij,ij->i",U@M,U)+X@rr
  assert eq<=1e-5*wt and xp<1e-14 and vp<1e-13 and ma(energy-E)<1e-20
  drift=ma(energy-energy[0]);rel=drift/abs(energy[0]) if amp else 0.
  if amp:assert rel<=1e-8
  # Exact semidiscrete reference of frozen numerical eigensystem, no integration.
  co=V.T@M@X[0];ref=(shift+np.cos(tf[:,None]*omega[None,:])*(co-shift))@V.T
  samples=X[data["common_index"]];dif=ma((samples-ref)@Eprobe.T)
  assert abs(dif-rec["full_probe_error_m"])<1e-14
  if amp:
   if hz==384:assert dif<=.005*abs(amp)
   errs.setdefault(tag,[]).append(dif)
   tipA=samples[:,tip];tipR=ref[:,tip];assert abs(ma(tipA)/ma(tipR)-1)<=.005
   def crosses(v):
    j=np.flatnonzero(v[1:]*v[:-1]<0);return tf[j]-v[j]/(v[j+1]-v[j])/24
   ca=crosses(tipA);cb=crosses(tipR);assert len(ca)==len(cb) and len(cb)>=3
   if hz==384:assert ma(np.diff(ca)/np.diff(cb)-1)<=.005
  J,der,lo,hi,gap,anglelo,step=geom(X);geo=rec["geom"]
  assert J==geo["chart_J_minus_R_upper"] and der==geo["derivative_l1_bounds"] and [lo,hi]==geo["P1_proxy_edge_ratio_bound"] and gap==geo["P1_proxy_nonincident_gap_lower_m"] and step==geo["all_frame_chord_step_upper_m"]
  if not amp:assert der[0]<.01*A
  runs[f"{hz}_{tag}"]={"steps":steps0,"force_N":eq,"Newmark_x_m":xp,"Newmark_v_m_s":vp,"energy_recompute_difference_J":ma(energy-E),"relative_energy_drift":rel,"probe_error_m":dif,"max_displacement":der[0],"J_upper":J,"P1_edge":[lo,hi],"P1_gap_m":gap,"actual_P1_angle_lower_deg":anglelo}
  history[tag]=X
  steps+=steps0
 zero=history["zero"];Pp=history["pos"];Pm=history["neg"];Hh=history["half"]
 # Coefficient superposition in full space; source gate uses common 65x5 probes.
 assert ma(Pp+Pm-2*zero)<1e-12 and ma(Pp+zero-2*Hh)<1e-12
 history.clear()
assert steps==16128
ratios={k:[a/b for a,b in zip(v[:-1],v[1:])] for k,v in errs.items()}
assert all(3<=a<=5 for v in ratios.values() for a in v)
print(json.dumps(dict(scope="bounded near-flat vertical F4 linearized coupon; no general cloth/tear/contact/actual render",manifest_files=len(pins),array_checks=arrays,steps=steps,source_weight_N=wt,mass_kg=mass,static=static,modal=modal,temporal=runs,time_ratio=ratios,most_strict_P1_angle_lower_deg=min(a["actual_P1_angle_lower_deg"] for a in runs.values()),elapsed_s=time.monotonic()-t0),indent=2,allow_nan=False))
