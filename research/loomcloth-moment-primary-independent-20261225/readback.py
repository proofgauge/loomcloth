"""Saved-only independent moment-primary enclosure readback. No producer import/IVP/solver."""
from pathlib import Path
from fractions import Fraction as Q
import time,math,json,hashlib,bisect
import numpy as np
t0=time.monotonic();p=Path("loomcloth-moment-primary-strip-private-20261225");old=p.parent/"loomcloth-raw-extensible-strip-private-20261225"
pins={"PLAN.md":"3b70dcdd07898fb36ef6725f7d4aeb8484db711a8dc7fe1318830b2f1ba51788","moment.py":"01c3b94cb632ee4ea47967fa89a49f410a1cc3131b0974594501c1418d66d176","actual/failure.json":"b601413748b82a84a18a113f4e59205f44766842da1544da05dc1c020e368f91","actual/strong-certificate.json":"39170182c98c17854ca3c7bf557ee5c3d3d463baea30dbc314eff531b12dbb71","actual/preflight.json":"849030b50e792a94ce981b787cfa381af100b0d6ee086297ca8f9c6d4cb32c8a","actual/mu-raw-receipt.json":"82c1ebf686f86e80f9438e9bcd4408024a5901a6293022d7f366de2dd12661b0","actual/strong-raw-receipt.json":"51e36a13301d0f4f989e1d72c063ee381bec4031dab33b7ed0b9610c53ea35be","actual/angle-ivp-raw-receipt.json":"75fd76131681c6196131ba44816e804020a226e2356b7a2bb27908fb89da6c9c","actual/angle-comparison-raw-receipt.json":"4c6e88d6c2c43a482578975a95283be417171a7178613a55612d006e8c6e10ee","actual/picard-raw-receipt.json":"9c207bbabda0c8d5b31d23d62e1ccfec5b3b3cb729b54746122b15776afb4203","actual/root-prefix-raw-receipt.json":"7ee49d50919779726704a7f56a0b46557d1eccc02c41199d4108db33a1423d9a"}
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
for n,h in pins.items():assert sha(p/n)==h,n
assert sha(old/"reference.py")=="fa60a5bc296560357009cd732d65efaae649752b9da59603efd51a7a6a418ede"
assert sha(old/"actual/bvp-raw.npz")=="f4f95950a43a2065f8fb7c7b0fe72726d9b1375c459859711d71f7a1b7b33f51"
assert sha(old/"actual/root-raw.npz")=="848e71726eb7e53365f5cec5148f4c5d79baf2ca9d4c5c8e0072c1ff502a0484"
assert sha(old/"actual/failure.json")=="744e324a9d8fddcbfca3e4866ee030ed69ad30696ff946d8601d28751a2aa643"
fail=json.loads((p/"actual/failure.json").read_text());assert fail["status"]=="HOLD" and fail["old_HOLD_unchanged"] and fail["stage"]=="INDEPENDENT_ANGLE_IVP" and fail["error"]=="need at least one array to concatenate"
assert not (p/"actual/root-raw.npz").exists() and not (p/"actual/geometry-raw.npz").exists()
hashes={};count=0
def load(name):
 global count
 f=p/"actual"/(name+"-raw.npz");receipt=json.loads((p/"actual"/(name+"-raw-receipt.json")).read_text());h=sha(f);hashes[name]=h
 assert h==receipt["raw_sha256"] and receipt["plan_sha256"]==pins["PLAN.md"] and receipt["source_sha256"]==pins["moment.py"] and receipt["state"]=="RAW_PRESERVED_BEFORE_SUMMARY"
 with np.load(f,allow_pickle=False) as d:r={k:d[k] for k in d.files}
 assert r.keys()==receipt["arrays"].keys()
 for k,a in r.items():
  m=receipt["arrays"][k];assert a.dtype.str==m["dtype"] and list(a.shape)==m["shape"] and hashlib.sha256(a.tobytes()).hexdigest()==m["sha256"]
  if a.dtype.kind=="f":assert np.isfinite(a).all()
 count+=len(r);return r
m=load("mu");s=load("strong");ar=load("angle-ivp");c=load("angle-comparison");pc=load("picard");r=load("root-prefix")
certificate=json.loads((p/"actual/strong-certificate.json").read_text())
with np.load(old/"actual/bvp-raw.npz",allow_pickle=False) as bv:
 assert m["x"].tobytes()==bv["x"].tobytes() and m["mu_y"].tobytes()==bv["y"][1].tobytes() and m["mu_yp"].tobytes()==bv["yp"][1].tobytes()
with np.load(old/"actual/root-raw.npz",allow_pickle=False) as d:prev={k:d[k] for k in d.files}
assert np.array_equal(prev["coeff_fraction"][1],m["mu_coeff_rational"])
L=.06;w=.005;Y=98.07/.014;B=7.6e-6;q=.025*.1618*9.81
beta0=q*L**3/B;gamma0=B/(Y*L**2);beta=Q(beta0);gamma=Q(gamma0);Q1=Q(1)
x=list(map(Q,m["x"].tolist()));y=list(map(Q,m["mu_y"].tolist()));yp=list(map(Q,m["mu_yp"].tolist()))
assert len(x)==327 and x[0]==0 and x[-1]==1 and y[-1]==0 and all(a<b for a,b in zip(x[:-1],x[1:]))
# Exact Bernstein endpoint controls, first/second derivative controls and cumulative degree-4 antiderivative.
bcs=[];dcs=[];ddcs=[];ics=[];cum=[Q(0)]
for i,h in enumerate([b-a for a,b in zip(x[:-1],x[1:])]):
 b0,b3=y[i],y[i+1];b1=b0+h*yp[i]/3;b2=b3-h*yp[i+1]/3
 b=[b0,b1,b2,b3]
 powc=[b0,3*(b1-b0),3*(b2-2*b1+b0),b3-3*b2+3*b1-b0]
 assert powc==list(map(Q,m["mu_coeff_rational"][i]))
 d=[3*(z-v)/h for v,z in zip(b[:-1],b[1:])];dd=[2*(z-v)/h for v,z in zip(d[:-1],d[1:])]
 assert d[0]==yp[i] and d[-1]==yp[i+1]
 ii=[cum[-1]]
 for a in b:ii.append(ii[-1]+h*a/4)
 cum.append(ii[-1]);bcs.append(b);dcs.append(d);ddcs.append(dd);ics.append(ii)
assert cum==list(map(Q,m["theta0_cumulative_rational"]))
mu0=min(min(a) for a in bcs);M=max(max(a) for a in bcs);M1=max(max(map(abs,a)) for a in dcs);M2=max(max(map(abs,a)) for a in ddcs)
# Branch and derivative bound derivation independent from saved scalar report.
branchlo=Q(.999);branchhi=Q(1.001)
assert mu0>=0 and M<=beta*branchhi/2
# At theta in [0,.189], use sin<=theta; verify sign at given global domain endpoints.
assert branchlo-1+gamma*M*M/branchlo**3<0 and branchhi-1-gamma*beta*Q(189,1000)>0
elo=1-gamma*M*M/branchlo**3;ehi=1+gamma*beta*Q(189,1000)
thmax=cum[-1]/elo**2;cf=1-3*gamma*M*M/elo**4
assert branchlo<elo<=1<=ehi<branchhi and thmax<=Q(189,1000) and cf>0
T1=M/elo**2
E1=gamma*(2*M*M1/elo**3+beta*(thmax+T1))/cf
T2=M1/elo**2+2*M*E1/elo**3
Fuu=gamma*(2*(M1*M1+M*M2)/elo**3+beta*(2*T1+thmax*T1*T1+T2))
FuE=6*gamma*M*M1/elo**4;FEE=12*gamma*M*M/elo**5
E2=(Fuu+2*FuE*E1+FEE*E1*E1)/cf
Mf2=beta*(2*(E1+ehi*thmax*T1)+E2+2*E1*thmax*T1+ehi*(T1*T1+thmax*T2))
Kl=2*M*gamma*beta/(elo**3*cf)
picbound=Kl*max(cum[-1]/elo**2-cum[-1],cum[-1]-cum[-1]/ehi**2)
assert Kl<Q(1,10**6)
assert float(Mf2)==certificate["Mf2"] and [float(elo),float(ehi)]==certificate["ell_global"] and float(thmax)==certificate["theta_upper"] and float(Kl)==certificate["picard_Lipschitz"]
# Bezier direct Bernstein evaluation (not producer local power/Horner).
def bez(ctrl,t):
 n=len(ctrl)-1
 return sum(math.comb(n,j)*q*t**j*(1-t)**(n-j) for j,q in enumerate(ctrl))
def value(u):
 i=max(0,min(len(x)-2,bisect.bisect_right(x,u)-1));t=(u-x[i])/(x[i+1]-x[i])
 return bez(bcs[i],t),bez(dcs[i],t),bez(ics[i],t)
def clipdy(x,direction):
 z=x*(1<<80);k=z.numerator//z.denominator if direction=="lo" else -((-z.numerator)//z.denominator)
 return Q(k,1<<80)
def out(lo,hi):
 assert lo<=hi
 return clipdy(lo,"lo"),clipdy(hi,"hi")
def trig(v):
 # Alternating Taylor exact rational polynomials with one-next-term absolute remainder.
 assert 0<=v<=Q(1,2);v2=v*v;s=a=v;c=b=Q(1)
 for i in range(1,6):
  a=-a*v2/((2*i)*(2*i+1));b=-b*v2/((2*i-1)*(2*i));s+=a;c+=b
 erra=abs(a*v2/(12*13));errb=abs(b*v2/(11*12))
 return (s-erra,s+erra),(c-errb,c+errb)
def end(u):
 mu,md,t0=value(u);th=out(t0/ehi**2,t0/elo**2);assert 0<=th[0]<=th[1]<=Q(1,2)
 s0,c0=trig(th[0]);s1,c1=trig(th[1]);sin=out(s0[0],s1[1]);cos=out(c1[0],c0[1]);assert cos[0]>0
 lo,hi=out(1+gamma*(beta*(1-u)*sin[0]-mu*mu/elo**3),1+gamma*(beta*(1-u)*sin[1]-mu*mu/ehi**3))
 lo=max(lo,elo);hi=min(hi,ehi);assert lo<=hi
 f=out(beta*(1-u)*lo*cos[0],beta*(1-u)*hi*cos[1]);return md,f
rows=s["interval_bounds_rational"];disp=s["interval_bounds_display"]
grid=sorted(set(x+[Q(j,4096) for j in range(4097)]))
assert len(rows)==len(grid)-1==4171 and disp.shape==(4171,3)
worst=Q(0);wi=None;previous=end(grid[0]);mins=Q(1)
for k,(a,b) in enumerate(zip(grid[:-1],grid[1:])):
 m0,f0=previous;m2,f1=end(b);previous=m2,f1
 mid=value((a+b)/2)[1];m1=2*mid-(m0+m2)/2
 # Exact Bernstein hull of derivative quadratic + exact linear endpoint enclosures,
 # plus affine interpolation error from the analytic bound on the true f''.
 lower=min(m0+f0[0],m1+(f0[0]+f1[0])/2,m2+f1[0])-Mf2*(b-a)**2/8
 upper=max(m0+f0[1],m1+(f0[1]+f1[1])/2,m2+f1[1])+Mf2*(b-a)**2/8
 exact=clipdy(max(abs(lower),abs(upper))/beta,"hi")
 assert [a,b,exact]==list(map(Q,rows[k])) and np.array_equal(np.array([float(a),float(b),float(exact)]),disp[k])
 assert exact<=Q(1,10**7);mins=min(mins,exact)
 if exact>worst:worst=exact;wi=(a,b)
assert worst==Q(str(s["worst_rational"].item()))==Q(certificate["upper_rational"]) and list(wi)==list(map(Q,s["worst_interval_rational"])) and certificate["pass"] and float(worst)==certificate["upper"]
# Saved 563 comparison samples, exact angle coarse enclosure, independent fixed branch evaluation.
ma=lambda z:float(np.max(np.abs(z)))
u=c["u"];sample=sorted(set(np.arange(257)/256)|set((m["x"][:-1]+m["x"][1:])/2))
assert np.array_equal(u,np.asarray(sample)) and np.array_equal(u,pc["u"])
val=np.array([[float(a) for a in value(Q(float(z)))] for z in u]);mu=val[:,0];md=val[:,1];int0=val[:,2]
assert ma(c["DOP_state"][1]-mu)<1e-15 and ma(c["RK_state"][1]-mu)<1e-15
low=int0/float(ehi)**2;high=int0/float(elo)**2
assert ma(low-c["theta_lo"])<1e-15 and ma(high-c["theta_hi"])<1e-15
for th in (c["DOP_state"][0],c["RK_state"][0]):
 assert min(th-low)>-2e-15 and min(high-th)>-2e-15
assert ma(c["DOP_state"][0]-c["RK_state"][0])<=1e-7
pdist=ma(pc["picard_q32"]-c["DOP_state"][0]);pq=max(ma(pc["picard_q8"]-pc["picard_q32"]),ma(pc["picard_q16"]-pc["picard_q32"]))
assert pdist<=float(picbound)+1e-11 and pq<=1e-11
# One explicit correction evaluates immutable angle/μ data's algebraic law (not integration).
th=c["DOP_state"][0];E=1-gamma0*(mu**2-beta0*(1-u)*np.sin(th));E-=(E-1+gamma0*(mu**2/E**3-beta0*(1-u)*np.sin(th)))/(1-3*gamma0*mu**2/E**4)
assert ma(E-1+gamma0*(mu**2/E**3-beta0*(1-u)*np.sin(th)))<1e-14
res=-md/beta0-(1-u)*E*np.cos(th)
assert ma(res)<1e-7
ru=r["u"];rr=np.searchsorted(u,ru);assert np.array_equal(u[rr],ru)
assert ma(r["state"]-c["DOP_state"][:,rr])<1e-15 and ma(r["ell"]-E[rr])<1e-14
theta,muR=r["state"];e=r["ell"];theta1,mu1=r["d"];theta2,mu2=r["dd"]
assert ma(theta1-muR/e**2)<1e-15
ep=gamma0*(beta0*((1-ru)*np.cos(theta)*theta1-np.sin(theta))-2*muR*mu1/e**3)/(1-3*gamma0*muR**2/e**4)
assert ma(ep-r["ell_u"])<1e-18 and ma(theta2-(mu1/e**2-2*muR*ep/e**3))<1e-14
mm=B/L*e**2*theta1
strong=-(B/L**2*(2*e*ep*theta1+e**2*theta2))-q*L*(1-ru)*e*np.cos(theta)
assert ma(mm-r["actual_m"])<1e-18 and ma(strong-r["actual_Rtheta"])<1e-14 and ma(strong/(q*L)-res[rr])<1e-14
assert ma(r["xy"]-r["independent_xy"])<=1e-8 and ma(r["xy"]-prev["shoot_positions"])<=1e-8
assert np.array_equal(r["xy"],r["quad32"][:,:2])
for key in ("DOP","RK"):
 tx=ar[key+"_u"];ys=ar[key+"_values"];assert tx[0]==0 and tx[-1]==1 and np.all(np.diff(tx)>0) and ys[0,0]==0
# No native dense-output coefficient arrays saved, so independent finite differences cannot be reconstructed.
# Endpoint FD masks are both empty on actual cell midpoint sets, source angular_fd nevertheless calls them.
empty_masks=[]
for h in (2**-16,2**-17):
 mid=(m["x"][:-1]+m["x"][1:])/2;mid=mid[np.diff(m["x"])>8*h]
 maskA=mid<2*h;maskB=mid>1-2*h
 empty_masks.append([len(mid),int(maskA.sum()),int(maskB.sum())])
assert empty_masks==[[326,0,0],[326,0,0]]
print(json.dumps(dict(scope="frozen moment exact all-domain residual certificate PASS; entire original run HOLD, independent FD/geometry/weak/modal absent",hashes=hashes,array_receipt_checks=count,interval_count=len(grid)-1,exact_bounds_reproduced=True,worst_rational=str(worst),worst=float(worst),worst_interval=[str(a) for a in wi],min_upper=float(mins),mu_minmax=[float(mu0),float(M)],mu_deriv_bound=float(M1),mu_second_bound=float(M2),ell_range=[float(elo),float(ehi)],theta_upper=float(thmax),Fell_lower=float(cf),Mf2=float(Mf2),Klip=float(Kl),picard_theory_bound=float(picbound),picard_numeric_difference=pdist,picard_q_8_16_vs_32_max=pq,angle_DOP_RK_max=ma(c["DOP_state"][0]-c["RK_state"][0]),actual_Rtheta_relative_563_sample=ma(res),actual_Rtheta_relative_257_sample=ma(strong)/(q*L),stretch_actual_range=[float(e.min()),float(e.max())],old_shoot_position_diff_m=ma(r["xy"]-prev["shoot_positions"]),two_actual_position_diff_m=ma(r["xy"]-r["independent_xy"]),actual_arc_m=float(r["quad32"][-1,2]),clamp_moment_Nm=float(w*mm[0]),gravity_moment_Nm=float(w*r["quad32"][-1,6]),tip_moment_Nm=float(w*mm[-1]),FD_empty_masks=empty_masks,elapsed_s=time.monotonic()-t0),indent=2,allow_nan=False))
