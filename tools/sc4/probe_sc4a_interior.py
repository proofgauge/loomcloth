"""SC4A-interior, one independent strengthened static diagnostic.
All physical gates and original frozen certificate remain unchanged.
Use exact rational residuals and certified outward sqrt/float conversion.
No accepted state, simulation, render, repair, retry or retuning.
"""
from pathlib import Path
import sys,math,time,resource,argparse,json,hashlib
from fractions import Fraction as Q
from functools import reduce
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'sc4a-coupled-endpoint'
sys.path.insert(0,str(OLD))
import probe_sc4a as a
s=a.s
OLD_SHA='20b36c7bffcec21e74c7ed77e27ab66c5fde1ced7b67715a14349ba650305562'
OLD_FILES={'evidence.json':'6d1a068c84d12a22a5eb7b49801702744555add9af656ac0dc4f962ed2bcb83c',
           'frozen-certificates.json':'9b38776a35a25d03b8c9ac4f5d8a682f6d80cfa7b2f6d4163adddce65c145830',
           'static-input.npz':'bc6dfb1cd54d7f614d090b6b8ff6e81972bcb38fe83f0d16fd6ed62da11c2bbd'}
TAU=Q(float(a.KKT));DELTA=2*TAU
LOW=max(Q(23,25),Q(.92));HIGH=min(Q(27,25),Q(1.08))
ALO=max(Q(49,50),Q(.98));AHI=min(Q(51,50),Q(1.02))
G=Q(s.GUARD_NUM,s.GUARD_DEN);SCALE=Q(s.RESPONSE);STEP=Q(s.MAXSTEP)
# No observed residual magnitude is used for any search margin.
def ck(ok,msg):a.ck(ok,msg)
def asQ(p):return [tuple(Q(float(t)) for t in row) for row in p]
def sub(x,y):return tuple(a-b for a,b in zip(x,y,strict=True))
def add(x,y):return tuple(a+b for a,b in zip(x,y,strict=True))
def mul(x,t):return tuple(a*t for a in x)
def dot(x,y):return sum(a*b for a,b in zip(x,y,strict=True))
def cross(x,y):return (x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0])
def lowfloat(z):
    y=float(z);ck(math.isfinite(y),"unrepresentable exact residual")
    if Q(y)>z:y=math.nextafter(y,-math.inf)
    ck(math.isfinite(y) and Q(y)<=z,"outward conversion")
    return y
def sqrt_bounds(z):
    """Certified by exact squares, not assumed libm accuracy."""
    ck(z>=0,"negative squared norm")
    if z==0:return Q(0),Q(0)
    f=float(z);ck(math.isfinite(f) and f>0,"unrepresentable sqrt radicand")
    y=math.sqrt(f);ck(math.isfinite(y) and y>0,"invalid sqrt seed")
    lo=hi=y
    for _ in range(4):
        if Q(lo)**2<=z:break
        lo=math.nextafter(lo,0.)
    for _ in range(4):
        if Q(hi)**2>=z:break
        hi=math.nextafter(hi,math.inf)
    L,H=Q(lo),Q(hi)
    ck(0<L<=H and L*L<=z<=H*H,"exact outward sqrt verification")
    return L,H
def ratio_low(n,dlo,dhi):
    ck(0<dlo<=dhi,"ratio denominator")
    return n/(dhi if n>=0 else dlo)
def edge_min_sq(u,v):
    d=sub(v,u);dd=dot(d,d)
    t=max(Q(0),min(Q(1),-dot(u,d)/dd)) if dd else Q(0)
    vv=add(u,mul(d,t));return dot(vv,vv)
def controls():
    for z in [Q(1),Q(2),Q(3,7),Q(1,2**100),Q(2**100,3),Q(.025)**4]:
        lo,hi=sqrt_bounds(z);ck(lo*lo<=z<=hi*hi,"sqrt control")
    for z in [Q(1,3),Q(-1,3),Q(1,2**100),Q(-1,2**100)]:
        v=lowfloat(z);ck(Q(v)<=z and Q(math.nextafter(v,math.inf))>z,"float lower control")
    u=(Q(1),Q(0),Q(0))
    ck(edge_min_sq(u,u)==1 and edge_min_sq(u,mul(u,-1))==0 and edge_min_sq(u,mul(u,2))==1 and edge_min_sq(u,mul(u,Q(1,2)))==Q(1,4),"edge min branches")
    return dict(exact_square_enclosures=6,exact_lower_conversions=4,edge_min_cases=4)
class RobustMaterial:
    def __init__(self,p,R,F,E,pins):
        self.p=asQ(p);self.R=asQ(R);self.F=F.tolist();self.E=E.tolist();self.pins=pins
        self.ef=[any(not pins[i] for i in e) for e in self.E];self.ff=[any(not pins[i] for i in f) for f in self.F]
        self.edges=[];self.faces=[]
        for i,j in self.E:
            u=sub(self.p[j],self.p[i]);rest=sub(self.R[j],self.R[i]);L2=dot(rest,rest)
            ck(L2>0 and LOW**2<=dot(u,u)/L2<=HIGH**2,"fixed start exact edge")
            self.edges.append((u,L2))
        for i,j,k in self.F:
            u=sub(self.p[j],self.p[i]);v=sub(self.p[k],self.p[i]);n=cross(u,v)
            rest=cross(sub(self.R[j],self.R[i]),sub(self.R[k],self.R[i]));A2=dot(rest,rest);ns=dot(n,n)
            dl,dh=sqrt_bounds(ns*A2);al,ah=sqrt_bounds(A2)
            ck(A2>0 and LOW**2<=ns/A2<=HIGH**2,"fixed start exact face")
            self.faces.append((u,v,n,A2,dl,dh,al,ah))
        self.restlo=sum(f[-2] for f in self.faces);self.resthi=sum(f[-1] for f in self.faces)
    def evaluate(self,q):
        vals=[[],[],[],[],[],[]];names=[[],[],[],[],[],[]];area_lo=Q(0);area_hi=Q(0)
        for k,((i,j),(u,L2)) in enumerate(zip(self.E,self.edges,strict=True)):
            v=sub(q[j],q[i]);lo=edge_min_sq(u,v)/L2-LOW**2;hi=HIGH**2-dot(v,v)/L2
            if self.ef[k]:
                vals[0].append(lo);names[0].append(('edge_low',k));vals[1].append(hi);names[1].append(('edge_high',k))
            else:ck(min(lo,hi)>=0,"fixed original exact edge residual")
        for k,((i,j,l),f) in enumerate(zip(self.F,self.faces,strict=True)):
            u0,v0,n0,A2,dl,dh,al,ah=f
            u1=sub(q[j],q[i]);v1=sub(q[l],q[i]);n1=cross(u1,v1)
            nb=mul(add(cross(u0,v1),cross(u1,v0)),Q(1,2))
            v=[ratio_low(dot(nb,n0),dl,dh)-LOW,ratio_low(dot(n1,n0),dl,dh)-LOW,
               HIGH**2-dot(nb,nb)/A2,HIGH**2-dot(n1,n1)/A2]
            an,bn=sqrt_bounds(dot(n1,n1));ck(an>0,"degenerate exact face");area_lo+=an;area_hi+=bn
            if self.ff[k]:
                for j2,lab in enumerate(('face_B_low','face_1_low','face_B_high','face_1_high'),2):
                    vals[j2].append(v[j2-2]);names[j2].append((lab,k))
            else:ck(min(v)>=0,"fixed original exact face residual")
        values=sum(vals,[])+[area_lo/self.resthi-ALO,AHI-area_hi/self.restlo]
        labels=sum(names,[])+[('area_total_low',0),('area_total_high',0)]
        for i,(p,x) in enumerate(zip(self.p,q,strict=True)):
            d=sub(x,p);val=1-dot(d,d)/STEP**2
            if self.pins[i]:ck(val>=0,"fixed original exact step")
            else:values.append(val);labels.append(('step',i))
        return values,labels
class RobustContact:
    def __init__(self,p,qstar,pins,leaves,keys):
        self.keys=[tuple(k) for k in keys];table={};P=asQ(p);X=asQ(qstar);allrows=zero=fixed=0
        for r in leaves:
            v=r['vertex_ids'];cut=1 if r['kind']==0 else 2
            n=r['axis'];gcd=reduce(math.gcd,(abs(t) for t in n));ck(gcd>0,"zero axis")
            n=tuple(t//gcd for t in n);nl,nh=sqrt_bounds(Q(dot(n,n)))
            for u in (r['left'],r['right']):
                t=Q(u,r['den'])
                for i in v[:cut]:
                    for j in v[cut:]:
                        allrows+=1;known=dot(n,sub(P[i],P[j]))
                        # At already fixed endpoints do the exact squared
                        # sign proof, not a positive inward margin.
                        if t==0 or (pins[i] and pins[j]):
                            val=known if t==0 else (1-t)*known+t*dot(n,sub(X[i],X[j]))
                            ck(val>=0 and val*val>=G*G*dot(n,n),"fixed/t0 exact guard")
                            if t==0:zero+=1
                            else:fixed+=1
                            continue
                        key=(i,j,*n);bound=(G*nh-(1-t)*known)/t
                        if key not in table or table[key][0]<bound:table[key]=(bound,nl,nh)
        ck(set(table)==set(self.keys),"exact contact row canonical coverage")
        self.rows=[table[k] for k in self.keys];self.stats=dict(original_rows=allrows,zero_time=zero,allfixed=fixed,unique_variable=len(table))
        # Old q* must pass all strengthened-from-rounding bound rows at
        # original physical threshold; no reinterpretation of old leaves.
        ck(min(self.evaluate(X))>=0,"qstar exact contact lower reconstruction")
    def evaluate(self,q):
        ans=[]
        for key,(bound,nl,nh) in zip(self.keys,self.rows,strict=True):
            i,j,*n=key;num=dot(n,sub(q[i],q[j]))-bound
            ans.append(ratio_low(num,nl*SCALE,nh*SCALE))
        return ans
def run(out):
    start=time.monotonic();cpu=time.process_time();out.mkdir(parents=True,exist_ok=False)
    report=dict(status="SC4A-interior separate static diagnostic; no accepted state/physical dynamics",passed=False,
                declared=dict(tau_normalized=float(TAU),search_margin_normalized=float(DELTA),maxiter=a.MAXITER,ftol=a.FTOL,wall_cap_s=60,internal_cap_s=a.CAP,one_solve=True,original_guard_m=float(G),old_gates_unchanged=True,no_repair=True,no_retry=True),
                source_sha256=s.sha(__file__))
    def save():
        report.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (out/'evidence.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    try:
        ck(s.sha(a.__file__)==OLD_SHA,"old SC4A source")
        for path,h in a.SHA.items():ck(s.sha(path)==h,"original source provenance")
        for name,h in OLD_FILES.items():ck(s.sha(OLD/'actual-sc4a'/name)==h,"old SC4A input "+name)
        ck(s.blob(s.finite.__file__)==s.FA and s.blob(s.scalar.__file__)==s.FS,"independent finite source")
        original=json.loads((OLD/'actual-sc4a/evidence.json').read_text())
        ck(not original['passed'] and not original['geometry_feasible'],"prior HOLD preserved")
        saved=a.load(OLD/'actual-sc4a/static-input.npz');leaves=json.loads((OLD/'actual-sc4a/frozen-certificates.json').read_text())
        c,R,P0,pins,F,E,L,A,pairs,pidx=s.make();m=c.area*c.params.mass
        for k,v in [('rest',R),('initial',P0),('faces',F),('edges',E),('pins',np.flatnonzero(pins)),('mass',m)]:
            ck(np.array_equal(saved[k],v),"exact fixture "+k)
        q_e=saved['event'];qstar=saved['rejected'];ve=saved['event_velocity'];p12=saved['outer_start'];dt=float(saved['duration'])
        target=s.driver(P0,13);expected=q_e+dt*ve;expected[pins]=target[pins]
        ck(np.array_equal(expected,qstar) and np.array_equal(qstar[pins],target[pins]),"exact recorded remainder")
        reproduced,cert=a.exact_leafs(q_e,qstar,F,E,pairs,pidx,original['input']['old_thickness_contact'],start)
        ck(reproduced==leaves and cert['certified_leaves']==257,"frozen exact leaf reproduction")
        ck(a.exact_frozen(q_e,qstar,leaves)['pass_exact'],"exact original frozen gate")
        row,b,keys,rs=a.contact_rows(q_e,qstar,leaves,pins)
        ck(np.array_equal(saved['contact_jac'],row) and np.array_equal(saved['contact_rhs'],b) and saved['contact_keys'].tolist()==[[str(z) for z in k] for k in keys],"identical original normalized rows")
        robust=RobustContact(q_e,qstar,pins,leaves,keys)
        ck(robust.stats['original_rows']==1888 and robust.stats['unique_variable']==508,"whole exact contact set")
        rm=RobustMaterial(q_e,R,F,E,pins);om=RobustMaterial(p12,R,F,E,pins)
        rem=a.Material(q_e,F,E,L,A,pins);outer=a.Material(p12,F,E,L,A,pins)
        free=~pins;sc=s.RESPONSE*math.sqrt(float(np.mean(m[free])));scale=sc/np.sqrt(m[free])
        report['preflight']=dict(controls=controls(),input_sha=OLD_FILES['static-input.npz'],frozen_sha=OLD_FILES['frozen-certificates.json'],source_sha=OLD_SHA,contact=robust.stats,
                                 old_material=original['input']['old_material'],old_contact=cert,dt=dt)
        cache_y=None;cache=None;evals=0
        def evalall(y):
            nonlocal cache_y,cache,evals
            a.deadline(start)
            if cache_y is not None and np.array_equal(cache_y,y):return cache
            x=qstar.copy();x[free]+=scale[:,None]*y.reshape(-1,3)
            ck(np.isfinite(x).all(),"nonfinite represented candidate")
            z1,G1,n1=rem.evalu(x);z2,G2,n2=outer.evalu(x)
            z3=row.reshape(len(row),-1)@x.ravel()-b
            xx=asQ(x);w1,l1=rm.evaluate(xx);w2,l2=om.evaluate(xx);w3=robust.evaluate(xx)
            ck(l1==n1 and l2==n2 and len(w3)==len(z3),"exact residual indexing")
            w=w1+w2+w3
            lower=np.array([lowfloat(z) for z in w]);tight=np.array([lowfloat(z-DELTA) for z in w])
            Gfull=np.concatenate((G1,G2,row));J=(Gfull[:,free]*scale[None,:,None]).reshape(len(Gfull),-1)
            nominal=np.r_[z1,z2,z3]
            ck(len(tight)==776 and np.isfinite(J).all() and np.isfinite(lower).all(),"constraint data")
            # Lower bound and tightened residual are both downward-rounded
            # from rational enclosures. The jacobian is the analytic
            # derivative of nominal g; not claimed as derivative of the
            # outward-rounded step function.
            names=[('remainder',*n) for n in n1]+[('outer',*n) for n in n2]+[('frozen_contact',i) for i in range(len(row))]
            cache_y=y.copy();cache=(x,tight,lower,nominal,Gfull,J,names,w);evals+=1
            return cache
        zero=np.zeros(3*free.sum());base=evalall(zero)
        d=np.cos(np.arange(len(zero),dtype=float)*1.23456789);d/=np.linalg.norm(d);eps=1e-6
        fd=(evalall(eps*d)[1]-evalall(-eps*d)[1])/(2*eps);ana=base[5]@d;near=base[1]<.02
        ck(a.ma((fd-ana)[near])<=1e-6,"analytic nominal/robust lower derivative control")
        report['preflight'].update(variable_constraints=len(base[1]),initial_negative=int(np.sum(base[1]<0)),derivative_near_max=a.ma((fd-ana)[near]),derivative_all_max=a.ma(fd-ana))
        report['iterates']=[];save()
        def callback(y):
            r=evalall(y);report['iterates'].append(dict(iteration=len(report['iterates'])+1,objective=.5*float(y@y),tight_min=float(r[1].min()),original_lower_min=float(r[2].min())))
            a.deadline(start)
        t0=time.monotonic();cc0=time.process_time()
        res=minimize(lambda y:.5*float(y@y),zero,jac=lambda y:y,method='SLSQP',
                     constraints=[dict(type='ineq',fun=lambda y:evalall(y)[1],jac=lambda y:evalall(y)[5])],
                     callback=callback,options=dict(maxiter=a.MAXITER,ftol=a.FTOL,disp=False))
        report['solver']=dict(success=bool(res.success),status=int(res.status),message=str(res.message),iterations=int(res.nit),evaluations=evals,objective=float(res.fun),wall_s=time.monotonic()-t0,cpu_s=time.process_time()-cc0)
        x,tight,lower,nominal,Gfull,J,names,w=evalall(np.asarray(res.x,float));mu=np.asarray(res.multipliers,float)
        ck(mu.shape==tight.shape and np.isfinite(mu).all(),"finite multipliers")
        report['kkt']=dict(primal=max(0.,-float(tight.min())),dual=max(0.,-float(mu.min())),stationarity=a.ma(res.x-J.T@mu),complementarity=a.ma(mu*tight))
        report['solver_kkt_pass']=bool(res.success and max(report['kkt'].values())<=a.KKT)
        report['certified_interior']=dict(minimum_lower=float(min(lower)),min_exact_lower_num=str(min(w).numerator),min_exact_lower_den=str(min(w).denominator),
                  minimum_tightened=float(min(tight)),all_exact_lower_at_least_tau=bool(min(w)>=TAU),float_lower_at_least_tau=bool(all(Q(float(z))>=TAU for z in lower)),
                  max_nominal_minus_lower=float(np.max(nominal-lower)),original_lower_negative_count=int(np.sum(lower<0)))
        cand=out/'unaccepted-static-candidate.npz'
        np.savez(cand,positions=x,scaled_x=res.x,tightened_residual=tight,original_lower=lower,nominal=nominal,multipliers=mu,full_nominal_jacobian=Gfull,names=np.asarray([str(k) for k in names]))
        report['candidate_sha256']=s.sha(cand);save()
        a.deadline(start)
        report['frozen_final']=a.exact_frozen(q_e,x,leaves)
        report['remainder_final']=dict(material=s.metric(q_e,x,F,E,L,A),chord=s.cert(q_e,x,F,E,pairs,pidx),finite=s.finite_check(x,F),step=float(s.norm(x-q_e).max()))
        a.deadline(start)
        report['outer_final']=dict(material=s.metric(p12,x,F,E,L,A),chord=s.cert(p12,x,F,E,pairs,pidx),step=float(s.norm(x-p12).max()))
        report['pin_error_m']=float(s.norm(x[pins]-target[pins]).max())
        v=(x-q_e)/dt;report['integral_error_m']=float(s.norm(x-q_e-dt*v).max());frac=original['input']['fraction']
        report['clock_error_s']=abs((12.+frac)/s.HZ+dt-13./s.HZ)
        CE=sc**2/dt**2;I=(CE*dt*(Gfull.reshape(len(Gfull),-1).T@mu)).reshape(x.shape);dv=v-ve;Iphysical=m[:,None]*dv
        dk=.5*float(np.sum(m[free,None]*(v[free]**2-ve[free]**2)));W=-float(np.sum(I[pins]*ve[pins]));etol=max(1e-12,1e-8*max(abs(dk),abs(W),.5*float(np.sum(m[free,None]*dv[free]**2))))
        report['energy_diagnostic']=dict(delta_K_free_J=dk,pin_work_estimate_J=W,delta_K_minus_pin_work_J=dk-W,tolerance_J=etol,noninjective=bool(dk-W<=etol),
                     max_velocity_correction_m_s=float(s.norm(dv).max()),free_impulse_residual_Ns=float(s.norm(I[free]-Iphysical[free]).max()),total_reaction_residual_Ns=float(s.norm(Iphysical[free].sum(axis=0)+I[pins].sum(axis=0))))
        p=np.concatenate((saved['prefix_positions'],x[None]),axis=0);old=a.load(a.REF/'ON-actual.npz')
        report['motion_candidate']=a.stats(p,pins);report['motion_SC1_ON']=a.stats(old['positions'][9:14],pins)
        report['motion_no_worse']=all(report['motion_candidate'][t][k]['max']<=report['motion_SC1_ON'][t][k]['max'] for t in ('accel','jerk') for k in ('all','free'))
        r=report['remainder_final'];o=report['outer_final']
        report['geometry_feasible']=bool(report['certified_interior']['all_exact_lower_at_least_tau'] and report['certified_interior']['float_lower_at_least_tau'] and report['frozen_final']['pass_exact'] and r['material']['material_gate'] and r['chord']['certified'] and r['finite']['static_finite_pass'] and r['step']<=s.MAXSTEP and o['material']['material_gate'] and o['chord']['certified'] and o['step']<=s.MAXSTEP and report['pin_error_m']<=s.PIN and report['integral_error_m']<=1e-12 and report['clock_error_s']<=1e-10)
        report['passed']=bool(report['solver_kkt_pass'] and report['geometry_feasible'] and report['energy_diagnostic']['noninjective'] and report['motion_no_worse'])
        report['stop_reason']=None if report['passed'] else 'HOLD: certified interior/old gates/energy/motion'
    except (ValueError,RuntimeError,FloatingPointError,AssertionError) as e:
        report['stop_reason']='HOLD: '+str(e)
    finally:save()
    print(json.dumps({k:v for k,v in report.items() if k not in ('iterates','preflight')},allow_nan=False),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);run(ap.parse_args().output)
