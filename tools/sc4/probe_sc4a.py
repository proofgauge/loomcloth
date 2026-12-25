"""SC4A single static coupled finite-geometry feasibility diagnostic.
No new time simulation, no accepted state, no rendering, no retry.
Frozen exact SC3B rejected contact-safe remainder and source time.
"""
import sys,time,math,hashlib,json,resource,argparse
from pathlib import Path
from functools import reduce
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent;C=HERE.parent;SCRATCH=C.parent.parent
sys.path[:0]=[str(C/'sc1-selfcontact'),str(C/'b0-s2'),str(SCRATCH/'loomcloth-tear-independent-qa'),str(SCRATCH/'loomcloth-light-root-qa/src')]
import loomcloth
loomcloth.__path__.insert(0,str(C))
import probe_sc1 as s
R3=C/'sc3b-certified-progress';REF=C/'sc1-selfcontact/actual-sc1'
SHA={
 str(R3/'probe_sc3b.py'):'4e119943ec34b466de6315fe6b9025cb0078a01a5e29828dc5cd0e0d2a53ac41',
 str(R3/'actual-sc3b/evidence.json'):'3a23ccfc04d28a0e1e1efb35374a3b180de8a1443df58df3b270ca036ec3d780',
 str(R3/'actual-sc3b/actual.npz'):'5df65b182cf16f0db9c14bceecfeca2b610526265cd4571a891ee4dd96a9ab49',
 str(C/'sc1-selfcontact/probe_sc1.py'):'a84bf52e4698e95912f06309116dee3845e907e315d15fcb1ace44dc25825941',
 str(REF/'ON-actual.npz'):'0694070155d64212595680a5618c72e50a322a876704ce0d9c7cfc0a2385cf0a',
 str(REF/'OFF-actual.npz'):'cb1c471c468684f4b9c02f7f9edc36cf2b043c590e3eac7fbe2a8fa2fd97e3bf'}
CAP=56.;MAXITER=30;FTOL=1e-12;KKT=1e-8
GUARD=s.GUARD_NUM/s.GUARD_DEN
def ck(ok,msg):
    if not ok:raise ValueError(msg)
def ma(x):return float(np.max(np.abs(x))) if np.asarray(x).size else 0.
def load(p):
    with np.load(p,allow_pickle=False) as q:return {k:q[k] for k in q.files}
def deadline(start):ck(time.monotonic()-start<CAP,"internal wall cap")
def exact_leafs(p,q,F,E,pairs,pidx,expected,start):
    """Reproduce SC1 exact_pair_certificate recursion, retain actual axes.
    No alternate axis selection, no changed subdivision or threshold.
    """
    cand,total,ncells=s.broad(p,q,F,E,pidx);Pi,Qi,S=s.integer_points(p,q)
    leaves=[];low=float('inf')
    num,den=s.GUARD_NUM,s.GUARD_DEN
    for kind,ids in enumerate(cand):
        cut=1 if kind==0 else 2
        for k0 in ids:
            k=int(k0);v=pairs[kind][k];P=p[v];Q=q[v];pi=Pi[v];qi=Qi[v]
            a=(pi[:cut,None]-pi[None,cut:]).reshape(-1,3).tolist()
            b=(qi[:cut,None]-qi[None,cut:]).reshape(-1,3).tolist()
            dv=Q-P
            def recurse(l,r,H,depth):
                nonlocal low
                deadline(start)
                mid=(l+r)/(2*H);dist,_,axis=s.near(P+mid*dv,kind)
                if dist>0.:
                    n=s.i_vector(axis);nn=sum(t*t for t in n)
                    if nn>0:
                        w=min(sum(n[j]*(xx[j]*(H-u)+yy[j]*u) for j in range(3)) for u in (l,r) for xx,yy in zip(a,b,strict=True))
                        if w>0 and w*w*den*den>=num*num*nn*(S*H)**2:
                            lb=float(w/(math.sqrt(nn)*(S*H)));low=min(low,lb)
                            leaves.append(dict(kind=kind,feature_pair=k,vertex_ids=v.tolist(),left=l,right=r,den=H,axis=n,lower_m=lb));return
                ck(depth<s.MAXDEPTH,"saved pair no longer certifiable")
                m=l+r;recurse(2*l,m,2*H,depth+1);recurse(m,2*r,2*H,depth+1)
            recurse(0,1,1,0)
    # Reproduction of persisted exact summary, not a substitute oracle.
    actual=dict(certified=True,minimum_certified_gap_m=low,chord_candidate_pairs=total,hash_cells=ncells,hash_missing=0,certified_leaves=len(leaves),failure=[],endpoint_thickness_witness=None)
    ck(actual==expected,"exact old certificate summary changed")
    return leaves,actual
def exact_frozen(p,q,leaves):
    Pi,Qi,S=s.integer_points(p,q);num,den=s.GUARD_NUM,s.GUARD_DEN
    fail=[];low=math.inf
    for r in leaves:
        v=r['vertex_ids'];cut=1 if r['kind']==0 else 2;n=r['axis'];nn=sum(z*z for z in n);H=r['den']
        a=(Pi[v[:cut],None]-Pi[v[cut:]][None,:]).reshape(-1,3).tolist()
        b=(Qi[v[:cut],None]-Qi[v[cut:]][None,:]).reshape(-1,3).tolist()
        w=min(sum(n[j]*(xx[j]*(H-u)+yy[j]*u) for j in range(3)) for u in (r['left'],r['right']) for xx,yy in zip(a,b,strict=True))
        if w<=0 or w*w*den*den<num*num*nn*(S*H)**2:
            fail.append(dict(kind=r['kind'],feature_pair=r['feature_pair'],interval=[r['left'],r['right'],H]))
        low=min(low,float(w/(math.sqrt(nn)*(S*H))))
    return dict(pass_exact=not fail,failed_leaves=len(fail),sample=fail[:8],minimum_axis_bound_m=low)
def contact_rows(p,q,leaves,pins):
    # Every leaf has a chosen axis. Both interval endpoints and every
    # relative primitive vertex pair are required. For t>0 rearrange to
    # endpoint inequality n·(q_i-q_j) >= (guard−(1−t)n·(p_i−p_j))/t.
    # Deduplicate only identical primitive integer-axis+i,j rows, retain
    # the strongest lower bound, and independently verify every original
    # exact frozen leaf after solving. Numeric rows are proposals.
    table={};nzeros=0;allrows=0;fixed=0
    for r in leaves:
        v=r['vertex_ids'];cut=1 if r['kind']==0 else 2
        n=r['axis'];gcd=reduce(math.gcd,(abs(t) for t in n));ck(gcd>0,"zero frozen axis")
        n=tuple(t//gcd for t in n)
        N=np.asarray(n,float)/math.sqrt(sum(t*t for t in n))
        for u in (r['left'],r['right']):
            t=u/r['den']
            for i in v[:cut]:
                for j in v[cut:]:
                    allrows+=1
                    known=float(N@(p[i]-p[j]))
                    if t==0.:
                        ck(known>=GUARD-1e-12,"zero-time certificate not feasible")
                        nzeros+=1;continue
                    bound=(GUARD-(1-t)*known)/t
                    if pins[i] and pins[j]:
                        ck(float(N@(q[i]-q[j]))>=bound-1e-12,"all-fixed certificate row invalid")
                        fixed+=1;continue
                    key=(i,j,*n)
                    if key not in table or table[key][1]<bound:table[key]=(N,bound)
    rows=np.zeros((len(table),len(p),3));b=np.empty(len(table));keys=[]
    for k,((i,j,*n),(N,bound)) in enumerate(table.items()):
        rows[k,i]=N/s.RESPONSE;rows[k,j]=-N/s.RESPONSE;b[k]=bound/s.RESPONSE;keys.append([i,j,*n])
    ck(np.min(rows.reshape(len(rows),-1)@q.ravel()-b)>=-1e-10,"reference q* does not satisfy floating frozen rows")
    return rows,b,keys,dict(original_rows=allrows,zero_time_rows=nzeros,fixed_rows=fixed,unique_variable_rows=len(table))
class Material:
    """Identical old chord metric inequalities, not a material energy."""
    def __init__(self,origin,F,E,L,A,pins):
        self.P=origin;self.F=F;self.E=E;self.L=L;self.A2=2*A;self.pins=pins
        self.a=origin[E[:,1]]-origin[E[:,0]]
        self.u0=origin[F[:,1]]-origin[F[:,0]];self.v0=origin[F[:,2]]-origin[F[:,0]]
        self.n0=np.cross(self.u0,self.v0);self.N=self.n0/s.norm(self.n0)[:,None]
        self.ef=np.any(~pins[E],axis=1);self.ff=np.any(~pins[F],axis=1);self.sf=~pins
        ck(np.min(s.norm(self.a)/L)>=.92 and np.max(s.norm(self.a)/L)<=1.08,"origin edge gate")
        ck(np.min(s.norm(self.n0)/self.A2)>=.92 and np.max(s.norm(self.n0)/self.A2)<=1.08,"origin face gate")
    def evalu(self,q):
        F,E,L,A2=self.F,self.E,self.L,self.A2
        a=self.a;b=q[E[:,1]]-q[E[:,0]];d=b-a;dd=np.sum(d*d,axis=1)
        t=np.clip(np.divide(-np.sum(a*d,axis=1),dd,out=np.zeros_like(dd),where=dd>0),0,1)
        v=a+t[:,None]*d
        el=np.sum(v*v,axis=1)/L**2-.92**2
        eh=1.08**2-np.sum(b*b,axis=1)/L**2
        u1=q[F[:,1]]-q[F[:,0]];v1=q[F[:,2]]-q[F[:,0]];n1=np.cross(u1,v1)
        nn=s.norm(n1);ck(np.min(nn)>1e-12,"degenerate trial triangle")
        nb=2*np.cross((self.u0+u1)*.5,(self.v0+v1)*.5)-.5*(self.n0+n1)
        flb=np.sum(nb*self.N,axis=1)/A2-.92;fl1=np.sum(n1*self.N,axis=1)/A2-.92
        fhb=1.08**2-np.sum(nb*nb,axis=1)/A2**2;fh1=1.08**2-np.sum(n1*n1,axis=1)/A2**2
        area=float(nn.sum()/A2.sum());vals=[];jac=[];names=[]
        def edge_block(z,g,lab):
            ck(np.min(z[~self.ef],initial=0.)>=-1e-12,"fixed edge gate")
            ii=np.flatnonzero(self.ef);de=np.zeros((len(ii),len(q),3));k=np.arange(len(ii))
            de[k,E[ii,0]]=-g[ii];de[k,E[ii,1]]=g[ii]
            vals.append(z[ii]);jac.append(de);names.extend((lab,int(i)) for i in ii)
        def face_block(z,S,mid,lab):
            ck(np.min(z[~self.ff],initial=0.)>=-1e-12,"fixed face gate")
            ii=np.flatnonzero(self.ff);k=np.arange(len(ii))
            du=np.cross((self.v0 if mid else v1),S)*(.5 if mid else 1.)
            dv=np.cross(S,(self.u0 if mid else u1))*(.5 if mid else 1.)
            de=np.zeros((len(ii),len(q),3))
            de[k,F[ii,0]]=-(du[ii]+dv[ii]);de[k,F[ii,1]]=du[ii];de[k,F[ii,2]]=dv[ii]
            vals.append(z[ii]);jac.append(de);names.extend((lab,int(i)) for i in ii)
        edge_block(el,2*t[:,None]*v/L[:,None]**2,'edge_low')
        edge_block(eh,-2*b/L[:,None]**2,'edge_high')
        face_block(flb,self.N/A2[:,None],True,'face_B_low')
        face_block(fl1,self.N/A2[:,None],False,'face_1_low')
        face_block(fhb,-2*nb/A2[:,None]**2,True,'face_B_high')
        face_block(fh1,-2*n1/A2[:,None]**2,False,'face_1_high')
        S=n1/nn[:,None]/A2.sum();du=np.cross(v1,S);dv=np.cross(S,u1);da=np.zeros_like(q)
        np.add.at(da,F[:,0],-(du+dv));np.add.at(da,F[:,1],du);np.add.at(da,F[:,2],dv)
        vals.append(np.asarray([area-.98,1.02-area]));jac.append(np.stack((da,-da)));names += [('area_total_low',0),('area_total_high',0)]
        step=q-self.P;z=1.-np.sum(step*step,axis=1)/s.MAXSTEP**2
        ck(np.min(z[self.pins],initial=0.)>=-1e-12,"fixed step cap")
        ii=np.flatnonzero(self.sf);ds=np.zeros((len(ii),len(q),3));ds[np.arange(len(ii)),ii]=-2*step[ii]/s.MAXSTEP**2
        vals.append(z[ii]);jac.append(ds);names.extend(('step',int(i)) for i in ii)
        return np.concatenate(vals),np.concatenate(jac),names
def stats(p,pins):
    ret={}
    for k,lab in [(2,'accel'),(3,'jerk')]:
        v=np.diff(p,n=k,axis=0)*s.HZ**k
        # Prefix t9–11; end ticks t12..13 only (same as SC2A).
        v=v[3-k:]
        ret[lab]={label:dict(max=float(s.norm(v[:,mask]).max()),p95=float(np.quantile(s.norm(v[:,mask]),.95))) for label,mask in [('all',np.ones(len(pins),bool)),('free',~pins)]}
    return ret
def run(out):
    start=time.monotonic();cpu=time.process_time();out.mkdir(parents=True,exist_ok=False)
    report=dict(status="SC4A static feasibility only; no accepted state / no physical simulation",passed=False,source_sha256=s.sha(__file__),
                declared=dict(maxiter=MAXITER,ftol=FTOL,kkt_tol=KKT,internal_cap_s=CAP,wall_cap_s=60,hard_guard_m=GUARD,material_bounds=[.92,1.08],area_bounds=[.98,1.02],one_solve=True,no_retry=True,no_render=True,one_R3_remainder_only=True))
    def save():
        report.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (out/'evidence.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    try:
        for path,h in SHA.items():ck(s.sha(path)==h,"reference SHA "+path)
        ck(s.blob(s.finite.__file__)==s.FA and s.blob(s.scalar.__file__)==s.FS,"finite source provenance")
        old=load(REF/'ON-actual.npz');off=load(REF/'OFF-actual.npz');act=load(R3/'actual-sc3b/actual.npz')
        ev=json.loads((R3/'actual-sc3b/evidence.json').read_text());rr=ev['records'][-1];ee=rr['events'][-1];bad=rr['segments'][-1]
        c,R,P0,pins,F,E,L,A,pairs,pidx=s.make();m=c.area*c.params.mass
        for k,a in [('rest',R),('initial',P0),('pins',np.flatnonzero(pins)),('faces',F),('edges',E),('mass',m)]:
            ck(all(np.array_equal(x[k],a) for x in (old,off,act)),"source "+k)
        ck(np.array_equal(act['ticks'],np.arange(9,13)) and np.array_equal(old['positions'][9:12],act['positions'][:3]) and np.array_equal(old['velocities'][9:12],act['velocities'][:3]),"saved prefix")
        p12=act['positions'][-1].copy();q_e=np.asarray(ee['positions_at_event']);ve=np.asarray(ee['velocity_after_event']);qstar=np.asarray(rr['last_rejected_segment_candidate'])
        a=float(ee['outer_fraction']);dt=(1.-a)*(1./s.HZ);target=s.driver(P0,13)
        ck(rr['tick']==13 and bad['fraction_begin']==a and bad['fraction_end']==1. and not bad['passed'] and bad['chord']['certified'] and not bad['metric']['material_gate'],"frozen event/failed segment")
        ck(np.array_equal(q_e,act['segment_end'][-1]) and np.array_equal(qstar[pins],target[pins]),"saved event/pin identity")
        expected=q_e+dt*ve;expected[pins]=target[pins]
        ck(np.array_equal(expected,qstar),"saved rejected endpoint exactly reproduced")
        ck(np.array_equal(q_e[pins],p12[pins]+a*(target[pins]-p12[pins])),"event pin geometry")
        ck(s.metric(q_e,qstar,F,E,L,A)==bad['metric'],"reference rejected material exact")
        leaves,ex=exact_leafs(q_e,qstar,F,E,pairs,pidx,bad['chord'],start)
        frozen=exact_frozen(q_e,qstar,leaves);ck(frozen['pass_exact'] and frozen['minimum_axis_bound_m']==ex['minimum_certified_gap_m'],"reference exact frozen recheck")
        (out/'frozen-certificates.json').write_text(json.dumps(leaves,allow_nan=False,indent=2)+'\n')
        row,b,keys,rowstats=contact_rows(q_e,qstar,leaves,pins)
        rem=Material(q_e,F,E,L,A,pins);outer=Material(p12,F,E,L,A,pins)
        # Dimensionless optimization y; objective proportional exactly to
        # 1/2 sum_free m |x-qstar|² / dt².
        free=~pins;sc=s.RESPONSE*math.sqrt(float(np.mean(m[free])));scale=sc/np.sqrt(m[free])
        report.update(input=dict(source_references=SHA,fraction=a,dt=dt,clock_end=13/s.HZ,old_thickness_contact=ex,old_material=bad['metric'],frozen=frozen,rowstats=rowstats,
             frozen_json_sha256=s.sha(out/'frozen-certificates.json'),free_dof=int(3*free.sum())))
        data=out/'static-input.npz';np.savez(data,event=q_e,event_velocity=ve,rejected=qstar,outer_start=p12,prefix_positions=act['positions'],prefix_velocities=act['velocities'],
                  rest=R,initial=P0,faces=F,edges=E,mass=m,pins=np.flatnonzero(pins),contact_jac=row,contact_rhs=b,contact_keys=np.asarray([list(map(str,z)) for z in keys]),duration=dt)
        report['static_input_sha256']=s.sha(data);save()
        cache_y=None;cache=None;evals=0
        def evalall(y):
            nonlocal cache_y,cache,evals
            deadline(start)
            if cache_y is not None and np.array_equal(cache_y,y):return cache
            q=qstar.copy();q[free]+=scale[:,None]*y.reshape(-1,3)
            ck(np.isfinite(q).all(),"nonfinite candidate")
            z1,G1,n1=rem.evalu(q);z2,G2,n2=outer.evalu(q)
            z3=row.reshape(len(row),-1)@q.ravel()-b
            values=np.r_[z1,z2,z3];G=np.concatenate((G1,G2,row))
            J=(G[:,free]*scale[None,:,None]).reshape(len(G),-1)
            ck(np.isfinite(values).all() and np.isfinite(J).all(),"nonfinite constraint")
            cache_y=y.copy();cache=(q,values,G,J,[('remainder',*n) for n in n1]+[('outer',*n) for n in n2]+[('frozen_contact',i) for i in range(len(row))])
            evals+=1;return cache
        zero=np.zeros(3*free.sum());base=evalall(zero)
        # One deterministic directional central difference; check only
        # smooth, finite active-near rows. Edge min at coincident b=a
        # can be nonsmooth; such slack rows are not required to agree.
        d=np.cos(np.arange(len(zero),dtype=float)*1.23456789);d/=np.linalg.norm(d);eps=1e-6
        fd=(evalall(eps*d)[1]-evalall(-eps*d)[1])/(2*eps);analytic=base[3]@d
        near=base[1]<.02
        ck(ma((fd-analytic)[near])<=1e-6,"constraint derivative preflight")
        report['derivative_preflight']=dict(direction_l2=1.,eps=eps,near_rows=int(near.sum()),near_max_abs_error=ma((fd-analytic)[near]),all_max_abs_error=ma(fd-analytic))
        report['constraint_counts']=dict(total=len(base[1]),violated_initial=int(np.sum(base[1]<0)),initial_min=float(base[1].min()))
        report['iterates']=[];save()
        def callback(y):
            _,z,_,_,_=evalall(y);report['iterates'].append(dict(iteration=len(report['iterates'])+1,objective=.5*float(y@y),minimum_constraint=float(z.min()),violated=int(np.sum(z<0))))
            deadline(start)
        t0=time.monotonic();cpu0=time.process_time()
        res=minimize(lambda y:.5*float(y@y),zero,jac=lambda y:y,method='SLSQP',
            constraints=[dict(type='ineq',fun=lambda y:evalall(y)[1],jac=lambda y:evalall(y)[3])],
            callback=callback,options=dict(maxiter=MAXITER,ftol=FTOL,disp=False))
        report['solver']=dict(success=bool(res.success),status=int(res.status),message=str(res.message),iterations=int(res.nit),objective=float(res.fun),evaluations=evals,wall_s=time.monotonic()-t0,cpu_s=time.process_time()-cpu0)
        x,z,G,J,names=evalall(np.asarray(res.x,float));mu=np.asarray(res.multipliers,float)
        ck(mu.shape==z.shape and np.isfinite(mu).all(),"missing finite KKT multipliers")
        report['kkt']=dict(primal=max(0.,-float(z.min())),dual=max(0.,-float(mu.min())),stationarity=ma(res.x-J.T@mu),complementarity=ma(mu*z))
        cand=out/'unaccepted-candidate.npz';np.savez(cand,positions=x,scaled_x=res.x,slack=z,multipliers=mu,full_jacobian=G,names=np.asarray([str(k) for k in names]))
        report['unaccepted_candidate_sha256']=s.sha(cand);save()
        report['solver_kkt_pass']=bool(res.success and max(report['kkt'].values())<=KKT)
        deadline(start)
        # Independent actual final proof, both remainder and whole tick.
        report['frozen_final']=exact_frozen(q_e,x,leaves)
        report['remainder_final']=dict(material=s.metric(q_e,x,F,E,L,A),chord=s.cert(q_e,x,F,E,pairs,pidx),finite=s.finite_check(x,F),step=float(s.norm(x-q_e).max()))
        deadline(start)
        report['outer_final']=dict(material=s.metric(p12,x,F,E,L,A),chord=s.cert(p12,x,F,E,pairs,pidx),step=float(s.norm(x-p12).max()))
        report['pin_error_m']=float(s.norm(x[pins]-target[pins]).max())
        v=(x-q_e)/dt
        report['integral_error_m']=float(s.norm(x-q_e-dt*v).max())
        report['clock_error_s']=abs((12.+a)/s.HZ+dt-13./s.HZ)
        # Numeric KKT pin reaction estimate, not a constitutive model.
        Cenergy=sc**2/dt**2
        I=(Cenergy*dt*(G.reshape(len(G),-1).T@mu)).reshape(x.shape)
        dv=v-ve;Iphysical=m[:,None]*dv
        dk=.5*float(np.sum(m[free,None]*(v[free]**2-ve[free]**2)))
        W=-float(np.sum(I[pins]*ve[pins]))
        etol=max(1e-12,1e-8*max(abs(dk),abs(W),.5*float(np.sum(m[free,None]*dv[free]**2))))
        report['energy_diagnostic']=dict(delta_K_free_J=dk,pin_work_estimate_J=W,delta_K_minus_pin_work_J=dk-W,tolerance_J=etol,noninjective=bool(dk-W<=etol),
             max_velocity_correction_m_s=float(s.norm(dv).max()),free_impulse_residual_Ns=float(s.norm(I[free]-Iphysical[free]).max()),
             total_reaction_residual_Ns=float(s.norm(Iphysical[free].sum(axis=0)+I[pins].sum(axis=0))))
        p=np.concatenate((act['positions'],x[None]),axis=0)
        report['motion_candidate']=stats(p,pins);report['motion_SC1_ON']=stats(old['positions'][9:14],pins)
        report['motion_no_worse']=all(report['motion_candidate'][t][k]['max']<=report['motion_SC1_ON'][t][k]['max'] for t in ('accel','jerk') for k in ('all','free'))
        r=report['remainder_final'];o=report['outer_final']
        report['geometry_feasible']=bool(report['frozen_final']['pass_exact'] and r['material']['material_gate'] and r['chord']['certified'] and r['finite']['static_finite_pass'] and r['step']<=s.MAXSTEP and o['material']['material_gate'] and o['chord']['certified'] and o['step']<=s.MAXSTEP and report['pin_error_m']<=s.PIN and report['integral_error_m']<=1e-12 and report['clock_error_s']<=1e-10)
        report['passed']=bool(report['solver_kkt_pass'] and report['geometry_feasible'] and report['energy_diagnostic']['noninjective'] and report['motion_no_worse'])
        report['stop_reason']=None if report['passed'] else 'HOLD: independent frozen/contact/material/energy/motion gate'
    except (ValueError,RuntimeError,FloatingPointError,AssertionError) as e:
        report['stop_reason']='HOLD: '+str(e)
    finally:save()
    print(json.dumps({k:v for k,v in report.items() if k not in ('iterates','input')},allow_nan=False),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);run(a.parse_args().output)
