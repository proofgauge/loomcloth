"""Geometry-only canonical cylindrical mapping; no numerical equilibrium solve."""
from fractions import Fraction as Q
from pathlib import Path
import math,json,time,resource,hashlib
import numpy as np
from f4_gradient import prepare,membrane
from f4_unit import YW,YF,GS,BW,BF,SIGMA
from geometry import topology,ck
from energy import setup,curvature,D
import face_exact as FX
ROOT=Path(__file__).resolve().parent;REF=ROOT.parent
PLAN='ccf2f12f85044abec5a1eb251ada1e3e1c1d994b43722579725f14d8b1651359'
FROZEN={'f4-isometry-chords/PLAN.md':PLAN,
'f4-elastica-strip/PLAN.md':'36574c4cd0ace434f5cd9889c407db35738a3d3c19865b921c2e4bcb336a3c41',
'f4-elastica-strip/RESULT.md':'15bd4f53dae4b0713eecc842ded0b62640ed35d2fef2e4ab897e989a7fc2eaab',
'f4-elastica-strip/elastica.py':'7d9ffe7584ea47039fd2f566e97ed2339a52d3ffa8ae9516c3d4464256dae086',
'f4-elastica-strip/actual/curves.npz':'8bff6772093c90d790a54cb664461aa66e7357191e946633926af2efaa3f73f9',
'f4-elastica-strip/actual/evidence.json':'e5ff8ccdc56cd7a33043b3c1c147a712c2304ef0e2385f63b10b87df0b5e4234',
'material-f4-surrogate/f4_unit.py':'17ce4275dc4e0f3a15e0484bf46df00e3cec20527ffe7fc448f7b1426d10daba',
'material-f4-surrogate/f4_gradient.py':'1f0e36270f26a48d4f74b70df993f6ad20c93548225abc5fe16f79a63ada169f',
'cusick-n10/energy.py':'8e66ba5e90f2fc89ffa20bf35c0eaf117e6e23823a8410ff2c58a31799a40d0e',
'cusick-n10/geometry.py':'caf38eb07cc75b4217bb00e8b79f96cdef5c1581bfb8bf8acffdd1ddb1327f21',
'face-invariant-certificate/face_exact.py':'0717d310b93b758ae36e562957b90592551989e7fd02c16fe322099b97448e57'}
L=.06;B=.005;ROWS=3;COUNTS=(2,4,8,16);CAP=27.
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dist2(a,b):return FX.norm2(FX.sub(FX.vec(a),FX.vec(b)))
def spr(q):
 a,b=FX.sqrt_enclosure(q);return (a+b)/2

def grid(t,ix,axis,curve):
 # No resampling: length coordinates and positions from identical stored indices.
 long=L*t[ix];cross=np.linspace(0.,B,ROWS);R=[];P=[];F=[];side=[]
 for i,s in enumerate(long):
  for v in cross:
   R.append([s,v,0.] if axis==0 else [v,s,0.]);P.append([curve[2,ix[i]],v,curve[3,ix[i]]] if axis==0 else [v,curve[2,ix[i]],curve[3,ix[i]]])
 for i in range(len(ix)-1):
  for j in range(ROWS-1):
   a=i*ROWS+j;b=a+ROWS;c=b+1;d=a+1
   face=[(a,b,c),(a,c,d)] if axis==0 else [(a,c,b),(a,d,c)]
   F+=face;side.extend([i,i])
 return np.array(R),np.array(P),np.array(F,dtype=np.int64),np.array(side,dtype=np.int64)
def exact_edges(F):return np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
def minangle(R,F):
 x=R[F];angs=[]
 for i in range(3):
  a=x[:,(i+1)%3]-x[:,i];b=x[:,(i+2)%3]-x[:,i];co=np.einsum('ij,ij->i',a,b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1));angs.append(np.arccos(np.clip(co,-1,1)))
 return float(np.min(angs)*180/math.pi)
def signed_xy(tri):
 a,b,c=map(FX.vec,tri);u=FX.sub(b,a);v=FX.sub(c,a);return u[0]*v[1]-u[1]*v[0]

def static_geometry(R,P,F,E):
 lows=(Q(.92)**2,Q(23,25)**2);highs=(Q(1.08)**2,Q(27,25)**2)
 e2=[dist2(P[i],P[j])/dist2(R[i],R[j]) for i,j in E];er=[all(l<=v<=h for l,h in zip(lows,highs)) for v in e2]
 fs=[FX.certify_face(R[f],P[f],P[f]) for f in F];face2=[FX.area2(P[f])/FX.area2(R[f]) for f in F];status,lo,hi=FX.certify_total_endpoint(R,P,F)
 project=sum(signed_xy(P[f])>0 for f in F);ma=minangle(R,F)
 return dict(edge_count=len(e2),edge_failed=sum(not a for a in er),edge_min=float(spr(min(e2))),edge_max=float(spr(max(e2))),face_count=len(fs),face_failed=sum(a.status!='PASS' for a in fs),face_min=float(spr(min(face2))),face_max=float(spr(max(face2))),total_status=status,total_ratio_lower=None if lo is None else float(lo),total_ratio_upper=None if hi is None else float(hi),rest_min_angle_deg=ma,old_aspect_pass=ma>=20.,positive_xy_faces=project,subset_pass=bool(all(er) and all(a.status=='PASS' for a in fs) and status=='PASS' and ma>=20 and project==len(F)),scope='static endpoint material and orientation/aspect subset only; no finite contact or physical trajectory')

def independent(R,P,axis,Y):
 n=len(R)//ROWS-1;vals=[];expected=np.zeros((n+1,3));energy=0.;lengths=[];exact=[]
 for i in range(n):
  a=i*ROWS;b=a+ROWS;h=abs(Q(float(R[b,axis]))-Q(float(R[a,axis])));c2=dist2(P[a],P[b]);ck(h>0 and c2>0,'finite nonzero segment')
  q=c2/(h*h);ls,us=FX.sqrt_enclosure(q);ratio=(ls+us)/2;eps=float(ratio-1);hlen=float(h);vec=P[b]-P[a];unit=vec/math.sqrt(float(c2));f=Y*B*eps*unit
  energy+=.5*Y*B*hlen*eps**2;expected[i]-=f;expected[i+1]+=f;vals.append(eps);lengths.append(hlen);exact.append(dict(s_index=i,chord_sq_over_rest_sq=str(q),exact_ratio_lower=str(ls),exact_ratio_upper=str(us),exact_compressed=c2<h*h))
 return np.asarray(vals),expected,float(energy),np.asarray(lengths),exact

def compare_membrane(R,P,F,side,axis,Y,A,C):
 en,g,cons,_=membrane(P,F,A,C,True);eps,expected,ere,h,exact=independent(R,P,axis,Y);got=g.reshape(len(h)+1,ROWS,3).sum(axis=1);ee=float(np.max(abs(cons[axis]-eps[side])));other=float(np.max(abs(cons[1-axis])));shear=float(np.max(abs(cons[2])));err=abs(en-ere);ef=float(np.max(abs(got-expected)));net=float(np.linalg.norm(g.sum(0)));torque=float(np.linalg.norm(np.cross(P,g).sum(0)))
 ok=bool(ee<=2e-12 and other<=2e-12 and shear<=2e-12 and err<=max(1e-20,1e-8*abs(ere)) and ef<=max(1e-10,1e-8*float(np.max(abs(expected)))))
 return dict(frozen_membrane_J=en,independent_membrane_J=ere,energy_abs_difference_J=err,station_gradient_max_difference_N=ef,longitudinal_strain_max_difference=ee,other_strain_max=other,shear_max_rad=shear,membrane_gradient_peak_N=float(np.max(np.linalg.norm(g,axis=1))),station_gradient_peak_N=float(np.max(np.linalg.norm(got,axis=1))),station_gradient_vectors=got.tolist(),independent_station_gradient_vectors=expected.tolist(),net_internal_gradient_norm_N=net,net_internal_torque_norm_Nm=torque,strains_by_segment=eps.tolist(),segment_length_m=h.tolist(),exact_segment_ratios=exact,compression_max=float(np.max(-eps)),compression_rms=float(np.sqrt(np.sum(h*eps*eps)/np.sum(h))),all_arc_chords_strictly_shorter=all(z['exact_compressed'] for z in exact),agreement_pass=ok)

def control(R,F,side,axis,Y,A,C):
 e0,g0=membrane(R,F,A,C);theta=.7;ct,st=math.cos(theta),math.sin(theta);rot=np.array([[ct,0,st],[0,1,0],[-st,0,ct]]);p=R@rot.T+np.array([.031,-.012,.014]);e1,g1=membrane(p,F,A,C)
 strain=.014 if axis==0 else .049;q=R.copy();q[:,axis]*=1+strain;ref=.5*(L*B)*Y*strain**2;e2,g2,cons,_=membrane(q,F,A,C,True);gres=g2.reshape(len(R)//ROWS,ROWS,3).sum(axis=1);res=float(np.linalg.norm(gres[-1])/B)
 ok=bool(max(e0,e1)<=1e-20 and max(np.max(abs(g0)),np.max(abs(g1)))<=1e-10 and abs(e2-ref)<=1e-9*ref and abs(res-98.07)<=1e-9*98.07 and max(np.max(abs(cons[1-axis])),np.max(abs(cons[2])))<=2e-12)
 return dict(flat_J=e0,rigid_J=e1,flat_grad_inf_N=float(np.max(abs(g0))),rigid_grad_inf_N=float(np.max(abs(g1))),stretch_expected_J=ref,stretch_J=e2,stretch_end_resultant_N_m=res,other_stretch_max=float(np.max(abs(cons[1-axis]))),shear_stretch_max_rad=float(np.max(abs(cons[2]))),passes=ok)

def curve_gap(R,PA,PB):
 n=len(R)//ROWS-1;max_diff=Q(0);max_bound=Q(0);worst_frac=Q(0);loose=0;coords=[]
 for i in range(n):
  a=i*ROWS;b=a+ROWS;qa=dist2(PA[a],PA[b]);qb=dist2(PB[a],PB[b]);alo,ahi=FX.sqrt_enclosure(qa);blo,bhi=FX.sqrt_enclosure(qb)
  diff=Q(0) if qa==qb else max(abs(ahi-blo),abs(bhi-alo));bound=sum((FX.sqrt_enclosure(dist2(PA[k],PB[k]))[1] for k in (a,b)),Q(0));ck(diff<=bound,'stored curve chord distance consistency')
  max_diff=max(max_diff,diff);max_bound=max(max_bound,bound);h=FX.sqrt_enclosure(dist2(R[a],R[b]))[0];worst_frac=max(worst_frac,bound/h)
 return dict(chord_diff_upper_m=float(max_diff),node_triangle_inequality_upper_m=float(max_bound),relative_chord_difference_bound=float(worst_frac),scope='rigorous enclosure of difference between two stored binary64 curves, not exact BVP continuum uncertainty')

def simpson(y,skip):
 z=np.asarray(y)[::skip];n=len(z)-1;ck(n%2==0,'Simpson grid');return float((z[0]+z[-1]+4*z[1:-1:2].sum()+2*z[2:-1:2].sum())/(3*n))

def run(out):
 start=time.monotonic();cp0=time.process_time();deadline=start+CAP;out.mkdir(exist_ok=False);ev=dict(scope='one saved-curve geometry-only isometry diagnostic, not equilibrium',source_sha=sha(__file__),plan_sha=sha(ROOT/'PLAN.md'),passed=False,stop_reason=None,cases=[],reference={},convergence={});raw={}
 try:
  hashes={k:sha(REF/k) for k in FROZEN};ev['frozen']=hashes;ck(hashes==FROZEN,'frozen hashes mismatch')
  z=np.load(REF/'f4-elastica-strip/actual/curves.npz',allow_pickle=False);t=z['t'];cv=z['curves'];names=z['names'].tolist();old=json.loads((REF/'f4-elastica-strip/actual/evidence.json').read_text());ck(old['passed'] and np.array_equal(t,np.linspace(0,1,257)) and cv.shape==(6,4,257),'saved curves exact contract')
  ck((SIGMA,BW,BF)==(.1618,7.6e-6,3.9e-6),'source material constants')
  ev['physical']=dict(L_m=L,width_m=B,transverse_rows=ROWS,sigma=SIGMA,YW=YW,YF=YF,GS=GS,BW=BW,BF=BF,D_mixed_ours=D)
  for direction,axis,Y,BD in [('warp',0,YW,BW),('weft',1,YF,BF)]:
   ca=cv[names.index(direction+'_collocation')];cb=cv[names.index(direction+'_shooting')];src=[q for q in old['cases'] if q['name']==direction][0];bend=[.5*BD*B/L*simpson(v[1]**2,k) for v in (ca,cb) for k in (1,2,4)];lead=[Y*B/1152*L*simpson((ca[1]/L)**4,k) for k in (1,2,4)]
   ref=dict(bend_BVP_J_Simpson_256_128_64=bend[:3],bend_shoot_J_Simpson_256_128_64=bend[3:],bend_reference_J=bend[0],bending_quadrature_finest_abs_difference_J=abs(bend[0]-bend[1]),leading_energy_coefficient_J_per_m4=lead,stored_independent_curve_max_xy_difference_m=src['independent_difference']['xy_m'],previous_BVP_32_64_coord_difference_m=src['collocation_metrics']['quad_coord_difference_m'],previous_shooting_32_64_coord_difference_m=src['shooting_metrics']['quad_coord_difference_m'],nominal_thickness_local_curvature_product_max_ours=.000439*float(np.max(ca[1])/L)/2,scope='1D independent bend reference Simpson only; not old shell bend or finite thickness proof')
   ev['reference'][direction]=ref
   for n in COUNTS:
    ck(time.monotonic()<deadline,'geometry time cap');ix=np.arange(0,257,256//n);R,PA,F,side=grid(t,ix,axis,ca);RB,PB,FB,sideB=grid(t,ix,axis,cb);ck(np.array_equal(R,RB) and np.array_equal(F,FB) and np.array_equal(side,sideB),'curve arms different topology');E=exact_edges(F);a,c=prepare(R[:,:2],F);g1=control(R,F,side,axis,Y,a,c)
    row=dict(direction=direction,n=n,nominal_h_m=L/n,indices=ix.tolist(),controls=g1,passed=False);ev['cases'].append(row);ck(g1['passes'],'flat/rigid/stretch control')
    ma=compare_membrane(R,PA,F,side,axis,Y,a,c);mb=compare_membrane(R,PB,F,side,axis,Y,a,c);row['bvp_membrane']=ma;row['shoot_membrane']=mb;ck(ma['agreement_pass'] and mb['agreement_pass'],'frozen vs independent membrane energy/force')
    ck(ma['all_arc_chords_strictly_shorter'] and mb['all_arc_chords_strictly_shorter'],'stored gravity arc not compressed in straight chord')
    row['curve_difference']=curve_gap(R,PA,PB);ga=static_geometry(R,PA,F,E);gb=static_geometry(R,PB,F,E);row['old_geometry_bvp']=ga;row['old_geometry_shoot']=gb
    mid=(ix[:-1]+ix[1:])//2;kap=ca[1,mid]/L;h=np.array(ma['segment_length_m']);analytic=-(kap*h)**2/24;row['small_h_local_prediction']=dict(predicted_strain=analytic.tolist(),actual_strain=ma['strains_by_segment'],max_curvature_h=float(np.max(ca[1]/L)*L/n))
    row['normalized_vs_bend']=dict(mem_BVP_over_1D_bend=ma['frozen_membrane_J']/bend[0],mem_shoot_over_1D_bend=mb['frozen_membrane_J']/bend[3],compression_max_per_h2=ma['compression_max']/(L/n)**2,compression_rms_per_h2=ma['compression_rms']/(L/n)**2,energy_J_per_h4=ma['frozen_membrane_J']/(L/n)**4,leading_asymptotic_coeff_J_per_m4=lead[0])
    try:
     fE,meta=topology(R[:,:2],F);ck(np.array_equal(E,fE),'existing topology edge identity');pinned=np.arange(len(R))<ROWS;dd=setup(R[:,:2],F,E,pinned);eb,gg,k=curvature(PA,dd);eb2,gg2,k2=curvature(PB,dd)
     row['frozen_3D_curvature']=dict(status='evaluated on old valid rest stencil, not actual 3D static state',stencil_cond=dd['cond_max'],bend_energy_bvp_J=eb,bend_energy_shoot_J=eb2,bend_BVP_over_1D=eb/bend[0],bend_shoot_over_1D=eb2/bend[3],curvature_max_by_component=np.max(abs(k),axis=0).tolist(),actual_mem_BVP_over_frozen_bend=ma['frozen_membrane_J']/eb if eb>0 else None)
    except (ValueError,np.linalg.LinAlgError) as e:row['frozen_3D_curvature']=dict(status='HOLD original topology/stencil condition, not bypassed',reason=str(e))
    row['passed']=True;key=f'{direction}_n{n}';raw[key+'_rest']=R;raw[key+'_BVP']=PA;raw[key+'_shoot']=PB;raw[key+'_faces']=F;raw[key+'_side']=side;print(key,'E_mem',ma['frozen_membrane_J'],'ratio',row['normalized_vs_bend']['mem_BVP_over_1D_bend'],'old geometry',ga['subset_pass'],flush=True)
   rr=[r for r in ev['cases'] if r['direction']==direction];en=[q['bvp_membrane']['frozen_membrane_J'] for q in rr];cm=[q['bvp_membrane']['compression_max'] for q in rr];rms=[q['bvp_membrane']['compression_rms'] for q in rr];slope=lambda v:[float(math.log(a/b)/math.log(2)) for a,b in zip(v[:-1],v[1:])]
   ev['convergence'][direction]=dict(energy_J=en,max_compression=cm,rms_compression=rms,energy_slope=slope(en),max_strain_slope=slope(cm),rms_strain_slope=slope(rms),monotone_energy=all(a>b for a,b in zip(en[:-1],en[1:])),monotone_max_compression=all(a>b for a,b in zip(cm[:-1],cm[1:])),scope='descriptive four sampled discretizations, not forced asymptotic convergence')
  ck(time.monotonic()<deadline,'overall deadline');ev['passed']=True
 except Exception as ex:ev['stop_reason']=str(ex);ev['exception_type']=type(ex).__name__
 finally:
  ev.update(wall_s=time.monotonic()-start,cpu_s=time.process_time()-cp0,maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  np.savez(out/'geometry.npz',**raw);ev['geometry_sha']=sha(out/'geometry.npz');(out/'evidence.json').write_text(json.dumps(ev,indent=2,allow_nan=False)+'\n');print(json.dumps({k:ev[k] for k in ('passed','stop_reason','wall_s','cpu_s','maxrss_KiB')}),flush=True)
if __name__=='__main__':run(ROOT/'actual')
