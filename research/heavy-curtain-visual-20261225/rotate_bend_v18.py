"""V18: authored late longitudinal rotation cage, four displayed samples only.
Exact V4 lateral opening/rebound; replace its additive depth motion with a
continuous curved lower-body frame. No material solver or physics claim.
"""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
FPS=24
V4='f96ed58638962ac832a1aaa0b49ab56419309212c882f3b3d90fe153ff0d6c32'
V3='04ea49a178a637f8e29b9b590529fa22422a2022bfb0f2a50f0eedb1530681c9'
SELECT=np.array([96,113,124,143]);START=10.2; LENGTH=8.1
LEFT_K=np.array([4.07,4.73,5.16,5.42,5.94]);LEFT_A=np.array([0.,.22,0.,-.075,0.])
RIGHT_K=np.array([4.22,4.92,5.29,5.53,5.94]);RIGHT_A=np.array([0.,-.15,0.,.05,0.])
GN,GW=np.polynomial.legendre.leggauss(8)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ease(u):
 u=np.clip(u,0.,1.);return u**3*(10.+u*(-15.+6.*u))
def beat(t,k,a):
 if t<=k[0] or t>=k[-1]:return 0.
 j=np.searchsorted(k,t,side='right')-1
 return a[j]+(a[j+1]-a[j])*ease((t-k[j])/(k[j+1]-k[j]))
def deform(v4,v3,UV,side,k):
 if k==96 or k==143:return v4.copy(),[0.,0.]
 p=v4.copy();p[:,2]=v3[:,2]
 t=k/FPS;la=beat(t,LEFT_K,LEFT_A);ra=beat(t,RIGHT_K,RIGHT_A)
 u,v=UV.T;center=side[1];left=side[0]
 inner=1.-np.clip(abs(u-center)/.5,0.,1.)
 # Small differing cross-width rotation amplitudes tilt the width while the
 # whole slab follows a curved longitudinal frame. No X transformation.
 amp=np.where(left,la*(.90+.20*inner),ra*(1.06-.12*inner))
 s=-p[:,1];q=np.clip((s-START)/LENGTH,0.,1.);m=(s>START)&(amp!=0.)
 if np.any(m):
  b=q[m];al=amp[m];th=al*ease(b)
  qn=b[:,None]*(GN[None,:]+1.)*.5
  theta=al[:,None]*ease(qn)
  cy=-START-LENGTH*b*.5*(np.cos(theta)@GW)
  cz=LENGTH*b*.5*(np.sin(theta)@GW)
  # Beyond cage end, continue tangent without creating endpoint kink.
  extra=np.maximum(s[m]-(START+LENGTH),0.)
  cy-=extra*np.cos(th);cz+=extra*np.sin(th)
  z=p[m,2];p[m,1]=cy+z*np.sin(th);p[m,2]=cz+z*np.cos(th)
 return p,[float(la),float(ra)]
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def cycles_for(F):
 E=np.sort(F[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1);E,C=np.unique(E,axis=0,return_counts=True)
 assert np.all((C==1)|(C==2));adj={}
 for a,b in E[C==1]:adj.setdefault(int(a),[]).append(int(b));adj.setdefault(int(b),[]).append(int(a))
 assert all(len(v)==2 for v in adj.values())
 unseen=set(adj);cycles=[]
 while unseen:
  a=min(unseen);r=[a];prev=-1;j=a
  while True:
   k=next(x for x in adj[j] if x!=prev)
   if k==a:break
   assert k in unseen and k not in r;r.append(k);prev,j=j,k
  cycles.append(np.array(r));unseen.difference_update(r)
 assert len(cycles)==2
 return E,cycles

def clear_screen(P,F,UV,cycles):
 # Practical display-sample projected boundary/graph check. Not CCD or proof.
 E=np.vstack([np.column_stack((c,np.roll(c,-1))) for c in cycles]);i,j=np.triu_indices(len(E),1);Ei,Ej=E[i],E[j];tol=1e-9
 a,b,c,d=(P[k,:2] for k in (Ei[:,0],Ei[:,1],Ej[:,0],Ej[:,1]));broad=np.all(np.minimum(a,b)<=np.maximum(c,d)+tol,axis=1)&np.all(np.minimum(c,d)<=np.maximum(a,b)+tol,axis=1)
 a,b,c,d=(v[broad] for v in (a,b,c,d));q,r=Ei[broad],Ej[broad]
 o1,o2,o3,o4=cross(b-a,c-a),cross(b-a,d-a),cross(d-c,a-c),cross(d-c,b-c)
 hit=(o1*o2<0.)&(o3*o4<0.)
 def on(p,a,b,o):return (np.abs(o)<=tol)&np.all(p>=np.minimum(a,b)-tol,axis=1)&np.all(p<=np.maximum(a,b)+tol,axis=1)
 shared=(q[:,0]==r[:,0])|(q[:,0]==r[:,1])|(q[:,1]==r[:,0])|(q[:,1]==r[:,1]);touch=(on(c,a,b,o1)|on(d,a,b,o2)|on(a,c,d,o3)|on(b,c,d,o4))&~shared
 def inside(pt,poly):
  a=poly;b=np.roll(poly,-1,axis=0);m=(a[:,1]>pt[1])!=(b[:,1]>pt[1]);aa=a[m];bb=b[m]
  return bool(np.count_nonzero(pt[0]<aa[:,0]+(pt[1]-aa[:,1])*(bb[:,0]-aa[:,0])/(bb[:,1]-aa[:,1]))%2)
 contain=int(inside(P[cycles[0][0],:2],P[cycles[1],:2]))+int(inside(P[cycles[1][0],:2],P[cycles[0],:2]))
 area=cross(P[F[:,1],:2]-P[F[:,0],:2],P[F[:,2],:2]-P[F[:,0],:2]);return [float(area.min()),int(hit.sum()),int(touch.sum()),contain]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--v4',type=Path,required=True);ap.add_argument('--v3',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();t0=time.monotonic()
 assert sha(a.v4)==V4 and sha(a.v3)==V3;d=np.load(a.v4,allow_pickle=False);old=np.load(a.v3,allow_pickle=False)
 P=d['positions'];Q=old['positions'];F=d['faces'];UV=d['uv'];sl=d['seam_left'];sr=d['seam_right'];R=d['released']
 assert P.shape==Q.shape==(144,6202,3) and all(np.array_equal(d[k],old[k]) for k in ('faces','uv','seam_left','seam_right','released','frame_indices'))
 assert R[96:].all() and np.array_equal(P[:96],Q[:96])
 c=np.interp(UV[:,1],UV[sl,1],UV[sl,0]);left=UV[:,0]<c;left[sl]=True;left[sr]=False
 E,cy=cycles_for(F);j,l=E.T;rows=[];samples=[];allP=[]
 a.out.mkdir(parents=True,exist_ok=False)
 for k in range(96,144):
  p,angles=deform(P[k],Q[k],UV,(left,c),k);allP.append(p)
  # No changes to existing X, upper support or release; both panels separated.
  assert np.array_equal(p[:,0],P[k,:,0]) and np.array_equal(p[UV[:,1]==0],P[k,UV[:,1]==0]) and np.isfinite(p).all()
  g=p[sr,0]-p[sl,0];oldedge=np.linalg.norm(P[k,j]-P[k,l],axis=1);edge=np.linalg.norm(p[j]-p[l],axis=1);rat=edge/oldedge
  y=p[:,1]-P[k,:,1];z=p[:,2]-P[k,:,2];hem=np.isclose(UV[:,1],1.,atol=1e-8);hl=hem&left;hr=hem&~left
  r={'frame':k,'left_angle_deg':float(np.degrees(angles[0])),'right_angle_deg':float(np.degrees(angles[1])),'left_hem_mean_y_delta_m':float(y[hl].mean()),'right_hem_mean_y_delta_m':float(y[hr].mean()),'left_hem_mean_z_delta_m':float(z[hl].mean()),'right_hem_mean_z_delta_m':float(z[hr].mean()),'hem_y_delta_range_m':[float(y[hem].min()),float(y[hem].max())],'max_displacement_m':float(np.linalg.norm(p-P[k],axis=1).max()),'edge_ratio_vs_v4':[float(rat.min()),float(rat.max())],'min_seam_x_gap_m':float(g.min()),'f64_display_screen':clear_screen(p,F,UV,cy),'f32_display_screen':clear_screen(p.astype(np.float32).astype(float),F,UV,cy)}
  rows.append(r)
  if k in SELECT:samples.append(p)
 W=np.array(allP);step=np.linalg.norm(np.diff(W,axis=0),axis=-1);jerk_like=np.linalg.norm(np.diff(W,n=2,axis=0),axis=-1);base=np.linalg.norm(np.diff(P[96:],axis=0),axis=-1)
 # Fixed practical screens; never loosen or repeat if they fail.
 pred=all(r['edge_ratio_vs_v4'][0]>=.92 and r['edge_ratio_vs_v4'][1]<=1.08 and r['min_seam_x_gap_m']>0 and all(scr[0]>0 and sum(scr[1:])==0 for scr in (r['f64_display_screen'],r['f32_display_screen'])) for r in rows)
 pred=bool(pred and step.max()<=.20 and jerk_like.max()<=.075 and np.array_equal(W[0],P[96]) and np.array_equal(W[-1],P[143]))
 report={'status':'FOUR_STILL_CANDIDATE' if pred else 'HOLD','scope':'authored rotational longitudinal depth bend after full tear, four actual output poses only; 48 late display positions screened in memory, no solver or continuous contact claim','inputs':{'v3':V3,'v4':V4},'source_sha':sha(__file__),'selection':SELECT.tolist(),'cage_start_m':START,'cage_length_m':LENGTH,'angles':{'left_times':LEFT_K.tolist(),'left_rad':LEFT_A.tolist(),'right_times':RIGHT_K.tolist(),'right_rad':RIGHT_A.tolist()},'rows':rows,'peak_adjacent_step_m':float(step.max()),'base_peak_adjacent_step_m':float(base.max()),'peak_adjacent_second_difference_m':float(jerk_like.max()),'all_screens_pass':pred,'seconds':time.monotonic()-t0}
 (a.out/'preview-evidence.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('SCREEN',pred,'steps',float(step.max()),'second',float(jerk_like.max()),'elapsed',report['seconds'],flush=True)
 if not pred:return
 out=a.out/'preview-poses.npz';np.savez(out,positions=np.asarray(samples),faces=F,uv=UV,frame_indices=SELECT,seam_left=sl,seam_right=sr,released=R[SELECT],row_age=d['row_age'][SELECT],boundary=d['boundary'],seam_id=d['seam_id']);report['preview_pose_sha']=sha(out);(a.out/'preview-evidence.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('POSE',report['preview_pose_sha'],flush=True)
if __name__=='__main__':main()
