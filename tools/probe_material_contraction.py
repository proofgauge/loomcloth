"""One prescribed material-space fold-contraction geometry witness.

Not a physical cloth solver or an alternative acceptance gate. The same
immutable material mesh and corrected tear clock are used. No force,
velocity reset or old solver projection is applied. Every represented
chord is evaluated by the same geometric and material limits.
"""
import json,time,math,numpy as np
from loomcloth import tear

TARGET_EACH_M=0.75
FRONT_RAMP_S=1.5
TOP_RAMP_M=4.5
def make(c):
 cols=c.cols;rows=c.rows
 cuts=np.delete(np.linspace(-tear.MATERIAL_WIDTH_M/2,tear.MATERIAL_WIDTH_M/2,2*cols-1),cols-1)
 fx,fz=tear._actual_fold_curve(cuts)
 delta=np.diff(cuts);theta=np.arctan2(np.diff(fz),np.diff(fx))
 maxscale=1.45/np.max(abs(theta))
 base_width=[np.interp(0,cuts,fx)-fx[0],fx[-1]-np.interp(0,cuts,fx)]
 def curve(scale,side):
  angle=theta*scale
  x=np.r_[0,np.cumsum(delta*np.cos(angle))]
  z=np.r_[0,np.cumsum(delta*np.sin(angle))]
  if side==0:
   x+=fx[0];z+=fz[0]
  else:
   x+=fx[-1]-x[-1];z+=fz[-1]-z[-1]
  return x,z
 def width(scale,side):
  x,z=curve(scale,side);mid=np.interp(0,cuts,x)
  return (mid-x[0]) if side==0 else (x[-1]-mid)
 scale=[]
 for side in range(2):
  goal=base_width[side]-TARGET_EACH_M
  if width(maxscale,side)>goal:
   raise RuntimeError("requested contraction is incompatible with the monotone angle bound")
  lo,hi=1.,maxscale
  for _ in range(55):
   mid=.5*(lo+hi)
   if width(mid,side)>goal:lo=mid
   else:hi=mid
  scale.append(.5*(lo+hi))
 r0=c.initial_pos.copy()
 top=np.linspace(0,tear.HEIGHT_M,rows)/TOP_RAMP_M
 top=np.clip(top,0,1);top=top*top*(3-2*top)
 def at(k):
  # Integer age after release; top boundary remains exactly fixed.
  a=np.clip((k-c.release_ticks)/(FRONT_RAMP_S*tear.TICK_HZ),0,1)
  a=a*a*(3-2*a);a*=top
  p=r0.copy()
  for side in range(2):
   for row in range(rows):
    if a[row]==0:continue
    q=np.arange(cols)+side*c.count+row*cols
    x,z=curve(1.+a[row]*(scale[side]-1.),side)
    xx=c.rest[q,0];p[q,0]=np.interp(xx,cuts,x);p[q,2]=np.interp(xx,cuts,z)
  return p,a
 return at,dict(target_each_m=TARGET_EACH_M,front_ramp_s=FRONT_RAMP_S,top_ramp_m=TOP_RAMP_M,
                nominal_initial_projected_half_widths_m=base_width,fold_angle_scale_max=scale,
                maxallowed_fold_angle_rad=1.45,max_angle_actual_rad=[float(np.max(abs(theta))*v) for v in scale],
                no_new_rest_or_forces=True,upper_boundary_fixed=True)
def run():
 c=tear.Curtain(moving_heading=False)
 at,info=make(c);print("DESIGN",json.dumps(info,allow_nan=False),flush=True)
 old=c.positions();records=[];fails=[];T=time.monotonic()
 for k in range(tear.END_TICK+1):
  p,a=at(k);c.tick=k;c.active_weld=c.release_ticks>k
  try:r=c._audit(p,old)
  except Exception as exc:
   print("FAIL_DOMAIN",k,str(exc),flush=True);break
  # The horizontal row metric is exact by construction, independent
  # of vertical/diagonal in-plane strain and 3-D face area.
  g=p[c.row_ids];h=c.rest[c.row_ids]
  hz=np.linalg.norm(np.diff(g,axis=2),axis=3)/np.linalg.norm(np.diff(h,axis=2),axis=3)
  r["row_arc_and_edge_max_abs_error"]=float(np.max(abs(hz-1)))
  r["activation_max"]=float(a.max());r["max_resolved_gap_m"]=float((p[c.right_seam,0]-p[c.left_seam,0]).max())
  if not r["material_gate"]:fails.append(k)
  records.append(r)
  if k in (0,72,144,288,432,576,648,720,858,864):print("SAMPLE",json.dumps(r,allow_nan=False),flush=True)
  old=p
 if records:
  emin=min(x["material_chord_edge_min_bound"] for x in records);emax=max(x["material_chord_edge_max_bound"] for x in records)
  amin=min(x["material_chord_face_min_bound"] for x in records);amax=max(x["material_chord_face_max_bound"] for x in records)
  worst=max(records,key=lambda x:x["material_chord_edge_max_bound"])
  print("RESULT",json.dumps(dict(checked_ticks=len(records),hold_ticks=len(fails),first_hold=min(fails) if fails else None,
       min_edge_bound=emin,max_edge_bound=emax,min_face_bound=amin,max_face_bound=amax,
       worst_edge_record=worst,final_gap_m=records[-1]["max_resolved_gap_m"],horizontal_max_error=max(x["row_arc_and_edge_max_abs_error"] for x in records),
       all_checked_domain_clear=True,material_hold=bool(fails) or len(records)!=tear.END_TICK+1,
       no_solver_or_physical_trajectory=True,elapsed_s=time.monotonic()-T),allow_nan=False),flush=True)
if __name__=="__main__":run()
