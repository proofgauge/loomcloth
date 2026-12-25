"""One numeric-only released-row age taper on exact V2 states.

Independent mathematical design: the offset difference between adjacent
material rows is at most 23.4375 mm, and every individual row is a rigid
horizontal translation. This is an explicit cinematic shape transform,
not actual external force, natural cloth simulation or a historical
support mechanism. No image or asset is output by this probe.
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from loomcloth import tear

SHIFT_EACH_M=.75
ROW_START_FIRST=84
ROW_START_SPACING=12
RAMP_TICKS=576
def shifts(tick:int,rows:int)->np.ndarray:
    if type(tick) is not int or not 0<=tick<=tear.END_TICK:raise ValueError("invalid integer tick")
    u=np.clip((tick-(ROW_START_FIRST+ROW_START_SPACING*np.arange(rows)))/RAMP_TICKS,0,1)
    return SHIFT_EACH_M*u*u*(3-2*u)
def transform(p,tick,rows,cols):
    q=np.array(p,float,copy=True)
    if q.shape!=(2*rows*cols,3) or not np.isfinite(q).all():raise ValueError("invalid base material positions")
    dx=np.repeat(shifts(tick,rows),cols)
    q[:rows*cols,0]-=dx
    q[rows*cols:,0]+=dx
    return q
class TaperAudit(tear.Curtain):
    def __init__(self):super().__init__(moving_heading=False)
    def support_target(self,tick):return transform(self.initial_pos,tick,self.rows,self.cols)
    def step_tick(self):raise RuntimeError("taper is not a dynamics solver")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--base",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    b=args.base;a=json.loads((b/"evidence.json").read_text())
    if a["moving_heading"] or a["material_hold_ticks"] or a["invalid"] or a["final_internal_tick"]!=tear.END_TICK:
        raise ValueError("requires accepted fixed-heading material-only record")
    p=np.load(b/"tick_positions.npy",mmap_mode="r",allow_pickle=False);v=np.load(b/"tick_velocities.npy",mmap_mode="r",allow_pickle=False);w=np.load(b/"tick_welds.npy",mmap_mode="r",allow_pickle=False)
    c=TaperAudit()
    with np.load(b/"material.npz",allow_pickle=False) as q:
        for name,x in (("rest",c.rest),("faces",c.faces),("material_ids",c.material_ids),("mass",c.mass),("release_ticks",c.release_ticks),("pin_mask",c.pin_mask)):
            if not np.array_equal(q[name],x):raise ValueError("base material mismatch "+name)
    started=time.monotonic();records=[];failed=[];graph_failure=None
    for k in range(tear.END_TICK+1):
        if tear._state_hash(p[k],v[k],w[k])!=a["all_tick_audits"][k]["state_sha256"]:raise ValueError("actual base state mismatch")
        d=shifts(k,c.rows)
        if not np.array_equal(w[k],c.release_ticks>k) or np.any(d[w[k]]!=0):raise ValueError("unreleased row moved")
        x=transform(p[k],k,c.rows,c.cols);old=transform(p[max(0,k-1)],max(0,k-1),c.rows,c.cols)
        c.tick=k;c.active_weld=w[k].copy()
        try:r=c._audit(x,old)
        except Exception as ex:
            graph_failure=dict(tick=k,error=str(ex));break
        if not r["material_gate"]:failed.append(k)
        # Same row translations preserve all transverse material edges.
        u=x[c.row_ids];b0=p[k][c.row_ids]
        row_delta=float(np.max(abs(np.diff(u,axis=2)-np.diff(b0,axis=2))))
        gap=x[c.right_seam,0]-x[c.left_seam,0]
        r.update(max_row_translation_m=float(d.max()),adjacent_translation_difference_max_m=float(np.max(abs(np.diff(d)))),
                 row_edge_vector_error_m=row_delta,seam_gaps_m=gap.tolist(),base_unchanged=bool(np.array_equal(x,p[k])),
                 no_force_model=True)
        records.append(r)
        if k in (0,72,84,144,288,432,576,648,720,858,864):
            print("TICK",json.dumps({key:val for key,val in r.items() if key!="seam_gaps_m"}|{"top_gap_m":float(gap[0]),"end_gap_m":float(gap[-1])},allow_nan=False),flush=True)
    report=dict(status="HOLD" if failed or graph_failure else "NUMERIC MATERIAL/DOMAIN PASS; ART/PHYSICS HOLD",
                base_source_evidence_sha256=hashlib.sha256((args.base/"evidence.json").read_bytes()).hexdigest(),
                base_source_hash=a["source_sha256"],checked_ticks=len(records),material_hold_ticks=failed,graph_failure=graph_failure,
                declared_row_start_tick_first=ROW_START_FIRST,declared_row_start_spacing_ticks=ROW_START_SPACING,
                declared_ramp_ticks=RAMP_TICKS,declared_shift_each_m=SHIFT_EACH_M,
                max_adjacent_row_translation_difference_m=max(x["adjacent_translation_difference_max_m"] for x in records),
                max_row_edge_vector_error_m=max(x["row_edge_vector_error_m"] for x in records),
                min_edge_bound=min(x["material_chord_edge_min_bound"] for x in records),
                max_edge_bound=max(x["material_chord_edge_max_bound"] for x in records),
                min_area_bound=min(x["material_chord_face_min_bound"] for x in records),
                max_area_bound=max(x["material_chord_face_max_bound"] for x in records),
                total_area_min=min(x["total_area_ratio"] for x in records),total_area_max=max(x["total_area_ratio"] for x in records),
                final_top_gap_m=records[-1]["seam_gaps_m"][0],final_bottom_gap_m=records[-1]["seam_gaps_m"][-1],
                maximum_tick_step_m=max(x["max_step_m"] for x in records),elapsed_s=time.monotonic()-started,
                records=records,no_image_or_dynamics=True)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("RESULT",json.dumps({k:v for k,v in report.items() if k not in ("records","material_hold_ticks")}|{"material_hold_count":len(failed)},allow_nan=False),flush=True)
if __name__=="__main__":main()

