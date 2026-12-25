"""Post-release visual translation of the verified fixed-heading curtain.

Both panels retain their simulated shape. No shift is applied until the
last welded strip releases. This is an authored image-space/world-space
boundary trajectory, NOT a natural tear force, physical actuation, or
historical mechanism. No new simulation coefficient or material metric.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from loomcloth import tear

SHIFT_EACH_M = 0.75
CUT_TICK = tear.RELEASE_FIRST_TICK + tear.RELEASE_SPACING_TICKS*(tear.ROWS-1)
STOP_TICK = tear.END_TICK


def shift_at(tick: int) -> float:
    if type(tick) is not int or not 0 <= tick <= STOP_TICK:
        raise ValueError("invalid integer curtain tick")
    if tick <= CUT_TICK:
        return 0.0
    u=(tick-CUT_TICK)/(STOP_TICK-CUT_TICK)
    return SHIFT_EACH_M*u*u*(3-2*u)


def translate(p: np.ndarray,tick: int,count: int) -> np.ndarray:
    a=np.asarray(p,dtype=np.float64)
    if type(count) is not int or count<=0 or a.shape!=(2*count,3) or not np.isfinite(a).all():
        raise ValueError("invalid fixed two-panel position space")
    b=a.copy()
    q=shift_at(tick)
    if q:
        b[:count,0]-=q
        b[count:,0]+=q
    return b


class OutputAudit(tear.Curtain):
    """Identical material, topology and geometric gate; never stepped."""
    def __init__(self):
        super().__init__(moving_heading=False)

    def support_target(self,tick: int) -> np.ndarray:
        # Suspension moves with whole separated piece after complete cut.
        return translate(self.initial_pos,tick,self.count)

    def step_tick(self):
        raise RuntimeError("OutputAudit is not a dynamics solver")


class PostReleaseView:
    def __init__(self) -> None:
        self._audit=OutputAudit()
        self.base_material_hash=self._audit._material_hash()

    @property
    def fixture(self) -> OutputAudit:
        return self._audit

    def transform(self,tick: int,positions: np.ndarray,velocities: np.ndarray,welds: np.ndarray,
                  previous_positions: np.ndarray) -> tuple[np.ndarray,np.ndarray,dict]:
        if type(tick) is not int or not 0<=tick<=STOP_TICK:
            raise ValueError("invalid integer curtain tick")
        c=self._audit
        p=np.asarray(positions,dtype=np.float64)
        v=np.asarray(velocities,dtype=np.float64)
        w=np.asarray(welds)
        prev=np.asarray(previous_positions,dtype=np.float64)
        if p.shape!=c.rest.shape or v.shape!=p.shape or prev.shape!=p.shape or not np.isfinite(v).all():
            raise ValueError("invalid base motion")
        if w.dtype!=np.bool_ or w.shape!=c.active_weld.shape or not np.array_equal(w,c.release_ticks>tick):
            raise ValueError("invalid base tear clock")
        if not np.array_equal(p[c.pin_mask],c.initial_pos[c.pin_mask]):
            raise ValueError("base fixed heading was changed")
        if tick<=CUT_TICK:
            # Critical exact contract: unchanged through full release.
            x=p.copy()
            vv=v.copy()
        else:
            if np.any(w):raise ValueError("post-release transform before full tear")
            x=translate(p,tick,c.count)
            old=translate(prev,tick-1,c.count)
            vv=(x-old)/(1/tear.TICK_HZ)
        old=translate(prev,max(0,tick-1),c.count)
        c.tick=tick
        c.active_weld=w.copy()
        rec=c._audit(x,old)
        if not rec["material_gate"]:
            raise RuntimeError("post-release output fails the original material gate")
        # Translation must not change source material edge vectors/areas.
        e=c.edge_ids
        edge_error=float(np.max(np.abs((x[e[:,1]]-x[e[:,0]])-(p[e[:,1]]-p[e[:,0]]))))
        face_error=float(np.max(np.abs(tear._areas(x,c.faces)-tear._areas(p,c.faces))))
        if edge_error>1e-12 or face_error>1e-12:
            raise RuntimeError("translation altered the base material metric")
        rec.update(shift_each_m=shift_at(tick),base_position_unchanged=bool(np.array_equal(x,p)),
                   base_velocity_unchanged=bool(np.array_equal(vv,v)),edge_vector_delta_max_m=edge_error,
                   area_delta_max_m2=face_error,authored_rigid_translation=True,
                   no_new_physical_force_or_tear_law=True,
                   authored_speed_increment_m_s=(shift_at(tick)-shift_at(max(0,tick-1)))*tear.TICK_HZ)
        if not np.isfinite(vv).all() or c._material_hash()!=self.base_material_hash:
            raise RuntimeError("immutable output material or velocity failure")
        return x,vv,rec

    def frame(self,tick: int,p: np.ndarray,v: np.ndarray,w: np.ndarray) -> tear.FrameState:
        if type(tick) is not int or tick%tear.STEPS_PER_FRAME or not 0<=tick//tear.STEPS_PER_FRAME<tear.FRAMES:
            raise ValueError("not an output frame tick")
        return tear.FrameState(tick//tear.STEPS_PER_FRAME,tick,p.copy(),v.copy(),w.copy(),tear._state_hash(p,v,w))

    def mesh(self,frame: tear.FrameState) -> tear.MeshFrame:
        return self._audit.mesh(frame)


def main() -> int:
    from loomcloth.export import save_png
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--mesh",choices=("obj","glb","both","none"),default="both")
    ap.add_argument("--png",action="store_true")
    args=ap.parse_args()
    if args.output.exists():
        raise ValueError("output already exists")
    args.output.mkdir(parents=True,exist_ok=False)
    base=tear.Curtain(moving_heading=False)
    view=PostReleaseView()
    prev=base.positions()
    records=[]
    start=time.monotonic()
    for tick in range(STOP_TICK+1):
        if tick:
            base.step_tick()
        p=base.positions()
        v=base.velocities()
        w=base.active_weld
        if base.metric_hold_ticks:
            raise RuntimeError("base material HOLD; no visual output")
        x,vv,rec=view.transform(tick,p,v,w,prev)
        prev=p
        if tick%tear.STEPS_PER_FRAME or tick//tear.STEPS_PER_FRAME>=tear.FRAMES:
            continue
        f=view.frame(tick,x,vv,w)
        q=view.mesh(f)
        top=tear.topology_report(q,1 if w.any() else 2)
        stem=args.output/f"frame_{f.index:03d}"
        if args.mesh in ("obj","both"):stem.with_suffix(".obj").write_bytes(tear.obj_bytes(q,f))
        if args.mesh in ("glb","both"):stem.with_suffix(".glb").write_bytes(tear.glb_bytes(q,f))
        if args.png:save_png(tear.render_frame(q),stem.with_suffix(".png"))
        records.append(dict(index=f.index,tick=tick,state_sha256=f.state_sha256,audit=rec,topology=top))
    report=dict(status="TECHNICAL RESEARCH ONLY; POST-CUT RIGID ART DIRECTION; NOT PHYSICAL TEAR",
                frames=records,elapsed_s=time.monotonic()-start,base_release_events=base.events)
    (args.output/"manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return 0

if __name__=="__main__":raise SystemExit(main())

