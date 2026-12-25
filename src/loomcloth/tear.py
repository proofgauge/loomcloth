"""Controlled tearing curtain, CPU-only experimental reduced strip model.

Not a free 3-D textile or measured fracture law. Material rows share a
vertical degree of freedom. Each projected panel is an injective XY strip
graph; a finite Z-extrusion and nonnegative separation of the complementary
seam prove no interior overlap of the represented solids. Unsupported
states fail closed instead of being rendered.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from loomcloth.physics import Cloth, ClothParams, compliance
from loomcloth.render import Camera, Light, Lighting, Material, rasterize, shade, vertex_normals

FPS = 24
TICK_HZ = 144
STEPS_PER_FRAME = TICK_HZ // FPS
FRAMES = 144
END_TICK = TICK_HZ * 6
ROWS = 49
COLS = 21
WIDTH_M = 9.0
HEIGHT_M = 18.0
MATERIAL_WIDTH_M = 10.8
THICKNESS_Z_M = 0.09
MASS_KG_M2 = 2.5  # explicit invented effective bulk, not ancient material measurement
SEED = 20261225
RELEASE_FIRST_TICK = 72
RELEASE_SPACING_TICKS = 12
MIN_X_GAP = 1e-7
MIN_Y_GAP = 1e-7
MIN_MATERIAL_RATIO = 0.92
MAX_MATERIAL_RATIO = 1.08
TOTAL_AREA_MIN = 0.98
TOTAL_AREA_MAX = 1.02
WIDTH_PX = 640
HEIGHT_PX = 720
# Same declared values for the entire first run, no tuning during it.
TENSION_ACCEL_M_S2 = 1.6
TENSION_RAMP_TICKS = 72
# Hard projected-row limits constrain the reduced mathematical model;
# these are neither measured strain nor physical supports.
ROW_MAX_VERTICAL_RATIO = 1.02
ITERATIONS = 8
SUPPORT_SHIFT_EACH_M = 0.75  # ours: cinematic external boundary trajectory, not a rail reconstruction


def _norm(a: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a, axis=-1)


def _areas(x: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    t = x[triangles]
    return 0.5 * _norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))


def _edges(f: np.ndarray) -> np.ndarray:
    return np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)


def _state_hash(p: np.ndarray, v: np.ndarray, closed: np.ndarray) -> str:
    h = hashlib.sha256()
    for x in (p, v, closed):
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def _solve_logged(cloth: Cloth, name: str, x: np.ndarray, alpha: float, lam: list[np.ndarray], force_eq: np.ndarray, h: float) -> None:
    # Same coloured XPBD arithmetic as existing Cloth._solve, with
    # numerical pinned-reaction accumulation. Read-only tests compare
    # exact projected state/multiplier bytes against the original.
    for (pairs, rest_len), lm in zip(cloth.constraints[name], lam, strict=True):
        i, j = pairs[:,0], pairs[:,1]
        d=x[i]-x[j]
        length=np.linalg.norm(d,axis=1)
        ok=length>1e-12
        n=np.zeros_like(d)
        n[ok]=d[ok]/length[ok,None]
        C=length-rest_len
        wi,wj=cloth.inv_mass[i],cloth.inv_mass[j]
        denom=wi+wj+alpha
        dl=np.where(denom>0,(-C-alpha*lm)/np.where(denom>0,denom,1.0),0.0)
        lm+=dl
        corr=dl[:,None]*n
        x[i]+=wi[:,None]*corr
        x[j]-=wj[:,None]*corr
        pp=cloth.pinned[i];qq=cloth.pinned[j]
        force_eq[i[pp]]+=corr[pp]/(h*h)
        force_eq[j[qq]]-=corr[qq]/(h*h)


def _actual_fold_curve(cuts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rest arclength preserved on every fixed transverse material strip.
    The seam lies in one central affine strip (no hidden stretch from
    independently evaluating a curved function at displaced seam points).
    """
    dx = np.diff(cuts)
    phase = (cuts[:-1] + cuts[1:]) / (2 * MATERIAL_WIDTH_M) + 0.5
    wave = 0.78 * np.sin(2 * np.pi * 10 * phase + 0.5 * np.sin(2 * np.pi * 3 * phase))
    wave += 0.22 * np.sin(2 * np.pi * 16 * phase + 0.83)
    wave -= float(dx @ wave / dx.sum())
    wave /= np.max(np.abs(wave))
    lo, hi = 0.0, 1.45
    if float(dx @ np.cos(hi * wave)) > WIDTH_M:
        raise RuntimeError("fixture fullness does not fit a monotone strip")
    for _ in range(55):
        mid = (lo + hi) * 0.5
        if float(dx @ np.cos(mid * wave)) > WIDTH_M:
            lo = mid
        else:
            hi = mid
    theta = (lo + hi) * 0.5 * wave
    xx = np.r_[0.0, np.cumsum(dx * np.cos(theta))]
    xx -= (xx[0] + xx[-1]) * 0.5
    zz = np.r_[0.0, np.cumsum(dx * np.sin(theta))]
    zz -= (zz.min() + zz.max()) * 0.5
    if not np.all(np.diff(xx) > 0) or abs(xx[-1] - xx[0] - WIDTH_M) > 1e-12:
        raise RuntimeError("invalid exact-width fold construction")
    return xx, zz


@dataclass(frozen=True)
class FrameState:
    index: int
    tick: int
    positions: np.ndarray
    velocities: np.ndarray
    active_weld: np.ndarray
    state_sha256: str


@dataclass(frozen=True)
class MeshFrame:
    positions: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    material_ids: np.ndarray
    face_ids: np.ndarray
    is_cap: np.ndarray


class Curtain:
    def __init__(self, *, moving_heading: bool = True) -> None:
        if type(moving_heading) is not bool:
            raise ValueError("moving_heading must be boolean")
        self.moving_heading = moving_heading
        self.tick = 0
        self.rows = ROWS
        self.cols = COLS
        rows, cols = self.rows, self.cols
        self.count = rows * cols
        self.release_ticks = RELEASE_FIRST_TICK + RELEASE_SPACING_TICKS * np.arange(rows, dtype=np.int64)
        # Release the last material strip as one event (two end nodes).
        # A sole remaining vertex weld in a Z-extruded solid is only a
        # shared vertical edge with 4 incident faces, not a manifold.
        self.release_ticks[-2] = self.release_ticks[-1]
        assert self.release_ticks[-1] < (FRAMES - 1) * STEPS_PER_FRAME
        rng = np.random.default_rng(SEED)
        # Complementary fracture path in material space. No cut-out area:
        # irregularities live on both matching sides, not random holes.
        yy = np.linspace(0.0, -HEIGHT_M, rows)
        phi = np.linspace(0, 1, rows)
        jag = 0.047 * np.sin(2 * np.pi * 8.3 * phi + 0.3)
        jag += 0.034 * np.sin(2 * np.pi * 19.7 * phi + 1.4) + rng.uniform(-0.023, 0.023, rows)
        jag[0] = 0.0
        grid = np.linspace(-MATERIAL_WIDTH_M / 2, MATERIAL_WIDTH_M / 2, 2 * cols - 1)
        if np.max(abs(jag)) >= grid[cols] * 0.8:
            raise RuntimeError("fracture leaves central affine material strip")
        cuts = np.delete(grid, cols - 1)
        fx, fz = _actual_fold_curve(cuts)
        self.left_seam = np.arange(cols - 1, self.count, cols, dtype=np.int64)
        self.right_seam = self.count + np.arange(0, self.count, cols, dtype=np.int64)
        self.weld_pairs = np.column_stack((self.left_seam, self.right_seam))
        self.weld_ids = np.arange(rows, dtype=np.int64)
        self.active_weld = np.ones(rows, bool)
        self.panels: list[Cloth] = []
        mids = []
        UV = []
        self.pin_mask = np.zeros(2 * self.count, bool)
        # All heading samples except the pair of seam tips are attached.
        # The tear cannot open at an infinitely fixed pair of central tips.
        self.pin_mask[:cols - 1] = True
        self.pin_mask[self.count + 1:self.count + cols] = True
        for side in range(2):
            x = np.broadcast_to(grid[:cols] if side == 0 else grid[cols - 1:], (rows, cols)).copy()
            x[:, -1 if side == 0 else 0] = jag
            y = np.broadcast_to(yy[:, None], x.shape)
            rest = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3)
            pos = np.stack([np.interp(x, cuts, fx), y, np.interp(x, cuts, fz)], axis=-1).reshape(-1, 3)
            pins = self.pin_mask[side * self.count:(side + 1) * self.count]
            prm = ClothParams(gravity=9.81, damping=1.3, wind=(0.0, 0.0, 0.8), turbulence=0.0,
                              mass=MASS_KG_M2, structural=1.0, shear=0.97, bending=0.018,
                              drag=1.1, tangent_drag=0.04, seed=SEED, iterations=ITERATIONS, substeps=1)
            c = Cloth(rest, cols, rows, prm, pinned=pins)
            # Distinguish flat in-plane material rest from an explicitly
            # pre-creased hanging reference for the old two-away bend
            # springs. A perfectly flat chord rest on already folded
            # cloth produced an artificial 72 mm first-step recoil.
            # This chosen curvature memory is ours, not textile data.
            c.constraints["bend"] = [(pairs, _norm(pos[pairs[:, 0]] - pos[pairs[:, 1]]))
                                     for pairs, _ in c.constraints["bend"]]
            c.pos = pos.copy()
            c.prev = pos.copy()
            self.panels.append(c)
            mat_col = np.arange(cols, dtype=np.int64) + side * (cols - 1)
            material_ids = np.arange(rows, dtype=np.int64)[:, None] * (2 * cols - 1) + mat_col[None, :]
            mids.append(material_ids.ravel())
            UV.append(np.stack([x / MATERIAL_WIDTH_M + 0.5, -y / HEIGHT_M], axis=-1).reshape(-1, 2))
        self.rest = np.concatenate([c.rest for c in self.panels])
        self.material_ids = np.concatenate(mids)
        self.uv = np.concatenate(UV)
        self.faces = np.concatenate([self.panels[0].tris, self.panels[1].tris + self.count])
        self.material_face_ids = np.arange(len(self.faces), dtype=np.int64)
        self.sim_ids = np.arange(len(self.rest), dtype=np.int64)
        self.edge_ids = _edges(self.faces)
        self.rest_len = _norm(self.rest[self.edge_ids[:, 1]] - self.rest[self.edge_ids[:, 0]])
        self.rest_areas = _areas(self.rest, self.faces)
        self.mass = np.concatenate([c.area * MASS_KG_M2 for c in self.panels])
        self.inv_mass = np.concatenate([c.inv_mass for c in self.panels])
        self.initial_pos = self.positions()
        self.row_ids = np.stack([np.arange(self.count).reshape(rows, cols),
                                 np.arange(self.count, 2*self.count).reshape(rows, cols)], axis=1)
        self.row_mass = self.mass[self.row_ids].sum((1, 2))
        self.row_height = HEIGHT_M / (rows - 1)
        # At frame zero every tessellated material triangle shares the
        # fixed affine fold strip. No change of rest area or edge lengths.
        er = _norm(self.initial_pos[self.edge_ids[:, 1]] - self.initial_pos[self.edge_ids[:, 0]]) / self.rest_len
        ar = _areas(self.initial_pos, self.faces) / self.rest_areas
        if np.max(abs(er - 1)) > 1e-11 or np.max(abs(ar - 1)) > 1e-11:
            raise RuntimeError("frame-zero fold changes the material metric")
        if abs(self.rest_areas.sum() - HEIGHT_M * MATERIAL_WIDTH_M) > 1e-9:
            raise RuntimeError("fracture changed total material area")
        self.scalar_stats = dict(row_vertical_projections=0, x_order_projections=0, seam_contact_projections=0)
        self.events: list[dict] = []
        self.last_tick_audit = self._audit(self.initial_pos, self.initial_pos)
        self.metric_hold_ticks = []
        self.work = dict(gravity_J=0.0, aerodynamic_J=0.0, outward_J=0.0, damping_impulse_J=0.0,
                         prescribed_support_reaction_estimate_J=0.0)
        self._initial_material_hash = self._material_hash()

    def _material_hash(self) -> str:
        h = hashlib.sha256()
        for a in (self.rest, self.faces, self.material_ids, self.mass, self.uv, self.pin_mask, self.weld_pairs,
                  self.rest_len,self.rest_areas,self.release_ticks,self.inv_mass):
            h.update(a.tobytes())
        for c in self.panels:
            h.update(json.dumps(asdict(c.params),sort_keys=True,allow_nan=False).encode())
            for name, batches in c.constraints.items():
                h.update(name.encode())
                for pairs,targets in batches:
                    h.update(pairs.tobytes());h.update(targets.tobytes())
        return h.hexdigest()

    def positions(self) -> np.ndarray:
        return np.concatenate([c.pos for c in self.panels])

    def velocities(self) -> np.ndarray:
        return np.concatenate([c.vel for c in self.panels])

    def support_target(self, tick: int) -> np.ndarray:
        if type(tick) is not int or not 0 <= tick <= END_TICK:
            raise ValueError("invalid integer support clock")
        # Ours: smooth displacement of the existing upper suspension
        # points during the exact commanded tear interval. No modeled
        # rail or claim of a historical machine. Smoothstep velocity
        # is zero at the start/end; support stays at the final location.
        u = np.clip((tick - int(self.release_ticks[0])) /
                    int(self.release_ticks[-1] - self.release_ticks[0]), 0.0, 1.0)
        shift = SUPPORT_SHIFT_EACH_M * u*u*(3-2*u) if self.moving_heading else 0.0
        p = self.initial_pos.copy()
        i = np.flatnonzero(self.pin_mask)
        p[i,0] += np.where(i < self.count, -shift, shift)
        return p

    def _events_now(self) -> None:
        due = np.flatnonzero((self.release_ticks == self.tick) & self.active_weld)
        for i in due:
            pos = self.positions()
            vel = self.velocities()
            before = hashlib.sha256(pos.tobytes() + vel.tobytes()).hexdigest()
            self.active_weld[i] = False
            after = hashlib.sha256(self.positions().tobytes() + self.velocities().tobytes()).hexdigest()
            if before != after:
                raise RuntimeError("weld release moved or reset material")
            self.events.append(dict(tick=self.tick, weld_id=int(i), before_motion_sha256=before,
                                    after_motion_sha256=after, node_pair=self.weld_pairs[i].tolist()))

    def _project_weld(self, p: np.ndarray) -> None:
        i = self.left_seam[self.active_weld]; j = self.right_seam[self.active_weld]
        wi, wj = self.inv_mass[i], self.inv_mass[j]
        ww = wi + wj
        if not np.all(ww > 0):
            raise RuntimeError("unexpected fixed welded node")
        # Inverse-mass correction implements mass-weighted shared point.
        q = (wj[:, None] * p[i] + wi[:, None] * p[j]) / ww[:, None]
        p[i] = q
        p[j] = q

    def _project_rows(self, p: np.ndarray, old: np.ndarray, h: float) -> None:
        # Restricted vertical degree of freedom: mass-weighted equality
        # across the same material row even after tearing. Documented
        # artificial coupling; no arbitrary per-frame pose replacement.
        mm = self.mass[self.row_ids]
        y = (mm * p[self.row_ids, 1]).sum((1, 2)) / self.row_mass
        y[0] = 0.0
        # Each projected height may shorten with drape but not invert or
        # exceed the declared vertical material reach. A forward pass is
        # a reduced-domain constraint, not a physical 3-D collider.
        raw = y.copy()
        for k in range(1, self.rows):
            y[k] = np.clip(y[k], y[k - 1] - self.row_height * ROW_MAX_VERTICAL_RATIO,
                           y[k - 1] - MIN_Y_GAP * 2)
        self.scalar_stats["row_vertical_projections"] += int(np.sum(y != raw))
        # Actual equality correction and its provisional kinetic-energy
        # change in the constraint iterations. This is not a physical
        # force balance, and it couples the detached panels vertically.
        before = p[self.row_ids, 1].copy()
        after = np.broadcast_to(y[:,None,None],before.shape)
        prev = old[self.row_ids,1]
        self._tick_row_correction_kg_m += float(np.sum(mm*abs(after-before)))
        self._tick_row_provisional_delta_K_J += float(.5*np.sum(mm*((after-prev)**2-(before-prev)**2))/(h*h))
        p[self.row_ids, 1] = after

    def _project_x(self, p: np.ndarray) -> None:
        # Non-overlap of each horizontal strip is a geometric inequality,
        # not an arbitrary contact push along Z. Unreleased exact weld is
        # projected separately. No thickness can cross this XY domain.
        for side in range(2):
            I = np.arange(self.count).reshape(self.rows, self.cols) + side * self.count
            for parity in range(2):
                i = I[:, parity:-1:2].ravel(); j = i + 1
                w, z = self.inv_mass[i], self.inv_mass[j]
                delta = np.maximum(0.0, 2 * MIN_X_GAP - (p[j, 0] - p[i, 0]))
                s = w + z
                if np.any((s == 0) & (delta > 0)):
                    raise RuntimeError("fixed heading crosses itself")
                q = np.divide(delta, s, out=np.zeros_like(delta), where=s > 0)
                p[i, 0] -= w * q
                p[j, 0] += z * q
                self.scalar_stats["x_order_projections"] += int(np.sum(delta > 0))
        i, j = self.left_seam[~self.active_weld], self.right_seam[~self.active_weld]
        w, z = self.inv_mass[i], self.inv_mass[j]
        d = np.maximum(0.0, p[i, 0] - p[j, 0])
        r = d / (w + z)
        p[i, 0] -= w * r
        p[j, 0] += z * r
        # Identical contact position instead of a floating roundoff
        # overlap. This is an explicit unilateral seam contact.
        contact = d > 0
        q = (p[i[contact], 0] + p[j[contact], 0]) * 0.5
        p[i[contact], 0] = q
        p[j[contact], 0] = q
        self.scalar_stats["seam_contact_projections"] += int(np.sum(contact))

    def _audit(self, p: np.ndarray, old: np.ndarray) -> dict:
        if not np.isfinite(p).all():
            raise RuntimeError("non-finite simulation state")
        D = p[self.row_ids]
        if not np.array_equal(p[self.pin_mask], self.support_target(int(self.tick))[self.pin_mask]):
            raise RuntimeError("heading pins moved")
        # All inequalities are affine in the represented state. Their
        # valid endpoint values are sufficient throughout the linear
        # substep chord. Positive dy and dx imply positive projected
        # triangle area; entire strips partition horizontal y.
        yy = D[:, 0, 0, 1]
        if not np.array_equal(D[..., 1], np.broadcast_to(yy[:, None, None], D[..., 1].shape)):
            raise RuntimeError("row degree of freedom violated")
        minx = float(np.diff(D[..., 0], axis=2).min())
        miny = float(-np.diff(yy).max())
        seamgap = p[self.right_seam, 0] - p[self.left_seam, 0]
        if minx <= MIN_X_GAP or miny <= MIN_Y_GAP or np.min(seamgap) < 0:
            raise RuntimeError(f"strip injectivity or mutual non-overlap failed: tick={self.tick}, minx={minx}, miny={miny}, seam={np.min(seamgap)}")
        if not np.array_equal(p[self.left_seam[self.active_weld]], p[self.right_seam[self.active_weld]]):
            raise RuntimeError("unreleased seam weld gap")
        # Graph shell proof includes all faces in all time chords, but
        # not arbitrary cubic playback or real unknown physical thickness.
        q0 = old[self.faces]
        q1 = p[self.faces]
        v0 = q0[:, 1:] - q0[:, :1]
        v1 = q1[:, 1:] - q1[:, :1]
        n0 = np.cross(v0[:, 0], v0[:, 1])
        n1 = np.cross(v1[:, 0], v1[:, 1])
        v = (v0 + v1) * 0.5
        nm = np.cross(v[:, 0], v[:, 1])
        nb = 2 * nm - (n0 + n1) * 0.5
        N0 = n0 / _norm(n0)[:, None]
        low_a = np.minimum.reduce([_norm(n0), np.sum(nb * N0, axis=1), np.sum(n1 * N0, axis=1)]) * .5
        high_a = np.maximum.reduce([_norm(n0), _norm(nb), _norm(n1)]) * .5
        newarea = _norm(n1) * .5
        # Edge distances over the full linear chord. Squared norm is
        # convex quadratic; min at nearest point on relative segment.
        e0 = old[self.edge_ids[:, 1]] - old[self.edge_ids[:, 0]]
        e1 = p[self.edge_ids[:, 1]] - p[self.edge_ids[:, 0]]
        de = e1 - e0
        den = np.sum(de * de, axis=1)
        k = np.clip(np.divide(-np.sum(e0 * de, axis=1), den, out=np.zeros_like(den), where=den > 0), 0, 1)
        elow = _norm(e0 + k[:, None] * de)
        ehigh = np.maximum(_norm(e0), _norm(e1))
        er = _norm(e1) / self.rest_len
        ar = newarea / self.rest_areas
        # Total area tighter engineering acceptance on endpoints. Local
        # conservative chord envelopes are reported separately.
        total = float(newarea.sum() / self.rest_areas.sum())
        mat = bool(np.min(elow / self.rest_len) >= MIN_MATERIAL_RATIO and
                   np.max(ehigh / self.rest_len) <= MAX_MATERIAL_RATIO and
                   np.min(low_a / self.rest_areas) >= MIN_MATERIAL_RATIO and
                   np.max(high_a / self.rest_areas) <= MAX_MATERIAL_RATIO and
                   TOTAL_AREA_MIN <= total <= TOTAL_AREA_MAX)
        if np.min(n1[:, 2]) <= 0:
            raise RuntimeError("projected triangle reversed or degenerate")
        # Z extrusion is vertical graph thickness. Local normal
        # component is reported rather than calling it constant normal thickness.
        normal_thickness = THICKNESS_Z_M * n1[:, 2] / _norm(n1)
        return dict(tick=self.tick, min_row_dx_m=minx, min_row_dy_m=miny,
                    min_seam_gap_m=float(seamgap.min()), max_seam_gap_m=float(seamgap.max()),
                    max_release_gap_m=float(seamgap[~self.active_weld].max()) if np.any(~self.active_weld) else 0.0,
                    material_edge_min=float(er.min()), material_edge_max=float(er.max()),
                    worst_edge_max_sim_ids=self.edge_ids[int(np.argmax(er))].tolist(),
                    worst_face_max_material_id=int(np.argmax(ar)),
                    edge_p95_log_abs=float(np.quantile(abs(np.log(er)), .95)),
                    material_area_min=float(ar.min()), material_area_max=float(ar.max()),
                    total_area_ratio=total, material_chord_edge_min_bound=float(np.min(elow / self.rest_len)),
                    material_chord_edge_max_bound=float(np.max(ehigh / self.rest_len)),
                    material_chord_face_min_bound=float(np.min(low_a / self.rest_areas)),
                    material_chord_face_max_bound=float(np.max(high_a / self.rest_areas)),
                    max_step_m=float(_norm(p - old).max()), finite=True, pins_exact=True,
                    closed_weld_exact=True, projected_domain_chord_safe=True,
                    normal_thickness_min_m=float(normal_thickness.min()), normal_thickness_max_m=float(normal_thickness.max()),
                    material_gate=mat, active_weld_count=int(self.active_weld.sum()))

    def step_tick(self) -> dict:
        if self.tick >= END_TICK:
            raise ValueError("bounded six-second clock exhausted")
        self._events_now()
        h = 1.0 / TICK_HZ
        old = self.positions()
        old_v = self.velocities()
        x = old.copy()
        pin_target = self.support_target(self.tick+1)
        lam_all = []
        self._tick_row_correction_kg_m = 0.0
        self._tick_row_provisional_delta_K_J = 0.0
        support_force_equiv = np.zeros_like(x)
        aero_force = np.zeros_like(x)
        outward_force = np.zeros_like(x)
        gravity_force = np.zeros_like(x)
        gravity_force[:, 1] = -self.mass * 9.81
        damping_equiv = np.zeros_like(x)
        # Existing XPBD constraint graph and pressure-law units, explicit
        # cinematic outward area-proportional load activates only behind
        # commanded tear frontier. No fracture-energy prediction.
        age = np.clip((self.tick - self.release_ticks) / TENSION_RAMP_TICKS, 0.0, 1.0)
        age = age * age * (3 - 2 * age)
        age[self.active_weld] = 0.0
        for side, c in enumerate(self.panels):
            sl = slice(side * self.count, (side + 1) * self.count)
            prm = c.params
            n = c.vertex_normals()
            wind = np.broadcast_to(np.asarray(prm.wind, float), c.pos.shape)
            rel = wind - c.vel
            vn = np.sum(rel * n, axis=1)
            speed = _norm(rel)
            f = n * (prm.drag * vn * abs(vn) * c.area)[:, None]
            f += (rel - vn[:, None] * n) * (prm.tangent_drag * speed * c.area)[:, None]
            aero_force[sl] = f
            acc = f * c.inv_mass[:, None]
            acc[:, 1] -= prm.gravity
            distance = abs(self.rest[sl, 0] - np.repeat(self.rest[self.left_seam, 0], self.cols))
            weight = np.exp(-distance / 1.3) * np.repeat(age, self.cols)
            outward = (-1.0 if side == 0 else 1.0) * TENSION_ACCEL_M_S2 * weight
            acc[:, 0] += outward
            outward_force[sl,0] = c.area*prm.mass*outward
            undamped = c.vel + acc*h
            vel = undamped * np.exp(-prm.damping*h)
            damping_equiv[sl] = (vel-undamped)*(c.area*prm.mass)[:,None]/h
            damping_equiv[sl][c.pinned] = 0.
            x[sl] = c.pos + vel * h
            x[sl][c.pinned] = pin_target[sl][c.pinned]
            lam_all.append({key: [np.zeros(len(pair)) for pair, _ in batches] for key, batches in c.constraints.items()})
        for _ in range(ITERATIONS):
            for side, c in enumerate(self.panels):
                sl = slice(side * self.count, (side + 1) * self.count)
                for name, stiffness in (("struct", c.params.structural), ("shear", c.params.shear), ("bend", c.params.bending)):
                    _solve_logged(c, name, x[sl], compliance(stiffness)/(h*h), lam_all[side][name], support_force_equiv[sl], h)
            self._project_x(x)
            self._project_weld(x)
            # Set shared y after the mass-weighted weld: the weld's
            # floating-point average could otherwise introduce an ULP
            # difference between equal row coordinates.
            self._project_rows(x,old,h)
            x[self.pin_mask] = pin_target[self.pin_mask]
        for side, c in enumerate(self.panels):
            sl = slice(side * self.count, (side + 1) * self.count)
            c.prev = c.pos.copy()
            c.pos = x[sl].copy()
            c.vel = (c.pos - c.prev) / h
            # A moving prescribed heading carries its actual discrete
            # velocity; never reset it at a tear event.
        new_v = self.velocities()
        dpos = x-old
        # Discrete force-work diagnostics in SI. XPBD multipliers are
        # numerical reaction estimates; row coupling/dissipation are
        # not a complete mechanical energy accounting.
        physical = gravity_force + aero_force + outward_force + damping_equiv
        support_reaction_est = (self.mass[:,None]*(new_v-old_v)/h - physical - support_force_equiv)
        support_reaction_est[~self.pin_mask] = 0.
        work = dict(gravity_J=float(np.sum(gravity_force*dpos)),
                    aerodynamic_J=float(np.sum(aero_force*dpos)),
                    outward_J=float(np.sum(outward_force*dpos)),
                    damping_impulse_J=float(np.sum(damping_equiv*dpos)),
                    prescribed_support_reaction_estimate_J=float(np.sum(support_reaction_est*dpos)))
        for key,val in work.items():
            self.work[key] += val
        self.tick += 1
        # Release at exactly the integer time, with unchanged motion
        # state, before the corresponding frame is exposed.
        self._events_now()
        rec = self._audit(x, old)
        rec.update(work_step_J=work, work_cumulative_J=dict(self.work),
                   heading_each_displacement_m=float(np.max(abs(pin_target[self.pin_mask,0]-self.initial_pos[self.pin_mask,0]))),
                   heading_speed_max_m_s=float(np.max(_norm(new_v[self.pin_mask]))),
                   kinetic_energy_J=float(.5*np.sum(self.mass*_norm(new_v)**2)),
                   row_correction_sum_kg_m=self._tick_row_correction_kg_m,
                   row_provisional_delta_K_J=self._tick_row_provisional_delta_K_J,
                   support_reaction_is_solver_estimate_not_measured=True)
        if not rec["material_gate"]:
            self.metric_hold_ticks.append(self.tick)
        self.last_tick_audit = rec
        return rec

    def frame(self) -> FrameState:
        if self.tick % STEPS_PER_FRAME or not 0 <= self.tick // STEPS_PER_FRAME < FRAMES:
            raise ValueError("not an output frame tick")
        p = self.positions()
        v = self.velocities()
        w = self.active_weld.copy()
        return FrameState(self.tick // STEPS_PER_FRAME, self.tick, p, v, w, _state_hash(p, v, w))

    def advance_frame(self, index: int) -> FrameState:
        if type(index) is not int or not 0 <= index < FRAMES:
            raise ValueError("frame index must be integer 0..143")
        goal = index * STEPS_PER_FRAME
        if goal < self.tick:
            raise ValueError("backward seek requires reset/replay")
        while self.tick < goal:
            self.step_tick()
        frame = self.frame()
        if self._material_hash() != self._initial_material_hash:
            raise RuntimeError("immutable material contract changed")
        return frame

    def frames(self) -> Iterator[FrameState]:
        if self.tick != 0:
            raise ValueError("frame iterator starts on a fresh curtain")
        for i in range(FRAMES):
            yield self.advance_frame(i)

    def mesh(self, frame: FrameState) -> MeshFrame:
        p = frame.positions
        w = frame.active_weld
        if (type(frame.index) is not int or type(frame.tick) is not int or not 0 <= frame.index < FRAMES or frame.tick != frame.index*STEPS_PER_FRAME
                or p.shape != self.rest.shape or frame.velocities.shape != p.shape
                or w.shape != self.active_weld.shape or w.dtype != np.bool_
                or not np.isfinite(p).all() or not np.isfinite(frame.velocities).all()):
            raise ValueError("invalid frame")
        if not np.array_equal(w,self.release_ticks > frame.tick):
            raise ValueError("frame tear clock is invalid")
        if not np.array_equal(p[self.pin_mask], self.support_target(int(frame.tick))[self.pin_mask]):
            raise ValueError("altered support target")
        D=p[self.row_ids]; yy=D[:,0,0,1]
        if (not np.array_equal(D[...,1],np.broadcast_to(yy[:,None,None],D[...,1].shape))
                or np.min(np.diff(D[...,0],axis=2)) <= MIN_X_GAP or np.min(-np.diff(yy)) <= MIN_Y_GAP
                or np.min(p[self.right_seam,0]-p[self.left_seam,0]) < 0
                or not np.array_equal(p[self.left_seam[w]],p[self.right_seam[w]])):
            raise ValueError("frame violates projected domain or weld geometry")
        if frame.state_sha256 != _state_hash(p, frame.velocities, w):
            raise ValueError("frame state digest mismatch")
        n = len(p)
        # Keep stable sim vertex order, including duplicate seam nodes.
        # The active welded member is represented by the left index in
        # exported connectivity. Back face index order is opposite.
        remap = np.arange(n, dtype=np.int64)
        remap[self.right_seam[w]] = self.left_seam[w]
        front = remap[self.faces]
        back = front[:, ::-1] + n
        positions = np.vstack([p + [0, 0, THICKNESS_Z_M/2], p - [0, 0, THICKNESS_Z_M/2]])
        side_f = []
        sides_ids = []
        # Original oriented boundary of each panel. Omit duplicate
        # interior wall for an intact seam. Tear edge segment becomes
        # exposed when either endpoint has released.
        for side, c in enumerate(self.panels):
            edges = {}
            for t in c.tris:
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    k = tuple(sorted((int(a), int(b))))
                    if k in edges:
                        edges[k] = None
                    else:
                        edges[k] = (int(a), int(b))
            offset = side * self.count
            for k, item in enumerate(x for _, x in sorted(edges.items()) if x is not None):
                a, b = item
                ca, cb = a % self.cols, b % self.cols
                ra, rb = a // self.cols, b // self.cols
                inner = self.cols - 1 if side == 0 else 0
                if ca == cb == inner and w[ra] and w[rb]:
                    continue
                i, j = int(remap[a + offset]), int(remap[b + offset])
                side_f.extend(((j, i, i+n), (j, i+n, j+n)))
                side_id = 2 * len(self.faces) + 2 * (side * (2*self.rows+2*self.cols) + k)
                sides_ids.extend((side_id, side_id+1))
        cap_faces = np.asarray(side_f, np.int64).reshape(-1, 3)
        faces = np.vstack([front, back, cap_faces])
        ids = np.r_[self.material_face_ids, self.material_face_ids + len(self.faces), sides_ids].astype(np.int64)
        cap = np.r_[np.zeros(2*len(self.faces), bool), np.ones(len(cap_faces), bool)]
        normals = vertex_normals(positions, faces)
        # Welded duplicate vertices are unreferenced but keep a valid
        # normal and stable mapping in OBJ/GLB.
        normals[self.right_seam[w]] = normals[self.left_seam[w]]
        normals[self.right_seam[w]+n] = normals[self.left_seam[w]+n]
        if not np.isfinite(normals).all() or np.min(_norm(normals)) < 0.99:
            raise RuntimeError("invalid shell normals")
        assert len(np.unique(ids)) == len(ids)
        return MeshFrame(positions, faces, normals, np.tile(self.uv, (2,1)), np.tile(self.material_ids, 2), ids, cap)


def topology_report(mesh: MeshFrame, expected_components: int) -> dict:
    """Closed oriented finite graph shell, no hidden internal weld wall."""
    f = mesh.faces
    # Components include only used vertices. Face IDs and sim vertices
    # remain stable while welded-pair canonicalization changes topology.
    used = np.unique(f)
    if np.any(_areas(mesh.positions, f) <= 1e-12):
        raise RuntimeError("degenerate shell face")
    if len(np.unique(np.sort(f, axis=1), axis=0)) != len(f):
        raise RuntimeError("duplicate shell face")
    directed = np.vstack([f[:, [0,1]], f[:, [1,2]], f[:, [2,0]]])
    keys = np.sort(directed, axis=1)
    edges, iv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    winding = np.bincount(iv, weights=np.where(directed[:,0] == keys[:,0], 1, -1), minlength=len(edges))
    if np.any(counts != 2) or np.any(winding != 0):
        raise RuntimeError("shell edge incidence/orientation is not closed")
    # Euler and component graph, independent of coincident but released
    # contacting pieces. Vertex manifold detail separately audited.
    parent = np.arange(len(mesh.positions))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in edges:
        u, v = root(a), root(b)
        if u != v:
            parent[v] = u
    components = len({root(int(i)) for i in used})
    euler = len(used) - len(edges) + len(f)
    if components != expected_components or euler != 2 * components:
        raise RuntimeError(f"unexpected shell topology: components={components}, chi={euler}")
    q = mesh.positions[f]
    volume = float(np.sum(np.einsum("ij,ij->i", q[:,0], np.cross(q[:,1],q[:,2]))) / 6)
    if volume <= 0:
        raise RuntimeError("nonpositive oriented shell volume")
    return dict(components=components, euler=euler, used_vertices=len(used), triangles=len(f),
                closed_oriented_edges=True, volume_m3=volume)


def obj_bytes(mesh: MeshFrame, frame: FrameState) -> bytes:
    lines = [f"# Loomcloth controlled curtain; frame {frame.index}, tick {frame.tick}/{TICK_HZ}; metres",
             "# Vertices are stable sim order: front all, back all. Welded duplicates unreferenced."]
    lines.extend(f"v {x:.17g} {y:.17g} {z:.17g}" for x,y,z in mesh.positions)
    lines.extend(f"vt {u:.17g} {v:.17g}" for u,v in mesh.uv)
    lines.extend(f"vn {x:.17g} {y:.17g} {z:.17g}" for x,y,z in mesh.normals)
    lines.extend("f " + " ".join(f"{i+1}/{i+1}/{i+1}" for i in tri) for tri in mesh.faces)
    return ("\n".join(lines) + "\n").encode("ascii")


def glb_bytes(mesh: MeshFrame, frame: FrameState) -> bytes:
    # glTF 2.0 single mesh per state. POSITION/NORMAL/UV and
    # _MATERIAL_ID/_SIM_ID in float32, uint32 triangle indices.
    # No fake morph animation for changing welded connectivity.
    p = np.asarray(mesh.positions, dtype="<f4")
    n = np.asarray(mesh.normals, dtype="<f4")
    uv = np.asarray(mesh.uv, dtype="<f4")
    # glTF UV convention is independent from our material chart.
    m = np.asarray(mesh.material_ids, dtype="<f4")
    sid = np.arange(len(p), dtype="<f4")
    f = np.asarray(mesh.faces.ravel(), dtype="<u4")
    views = []
    accessors = []
    raw = bytearray()
    def put(a, ctype, kind, target, span=False):
        if len(raw) % 4:
            raw.extend(bytes(4 - len(raw) % 4))
        i = len(views)
        content = a.tobytes()
        views.append(dict(buffer=0, byteOffset=len(raw), byteLength=len(content), target=target))
        raw.extend(content)
        ac = dict(bufferView=i, componentType=ctype, count=len(a), type=kind)
        if span:
            ac.update(min=np.min(a,axis=0).tolist(), max=np.max(a,axis=0).tolist())
        accessors.append(ac)
        return len(accessors)-1
    attrs = dict(POSITION=put(p,5126,"VEC3",34962,True), NORMAL=put(n,5126,"VEC3",34962),
                 TEXCOORD_0=put(uv,5126,"VEC2",34962),
                 _MATERIAL_ID=put(m,5126,"SCALAR",34962), _SIM_ID=put(sid,5126,"SCALAR",34962))
    ind = put(f,5125,"SCALAR",34963)
    doc = dict(asset=dict(version="2.0", generator="loomcloth controlled curtain research"), scene=0,
               scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], meshes=[dict(primitives=[dict(attributes=attrs,
               indices=ind, mode=4, material=0)])], materials=[dict(name="plain woven curtain",
               pbrMetallicRoughness=dict(baseColorFactor=[0.24,0.045,0.027,1.0],metallicFactor=0.0,roughnessFactor=0.83))],
               buffers=[dict(byteLength=len(raw))], bufferViews=views, accessors=accessors,
               extras=dict(frame=frame.index,tick=frame.tick,tick_hz=TICK_HZ,active_weld_count=int(frame.active_weld.sum()),
                           state_sha256=frame.state_sha256, units="metres", representation="finite_z_extruded_strip_graph"))
    j = json.dumps(doc, separators=(",",":"), allow_nan=False).encode("utf8")
    j += b" " * (-len(j)%4)
    raw.extend(bytes(-len(raw)%4))
    total = 12 + 8 + len(j) + 8 + len(raw)
    return struct.pack("<4sII", b"glTF",2,total)+struct.pack("<I4s",len(j),b"JSON")+j+struct.pack("<I4s",len(raw),b"BIN\x00")+raw


def render_frame(mesh: MeshFrame, width: int = WIDTH_PX, height: int = HEIGHT_PX, oblique: bool = False) -> np.ndarray:
    if (type(width) is not int or type(height) is not int or width < 16 or height < 16 or
            width > 1280 or height > 1440 or width * height > 1_843_200):
        raise ValueError("bounded CPU curtain raster dimensions required")
    camera = Camera(eye=(13.5 if oblique else 1.5, -8.3, 28.5), target=(0., -9.0, 0.), fov=42)
    lighting = Lighting(key=Light((-0.50,0.73,0.55),(1.0,0.88,0.71),1.7),
                        fill=Light((0.72,0.12,0.60),(0.68,0.78,1.0),0.34),
                        rim=Light((0.25,0.45,-0.84),(1.0,0.75,0.51),0.42),
                        ambient_top=(0.18,0.17,0.19),ambient_bottom=(0.09,0.085,0.09),exposure=1.05)
    material = Material(name="plain heavy woven cloth",base=(0.24,0.045,0.027),roughness=0.88,
                        specular=0.035,sheen=0.16,sheen_color=(0.8,0.50,0.38),
                        weave=0.1,weave_freq=900.,weave_kind="plain",fuzz=0.025)
    # Texture-free, neutral backdrop. Fold light/shadow from actual
    # normals; no painted crease or cut. Shared shell vertex normals
    # remain smooth at the caps (a documented visualization limit).
    attrs = np.concatenate([mesh.normals,mesh.uv,np.ones((len(mesh.positions),1)),mesh.positions],axis=1).astype(np.float32)
    a, cov, depth = rasterize(mesh.positions,mesh.faces,attrs,camera,width,height)
    color = shade(a,cov,camera,material,lighting,None,MATERIAL_WIDTH_M/HEIGHT_M)
    y = np.linspace(0,1,height,dtype=np.float32)[:,None,None]
    bg = np.broadcast_to(np.array([0.145,0.135,0.13],np.float32)[None,None,:]*(1-0.28*y),(height,width,3)).copy()
    bg[cov] = color[cov]
    return np.clip(bg,0,1).astype(np.float32)


def _write_main(args) -> int:
    from loomcloth.export import save_png
    if not (16 <= args.width <= 1280 and 16 <= args.height <= 1440 and args.width*args.height <= 1_843_200):
        raise ValueError("bounded CPU curtain raster dimensions required")
    if args.output.exists():
        raise ValueError("output directory already exists; choose a new path")
    args.output.mkdir(parents=True, exist_ok=False)
    curtain = Curtain(moving_heading=not args.fixed_heading)
    frame_manifest = []
    started = time.monotonic()
    for f in curtain.frames():
        if curtain.metric_hold_ticks and not args.research_hold_exports:
            raise RuntimeError("material gate HOLD; only --research-hold-exports permits explicit evidence output")
        mesh = curtain.mesh(f)
        top = topology_report(mesh, 1 if f.active_weld.any() else 2)
        stem = args.output / f"frame_{f.index:03d}"
        if args.mesh in ("obj", "both"):
            stem.with_suffix(".obj").write_bytes(obj_bytes(mesh,f))
        if args.mesh in ("glb", "both"):
            stem.with_suffix(".glb").write_bytes(glb_bytes(mesh,f))
        if args.png:
            save_png(render_frame(mesh,args.width,args.height),stem.with_suffix(".png"))
        frame_manifest.append(dict(index=f.index,tick=f.tick,t_seconds=f.tick/TICK_HZ,state_sha256=f.state_sha256,
                                   active_weld_count=int(f.active_weld.sum()),topology=top,audit=curtain.last_tick_audit))
    report = dict(status="RESEARCH_REDUCED_STRIP_MATH_MODEL; MATERIAL_HOLD" if curtain.metric_hold_ticks else "RESEARCH_REDUCED_STRIP_MATH_MODEL; NOT_REAL_PHYSICS_PASS",
                  seed=SEED,fps=FPS,tick_hz=TICK_HZ,frames=frame_manifest,events=curtain.events,
                  material_hold_ticks=curtain.metric_hold_ticks,elapsed_s=time.monotonic()-started)
    (args.output / "manifest.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mesh",choices=("obj","glb","both","none"),default="both")
    parser.add_argument("--png",action="store_true")
    parser.add_argument("--fixed-heading",action="store_true",help="fixed-heading V2 comparison")
    parser.add_argument("--research-hold-exports",action="store_true",help="export geometrically safe but material-gate HOLD evidence, not accepted animation")
    parser.add_argument("--width",type=int,default=WIDTH_PX)
    parser.add_argument("--height",type=int,default=HEIGHT_PX)
    return _write_main(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

