"""Independent CPU QA of a fixed-clock, pre-duplicated seam curtain trace.

This verifies identity, topology, release/clock semantics and sampled continuity.
It is not a solver, collision/cloth-material certification, or an image-quality
score. Nothing is reconstructed, smoothed or retimed to satisfy the audit.
"""
from __future__ import annotations

import hashlib
import random
import time
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


FPS = 24
FRAME_COUNT = 144
SECONDS = 6


class TearAuditError(ValueError):
    """Evidence is incomplete, malformed, or contradicted by the trace."""


@dataclass(frozen=True)
class CurtainTopology:
    sim_ids: np.ndarray
    material_ids: np.ndarray
    faces: np.ndarray
    face_ids: np.ndarray
    uv: np.ndarray
    rest: np.ndarray
    rest_mass: np.ndarray
    pinned: np.ndarray
    weld_ids: np.ndarray
    weld_pairs: np.ndarray  # simulation row indices in independently declared top-to-bottom order


@dataclass(frozen=True)
class TearInstant:
    released_ids: np.ndarray
    positions_before: np.ndarray
    positions_after: np.ndarray
    velocities_before: np.ndarray
    velocities_after: np.ndarray


@dataclass(frozen=True)
class TickState:
    tick: int
    time_s: float
    preceding_step_start_s: float | None
    preceding_step_h_s: float | None
    positions: np.ndarray
    velocities: np.ndarray
    active_welds: np.ndarray
    topology: CurtainTopology
    instant: TearInstant | None = None


@dataclass(frozen=True)
class FrameState:
    index: int
    tick: int
    time_s: float
    positions: np.ndarray
    topology: CurtainTopology


def _require(ok, message):
    if not ok:
        raise TearAuditError(message)


def _integer(value, label):
    _require(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)), label)
    return int(value)


def _finite_scalar(value, label):
    _require(isinstance(value, (int, float, np.integer, np.floating))
             and not isinstance(value, (bool, np.bool_)), label)
    try:
        v = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise TearAuditError(label) from exc
    _require(np.isfinite(v), label)
    return v


def _time_equal(value, expected, label):
    _require(_finite_scalar(value, label) == expected, label)


def _array(value, shape, kind, label):
    _require(isinstance(value, np.ndarray), f"{label}: expected NumPy array")
    _require(value.shape == shape, f"{label}: wrong shape")
    if kind == "i":
        _require(value.dtype.kind in "iu", f"{label}: expected integer dtype")
    else:
        _require(value.dtype.kind == kind, f"{label}: wrong dtype")
    if kind == "f":
        _require(value.dtype.itemsize in (4, 8) and np.isfinite(value).all(), f"{label}: nonfinite/unsupported float")
    return value


def _update_hash(hasher, label, arr):
    arr = np.ascontiguousarray(arr)
    hasher.update((label + "|" + arr.dtype.str + "|" + repr(arr.shape) + "|").encode("ascii"))
    hasher.update(memoryview(arr).cast("B"))


def _digest(arr):
    h = hashlib.sha256()
    _update_hash(h, "array", arr)
    return h.hexdigest()


def _exact(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape
            and memoryview(np.ascontiguousarray(a)).cast("B")
            == memoryview(np.ascontiguousarray(b)).cast("B"))


def topology_digest(topology: CurtainTopology):
    _require(isinstance(topology, CurtainTopology), "missing topology snapshot")
    h = hashlib.sha256()
    for name in CurtainTopology.__dataclass_fields__:
        arr = getattr(topology, name)
        _require(isinstance(arr, np.ndarray), f"topology {name}: expected array")
        _require(arr.dtype.kind in "iufb", f"topology {name}: unsupported dtype")
        _update_hash(h, name, arr)
    return h.hexdigest()


def _unique_ids(a, label):
    _require(np.all(a >= 0) and len(np.unique(a)) == len(a), f"{label}: duplicate/negative ID")


def _components(n, faces):
    # Raw mesh components ignore the virtual weld constraints.
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    for a, b, c in faces:
        union(int(a), int(b))
        union(int(a), int(c))
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def _validate_topology(t):
    _require(isinstance(t, CurtainTopology), "missing curtain topology")
    _require(isinstance(t.sim_ids, np.ndarray) and t.sim_ids.ndim == 1, "sim_ids shape")
    n = len(t.sim_ids)
    _require(n >= 6, "too few simulation vertices")
    sim_ids = _array(t.sim_ids, (n,), "i", "sim_ids")
    _unique_ids(sim_ids, "sim_ids")
    material = _array(t.material_ids, (n,), "i", "material_ids")
    _require(np.all(material >= 0), "negative material ID")
    _require(isinstance(t.face_ids, np.ndarray) and t.face_ids.ndim == 1, "face_ids shape")
    f = len(t.face_ids)
    _require(f > 0, "no faces")
    _unique_ids(_array(t.face_ids, (f,), "i", "face_ids"), "face_ids")
    faces = _array(t.faces, (f, 3), "i", "faces")
    _require(np.all((faces >= 0) & (faces < n)), "face index out of bounds")
    sf = np.sort(faces, axis=1)
    _require(np.all(sf[:, 1:] != sf[:, :-1]), "face repeats a vertex")
    _require(len(np.unique(sf, axis=0)) == f, "duplicate face")
    _require(len(np.unique(faces)) == n, "unused simulation vertex")
    uv = _array(t.uv, (n, 2), "f", "uv")
    rest = _array(t.rest, (n, 3), "f", "rest")
    mass = _array(t.rest_mass, (n,), "f", "rest_mass")
    _require(np.all(mass > 0) and np.isfinite(np.sum(mass, dtype=np.float64)), "nonpositive/nonfinite rest mass")
    pinned = _array(t.pinned, (n,), "b", "pinned")
    _require(np.any(pinned) and np.any(~pinned), "expected fixed and free curtain vertices")
    _require(isinstance(t.weld_ids, np.ndarray) and t.weld_ids.ndim == 1, "weld_ids shape")
    w = len(t.weld_ids)
    _require(w > 0 and w <= n // 2, "weld count")
    _unique_ids(_array(t.weld_ids, (w,), "i", "weld_ids"), "weld_ids")
    pairs = _array(t.weld_pairs, (w, 2), "i", "weld_pairs")
    _require(np.all((pairs >= 0) & (pairs < n)), "weld index out of bounds")
    _require(len(np.unique(pairs)) == 2 * w, "weld endpoints repeat")
    _require(np.all(material[pairs[:, 0]] == material[pairs[:, 1]]), "weld joins different material IDs")
    _, counts = np.unique(material, return_counts=True)
    _require(np.all(counts <= 2) and int(np.count_nonzero(counts == 2)) == w,
             "duplicated material vertices do not exactly match seam welds")
    _require(np.array_equal(rest[pairs[:, 0]], rest[pairs[:, 1]]), "duplicated seam rest positions disagree")
    _require(np.array_equal(uv[pairs[:, 0]], uv[pairs[:, 1]]), "duplicated seam material UV disagrees")
    # +Y up: independently verify supplied seam row order is top-to-bottom
    # using the geometry, not merely event ID order.
    y = rest[pairs[:, 0], 1].astype(np.float64)
    _require(np.all(y[1:] < y[:-1]), "weld rank is not strict top-to-bottom in rest +Y")
    raw = _components(n, faces)
    _require(len(np.unique(raw)) == 2, "raw pre-duplicated mesh must have exactly two panels")
    _require(np.all(raw[pairs[:, 0]] != raw[pairs[:, 1]]), "a seam weld does not connect the two panels")
    # With exactly two raw components and every weld crossing them, any active
    # weld implies connected=1, and no active weld implies connected=2.
    return n, w


def _norm(v):
    # Convert before subtraction in callers; reject nonfinite derived geometry.
    out = np.linalg.norm(v, axis=-1)
    _require(np.isfinite(out).all(), "nonfinite derived displacement/derivative")
    return out


def _stats(parts):
    if not parts:
        return {"count": 0, "max": None, "p95": None, "p99": None}
    a = np.concatenate(parts)
    if not len(a):
        return {"count": 0, "max": None, "p95": None, "p99": None}
    return {"count": int(len(a)), "max": float(a.max()),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}


def audit_curtain(topology: CurtainTopology, release_ticks: np.ndarray, tick_hz: int, end_tick: int,
                  ticks: Iterable[TickState], frames: Iterable[FrameState], *,
                  weld_gap_limit_m: float, velocity_residual_limit_m: float | None = None):
    """Audit streamed actual simulation ticks and independently supplied frames.

    Event convention: at integer tick n, apply scheduled releases (without
    altering positions or velocity), then expose that state; integrate to
    n+1 thereafter. Frame k displays this exact state at k*(tick_hz/24).
    Tick time and preceding actual integration start/h must be recorded
    from the solver, not reverse-inferred from a displayed frame.
    end_tick is explicitly either the last displayed tick or the 6s endpoint.
    The supplied gap limit is a predeclared solver requirement, not ours.
    A velocity-residual limit is optional and valid only for solvers declaring
    v[n] = (x[n]-x[n-1])/h, as in the existing Cloth._substep. Without it the
    residual is reported, not rated.
    """
    w0, c0 = time.perf_counter(), time.process_time()
    hz = _integer(tick_hz, "tick_hz must be integer")
    _require(hz >= FPS and hz % FPS == 0, "tick_hz must be a positive multiple of 24")
    stride = hz // FPS
    last_display = (FRAME_COUNT - 1) * stride
    end = _integer(end_tick, "end_tick must be integer")
    _require(end in (last_display, SECONDS * hz), "end_tick must be last display or explicit 6s endpoint")
    weld_gap_limit_m = _finite_scalar(weld_gap_limit_m, "weld gap limit must be predeclared finite nonnegative metres")
    _require(weld_gap_limit_m >= 0, "weld gap limit must be nonnegative")
    if velocity_residual_limit_m is not None:
        velocity_residual_limit_m = _finite_scalar(velocity_residual_limit_m,
                                                    "velocity residual limit must be predeclared finite nonnegative metres")
        _require(velocity_residual_limit_m >= 0, "velocity residual limit must be nonnegative")
    n, n_weld = _validate_topology(topology)
    base_hash = topology_digest(topology)
    face_count = len(topology.face_ids)
    rest_mass_total = float(np.sum(topology.rest_mass, dtype=np.float64))
    release = _array(release_ticks, (n_weld,), "i", "release_ticks").astype(np.int64, copy=True)
    _require(np.all((release > 0) & (release <= last_display)), "release must follow tick 0 and finish on visible clock")
    _require(np.all(release[1:] >= release[:-1]), "release schedule not a top-to-bottom prefix")
    pairs = topology.weld_pairs.copy()
    weld_ids = topology.weld_ids.copy()
    pinned = topology.pinned.copy()
    frame_iter = iter(frames)
    sentinel = object()
    tick_hash, frame_hash = hashlib.sha256(), hashlib.sha256()
    for hasher in (tick_hash, frame_hash):
        hasher.update((base_hash + ":" + _digest(release)).encode("ascii"))
    frame_digests, release_log, continuity = [], [], []
    stats = {name: [[], []] for name in ("displacement_m", "speed_mps", "acceleration_mps2", "jerk_mps3")}
    seen, previous_x, initial_pins, dtype_pos, dtype_vel = 0, None, None, None, None
    path_length = np.zeros(n, dtype=np.float64)
    frames_x, frame_ticks = [], []
    previous_active = np.ones(n_weld, dtype=bool)
    active_gap_max, max_path_excess, unique_hashes = 0., 0., set()
    max_repeat, repeat, prior_digest = 0, 0, None
    max_tick_jump, max_tick_jump_tick, max_velocity_residual = 0., 0, 0.

    for idx, tick in enumerate(ticks):
        _require(isinstance(tick, TickState) and idx <= end and _integer(tick.tick, "tick index must be integer") == idx,
                 "missing/extra/out-of-order tick")
        _require(topology_digest(tick.topology) == base_hash, "tick topology/ID/UV/rest mass changed")
        _time_equal(tick.time_s, idx / hz, "source clock does not match integer tick")
        if idx:
            _time_equal(tick.preceding_step_start_s, (idx - 1) / hz, "integration start clock mismatch")
            _time_equal(tick.preceding_step_h_s, 1 / hz, "integration h mismatch")
        else:
            _require(tick.preceding_step_start_s is None and tick.preceding_step_h_s is None,
                     "tick zero has an unexplained preceding step")
        seen += 1
        pos = _array(tick.positions, (n, 3), "f", "tick positions")
        vel = _array(tick.velocities, (n, 3), "f", "tick velocities")
        active = _array(tick.active_welds, (n_weld,), "b", "active_welds")
        if idx == 0:
            initial_pins = pos[pinned].copy()
            dtype_pos, dtype_vel = pos.dtype, vel.dtype
            _require(np.array_equal(pos[pairs[:, 0]], pos[pairs[:, 1]]), "initial seam positions differ")
        _require(pos.dtype == dtype_pos and vel.dtype == dtype_vel, "tick state dtype changed")
        _require(np.array_equal(pos[pinned], initial_pins) and np.all(vel[pinned] == 0), "fixed pin moved")
        expected_active = idx < release
        _require(np.array_equal(active, expected_active), "release clock/mask mismatch or re-weld")
        released = np.flatnonzero(previous_active & ~active)
        if len(released):
            event = tick.instant
            _require(isinstance(event, TearInstant), "missing release instant")
            actual_ids = _array(event.released_ids, (len(released),), "i", "released IDs")
            _require(np.array_equal(actual_ids, weld_ids[released]), "release IDs/order mismatch")
            before_p = _array(event.positions_before, (n, 3), "f", "release positions_before")
            after_p = _array(event.positions_after, (n, 3), "f", "release positions_after")
            before_v = _array(event.velocities_before, (n, 3), "f", "release velocities_before")
            after_v = _array(event.velocities_after, (n, 3), "f", "release velocities_after")
            _require(_exact(before_p, after_p) and _exact(before_v, after_v), "release teleported/reset same-tick state")
            _require(_exact(after_p, pos) and _exact(after_v, vel), "release post-state is not the exposed tick")
            release_log.append({"tick": idx, "weld_ids": [int(x) for x in actual_ids],
                                "components_after": 1 if np.any(active) else 2})
        else:
            _require(tick.instant is None, "undeclared release event")
        # The raw face graph is permanently two panels; connectivity of the
        # material sheet is one until the final actual cross-panel weld goes.
        if np.any(active):
            q = pairs[active]
            gaps = _norm(pos[q[:, 0]].astype(np.float64) - pos[q[:, 1]].astype(np.float64))
            gap = float(np.max(gaps))
            active_gap_max = max(active_gap_max, gap)
            _require(gap <= weld_gap_limit_m, "unreleased weld exceeds declared gap limit")
        x = pos.astype(np.float64)
        if previous_x is not None:
            dx = x - previous_x
            step_delta = _norm(dx)
            jump = float(np.max(step_delta))
            if jump > max_tick_jump:
                max_tick_jump, max_tick_jump_tick = jump, idx
            residual = float(np.max(_norm(dx - vel.astype(np.float64) / hz)))
            max_velocity_residual = max(max_velocity_residual, residual)
            if velocity_residual_limit_m is not None:
                _require(residual <= velocity_residual_limit_m, "tick displacement/declared velocity mismatch")
            path_length += step_delta
            _require(np.isfinite(path_length).all(), "nonfinite tick path length")
        previous_x = x
        previous_active = active.copy()
        tick_hash.update((str(idx) + "|").encode("ascii"))
        _update_hash(tick_hash, "x", pos)
        _update_hash(tick_hash, "v", vel)
        _update_hash(tick_hash, "weld", active)

        if idx <= last_display and idx % stride == 0:
            k = idx // stride
            # An encoder/preview adapter must not mutate the source tick while
            # preparing its geometry, even if it aliases the same arrays.
            pos_hash, vel_hash = _digest(pos), _digest(vel)
            frame = next(frame_iter, sentinel)
            _require(_digest(pos) == pos_hash and _digest(vel) == vel_hash
                     and np.array_equal(active, expected_active)
                     and topology_digest(tick.topology) == base_hash, "frame extraction mutated solver state")
            _require(isinstance(frame, FrameState) and _integer(frame.index, "frame index") == k
                     and _integer(frame.tick, "frame tick") == idx, "missing/out-of-order frame or bad clock")
            _time_equal(frame.time_s, k / FPS, "frame time mismatch")
            fp = _array(frame.positions, (n, 3), "f", "frame positions")
            _require(topology_digest(frame.topology) == base_hash, "frame topology/ID/UV/rest mass changed")
            _require(_exact(fp, pos), "frame is not exact tick geometry (jump/retime/crossfade)")
            digest = _digest(fp)
            frame_hash.update((str(k) + ":" + str(idx) + ":" + digest).encode("ascii"))
            frame_digests.append(digest)
            unique_hashes.add(digest)
            repeat = repeat + 1 if digest == prior_digest else 1
            max_repeat, prior_digest = max(max_repeat, repeat), digest
            if frames_x:
                dis = _norm(x - frames_x[-1])
                # This is a numerical sampling/path consistency bound, never
                # a model of physically acceptable velocity or acceleration.
                scale = np.maximum(1., np.maximum(np.max(np.abs(x), axis=1), path_length))
                tolerance = 256 * np.finfo(np.float64).eps * stride * scale
                _require(np.all(dis <= path_length + tolerance), "frame jump exceeds independently traced tick path")
                max_path_excess = max(max_path_excess, float(np.max(dis - path_length)))
                continuity.append(float(np.max(dis)))
            frames_x.append(x.copy())
            frame_ticks.append(idx)
            if len(frames_x) > 4:
                frames_x.pop(0)
                frame_ticks.pop(0)
            # Classify release-associated nodes across each derivative's own
            # support interval; other nodes are NOT presumed stationary.
            for name, order in (("displacement_m", 1), ("speed_mps", 1),
                                ("acceleration_mps2", 2), ("jerk_mps3", 3)):
                if len(frames_x) <= order:
                    continue
                diff = np.diff(np.stack(frames_x[-order - 1:]), n=order, axis=0)[0]
                values = _norm(diff) * (1 if name == "displacement_m" else FPS ** order)
                _require(np.isfinite(values).all(), "nonfinite frame derivative")
                related = np.zeros(n, dtype=bool)
                r = (release > frame_ticks[-order - 1]) & (release <= idx)
                related[pairs[r].ravel()] = True
                stats[name][0].append(values[related])
                stats[name][1].append(values[~related])
            path_length.fill(0)

    _require(seen == end + 1, "incomplete fixed-tick trace")
    _require(len(frame_digests) == FRAME_COUNT and next(frame_iter, sentinel) is sentinel, "must supply exactly 144 frames")
    _require(topology_digest(topology) == base_hash, "topology changed during stream termination")
    _require(not np.any(previous_active) and sum(len(e["weld_ids"]) for e in release_log) == n_weld,
             "terminal curtain is not split into exactly two material panels")
    return {"version": 1, "fps": FPS, "display_frames": FRAME_COUNT, "playback_seconds": SECONDS,
            "tick_hz": hz, "ticks_observed": seen, "last_display_tick": last_display,
            "last_display_time_s": last_display / hz, "end_tick": end, "end_time_s": end / hz,
            "vertices": n, "faces": face_count, "seam_welds": n_weld,
            "rest_mass_total": rest_mass_total,
            "topology_sha256": base_hash, "schedule_sha256": _digest(release),
            "tick_state_sha256": tick_hash.hexdigest(), "frame_state_sha256": frame_hash.hexdigest(),
            "frame_digests": frame_digests, "unique_geometry_frames": len(unique_hashes),
            "longest_identical_geometry_run_frames": max_repeat,
            "initial_welded_components": 1, "final_welded_components": 2, "release_log": release_log,
            "declared_weld_gap_limit_m": float(weld_gap_limit_m), "max_active_weld_gap_m": active_gap_max,
            "max_frame_path_excess_m": max_path_excess, "frame_max_displacement_m": continuity,
            "max_tick_jump_m": max_tick_jump, "max_tick_jump_tick": max_tick_jump_tick,
            "max_tick_velocity_residual_m": max_velocity_residual,
            "declared_velocity_residual_limit_m": velocity_residual_limit_m,
            "frame_metrics": {name: {"release_associated": _stats(parts[0]), "other": _stats(parts[1])}
                              for name, parts in stats.items()},
            "audit_cpu_seconds": time.process_time() - c0, "audit_wall_seconds": time.perf_counter() - w0}

def audit_video_probe(probe: dict):
    """Validate actual video-only ffprobe JSON; never infer pixel fidelity.

    Use ffprobe -v error -select_streams v:0 -count_frames -show_streams
    -show_frames -show_format -of json OUTPUT.mp4. Fail if timestamps or
    required evidence are absent. No playback/audio generation here.
    """
    _require(isinstance(probe, dict), "invalid ffprobe metadata")
    streams = probe.get("streams")
    frames = probe.get("frames")
    _require(isinstance(streams, list) and len(streams) == 1 and isinstance(streams[0], dict)
             and streams[0].get("codec_type") == "video", "expected one selected video stream")
    _require(isinstance(frames, list) and len(frames) == FRAME_COUNT, "encoded frame count is not 144")
    stream = streams[0]
    def frac(value, label):
        try:
            _require(isinstance(value, (str, int)) and not isinstance(value, bool), label)
            return Fraction(value)
        except (ValueError, ZeroDivisionError, TypeError, OverflowError) as exc:
            raise TearAuditError(label) from exc
    base = frac(stream.get("time_base"), "missing/invalid video time base")
    _require(base > 0, "video time base must be positive")
    _require(frac(stream.get("avg_frame_rate"), "missing average frame rate") == FPS,
             "encoded average frame rate is not 24")
    if stream.get("r_frame_rate") not in (None, "N/A"):
        _require(frac(stream["r_frame_rate"], "invalid nominal frame rate") == FPS,
                 "encoded nominal frame rate is not 24")
    for name in ("nb_read_frames", "nb_frames"):
        if stream.get(name) not in (None, "N/A"):
            _require(frac(stream[name], f"invalid {name}") == FRAME_COUNT, f"{name} does not match frame trace")
    has_all_durations = True
    for k, frame in enumerate(frames):
        _require(isinstance(frame, dict) and frame.get("media_type") == "video", "non-video decoded frame")
        pts = frac(frame.get("best_effort_timestamp", frame.get("pts")), "missing actual presentation tick")
        _require(pts.denominator == 1 and pts * base == Fraction(k, FPS), "encoded PTS not exact k/24")
        duration = frame.get("duration", frame.get("pkt_duration"))
        if duration not in (None, "N/A"):
            value = frac(duration, "invalid frame duration")
            _require(value.denominator == 1 and value * base == Fraction(1, FPS),
                     "encoded frame duration not exact 1/24")
        else:
            has_all_durations = False
    duration_evidence = False
    if stream.get("duration_ts") not in (None, "N/A"):
        duration = frac(stream["duration_ts"], "invalid stream duration")
        _require(duration.denominator == 1 and duration * base == SECONDS, "encoded stream duration not 6s")
        duration_evidence = True
    if stream.get("duration") not in (None, "N/A"):
        _require(frac(stream["duration"], "invalid stream duration seconds") == SECONDS,
                 "encoded stream duration seconds not 6")
        duration_evidence = True
    _require(duration_evidence or has_all_durations, "missing actual final-frame/video duration")
    container = probe.get("format", {})
    if isinstance(container, dict) and container.get("duration") not in (None, "N/A"):
        _require(frac(container["duration"], "invalid container duration") == SECONDS,
                 "encoded container does not last exactly 6s")
    return {"video_frames": FRAME_COUNT, "fps": FPS, "duration_s": SECONDS,
            "first_pts_s": 0, "last_pts_s": str(Fraction(FRAME_COUNT - 1, FPS)),
            "time_base": str(base)}

def compare_replay(first: dict, second: dict):
    """Assert two independently run audits at the same clock are identical.

    CPU/wall timing is intentionally excluded from the replay identity.
    """
    keys = ("tick_hz", "end_tick", "topology_sha256", "schedule_sha256",
            "tick_state_sha256", "frame_state_sha256", "frame_digests")
    _require(isinstance(first, dict) and isinstance(second, dict), "missing replay reports")
    for key in keys:
        _require(key in first and key in second and first[key] == second[key], f"replay mismatch: {key}")
    return {"replay_equal": True, "tick_state_sha256": first["tick_state_sha256"],
            "frame_state_sha256": first["frame_state_sha256"]}


def audit_frame_seek(reference: dict, fetch_frame, *, seed: int = 0x5EED):
    """Use the actual playback/seek adapter, not a synthetic replacement."""
    _require(isinstance(reference, dict) and isinstance(reference.get("frame_digests"), list)
             and len(reference["frame_digests"]) == FRAME_COUNT, "missing reference frame hashes")
    hz = _integer(reference.get("tick_hz"), "reference tick_hz")
    _require(hz >= FPS and hz % FPS == 0, "invalid reference clock")
    seed = _integer(seed, "seek seed")
    shuffled = list(range(FRAME_COUNT))
    random.Random(seed).shuffle(shuffled)
    order = [FRAME_COUNT-1, 0, FRAME_COUNT-1, 0] + list(reversed(range(FRAME_COUNT))) + shuffled
    for k in order:
        f = fetch_frame(k)
        _require(isinstance(f, FrameState) and _integer(f.index, "seek frame index") == k
                 and _integer(f.tick, "seek tick") == k*(hz//FPS), "seek returned wrong frame/tick")
        _time_equal(f.time_s, k/FPS, "seek returned wrong time")
        _require(topology_digest(f.topology) == reference.get("topology_sha256"), "seek topology changed")
        _require(isinstance(f.positions, np.ndarray) and f.positions.dtype.kind == "f"
                 and np.isfinite(f.positions).all() and _digest(f.positions) == reference["frame_digests"][k],
                 "seek returned changed/stale geometry")
    return {"seek_samples": len(order), "seed": seed, "reverse_and_shuffled_equal": True}
