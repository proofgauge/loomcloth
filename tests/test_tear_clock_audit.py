"""Synthetic QA traces: prove the audit fails closed, not a cloth simulation."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from loomcloth.tear_clock_audit import (
    CurtainTopology, TearInstant, TickState, FrameState, TearAuditError, audit_curtain, audit_video_probe, compare_replay, audit_frame_seek,
)


HZ = 48
RELEASE = np.array([12, 24, 36], dtype=np.int64)


def topology():
    left = [(x, y, 0.) for y in (0., -1., -2.) for x in (-1., 0.)]
    right = [(x, y, 0.) for y in (0., -1., -2.) for x in (0., 1.)]
    rest = np.array(left + right, dtype=np.float64)
    faces = []
    for off in (0, 6):
        for row in (0, 1):
            a = off + 2 * row
            faces.extend([(a, a+1, a+2), (a+1, a+3, a+2)])
    ids = np.array([0, 1, 2, 3, 4, 5, 1, 6, 3, 7, 5, 8], dtype=np.int64)
    pinned = np.zeros(12, dtype=bool)
    pinned[[0, 1, 6, 7]] = True
    mass = np.ones(12)
    mass[[1,3,5,6,8,10]] = .5  # duplicate material rows split the synthetic unit mass
    return CurtainTopology(np.arange(12), ids, np.array(faces), np.arange(8),
                           rest[:, :2].copy(), rest, mass, pinned,
                           np.array([100, 200, 300]), np.array([[1,6],[3,8],[5,10]]))


def states(topo, end=288, schedule=RELEASE):
    previous = topo.rest.copy()
    for t in range(end+1):
        x = topo.rest.copy()
        # Ours: simple continuous synthetic release. Not a material simulation.
        for r, pair in enumerate(topo.weld_pairs):
            elapsed = max(0, t - int(schedule[r])) / HZ
            for side, node in enumerate(pair):
                if not topo.pinned[node]:
                    x[node, 0] += (-1 if side == 0 else 1) * .01 * elapsed ** 2
        v = (x - previous) * HZ if t else np.zeros_like(x)
        active = t < schedule
        ids = topo.weld_ids[t == schedule]
        event = TearInstant(ids.copy(), x.copy(), x.copy(), v.copy(), v.copy()) if len(ids) else None
        yield TickState(t, t/HZ, (t-1)/HZ if t else None, 1/HZ if t else None, x, v, active, topo, event)
        previous = x


def frames(topo, schedule=RELEASE):
    for s in states(topo, 286, schedule):
        if s.tick % 2 == 0:
            yield FrameState(s.tick // 2, s.tick, (s.tick//2)/24, s.positions.copy(), topo)


def audit(top=None, schedule=RELEASE, tick_stream=None, frame_stream=None, end=288):
    top = topology() if top is None else top
    return audit_curtain(top, schedule, HZ, end,
                         states(top, end, schedule) if tick_stream is None else tick_stream,
                         frames(top, schedule) if frame_stream is None else frame_stream,
                         weld_gap_limit_m=0., velocity_residual_limit_m=1e-14)


def mutate(stream, index, **kwargs):
    for i, s in enumerate(stream):
        yield replace(s, **kwargs) if i == index else s


def test_fixed_clock_full_replay_and_visible_endpoint():
    a, b = audit(), audit()
    for key in ("topology_sha256", "schedule_sha256", "tick_state_sha256", "frame_state_sha256", "frame_digests"):
        assert a[key] == b[key]
    assert a["display_frames"] == 144 and a["playback_seconds"] == 6
    assert a["ticks_observed"] == 289 and a["end_time_s"] == 6
    assert a["last_display_tick"] == 286 and a["last_display_time_s"] == 143/24
    assert a["initial_welded_components"] == 1 and a["final_welded_components"] == 2
    assert a["release_log"] == [{"tick":12,"weld_ids":[100],"components_after":1},
                              {"tick":24,"weld_ids":[200],"components_after":1},
                              {"tick":36,"weld_ids":[300],"components_after":2}]
    assert a["max_active_weld_gap_m"] == 0
    assert a["max_tick_velocity_residual_m"] < 1e-14
    assert a["unique_geometry_frames"] > 100
    assert a["frame_metrics"]["jerk_mps3"]["release_associated"]["count"] > 0
    visible = audit(end=286)
    assert visible["frame_digests"] == a["frame_digests"]
    assert visible["tick_state_sha256"] != a["tick_state_sha256"]
    assert visible["end_time_s"] == 143/24


@pytest.mark.parametrize("fault", ["reordered_tick", "missing_tick", "missing_frame", "duplicate_frame",
                                  "wrong_frame_tick", "wrong_frame_time", "wrong_source_time", "wrong_step_h", "wrong_step_start", "extra_frame", "invalid_clock"])
def test_clock_and_frame_count_faults(fault):
    top = topology()
    ticks = list(states(top))
    fs = list(frames(top))
    if fault == "reordered_tick":
        ticks[12], ticks[13] = ticks[13], ticks[12]
    elif fault == "missing_tick":
        del ticks[12]
    elif fault == "missing_frame":
        del fs[40]
    elif fault == "duplicate_frame":
        fs[40] = fs[39]
    elif fault == "wrong_frame_tick":
        fs[40] = replace(fs[40], tick=79)
    elif fault == "wrong_frame_time":
        fs[40] = replace(fs[40], time_s=fs[40].time_s+1e-10)
    elif fault == "wrong_source_time":
        ticks[13] = replace(ticks[13], time_s=13/HZ+1e-10)
    elif fault == "wrong_step_h":
        ticks[13] = replace(ticks[13], preceding_step_h_s=1/24)
    elif fault == "wrong_step_start":
        ticks[13] = replace(ticks[13], preceding_step_start_s=13/HZ)
    elif fault == "extra_frame":
        fs.append(None)
    elif fault == "invalid_clock":
        with pytest.raises(TearAuditError, match="multiple of 24"):
            audit_curtain(top, RELEASE, 50, 300, ticks, fs, weld_gap_limit_m=0.)
        return
    with pytest.raises(TearAuditError):
        audit(top, tick_stream=ticks, frame_stream=fs)


@pytest.mark.parametrize("fault", ["reweld", "missing_event", "event_ids", "event_position",
                                  "event_velocity", "event_after_not_tick", "unexpected_event",
                                  "nonfinite", "moving_pin", "active_gap", "velocity_residual"])
def test_actual_release_state_faults(fault):
    top = topology()
    ticks = list(states(top))
    i = 24
    if fault == "reweld":
        a = ticks[i+1].active_welds.copy()
        a[0] = True
        ticks[i+1] = replace(ticks[i+1], active_welds=a)
    elif fault == "missing_event":
        ticks[i] = replace(ticks[i], instant=None)
    elif fault == "event_ids":
        ticks[i] = replace(ticks[i], instant=replace(ticks[i].instant,released_ids=np.array([100])))
    elif fault == "event_position":
        x = ticks[i].instant.positions_before.copy()
        x[3,2] += .01
        ticks[i] = replace(ticks[i], instant=replace(ticks[i].instant,positions_before=x))
    elif fault == "event_velocity":
        v = ticks[i].instant.velocities_after.copy()
        v[3,2] += .01
        ticks[i] = replace(ticks[i], instant=replace(ticks[i].instant,velocities_after=v))
    elif fault == "event_after_not_tick":
        x = ticks[i].instant.positions_after.copy()
        x[3,2] += .01
        ticks[i] = replace(ticks[i], instant=replace(ticks[i].instant,positions_before=x,positions_after=x))
    elif fault == "unexpected_event":
        ticks[i+1] = replace(ticks[i+1], instant=ticks[i].instant)
    elif fault == "nonfinite":
        x = ticks[i].positions.copy()
        x[3,2] = np.nan
        ticks[i] = replace(ticks[i],positions=x)
    elif fault == "moving_pin":
        x = ticks[1].positions.copy()
        x[0,2] += .01
        ticks[1] = replace(ticks[1],positions=x)
    elif fault == "active_gap":
        x = ticks[1].positions.copy()
        x[3,2] += .01
        ticks[1] = replace(ticks[1],positions=x)
    elif fault == "velocity_residual":
        x = ticks[40].positions.copy()
        x[3,2] += .01
        ticks[40] = replace(ticks[40],positions=x)
    with pytest.raises(TearAuditError):
        audit(top,tick_stream=ticks)


@pytest.mark.parametrize("field", ["sim_ids", "material_ids", "face_ids", "faces", "rest_mass", "uv", "rest"])
def test_topology_fingerprint_at_intermediate_tick_and_render(field):
    top = topology()
    a = getattr(top,field).copy()
    a.flat[0] += 1
    changed = replace(top,**{field:a})
    # Odd tick is not a displayed frame: transient topology remapping still fails.
    with pytest.raises(TearAuditError, match="tick topology"):
        audit(top,tick_stream=mutate(states(top),13,topology=changed))
    with pytest.raises(TearAuditError, match="frame topology"):
        audit(top,frame_stream=mutate(frames(top),13,topology=changed))


def test_bad_topology_or_schedule_and_display_teleport():
    top = topology()
    with pytest.raises(TearAuditError,match="top-to-bottom"):
        audit(replace(top,weld_pairs=top.weld_pairs[::-1]))
    with pytest.raises(TearAuditError,match="prefix"):
        audit(schedule=np.array([24,12,36],dtype=np.int64))
    with pytest.raises(TearAuditError,match="visible"):
        audit(schedule=np.array([12,24,288],dtype=np.int64))
    fs=list(frames(top))
    x=fs[20].positions.copy()
    x[4,2] += .02
    fs[20]=replace(fs[20],positions=x)
    with pytest.raises(TearAuditError,match="exact tick"):
        audit(top,frame_stream=fs)


def test_one_simultaneous_event_group_still_checks_order_and_final_connection():
    release=np.array([12,12,36],dtype=np.int64)
    result=audit(schedule=release)
    assert result["release_log"] == [{"tick":12,"weld_ids":[100,200],"components_after":1},
                                     {"tick":36,"weld_ids":[300],"components_after":2}]
    top=topology()
    ticks=list(states(top,schedule=release))
    event=ticks[12].instant
    ticks[12]=replace(ticks[12],instant=replace(event,released_ids=event.released_ids[::-1]))
    with pytest.raises(TearAuditError,match="IDs/order"):
        audit(top,schedule=release,tick_stream=ticks)

def probe():
    return {"streams":[{"codec_type":"video","time_base":"1/12288","avg_frame_rate":"24/1",
                        "r_frame_rate":"24/1","nb_read_frames":"144","nb_frames":"144",
                        "duration_ts":73728,"duration":"6.000000"}],
            "frames":[{"media_type":"video","best_effort_timestamp":512*k,"duration":512}
                      for k in range(144)],"format":{"duration":"6.000000"}}


def test_encoded_video_clock_metadata():
    result=audit_video_probe(probe())
    assert result == {"video_frames":144,"fps":24,"duration_s":6,"first_pts_s":0,
                      "last_pts_s":"143/24","time_base":"1/12288"}


@pytest.mark.parametrize("fault",["missing_frame","duplicate_pts","shifted_pts","bad_last_duration",
                                 "bad_stream_duration","wrong_rate","undocumented_end"])
def test_encoded_video_clock_refusals(fault):
    p=probe()
    if fault=="missing_frame":
        p["frames"].pop()
    elif fault=="duplicate_pts":
        p["frames"][40]["best_effort_timestamp"] = 512*39
    elif fault=="shifted_pts":
        p["frames"][0]["best_effort_timestamp"] = 1
    elif fault=="bad_last_duration":
        p["frames"][-1]["duration"] = 511
    elif fault=="bad_stream_duration":
        p["streams"][0]["duration_ts"] -= 1
    elif fault=="wrong_rate":
        p["streams"][0]["avg_frame_rate"] = "24000/1001"
    elif fault=="undocumented_end":
        del p["streams"][0]["duration_ts"]
        del p["streams"][0]["duration"]
        del p["frames"][-1]["duration"]
    with pytest.raises(TearAuditError): audit_video_probe(p)

def test_frame_adapter_cannot_mutate_aliased_tick_or_hidden_topology():
    top=topology()
    ticks=list(states(top))
    fs=list(frames(top))
    def malicious_frames():
        for k, frame in enumerate(fs):
            if k==20:
                ticks[40].positions[4,2] += .01
                yield replace(frame,positions=ticks[40].positions)
            else:
                yield frame
    with pytest.raises(TearAuditError,match="mutated solver state"):
        audit(top,tick_stream=ticks,frame_stream=malicious_frames())
    top=topology()
    def mutated_end():
        yield from states(top)
        top.rest_mass[0] += 1
    with pytest.raises(TearAuditError,match="stream termination"):
        audit(top,tick_stream=mutated_end())


def test_malformed_probe_and_extreme_clock_scalar_refused():
    with pytest.raises(TearAuditError):
        audit_video_probe({"streams":[None],"frames":[]})
    top=topology()
    ticks=list(states(top))
    ticks[1]=replace(ticks[1],time_s=10**1000)
    with pytest.raises(TearAuditError,match="source clock"):
        audit(top,tick_stream=ticks)

def test_repeat_and_random_seek_detects_stale_geometry():
    top=topology()
    a=audit(top)
    b=audit(top)
    result=compare_replay(a,b)
    assert result["replay_equal"]
    fs=list(frames(top))
    seeks=audit_frame_seek(a,fs.__getitem__)
    assert seeks["seek_samples"]==292 and seeks["reverse_and_shuffled_equal"]
    with pytest.raises(TearAuditError,match="wrong frame"):
        audit_frame_seek(a,lambda k:fs[0])
    def stale(k):
        f=fs[k]
        return replace(f,positions=fs[max(0,k-1)].positions)
    with pytest.raises(TearAuditError,match="stale geometry"):
        audit_frame_seek(a,stale)
    changed=dict(b)
    changed["tick_state_sha256"]="not same"
    with pytest.raises(TearAuditError,match="tick_state"):
        compare_replay(a,changed)
