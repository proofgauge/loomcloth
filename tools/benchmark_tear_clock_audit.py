"""Measure independent tear-clock audit overhead on a synthetic geometry stream.

This is not cloth physics, a visual asset or an actual scene benchmark.
Run after installing the repository's existing dependencies.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from loomcloth.tear_clock_audit import CurtainTopology, FrameState, TearInstant, TickState, audit_curtain


def run():
    hz, cols, rows = 120, 21, 41
    rest, material, uv, faces, pairs, pin = [], [], [], [], [], []
    for side in (0, 1):
        off = side * cols * rows
        for r in range(rows):
            for c in range(cols):
                rest.append(((-4.5 if side == 0 else 0.) + 4.5*c/(cols-1), -18*r/(rows-1), 0.))
                material.append(r*(2*cols-1) + side*(cols-1) + c)
                uv.append(((side*(cols-1)+c)/(2*cols-2), r/(rows-1)))
                pin.append(r == 0)
        for r in range(rows-1):
            for c in range(cols-1):
                a = off + r*cols + c
                faces.extend(((a, a+1, a+cols), (a+1, a+cols+1, a+cols)))
    for r in range(rows):
        pairs.append((r*cols + cols-1, cols*rows+r*cols))
    pairs = np.array(pairs)
    mass = np.ones(len(rest))
    mass[pairs.ravel()] = .5
    top = CurtainTopology(np.arange(len(rest)), np.array(material), np.array(faces), np.arange(len(faces)),
                          np.array(uv), np.array(rest), mass, np.array(pin), np.arange(rows), pairs)
    release = np.round(np.linspace(hz//2, int(5.5*hz), rows)).astype(np.int64)

    def ticks(end):
        previous = top.rest.copy()
        for i in range(end+1):
            x = top.rest.copy()
            delta = .01*np.maximum(0, (i-release[1:])/hz)**2
            x[pairs[1:,0],0] -= delta
            x[pairs[1:,1],0] += delta
            v = (x-previous)*hz if i else np.zeros_like(x)
            ids = top.weld_ids[release==i]
            event = TearInstant(ids,x.copy(),x.copy(),v.copy(),v.copy()) if len(ids) else None
            yield TickState(i,i/hz,(i-1)/hz if i else None,1/hz if i else None,x,v,i<release,top,event)
            previous = x

    def frames():
        for tick in ticks(715):
            if tick.tick % 5 == 0:
                yield FrameState(tick.tick//5,tick.tick,tick.tick//5/24,tick.positions,top)

    try:
        import resource
        def rss():
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return peak / 1024 if sys.platform == 'darwin' else peak
    except ImportError:
        # Windows does not supply the POSIX resource module; do not invent RSS.
        def rss():
            return None
    peak_before = rss()
    result = audit_curtain(top,release,hz,720,ticks(720),frames(),
                           weld_gap_limit_m=0,velocity_residual_limit_m=1e-14)
    keys = ("vertices","faces","tick_hz","ticks_observed","display_frames","unique_geometry_frames",
            "max_active_weld_gap_m","max_tick_velocity_residual_m","frame_state_sha256",
            "tick_state_sha256","audit_cpu_seconds","audit_wall_seconds")
    return {**{k:result[k] for k in keys},"rss_before_kib":peak_before,"rss_peak_kib":rss()}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
