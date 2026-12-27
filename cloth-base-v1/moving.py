"""Exact checked Motion Base walk/load positions. A matte study figure under the cloth."""

import os
import sys
from pathlib import Path

import numpy as np
from numpy import cos, exp, pi, sin

from fabric import FABRICS, smooth, unit, xyz
from weave import grid, patch, rgb


def load(shot, path=None):
    """Cache for the renderer. Passing no path always runs the motion checks."""
    root = Path(os.environ["MOTION_BASE"]).resolve()
    if not (root / "motion.py").is_file():
        raise FileNotFoundError(root)
    sys.path.insert(0, str(root))
    from motion import Score, export
    from rig import Body

    w = Body()
    if path is None:
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checked.npz"
            movement = "walk" if shot.key == "curtain" else "load"
            motion = Score(w, [(movement, shot.seconds)], prop="cloth")
            print("Motion", export(motion, path), flush=True)
            with np.load(path, allow_pickle=False) as a:
                p, j = a["body"], a["joints"]
    else:
        with np.load(path, allow_pickle=False) as a:
            p, j = a["body"], a["joints"]
    if len(p) != shot.count:
        raise ValueError("motion length")
    return p, j, w


def figure(s, actor, i):
    p, j, w = actor
    v = p[i]
    joints = j[i]
    coat = np.broadcast_to(rgb("4f4941"), v.shape).copy()
    head = np.isin(w.labels, [5, 6, 7])
    hands = ((w.labels > 10) & (w.labels < 32)) | ((w.labels > 34) & (w.labels < 56))
    coat[head | hands] = rgb("876249")
    coat[np.isin(w.labels, [57, 58, 59, 61, 62, 63])] = rgb("43392e")
    coat[head & (w.v[:, 1] > w.v[:, 1].max() - 0.064)] = rgb("392d23")
    s.add("walker", v, w.skin, coat, 6, xyz(w.v[:, 0], w.v[:, 1], 0))
    # Flared overshirt about the moving pelvis. It is part of the collision set.
    a = np.linspace(0, 2 * pi, 61)[:-1]
    b = np.linspace(0, 1, 29)[:, None]
    mid = joints[0]
    cx = mid[0] + 0.26 * (joints[3, 0] - mid[0])
    cz = mid[2] + (joints[3, 2] - mid[2]) * (1 - b)
    spread = (joints[57, 2] - joints[61, 2]) * 0.35
    raised = 0.008 * sin(a * 11 + 2 * b) + 0.006 * sin(a * 17 - 1.5 * b)
    x = cx + sin(a) * (0.165 + 0.046 * b + 0.021 * b * b + b * raised)
    y = mid[1] + 0.245 - b * 0.528 + 0.012 * sin(a * 4) * b
    z = cz + cos(a) * (0.149 + 0.027 * b + raised * b) - b * b * spread * sin(a)
    s.add(
        "overshirt",
        xyz(x, y, z),
        patch(len(b), len(a), True),
        "524942",
        14,
        xyz(a / 5, b * 0.54, 1),
    )
    return joints


def curtain(s, shot, i, actor):
    W, H = shot.size
    m = shot.mat
    t, _f = shot.now(i)
    r = shot.phase
    _p, j, _w = actor
    z = 0.5 * (j[0, 0, 2] + j[-1, 0, 2])
    jn = figure(s, actor, i)
    top = H + 0.117
    end = 0.405 * W
    s.pole("beam", [-end - 0.214, top + 0.055, z], [end + 0.214, top + 0.055, z], 0.035)
    for k in (-1, 1):
        s.box(
            "jamb" + str(k), (k * (end + 0.137), top * 0.5, z), (0.136, top + 0.21, 0.195), "69412a"
        )
        s.box("foot" + str(k), (k * (end + 0.137), 0.093, z), (0.199, 0.186, 0.226), "73482d")
        s.box("tie" + str(k), (k * (end + 0.137), top - 0.052, z), (0.152, 0.06, 0.211), "a67a4f")
    s.box("lintel", (0, top + 0.183, z), (2 * end + 0.58, 0.152, 0.205), "754b30")
    a, b = grid(W / 2, H, 72, 83)
    u = a / (W / 2)
    v = b / H
    for k in (-1, 1):
        d = jn[0, 2] - z
        opening = smooth(-0.68, -0.237, d) - smooth(0.324, 1.105, d)
        wave, w2, _w3, _w4 = m.response(t, shot.wind, r + 0.4 * k)
        amount = 0.421 * opening
        gather = amount * (0.71 + 0.27 * sin(pi * 0.89 * v) + 0.11 * v)
        hand = 0.045 * exp(-(((v - 0.56) / 0.174) ** 2)) * opening
        x = (0.015 + gather + hand) * (1 - u) + u * end
        x += v * (0.012 + 0.005 * k + 0.014 * sin(t * 4 + 0.22 * k)) * (1 - u)
        y = top - b * (1 + m.stretch(H)) + 0.046 * opening * v * sin(pi * u)
        y -= 0.018 * sin(pi * 6 * u) ** 2 * (1 - 0.74 * v)
        phi = (
            pi * 9 * u
            + 0.54 * sin(8 * u + v * 3.4)
            + 0.34 * v * sin(3 * v + 6 * u + 2 * k)
            + 0.41 * k
        )
        folds = (
            (0.047 - 0.011 * opening) * sin(phi)
            + 0.007 * cos(2 * phi + 0.38)
            + 0.006 * cos(15 * pi * u - 0.5 * v)
        )
        z1 = z + folds - 0.033 * sin(2.3 * v) + v**2 * (wave * 2.13 + w2 * sin(4.14 * u + 6 * v))
        z1 += 0.17 * opening * smooth(0.06, 0.6, v) * (1 - u) ** 2
        z1 += 0.079 * sin(7 * v + u * 6) * u * (1 - u) * v
        s.fabric(
            "divider" + str(k),
            (a, b),
            xyz(k * x, y, z1),
            m,
            style=2,
            seed=shot.seed + 4 + k,
            bound_top=True,
        )
        heading = s.parts[-1]
        for g in range(7):
            anchor = int(np.argmin(abs(u[0] - g / 6)))
            cx = k * x[0, anchor]
            # Bind each ring to its own local heading, including an allowance
            # for both sides of the rolled selvage.
            n = a.shape[1] * b.shape[0]
            band = np.r_[np.arange(max(0, anchor - 1), min(a.shape[1], anchor + 2))]
            ht = heading.p[np.r_[band, band + n], 1].max()
            line = z1[0, anchor]
            s.rope(
                f"loop{k}-{g}",
                [
                    [cx, ht + 0.00012, line],
                    [cx, ht + 0.016, line],
                    [cx, top + 0.032, z - 0.042],
                    [cx, top + 0.087, z - 0.045],
                    [cx, top + 0.103, z],
                    [cx, top + 0.09, z + 0.042],
                    [cx, top + 0.029, z + 0.044],
                    [cx, ht + 0.013, line + 0.004],
                    [cx, ht + 0.0014, line + 0.002],
                ],
                [0.005, 0.007, 0.007, 0.008, 0.008, 0.008, 0.007, 0.007, 0.005],
                "987757",
            )
    return ((0, 1.099, z + 0.076), top * 1.33, 14, 0.085)


def carry(s, shot, i, actor):
    W, H = shot.size
    m = shot.mat
    t, f = shot.now(i)
    j = figure(s, actor, i)
    osc = sin(4.86 * t - 0.61) * smooth(0.02, 0.24, f) * smooth(0.97, 0.74, f)
    wave, _lo, _mid, _hi = m.response(t, shot.wind, shot.phase)
    # Shoulder. The short flap stays above the approaching wrist.
    a, b = grid(W * 0.447, H, 38, 101)
    u = a / (W * 0.447)
    v = b / H
    shoulder = j[33]
    s0 = b - 0.322
    x = shoulder[0] + (u - 0.63) * 0.106 + 0.008 * sin(4 * v) * v
    fabric = 0.007 * sin(u * 9 + 4 * v) + 0.004 * cos(u * 16 + 2 * v)
    ang = np.clip(s0 / 0.117, -pi / 2, pi / 2)
    y = (
        shoulder[1]
        + 0.094
        - 0.031 * u
        - 0.117 * (1 - cos(ang))
        - np.maximum(abs(s0) - pi * 0.117 / 2, 0)
        + fabric * 0.42
    )
    z = shoulder[2] - 0.148 * sin(ang) + 0.0035 + fabric
    z -= v**2 * (0.138 + 0.048 * osc + 0.086 * wave + 0.026 * sin(6 * v + 4 * u - shot.phase))
    z += 0.017 * smooth(0.14, 0.01, v)
    s.fabric("shoulder", (a, b), xyz(x, y, z), m, style=2, seed=shot.seed)
    # Across the opposite forearm. Keep the shaft, anchors and ridge in
    # the same coordinate system as the animated arm.
    a, b = grid(0.42 * W, 0.653 * H, 39, 91)
    u = a / (0.42 * W)
    v = b / (0.653 * H)
    direction = unit(j[11] - j[10])
    across = unit(np.cross([0, 1.0, 0], direction))
    center = j[10] * 0.441 + j[11] * 0.559 + (a[..., None] - 0.21 * W) * direction
    d = b - 0.31 * H
    curve = np.clip(d / 0.081, -pi / 2, pi / 2)
    tails = np.maximum(abs(d) - pi * 0.081 / 2, 0)
    yz = 0.006 * cos(9 * u - 4 * v) + 0.004 * sin(12 * u + 3 * v)
    lift = 0.066 - 0.081 * (1 - cos(curve)) - tails + yz
    off = (0.084 + yz) * sin(curve) + tails * (0.039 * osc + 0.093 * wave)
    p = (
        center
        + off[..., None] * across
        + xyz(0, lift, 0.0018 * cos(12 * u + 2 * v) + tails * (0.165 + 0.103 * osc))
    )
    s.fabric("forearm", (a, b), p, FABRICS["linen"], style=1, seed=shot.seed + 2)
    return (
        (0, 0.875 + 0.161 * smooth(0.11, 0.88, f), j[0, 2]),
        2.099 - 0.48 * smooth(0.11, 0.88, f),
        -42 + 49 * f,
        0.135,
    )
