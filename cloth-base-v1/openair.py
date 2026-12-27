"""Suspended cloth studies. Air response is evaluated in material coordinates."""

import numpy as np
from numpy import cos, pi, sin

from fabric import FABRICS, smooth, xyz
from weave import grid, integrate, rgb


def wash(s, shot, i, actor=None):
    t, _f = shot.now(i)
    W, H = shot.size
    r = shot.phase
    # Equal cut, dye and wind. Only the material values differ.
    top = H + 0.953

    def height(x):
        return top - 0.083 * (1 - (x / (1.7 * W)) ** 2)

    for k in (-1, 1):
        s.pole("post" + str(k), [1.71 * W * k, 0, 0], [1.71 * W * k, top + 0.135, 0])
    d = np.linspace(-1.72 * W, 1.72 * W, 71)
    s.rope("line", xyz(d, height(d), 0), 0.009)
    for k, m in enumerate([shot.mat, FABRICS["goat" if shot.mat.key != "goat" else "silk"]]):
        a, b = grid(W, H, 76, 81)
        u = a / W
        v = b / H
        dx = (2 * k - 1) * W * 0.6
        x = dx + (a - 0.5 * W) * 0.951
        sag = (0.053 + 0.047 * H) * sin(pi * u) ** 2
        pin = sin(pi * u)
        wave, trail, mid, fine = m.response(t, shot.wind, r)
        theta = (
            wave * 4.38
            + trail * 3.94 * sin(3.3 * v - 1.1 * u)
            + mid * 4.2 * cos(5 * v + u * 6 - 1.7)
        ) * v**0.56
        theta += 0.15 * pin * sin(4.5 * v + r) + fine * 7.6 * sin(v * 8 + u * 10)
        theta += 0.087 * m.flex * v * sin(u * 8.6 + v * 9.1 - 6.5 * t + r) * shot.wind
        down, depth = integrate(b * (1 + m.stretch(H)), theta, 0)
        y = height(x) - 0.034 - down - sag * (1 - 0.41 * v) + 0.009 * v * sin(9 * u + 3 * v)
        z = 0.009 + depth + 0.036 * sin(16 * u + 0.67 * sin(v * 7) + r) * (0.42 + 0.58 * v)
        z += 0.034 * sin(27 * u + 0.45 * cos(8 * v) + r) * (0.43 + 0.43 * v) * m.flex
        z += 0.105 * pin * sin(4.1 * v + 0.7) * m.flex
        z += shot.wind * 0.051 * m.floatiness * v**2 * sin(11 * u + 5 * v - 5 * t)
        x = x + 0.049 * v * sin(v * 3.2 + u + r) * shot.wind + 0.035 * v * wave
        s.fabric("air-" + str(k), (a, b), xyz(x, y, z), m, "cfc1aa", style=2, seed=shot.seed)
        for k2 in [-1, 1]:
            cx = dx + 0.458 * k2 * W
            q = -2 if k2 == 1 else 1
            cx = x[0, q]
            zz = z[0, q]
            for zside in [-1, 1]:
                s.rope(
                    f"pin-{k}-{k2}-{zside}",
                    [
                        [cx, height(cx) + 0.045, 0.010 * zside],
                        [cx, height(cx) + 0.012, 0.017 * zside],
                        [cx, height(cx) - 0.008, 0.026 * zside],
                        [cx, height(cx) - 0.034, zz + 0.024 * zside],
                        [cx, height(cx) - 0.054, zz + 0.026 * zside],
                    ],
                    0.0068,
                    "875133",
                    2,
                )
    return ((0, top - 0.53 * H, 0), max(2.03 * W, 1.58 * H), -19, 0.105)


def tent(s, shot, i, actor=None):
    W, H = shot.size
    m = shot.mat
    t, _f = shot.now(i)
    r = shot.phase
    a, b = grid(W, H, 123, 79)
    u = a / W
    v = b / H
    foot = 0.45 * W
    high = 2.27
    # A ridge held just under the cloth. Guy ropes fan out beyond its corners.
    wind, lo, mid, hi = m.response(t, shot.wind, r)
    pitch = np.sqrt((u - 0.5) ** 2 + 0.00041)
    fall = (pitch - 0.02025) * 0.512 * W
    x = (u - 0.5) * 2 * foot
    z = b - 0.5 * H + 0.009 * sin(9 * u)
    arch = sin(2 * pi * u) ** 2
    y = high - fall - 0.119 * arch - 0.091 * sin(pi * v) ** 2
    y += 0.083 * sin(pi * v) ** 2 * (1 - smooth(0.01, 0.064, pitch))
    y += arch * (wind * 5.1 + lo * 5.2 * cos(3 * v + 3 * u) + mid * 4 * sin(7 * v + 5 * u))
    y += 0.036 * sin(11.8 * pi * v + 0.17 * sin(8 * u + r)) * arch
    y += 0.043 * sin(4.2 * pi * u + 0.36 * sin(9 * v)) * sin(4.1 * pi * v)
    y += 0.021 * cos(22 * u + 12 * v) * sin(5 * v + 13 * u) * sin(pi * v) ** 2
    y += 0.012 * cos(74 * v + 6 * u + hi * 6) * sin(pi * v)
    y -= 0.045 * sin(6.26 * v) ** 2 * smooth(0.372, 0.492, pitch)
    panel = np.floor(v * 7.999) % 2
    tint = np.where(panel[..., None] == 0, rgb(m.color), rgb("352821"))
    sel = (abs((v * 8) % 1 - 0.5) > 0.475) | (abs(v - 0.821) < 0.006)
    tint = np.where(sel[..., None], rgb("926d50"), tint)
    s.fabric("hair-roof", (a, b), xyz(x, y, z), m, tint, style=2, seed=shot.seed)
    for side in (-1, 1):
        cz = side * (0.5 * H + 0.065)
        s.pole("ridge-post" + str(side), (0, 0, cz), (0, high + 0.09, cz), 0.049)
        s.rope("ridge-guy" + str(side), [(0, high - 0.012, cz), (0, 0, cz + side * 1.32)], 0.012)
        for sign in (-1, 1):
            name = str(side) + "_" + str(sign)
            cx = sign * (foot + 0.044)
            outer = high - 0.245 * W
            corner = (0 if side < 0 else -1, 0 if sign < 0 else -1)
            tie = [float(x[0, corner[1]]) + sign * 0.009, float(y[corner]), float(z[corner])]
            s.rope(
                "corner-tie" + name,
                [tie, [cx, outer + 0.022, cz], [cx + 0.041 * sign, outer + 0.017, cz]],
                0.006,
            )
            s.pole("edge" + name, (cx * 1.06, 0, cz), (cx, outer + 0.05, cz), 0.034)
            end = (cx + sign * 0.72, 0.036, cz + side * 0.5)
            s.rope("guy" + name, [(cx, outer, cz), end], 0.0125)
            s.pole("peg" + name, end, (end[0] + sign * 0.052, 0.194, end[2]), 0.032)
    for k in (-1, 1):
        s.rope(
            "ridge-tie" + str(k),
            [
                (0, high + 0.052, k * (H * 0.5 + 0.065)),
                (0, high + 0.052, k * (H * 0.5 + 0.033)),
                (0, high - 0.008, k * (H * 0.5 + 0.023)),
            ],
            0.006,
        )
    s.pole("ridge", (0, high - 0.089, -0.5 * H - 0.084), (0, high - 0.089, 0.5 * H + 0.084), 0.031)
    return ((0, 1.05, 0), max(W * 0.91, 3.4), -29, 0.264)


def sail(s, shot, i, actor=None):
    W, H = shot.size
    m = shot.mat
    t, f = shot.now(i)
    r = shot.phase
    a, b = grid(W, H, 107, 133)
    u = a / W
    v = b / H
    top = H + 1.203
    s.pole("mast", (0, 0, -0.515), (0, top + 0.58, -0.515), 0.087)
    s.pole("yard", (-W * 0.596, top + 0.094, 0), (W * 0.596, top + 0.094, 0), 0.064)
    s.rope("brace", [(0, top + 0.096, -0.56), (0, top + 0.096, 0.025)], 0.054, "614433", 2)
    for k in (-1, 1):
        s.rope("rig" + str(k), [(k * 0.565 * W, top + 0.1, 0), (0, top + 0.47, -0.515)], 0.015)
    gust, w2, _w3, _w4 = m.response(t, shot.wind, r)
    lift = smooth(0.02, 0.29, f) - smooth(0.335, 0.596, f)
    furl = smooth(0.5, 0.925, f)
    billow = (0.208 + 0.75 * lift) * (1 - furl) ** 2
    # Integrate tangent angle to keep the luff length while reefing.
    angle = (
        (1 - 2 * v) * billow * (0.69 + 0.89 * sin(pi * u) + 0.45 * gust) * min(1.4, 1.7 * shot.wind)
    )
    angle += 0.063 * sin(6.8 * v + 3 * u - 3 * t) * shot.wind * (1 - furl) * sin(pi * v)
    stack = 7 * pi * v + 0.24 * sin(2 * pi * v) + 0.16 * sin(4.4 * pi * u)
    angle += furl * 1.46 * np.tanh(2.85 * sin(stack))
    dy, dz = integrate(b * (1 + m.stretch(H)), angle, 0)
    x = (a - 0.5 * W) * (1 - 0.078 * v - 0.051 * sin(pi * v) * lift)
    x += 0.029 * sin(8 * v + 3 * u) * v
    y = (
        top
        - dy
        - 0.052 * (sin(8 * pi * u) ** 2) * sin(pi * (0.48 + 0.5 * v))
        - 0.13 * sin(pi * u) * v
    )
    z = dz + 0.022 * cos(41 * u + 1.1 * v + r) * (0.49 + v)
    z += 0.048 * cos(19 * u + sin(4 * v)) * sin(pi * v)
    z += 0.058 * billow * sin(22 * u + v * 8 + 3 * t) * sin(pi * v) ** 2
    z += 0.144 * sin(pi * v) * v * w2 * sin(6 * u + 6 * v) * (1 - furl)
    panel = 0.94 + 0.06 * (np.floor(u * 10.999) % 2)
    col = np.where(
        (abs((u * 11.0) % 1 - 0.5) > 0.472)[..., None],
        rgb("a88052"),
        panel[..., None] * rgb(m.color),
    )
    s.fabric("square-course", (a, b), xyz(x, y, z), m, col, style=1, seed=shot.seed)
    for k in range(9):
        cx = W * (k / 8 - 0.5)
        s.rope(
            "tie" + str(k),
            [
                [cx, top + 0.118, -0.068],
                [cx, top + 0.178, 0],
                [cx, top + 0.117, 0.078],
                [cx, top + 0.011, 0.048],
                [cx, top + 0.011, -0.036],
                [cx, top + 0.12, -0.062],
            ],
            0.006,
        )
    for k in (-1, 1):
        j = -1 if k == 1 else 0
        s.rope(
            "sheet" + str(k),
            [
                (float(x[-1, j]) + 0.013 * k, float(y[-1, j]), float(z[-1, j])),
                (k * W * 0.731, 0.31, 0.57),
            ],
            [0.006, 0.017],
        )
    return (
        (0, top - 0.455 * H + 0.57 * furl, 0),
        max(1.43 * H, 0.86 * W),
        26,
        -0.035 - 0.153 * furl,
    )
