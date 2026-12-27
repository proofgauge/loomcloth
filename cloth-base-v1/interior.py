"""Single-grip descent and arcs in material coordinates for turning, rolling and bedding."""

import numpy as np
from numpy import cos, exp, pi, sin

from fabric import smooth, soften, xyz
from weave import grid, integrate


def release_hand(s, top, f, gap=0.0):
    # Top of the ruched selvage between the pads. Wrist exits the frame.
    a = smooth(0.106, 0.228, f)
    b = smooth(0.17, 0.41, f)
    c = np.array([0.31 * b, top - 0.008 + 0.42 * b, -0.1 * b])

    def digit(title, path, rs):
        s.rope(title, c + np.array(path), rs, "aa704e", 6, 16)

    digit(
        "wrist",
        [[0.43, 0.39, -0.08], [0.139, 0.177, -0.04], [0.061, 0.105, -0.03], [0.035, 0.07, -0.012]],
        [0.061, 0.044, 0.036, 0.042],
    )
    s.rope(
        "cuff",
        c + np.array([[0.16, 0.20, -0.04], [0.18, 0.22, -0.04], [0.54, 0.51, -0.1]]),
        [0.069, 0.063, 0.108],
        "5d4b39",
        14,
        20,
    )
    s.oval("palm", c + [0.017, 0.063, -0.027 - gap], [0.05, 0.056, 0.032], "ab7250", 6)
    for j in range(4):
        x = -0.044 + 0.021 * j
        d = 0.009 * abs(j - 1)
        digit(
            "finger" + str(j),
            np.array(
                [
                    [x + 0.016, 0.066, -0.036],
                    [x, 0.038, -0.046 - 0.01 * a],
                    [x - 0.003, 0.013 + d, -0.041 - 0.036 * a],
                    [x - 0.001, -0.004 + d, -0.020 - 0.066 * a],
                    [x + 0.002, -0.005 + d, -0.017 - 0.068 * a],
                ]
            )
            - [0, 0, gap],
            [0.013, 0.012, 0.010, 0.009, 0.005],
        )
    digit(
        "thumb",
        np.array(
            [
                [0.049, 0.069, 0.001],
                [0.039, 0.043, 0.023],
                [0.015, 0.013, 0.026 + 0.026 * a],
                [-0.009, 0.003, 0.016 + 0.044 * a],
                [-0.014, 0.003, 0.016 + 0.046 * a],
            ]
        )
        + [0, 0, gap],
        [0.022, 0.018, 0.014, 0.012, 0.007],
    )


def drop(s, shot, i, actor=None):
    t, f = shot.now(i)
    W, H = shot.size
    m = shot.mat
    a, b = grid(W, H, 121, 70)
    u = 2 * a / W - 1
    v = b / H
    r = shot.phase
    q = np.sqrt(u * u + 0.0009) - 0.03
    time = max(0.0, t - 0.142 * shot.seconds)
    # Drag-limited free fall. Greater area facing the flow as the sheet opens.
    g = 9.81
    # Loose heavy throws cup more air. Increase the drag as the coarser
    # sections open, and increase the floor contact length for rigid cloth.
    coarse = smooth(0.18, 0.6, m.mass)
    cup = 1 + 0.83 * max(0, m.mass / 0.205 - 1)
    vt = np.sqrt(2 * m.mass * g / (1.22 * (0.27 + 0.1 * shot.wind) * cup))
    zeta = g * time / vt
    flight = (np.logaddexp(zeta, -zeta) - np.log(2)) * vt**2 / g
    top = 1.01 * H + 0.29 * W
    unfurl = smooth(0.01, 0.68 + 0.13 * m.floatiness, time)
    hit = smooth(-0.29, 0.51, flight - top + b + 0.21 * W * q)
    relax = smooth(0.56, 0.87, f)
    swing = (1 - relax) * np.sin(8.1 * time / m.floatiness)
    opened = unfurl * (0.88 + 0.12 * hit)
    d = 0.18 + 0.492 * (v + 0.596 * q * (1 - 0.46 * v))
    x = (a - 0.5 * W) * (d * (1 - opened) + (0.895 + 0.052 * v + 0.022 * sin(6 * v + r)) * opened)
    x += W * 0.012 * unfurl * sin(v * 5 + r) + 0.058 * m.floatiness * shot.wind * (v + 0.25) * sin(
        3 * f
    ) * unfurl * (1 - relax)
    phase = (
        21 * u + 3.8 * q * sin(r) + 1.15 * v + 0.96 * sin(9 * u - r) + 0.42 * cos(3 * v + 14 * u)
    )
    pat = sin(phase) + 0.32 * sin(2.09 * phase + 0.4) + 0.24 * sin(phase * 1.41 - 3.37 * v)
    raised = (0.024 + 0.02 * m.flex) * (1 + 0.17 * cos(5 * v + u))
    ripples = (
        0.5
        + 0.5
        * sin(phase + 1.64 * sin(5.20 * v + 4 * u) + r + 3 * u * v + 1.05 * cos(14 * v - 3 * u))
    ) ** 3
    crumples = 0.005 + raised * ripples * (0.55 + 0.77 * cos(6 * v + 2 * u - 0.4) ** 2)
    crumples += 0.018 * (0.5 + 0.5 * sin(48 * u + 11 * v + 2.1 * cos(16 * u + v) + r)) ** 3
    crumples += (
        0.056
        * (0.5 + 0.5 * sin(24 * v + 7 * u + 4.1 * cos(2 * u + 3 * v) + r)) ** 4
        * exp(-(((v - 0.68 + 0.12 * sin(8 * u)) / 0.25) ** 2))
    )
    crumples += 0.029 * (1 - relax) * hit * (0.5 + 0.5 * cos(32 * v + 9 * time + u * 4))
    crumples += 0.12 * exp(-(((u + 0.45 * v - 0.36) / 0.143) ** 2) - ((v - 0.297) / 0.31) ** 2)
    y0 = (
        top - b * (1 + m.stretch(H)) - 0.301 * W * q * (1 - 0.46 * v) * (1 - 0.53 * opened) - flight
    )
    y0 += 0.009 * v * (sin(14 * u + 3 * v) + swing * pat)
    # Continuously transfer each descending strip's tangent into the floor plane.
    if m.key == "quilt":
        # Loft resists sharp bends. Flatten the fine corrugations near the grip.
        x = (a - 0.5 * W) * (0.57 + 0.22 * v + 0.134 * opened)
        y0 = top - b - 0.218 * W * u * u - flight
        crumples = (
            0.006 + 0.024 * (1 + sin(11 * u + 4 * v + 0.2)) + 0.017 * (1 + cos(14 * v - 3 * u + r))
        )
        crumples += 0.081 * exp(-(((u + 0.21 * v - 0.41) / 0.241) ** 2) - ((v - 0.45) / 0.344) ** 2)
    floor = crumples * (0.19 + 0.81 * smooth(0.38, -0.34, y0)) + 0.5 * m.gauge
    y = floor + soften(y0 - floor, 0.046 + 0.034 * coarse)
    bent = smooth(0.42 + 0.10 * coarse, -0.20 - 0.087 * coarse, y0)
    dz = 0.04 + 0.89 * bent
    advance = np.cumsum(
        np.vstack([np.zeros_like(u), np.diff(b, axis=0) * 0.5 * (dz[:-1] + dz[1:])]), 0
    )
    z = advance - 0.44 * H * unfurl + 0.025 * u + 0.052 * sin(u * 4 + v) * hit
    z += (1 - bent) * (0.004 + 0.054 * v + 0.016 * q) * pat * (1 - 0.68 * opened)
    z += 0.012 * v * pat * bent + shot.wind * 0.051 * v * swing
    if m.key == "quilt":
        z = (
            advance
            - 0.44 * H * unfurl
            + 0.14 * v
            + (0.019 + 0.050 * smooth(0.03, 0.27, v)) * sin(7 * u + v) * (1 - 0.71 * bent)
            + 0.009 * v * swing
        )
    s.fabric("falling-linen", (a, b), xyz(x, y, z), m, style=1, seed=shot.seed)
    release_hand(s, top, f, max(0, m.gauge - 0.004) * 1.28)
    return (
        (0, top * (0.49 - 0.441 * smooth(0.17, 0.64, f)), 0),
        max(0.73 * W, top * 1.31) * (1 - 0.345 * smooth(0.23, 0.82, f)),
        17,
        0.119 + 0.57 * smooth(0.14, 0.77, f),
    )


def timber(s, w, h, d):
    for sx in (-1, 1):
        for sz in (-1, 1):
            x = sx * (w / 2 - 0.079)
            z = sz * (d / 2 - 0.079)
            s.box(f"trestle{sx}{sz}", (x, (h - 0.05) / 2, z), (0.085, h - 0.05, 0.083))
        s.box("rail" + str(sx), (sx * (w / 2 - 0.079), 0.25, 0), (0.061, 0.067, d - 0.12))
        s.box(
            "apron" + str(sx),
            (0, h - 0.116, sx * (d / 2 - 0.077)),
            (w - 0.105, 0.126, 0.045),
            "694431",
        )
    s.box("crossrail", (0, 0.245, 0), (w - 0.092, 0.058, 0.063), "79593d")
    for k in range(5):
        s.box(
            "plank" + str(k),
            (0, h - 0.032, d * ((k + 0.5) / 5 - 0.5)),
            (w, 0.064, d / 5 - 0.002),
            ["8c6645", "946945", "866244"][k % 3],
        )


def table(s, shot, i, actor=None):
    _t, f = shot.now(i)
    W, H = shot.size
    m = shot.mat
    a, b = grid(W, H, 193, 46)
    u = a / W
    v = b / H
    r = shot.phase
    top = 0.756
    timber(s, W * 0.637, top, H * 1.12)
    lift = smooth(0.03, 0.20, f)
    fold = smooth(0.155, 0.392, f) - smooth(0.478, 0.702, f)
    take = smooth(0.65, 0.936, f)
    droop = 1 - lift
    tension = 0.13 * sin(2 * pi * fold) * cos(v * 6.7 + r)
    left = 1.46 * smooth(0.195, 0.114, u)
    right = -1.51 * smooth(0.811, 0.879, u) * droop
    pivot = 0.602 + 0.012 * sin(6 * v + 0.57)
    turn = (pi + 0.134) * fold * smooth(pivot - 0.031, pivot + 0.033, u)
    loose = 0.041 * sin(26 * u + cos(v * 7) + 0.86 * r) + 0.023 * cos(45 * u - 7 * v)
    theta = left + right + turn + loose * (1 - 0.84 * fold)
    # Curvature gradually increases towards the innermost wound edge.
    rad = 0.093 * W
    start = 1.06 - 0.79 * take
    swept = soften(u - start, 0.005) * W
    k = 4.45 / W
    theta += swept / rad * (1 + k * swept * 0.22)
    theta += tension * smooth(0.54, 0.89, u) - 0.102 * fold * smooth(0.628, 0.715, u)
    # The gripped edge leads the loose one. Integrate a travelling bend
    # through the section to avoid a rigid hinge along the entire width.
    arch = sin(pi * fold) ** 2 * smooth(0.596, 0.72, u)
    theta += arch * (
        0.56 * cos((u - 0.67) * 13.9 + 1.24 * fold - 1.1 * v)
        + 0.22 * cos(6.62 * v - 0.92)
        + 0.11 * sin(16 * v + 9 * u)
    )
    x, y = integrate(a, theta)
    j = np.argmin(abs(a - W * 0.26))
    x = x - x[:, j, None] + a[:, j, None] - W * 0.5
    y = y - y[:, j, None] + top + 0.015 + 0.004 * sin(v * 18 - 1.2 + r) * cos(u * 9 + v)
    # A supported flap loses its height as its weight transfers to the table.
    over = smooth(pivot + 0.024, pivot + 0.087, u) * smooth(0.86, 0.998, fold)
    y = (
        y * (1 - over)
        + (top + 0.043 + 0.006 * sin(14 * v + 5 * u + r) + 0.007 * sin(v * 19 - u * 15)) * over
    )
    edge = 0.01 * sin(27 * v + 2 * sin(u * 7)) + 0.017 * sin(13 * v + 3 * u + r)
    x += edge * left * 0.62
    x -= edge * right * 0.54
    z = (v - 0.5) * H + 0.008 * cos(14 * u + 3 * v + 0.3) * v + 0.008 * sin(17 * v + 3 * u) * fold
    s.fabric("turn-and-roll", (a, b), xyz(x, y, z), m, style=2, seed=shot.seed)
    return (
        (-0.04, 0.582 + 0.164 * sin(pi * fold), 0),
        max(1.69, W * 0.852) + 0.25 * sin(pi * fold),
        -23,
        0.326 + 0.17 * take,
    )


def bed(s, shot, i, actor=None):
    _t, f = shot.now(i)
    W, H = shot.size
    m = shot.mat
    r = shot.phase
    top = 0.52
    timber(s, 1.09 * W, 0.34, H * 1.037)
    s.box("headboard", (0.57 * W, 0.552, 0), (0.078, 0.638, H * 1.04), "654937")
    for side in (-1, 1):
        s.box("post" + str(side), (0.569 * W, 0.49, side * 0.506 * H), (0.096, 0.98, 0.102))
        s.oval(
            "cap" + str(side),
            [0.569 * W, 0.978, side * 0.506 * H],
            [0.053, 0.052, 0.051],
            "8c6440",
            2,
        )
    s.box("pallet", (0, 0.425, 0), (W * 1.046, 0.17, H * 0.999), "b8aa89", 10)
    for j in range(2):
        s.oval(
            "pillow" + str(j),
            [0.389 * W, 0.571, (j - 0.5) * 0.44 * H],
            [0.11 * W, 0.085, 0.254 * H],
            "c7bca5",
            10,
            40,
        )
    a, b = grid(W, H, 132, 76)
    u = a / W
    v = b / H
    turn = smooth(0.13, 0.65, f)
    settle = smooth(0.57, 0.89, f)
    shift = turn * (0.043 * sin(3.8 * v + 0.6) + 0.067 * (v - 0.5))
    pivot = 0.811 - 0.214 * turn + shift
    crest = exp(-(((v - 0.61) / 0.229) ** 2))
    theta = (pi + 0.086 - 0.041 * cos(v * 10)) * turn * smooth(pivot - 0.098, pivot + 0.1, u)
    theta += 0.113 * sin(6 * u + 4 * v) * sin(pi * turn)
    theta -= 0.049 * cos(19 * u + 7 * v + r) * turn
    x, y = integrate(a, theta)
    x = x - 0.489 * W
    quarry = 0.067 * exp(-(((u - 0.19 - 0.145 * v) / 0.101) ** 2)) * (0.72 + 0.28 * sin(16 * v))
    lump = (0.161 + 0.21 * exp(-(((u - 0.543) / 0.174) ** 2))) * (1 - smooth(0.1, 0.56, f))
    y += top + 0.044 + 0.014 * m.flex + quarry + crest * lump * smooth(0.03, 0.39, u)
    y += 0.139 * smooth(0.649, 0.837, u) * (1 - turn)
    y += 0.012 * turn * (1 - settle) * np.cos(26 * f + v * 3) * smooth(0.30, 0.62, u)
    seams = np.maximum(cos(2 * pi * 8 * u), cos(2 * pi * 5 * v))
    y += 0.007 * (1 - seams) - 0.002 * seams**6
    y += 0.010 * sin(25 * u - 13 * v + r) * sin(11 * v + 19 * u + 2 * turn) + 0.004 * sin(
        49 * v + 14 * u
    )
    z = (v - 0.5) * H + 0.018 * sin(7 * u + v * 3 + turn * r)
    col = (1 - 0.14 * seams**12)[..., None]
    from weave import rgb

    s.fabric(
        "turned-coverlet", (a, b), xyz(x, y, z), m, col * rgb(m.color), style=2, seed=shot.seed
    )
    # A wool throw at the foot follows the cover. Extend the side selvages
    # past the mattress, turn them over a finite radius and let them hang.
    from fabric import FABRICS

    cloth = xyz(x, y, z)
    bw = 0.115 * W
    tie, drop = grid(bw, H + 0.702, 36, 102)
    cross = tie / bw
    far = drop - 0.351
    over = far - np.clip(far, 0, H)
    flat = np.clip(far, 0, H)
    sample = 0.017 + 0.115 * cross

    def interp(axis, at):
        k = np.clip(np.searchsorted(axis, at, side="right") - 1, 0, len(axis) - 2)
        return k, ((at - axis[k]) / (axis[k + 1] - axis[k]))[..., None]

    ix, tx = interp(u.ravel(), sample)
    iz, tz = interp(b.ravel(), flat)

    def layer(j):
        return cloth[iz + j, ix] * (1 - tx) + cloth[iz + j, ix + 1] * tx

    blanket = layer(0) * (1 - tz) + layer(1) * tz
    g = np.abs(over)
    q = np.minimum(g / 0.061, pi * 0.49)
    drape = np.maximum(g - pi * 0.49 * 0.061, 0)
    weave = 0.006 * sin(12 * cross + sin(far * 8))
    blanket += xyz(
        0.006 * cos(11 * far),
        0.026 + weave - (0.061 * (1 - cos(q)) + drape),
        np.sign(over) * ((0.061 + weave) * sin(q) + 0.071 * drape),
    )
    s.fabric("wool-throw", (tie, drop), blanket, FABRICS["wool"], "754334", style=2, seed=shot.seed)
    return (
        (0, 0.495 + 0.217 * sin(pi * turn), 0),
        max(H * 1.57, W * 1.041) + 0.21 * sin(pi * turn),
        -34,
        0.54 + 0.14 * turn,
    )
