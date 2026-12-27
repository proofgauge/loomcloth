"""V16-style two-sided indexed shell with a rolled hem and explicit loose warp."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy import cos, pi, sin

from fabric import smooth, unit, xyz

V = np.array
Y = V([0.0, 1.0, 0.0])


def rgb(s):
    return (np.frombuffer(bytes.fromhex(s), np.uint8) / 255) ** 2.2


@dataclass
class Part:
    name: str
    p: np.ndarray
    f: np.ndarray
    uv: np.ndarray
    dye: np.ndarray
    mat: np.ndarray
    cloth: bool


class Scene:
    def __init__(self):
        self.parts = []

    def add(self, name, p, f, color, code=0, uv=None, cloth=False):
        p = np.ascontiguousarray(p.reshape(-1, 3), "f")
        f = np.ascontiguousarray(f.reshape(-1, 3), "i")
        c = rgb(color) if isinstance(color, str) else color
        d = np.broadcast_to(c, p.shape).astype("f")
        if uv is None:
            uv = xyz(p[:, 0] + 0.34 * p[:, 2], p[:, 1] + 0.81 * p[:, 2], 0)
        self.parts.append(
            Part(
                name,
                p,
                f,
                np.ascontiguousarray(uv.reshape(-1, 3), "f"),
                d,
                np.broadcast_to(code, len(f)).astype("i"),
                cloth,
            )
        )

    def box(self, name, center, d, color="76523b", code=2):
        c = V(center)
        s = np.asarray(d) * 0.5
        cube = V(
            [
                [-1, -1, -1],
                [-1, -1, 1],
                [-1, 1, 1],
                [-1, 1, -1],
                [1, -1, -1],
                [1, -1, 1],
                [1, 1, 1],
                [1, 1, -1],
            ]
        )
        q = cube[
            V([[0, 1, 2, 3], [7, 6, 5, 4], [4, 5, 1, 0], [3, 2, 6, 7], [0, 3, 7, 4], [5, 6, 2, 1]])
        ].reshape(-1, 3)
        self.add(name, c + q * s, quad(np.arange(24).reshape(-1, 4)), color, code)

    def rope(self, name, path, r=0.01, color="927350", code=3, n=10):
        a = np.array(path)
        b = unit(np.gradient(a, axis=0))
        ref = np.eye(3)[np.argmin(np.max(abs(b), axis=0))]
        u = unit(np.cross(b, ref))
        v = np.cross(b, u)
        phi = 2 * pi * np.arange(n) / n
        offset = cos(phi)[None, :, None] * u[:, None] + sin(phi)[None, :, None] * v[:, None]
        rad = np.broadcast_to(r, len(a))
        p = a[:, None] + offset * rad[:, None, None]
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
        uv = xyz(phi * rad[:, None], l[:, None], 0.0).reshape(-1, 3)
        cap = V([[0, j + 1, j] for j in range(1, n - 1)])
        faces = np.vstack([patch(len(a), n, True), cap, cap[:, ::-1] + (len(a) - 1) * n])
        self.add(name, p, faces, color, code, uv)

    def oval(self, name, at, scale, color, code=0, n=24, rot=None):
        a = pi * np.linspace(0.00008, 0.99992, n // 2 + 2)[:, None]
        b = 2 * pi * np.arange(n) / n
        p = xyz(cos(b) * sin(a), -cos(a), sin(b) * sin(a)) * scale
        if rot is not None:
            p = p @ rot.T
        self.add(name, p + at, patch(len(a), n, True), color, code)

    def pole(self, name, at, top, r=0.047):
        self.rope(name, [at, top], r, "785239", 2, 16)

    def fabric(self, name, xy, p, mat, dye=None, style=0, seed=2, threads=True, bound_top=False):
        shape = p.shape[:2]
        n, m = shape
        a, b = xy
        x, y = np.broadcast_arrays(a, b)
        w = x[0, -1]
        h = y[-1, 0]
        dist = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y))
        t = mat.gauge
        hem = min(0.018, min(w, h) * 0.08)
        loc = 1 - smooth(0.48 * hem, hem, dist)
        # Average unit corner normals, not slope vectors. Enforce the positive
        # half-space of both incident triangles at every material vertex.
        d = p[1:, 1:] - p[:-1, :-1]
        left = unit(np.cross(p[:-1, 1:] - p[:-1, :-1], d))
        right = unit(np.cross(d, p[1:, :-1] - p[:-1, :-1]))
        h0, h1 = np.s_[:-1, :-1], np.s_[1:, 1:]
        corners = [
            (h0, left),
            (h1, left),
            (np.s_[:-1, 1:], left),
            (h0, right),
            (h1, right),
            (np.s_[1:, :-1], right),
        ]
        norm = np.zeros_like(p)
        for at, vec in corners:
            norm[at] += vec
        norm = unit(norm)
        for step in range(5):
            changed = False
            for at, vec in corners:
                gain = 0.168 - np.einsum("ijk,ijk->ij", norm[at], vec)
                if gain.max() <= 0.00001:
                    continue
                changed = True
                norm[at] += np.maximum(gain, 0)[..., None] * vec
            if not changed:
                break
            norm = unit(norm)
        delta = norm * (0.5 * t + (min(0.00195, t * 1.35) * loc))[..., None]
        uv = xyz(x, y, dist).reshape(-1, 3)
        points = np.vstack([(p + delta).reshape(-1, 3), (p - delta).reshape(-1, 3)])
        colors = np.broadcast_to(
            rgb(dye or mat.color) if isinstance(dye, (type(None), str)) else dye, p.shape
        )
        color = colors * (1 - 0.13 * loc[..., None])
        if style:
            stripe = (abs(dist - hem * 1.74) < hem * 0.36) | (abs(dist - hem * 3.4) < hem * 0.28)
            color = np.where(
                stripe[..., None], (rgb("a55934") if style == 1 else rgb("cca268")) * 0.7, color
            )
        color = np.tile(color.reshape(-1, 3), (2, 1))
        # Shared vertex index for the cap prevents detached seams.
        base = patch(n, m)
        N = n * m
        k = np.arange(N).reshape(n, m)
        rim = np.r_[k[0, :-1], k[:-1, -1], k[-1, :0:-1], k[:0:-1, 0]]
        nr = np.roll(rim, -1)
        sides = quad(np.array([nr, rim, rim + N, nr + N]).T)
        faces = np.vstack([base, base[:, ::-1] + N, sides])
        code = 10 + ["linen", "flax", "silk", "goat", "wool", "quilt"].index(mat.key)
        surf = np.r_[np.full(len(base) * 2, code), np.full(len(sides), 4)]
        material = np.vstack([uv, uv])
        if threads:
            # Start with the real cap edge. The tip has freedom along tangent
            # and normal but stays within its own short length of selvage.
            rng = np.random.default_rng(seed)
            dirs = np.arange(len(rim))
            starts = np.cumsum([0, m - 1, n - 1, m - 1, n - 1])
            idx = dirs[np.all(abs(dirs[:, None] - starts[None, :]) > 2, axis=1)]
            idx = idx[rng.random(len(idx)) < 0.77]
            if bound_top:
                # No cut warp projects out of the folded tape at the heading.
                idx = idx[idx >= m - 1]
            roots = rim[idx]
            q = nr[idx]
            A = points[roots]
            B = points[q]
            tangent = unit(B - A)
            outward = unit(np.cross(tangent, norm.reshape(-1, 3)[roots]))
            g = norm.reshape(-1, 3)[roots]
            slots = 3
            count = len(idx) * slots
            j = np.repeat(np.arange(len(idx)), slots)
            frac = (np.tile(np.arange(slots), len(idx)) + 0.5 + rng.uniform(-0.19, 0.19, count))[
                :, None
            ] / slots
            width = np.minimum(0.00026, np.linalg.norm(B - A, axis=1)[j, None] * 0.052)
            # independent, tapered, non-coplanar strips inset by one root pin
            off = outward[j]
            tv = tangent[j]
            gv = g[j]
            length = rng.uniform(0.00076, 0.0051, (count, 1)) * (1 + 0.09 * (mat.key == "goat"))
            root = A[j] + (B[j] - A[j]) * frac + off * 0.000024
            slant = tv * rng.uniform(-0.65, 0.65, (count, 1)) + gv * rng.uniform(
                -0.85, 0.85, (count, 1)
            )
            middle = root + length * 0.42 * off + slant * width
            end = root + length * off + slant * width * 3.6
            fw = width * (tv + 0.35 * gv)
            fibers = np.stack(
                [root - fw, root + fw, middle + fw * 0.76, middle - fw * 0.76, end], 1
            ).reshape(-1, 3)
            ff = (np.arange(count)[:, None, None] * 5 + V([[0, 1, 2], [0, 2, 3], [3, 2, 4]]))[
                0:
            ].reshape(-1, 3)
            faces = np.vstack([faces, ff + len(points)])
            points = np.vstack([points, fibers])
            color = np.vstack([color, np.repeat(color[roots[j]], 5, 0) * 1.56])
            material = np.vstack([material, np.repeat(uv[roots[j]], 5, 0)])
            surf = np.r_[surf, np.full(len(ff), 5)]
        self.add(name, points, faces, color, surf, material, True)


def quad(idx):
    return idx[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


@lru_cache(256)
def patch(n, m, closed=False):
    ids = np.arange(m * n).reshape(n, m)
    if closed:
        ids = np.c_[ids, ids[:, 0]]
    a = ids[:-1, :-1].ravel()
    b = ids[:-1, 1:].ravel()
    return quad(V([a, b, b + m, a + m]).T)


def grid(w, h, m=84, n=58):
    def axis(a, i):
        q = min(0.028, 0.12 * a)
        return np.r_[
            0,
            q * 0.18,
            q * 0.34,
            q * 0.55,
            q * 0.77,
            np.linspace(q, a - q, i - 9),
            a - q * 0.77,
            a - q * 0.55,
            a - q * 0.34,
            a - q * 0.18,
            a,
        ]

    return axis(w, m)[None, :], axis(h, n)[:, None]


def integrate(x, theta, axis=1):
    # integrate material directions on a nonuniform grid, in metres
    a, b = np.broadcast_arrays(x, theta)
    delta = np.diff(a, axis=axis)
    mid = (
        np.take(b, np.arange(b.shape[axis] - 1), axis=axis)
        + np.take(b, np.arange(1, b.shape[axis]), axis=axis)
    ) * 0.5

    def run(v):
        return np.cumsum(np.insert(delta * v, 0, 0, axis=axis), axis=axis)

    return run(cos(mid)), run(sin(mid))
