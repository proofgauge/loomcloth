"""Vectorized XPBD cloth solver with structural, shear and bending constraints."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PIN_MODES = ("top-edge", "left-edge", "two-corner", "drape-arch", "free")


@dataclass
class ClothParams:
    """Physical parameters of a cloth simulation (metres / seconds)."""

    gravity: float = 9.81
    damping: float = 1.2  # velocity damping rate (1/s)
    wind: tuple[float, float, float] = (6.0, 0.0, 0.0)
    wind_speed: float = 1.0  # multiplier on the preset wind vector
    turbulence: float = 0.5  # 0 = steady wind, 1 = strongly gusty
    structural: float = 1.0  # stiffness 0..1 of edge-length constraints
    shear: float = 0.7
    bending: float = 0.05
    drag: float = 1.3  # normal aerodynamic pressure coefficient
    tangent_drag: float = 0.04
    substeps: int = 6
    iterations: int = 4
    seed: int = 3
    mass: float = 0.25  # kg / m^2


@dataclass
class Collider:
    kind: str  # "cylinder" (axis along x) or "box"
    center: tuple[float, float, float]
    radius: float = 0.1
    half: tuple[float, float, float] = (1.0, 1.0, 1.0)


def compliance(stiffness: float) -> float:
    s = float(np.clip(stiffness, 1e-4, 1.0))
    return (1.0 - s) / s * 2.0e-6


class Cloth:
    """A grid cloth (optionally masked to a non-rectangular outline)."""

    def __init__(
        self,
        rest: np.ndarray,
        cols: int,
        rows: int,
        params: ClothParams,
        active: np.ndarray | None = None,
        pinned: np.ndarray | None = None,
        colliders: list[Collider] | None = None,
    ) -> None:
        self.cols = cols
        self.rows = rows
        self.params = params
        self.rest = np.asarray(rest, dtype=np.float64).reshape(-1, 3).copy()
        n = self.rest.shape[0]
        self.active = np.ones(n, bool) if active is None else np.asarray(active, bool).copy()
        self.pinned = np.zeros(n, bool) if pinned is None else np.asarray(pinned, bool).copy()
        self.pos = self.rest.copy()
        self.prev = self.rest.copy()
        self.vel = np.zeros_like(self.pos)
        self.colliders = list(colliders or [])
        self.time = 0.0
        self.tris = self._build_tris()
        self._build_constraints()
        self.area = self._vertex_areas()
        self.inv_mass = 1.0 / np.maximum(self.area * params.mass, 1e-6)
        self.inv_mass[self.pinned | ~self.active] = 0.0
        self._phase = np.random.default_rng(params.seed).uniform(0, 2 * np.pi, 12)

    def idx(self, c: int, r: int) -> int:
        return r * self.cols + c

    def _build_tris(self) -> np.ndarray:
        tris = []
        act = self.active
        for r in range(self.rows - 1):
            for c in range(self.cols - 1):
                a = self.idx(c, r)
                b = self.idx(c + 1, r)
                d = self.idx(c, r + 1)
                e = self.idx(c + 1, r + 1)
                if not act[[a, b, d, e]].all():
                    continue
                if (r + c) % 2 == 0:
                    tris.append((a, d, b))
                    tris.append((b, d, e))
                else:
                    tris.append((a, d, e))
                    tris.append((a, e, b))
        return np.asarray(tris, np.int64).reshape(-1, 3)

    def _vertex_areas(self) -> np.ndarray:
        t = self.tris
        p = self.rest
        cross = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        a = 0.5 * np.linalg.norm(cross, axis=1) / 3.0
        area = np.zeros(len(p))
        for k in range(3):
            np.add.at(area, t[:, k], a)
        mean = area[area > 0].mean() if np.any(area > 0) else 1.0
        area[area <= 0] = mean
        return area

    def _build_constraints(self) -> None:
        cols, rows = self.cols, self.rows
        act = self.active
        groups: dict[str, list[tuple[int, int]]] = {"struct": [], "shear": [], "bend": []}
        for r in range(rows):
            for c in range(cols):
                i = self.idx(c, r)
                if not act[i]:
                    continue
                if c + 1 < cols and act[self.idx(c + 1, r)]:
                    groups["struct"].append((i, self.idx(c + 1, r)))
                if r + 1 < rows and act[self.idx(c, r + 1)]:
                    groups["struct"].append((i, self.idx(c, r + 1)))
                if c + 1 < cols and r + 1 < rows:
                    j1, j2, k = self.idx(c + 1, r), self.idx(c, r + 1), self.idx(c + 1, r + 1)
                    if act[j1] and act[j2] and act[k]:
                        groups["shear"].append((i, k))
                        groups["shear"].append((j1, j2))
                if c + 2 < cols and act[self.idx(c + 2, r)] and act[self.idx(c + 1, r)]:
                    groups["bend"].append((i, self.idx(c + 2, r)))
                if r + 2 < rows and act[self.idx(c, r + 2)] and act[self.idx(c, r + 1)]:
                    groups["bend"].append((i, self.idx(c, r + 2)))
        self.constraints: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for name, pairs in groups.items():
            arr = np.asarray(pairs, np.int64).reshape(-1, 2)
            self.constraints[name] = self._color(arr)

    def _color(self, arr: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Greedy graph colouring so each batch touches every vertex at most once."""
        colors: list[list[int]] = []
        used: list[set[int]] = []
        assign = []
        for a, b in arr:
            ci = len(used)
            for i, u in enumerate(used):
                if a not in u and b not in u:
                    ci = i
                    break
            if ci == len(used):
                used.append(set())
                colors.append([])
            used[ci].update((int(a), int(b)))
            colors[ci].append(len(assign))
            assign.append(ci)
        out = []
        for members in colors:
            sub = arr[np.asarray(members, np.int64)]
            rest_len = np.linalg.norm(self.rest[sub[:, 0]] - self.rest[sub[:, 1]], axis=1)
            out.append((sub, rest_len))
        return out

    def wind_field(self, p: np.ndarray, t: float) -> np.ndarray:
        """Base flow modulated by travelling gusts plus a divergence-free curl-noise swirl."""
        prm = self.params
        base = np.asarray(prm.wind, np.float64) * prm.wind_speed
        turb = float(prm.turbulence)
        ph = self._phase
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        k = 1.6

        def psi(xx: np.ndarray, yy: np.ndarray, zz: np.ndarray) -> tuple[np.ndarray, ...]:
            a = np.sin(0.9 * k * yy + 0.7 * k * zz - 1.9 * t + ph[0]) + 0.5 * np.sin(
                2.1 * k * zz - 1.3 * k * xx + 2.7 * t + ph[1]
            )
            b = np.sin(0.8 * k * zz + 0.6 * k * xx - 1.4 * t + ph[2]) + 0.5 * np.sin(
                1.9 * k * xx + 1.1 * k * yy + 2.2 * t + ph[3]
            )
            c = np.sin(1.0 * k * xx + 0.5 * k * yy - 2.3 * t + ph[4]) + 0.5 * np.sin(
                2.3 * k * yy - 0.9 * k * zz + 1.6 * t + ph[5]
            )
            return a, b, c

        e = 1e-3
        dc_dy = (psi(x, y + e, z)[2] - psi(x, y - e, z)[2]) / (2 * e)
        db_dz = (psi(x, y, z + e)[1] - psi(x, y, z - e)[1]) / (2 * e)
        da_dz = (psi(x, y, z + e)[0] - psi(x, y, z - e)[0]) / (2 * e)
        dc_dx = (psi(x + e, y, z)[2] - psi(x - e, y, z)[2]) / (2 * e)
        db_dx = (psi(x + e, y, z)[1] - psi(x - e, y, z)[1]) / (2 * e)
        da_dy = (psi(x, y + e, z)[0] - psi(x, y - e, z)[0]) / (2 * e)
        curl = np.stack([dc_dy - db_dz, da_dz - dc_dx, db_dx - da_dy], axis=1)
        speed = float(np.linalg.norm(base)) + 1e-6
        g1 = np.sin(1.3 * t + ph[6] + 0.8 * x - 0.5 * y)
        g2 = np.sin(2.9 * t + ph[7] - 1.1 * y + 0.6 * z)
        mod = 1.0 + turb * (0.5 * g1 + 0.3 * g2)
        w = base[None, :] * mod[:, None]
        w = w + curl * (turb * 0.30 * speed)
        w[:, 1] += turb * 0.15 * speed * np.sin(3.1 * t + 1.4 * x + ph[8])
        return w

    def step(self, dt: float) -> None:
        """Advance an ordered sequence of physical substeps.

        Wind at each substep is sampled at its starting simulation time.
        Equal sequences of representable h values therefore have the same
        clock regardless of how callers group them into outer frames.
        """
        if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, float, np.integer, np.floating)):
            raise ValueError("dt must be a finite positive number")
        substeps = self.params.substeps
        if isinstance(substeps, (bool, np.bool_)) or not isinstance(substeps, (int, np.integer)):
            raise ValueError("substeps must be an integer")
        n_sub = max(1, int(substeps))  # retain the existing minimum of one
        try:
            duration = float(dt)
            h = duration / n_sub
            start = float(self.time)
        except (OverflowError, TypeError, ValueError):
            raise ValueError("invalid or unrepresentable simulation step") from None
        h2 = h * h
        if not math.isfinite(duration) or duration <= 0 or not math.isfinite(h2) or h2 <= 0:
            raise ValueError("dt and the squared substep must be finite and positive")
        if not math.isfinite(start) or start < 0:
            raise ValueError("simulation time must be finite and nonnegative")
        # A positive, finite h² can be subnormal. Check the actual XPBD
        # alpha values used by _substep before any solver state is mutated:
        # compliance / h² may overflow even though both operands are finite.
        try:
            scaled = tuple(
                compliance(stiffness) / h2
                for stiffness in (self.params.structural, self.params.shear, self.params.bending)
            )
        except (OverflowError, TypeError, ValueError):
            raise ValueError("XPBD scaled compliance must be finite and nonnegative") from None
        if not all(math.isfinite(alpha) and alpha >= 0 for alpha in scaled):
            raise ValueError("XPBD scaled compliance must be finite and nonnegative")
        # Validate the complete clock schedule before changing cloth state.
        # A positive h may still round away at a large absolute timestamp.
        end = start
        for _ in range(n_sub):
            following = end + h
            if not math.isfinite(following) or following <= end:
                raise ValueError("substep does not advance the simulation clock")
            end = following
        self.time = start
        for _ in range(n_sub):
            self._substep(h)
            self.time += h

    def _substep(self, h: float) -> None:
        prm = self.params
        free = self.inv_mass > 0
        n_v = self.vertex_normals()
        wind = self.wind_field(self.pos, self.time)
        rel = wind - self.vel
        vn = np.sum(rel * n_v, axis=1)
        speed = np.linalg.norm(rel, axis=1) + 1e-9
        f = n_v * (prm.drag * vn * np.abs(vn) * self.area)[:, None]
        tang = rel - vn[:, None] * n_v
        f += tang * (prm.tangent_drag * speed * self.area)[:, None]
        acc = f * self.inv_mass[:, None]
        acc[:, 1] -= prm.gravity
        vel = (self.vel + acc * h) * np.exp(-prm.damping * h)
        self.prev = self.pos.copy()
        x = self.pos + vel * h
        x[~free] = self.pos[~free]
        lam = {
            kname: [np.zeros(len(b[0])) for b in batches]
            for kname, batches in self.constraints.items()
        }
        stiff = {"struct": prm.structural, "shear": prm.shear, "bend": prm.bending}
        for _ in range(max(1, prm.iterations)):
            for name in ("struct", "shear", "bend"):
                self._solve(name, x, compliance(stiff[name]) / (h * h), lam[name])
            self._collide(x)
        self.vel = (x - self.prev) / h
        self.vel[~free] = 0.0
        self.pos = x

    def _solve(
        self, name: str, x: np.ndarray, alpha: float, lam: list[np.ndarray], omega: float = 1.0
    ) -> None:
        for (pairs, rest_len), lm in zip(self.constraints[name], lam, strict=True):
            i, j = pairs[:, 0], pairs[:, 1]
            d = x[i] - x[j]
            length = np.linalg.norm(d, axis=1)
            ok = length > 1e-12
            n = np.zeros_like(d)
            n[ok] = d[ok] / length[ok, None]
            c = length - rest_len
            wi = self.inv_mass[i]
            wj = self.inv_mass[j]
            denom = wi + wj + alpha
            dl = np.where(denom > 0, (-c - alpha * lm) / np.where(denom > 0, denom, 1.0), 0.0)
            lm += dl
            corr = (omega * dl)[:, None] * n
            x[i] += wi[:, None] * corr
            x[j] -= wj[:, None] * corr

    def _collide(self, x: np.ndarray) -> None:
        free = self.inv_mass > 0
        for col in self.colliders:
            c = np.asarray(col.center, np.float64)
            if col.kind == "cylinder":
                dy = x[:, 1] - c[1]
                dz = x[:, 2] - c[2]
                r = np.sqrt(dy * dy + dz * dz)
                inside = (r < col.radius) & free & (np.abs(x[:, 0] - c[0]) < col.half[0])
                if inside.any():
                    rr = np.maximum(r[inside], 1e-9)
                    x[inside, 1] = c[1] + dy[inside] / rr * col.radius
                    x[inside, 2] = c[2] + dz[inside] / rr * col.radius
            elif col.kind == "box":
                hlf = np.asarray(col.half, np.float64)
                d = x - c
                inside = np.all(np.abs(d) < hlf, axis=1) & free
                rows = np.nonzero(inside)[0]
                if len(rows):
                    pen = hlf - np.abs(d[rows])
                    axis = np.argmin(pen, axis=1)
                    for a in range(3):
                        rr = rows[axis == a]
                        if len(rr):
                            x[rr, a] = c[a] + np.sign(d[rr, a] + 1e-12) * hlf[a]

    def vertex_normals(self, pos: np.ndarray | None = None) -> np.ndarray:
        p = self.pos if pos is None else pos
        t = self.tris
        fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        n = np.zeros_like(p)
        for k in range(3):
            np.add.at(n, t[:, k], fn)
        ln = np.linalg.norm(n, axis=1)
        ln[ln < 1e-12] = 1.0
        return n / ln[:, None]

    def max_stretch(self) -> float:
        ratios = []
        for pairs, rest_len in self.constraints["struct"]:
            length = np.linalg.norm(self.pos[pairs[:, 0]] - self.pos[pairs[:, 1]], axis=1)
            ratios.append(length / rest_len)
        return float(np.max(np.concatenate(ratios))) if ratios else 1.0


def pin_mask(cols: int, rows: int, mode: str, active: np.ndarray | None = None) -> np.ndarray:
    """Boolean pin mask for a named pinning mode."""
    if mode not in PIN_MODES:
        raise ValueError(f"unknown pinning mode {mode!r}; choose from {PIN_MODES}")
    m = np.zeros((rows, cols), bool)
    if mode == "top-edge":
        m[0, :] = True
    elif mode == "left-edge":
        m[:, 0] = True
    elif mode in ("two-corner", "drape-arch"):
        m[0, 0] = True
        m[0, -1] = True
    flat = m.reshape(-1)
    if active is not None:
        flat = flat & np.asarray(active, bool)
    return flat
