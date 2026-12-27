"""Metres, kg, seconds. The modal approximations and their sources are in sources.md."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def soften(x, width):
    return width * np.logaddexp(x / width, 0.0)


def unit(d):
    return d / np.maximum(1.0e-14, np.linalg.norm(d, axis=-1, keepdims=True))


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


@dataclass(frozen=True)
class Fabric:
    key: str
    mass: float
    bend: float
    tension: float
    gauge: float
    color: str
    yarn: float

    @property
    def flex(self):
        return (51.713814 / self.bend) ** 0.26

    @property
    def floatiness(self):
        return (0.18 / self.mass) ** 0.54 * self.flex**0.38

    def stretch(self, length):
        # Average self-load, limited to the measured strip's small-load regime
        return min(20.0, 0.5 * self.mass * 9.81 * length) / self.tension

    def response(self, t, wind, phase):
        return modes(self, t, wind, phase)


FABRICS = {
    x.key: x
    for x in (
        Fabric("silk", 0.113, 14.293814, 3149.61, 0.00033, "d2ab77", 0.00053),
        Fabric("linen", 0.128, 51.713814, 7272.73, 0.00049, "d1c2a2", 0.00078),
        Fabric("flax", 0.1997, 125.409805, 12121.2, 0.00067, "b6a68b", 0.00104),
        Fabric("wool", 0.324, 14.293814 * 105.94 / 7.63, 4784.69, 0.00165, "875049", 0.00149),
        Fabric("goat", 0.648, 2 * 14.293814 * 105.94 / 7.63, 9569.38, 0.0034, "4c3930", 0.00208),
        Fabric("quilt", 0.552, 2 * 46.237591, 14545.46, 0.022, "bd9771", 0.00110),
    )
}


@lru_cache(4096)
def modes(f, t, wind, phase):
    # Four damped modes. Solve the oscillator for gusts using a symplectic
    # step, with modal mass per unit area and the bending term B k^4.
    dt = 1 / 240
    k = np.array([2.7, 5.4, 10.8, 20.1])
    w2 = 9.81 * k + f.bend * 1.0e-6 * k**4 / f.mass
    damping = 2 * np.sqrt(w2) * np.array([0.45, 0.36, 0.33, 0.34])
    a = np.zeros(4)
    v = np.zeros_like(a)
    freq = np.array([3.4, 5.4, 8.0, 11.6])
    scale = 0.61 * wind / f.mass / (1 + f.bend * k * k * 1.0e-5)
    # vectorize forcing, then step through the history
    clock = np.arange(-240, round(t / dt) + 1)[:, None] * dt
    gust = 0.63 + 0.31 * np.sin(2.9 * clock + phase) + 0.22 * np.sin(6.5 * clock - 1.1)
    force = scale * gust * (np.sin(freq * clock + phase + np.arange(4)) + 0.9)
    for p in force:
        v += dt * (p - damping * v - w2 * a)
        a += dt * v
    return a


DEFAULTS = {
    "drop": ((2.4, 1.1), "linen"),
    "table": ((1.98, 0.91), "flax"),
    "curtain": ((2.56, 2.10), "wool"),
    "tent": ((4.4, 2.85), "goat"),
    "sail": ((3.65, 2.88), "flax"),
    "bed": ((2.02, 1.35), "quilt"),
    "wash": ((1.05, 1.05), "silk"),
    "carry": ((0.245, 1.36), "wool"),
}


@dataclass
class Shot:
    key: str
    size: tuple
    mat: Fabric
    wind: float = 0.53
    seed: int = 2
    seconds: float = 4.0

    @property
    def count(self):
        return round(self.seconds * 24)

    @property
    def phase(self):
        return (self.seed * 0.58455) % 6.2831853

    def now(self, i):
        return i / 24, i / (self.count - 1)


def shot(key, size=None, weight=None, wind=0.53, seed=2, seconds=4):
    wh, mat = DEFAULTS[key]
    if not 0.7 <= seconds <= 60 or not 0 <= wind <= 1.5:
        raise ValueError("Use 0.7–60 seconds and wind 0–1.5")
    w, h = size or wh
    if not (0.1 <= w <= 10 and 0.45 <= h <= 9):
        raise ValueError("size in metres")
    return Shot(key, (w, h), FABRICS[weight or mat], wind, seed, seconds)
