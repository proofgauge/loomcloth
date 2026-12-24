"""Prop meshes (rods, poles, finials), prop shading and procedural backgrounds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from loomcloth import fabrics
from loomcloth.render import Camera, Lighting


def cylinder_mesh(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float,
    segments: int = 48,
    radius2: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(p0, float)
    b = np.asarray(p1, float)
    axis = b - a
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    helper = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    r2 = radius if radius2 is None else radius2
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
    pos = np.concatenate([a + ring * radius, b + ring * r2])
    nrm = np.concatenate([ring, ring])
    tris = []
    for k in range(segments):
        k2 = (k + 1) % segments
        tris.append((k, k2, segments + k))
        tris.append((k2, segments + k2, segments + k))
    base = len(pos)
    pos = np.concatenate([pos, a[None], b[None]])
    nrm = np.concatenate([nrm, -axis[None], axis[None]])
    for k in range(segments):
        k2 = (k + 1) % segments
        tris.append((base, k2, k))
        tris.append((base + 1, segments + k, segments + k2))
    return pos, nrm, np.asarray(tris, np.int64)


def sphere_mesh(c: tuple[float, float, float], r: float, n: int = 32) -> tuple[np.ndarray, ...]:
    theta = np.linspace(0, np.pi, n)
    phi = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    nrm = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], -1).reshape(-1, 3)
    pos = np.asarray(c) + r * nrm
    tris = []
    cols = 2 * n
    for i in range(n - 1):
        for j in range(cols):
            j2 = (j + 1) % cols
            a = i * cols + j
            b = i * cols + j2
            cc = (i + 1) * cols + j
            dd = (i + 1) * cols + j2
            tris.append((a, cc, b))
            tris.append((b, cc, dd))
    return pos, nrm, np.asarray(tris, np.int64)


@dataclass
class Prop:
    pos: np.ndarray
    nrm: np.ndarray
    tris: np.ndarray
    color: tuple[float, float, float]
    metallic: float = 1.0
    roughness: float = 0.35


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _norm(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def shade_prop(attrs: np.ndarray, prop: Prop, cam: Camera, lighting: Lighting) -> np.ndarray:
    n = _norm(attrs[..., 0:3].astype(np.float64))
    wp = attrs[..., 3:6].astype(np.float64)
    view = _norm(np.asarray(cam.eye)[None, None, :] - wp)
    base = srgb_to_linear(np.asarray(prop.color))
    ndv = np.clip(np.sum(n * view, -1), 0, 1)
    col = np.broadcast_to(base * np.asarray(lighting.ambient_top) * 1.2, n.shape).copy()
    if prop.metallic >= 0.5:
        refl = 2 * np.sum(n * view, -1, keepdims=True) * n - view
        env = 0.5 + 0.5 * refl[..., 1]
        band = np.exp(-((refl[..., 1] - 0.25) ** 2) / 0.02)
        col = base * (0.12 + 0.7 * env**1.5 + 0.35 * band)[..., None]
    for light in (lighting.key, lighting.fill, lighting.rim):
        ld = _norm(np.asarray(light.direction, float))
        lc = np.asarray(light.color) * light.intensity * lighting.intensity
        ndl = np.clip(np.sum(n * ld, -1), 0, 1)
        hv = _norm(ld[None, None, :] + view)
        ndh = np.clip(np.sum(n * hv, -1), 0, 1)
        shin = 2.0 / max(prop.roughness, 0.05) ** 3
        spec = ndh**shin * (ndl > 0)
        if prop.metallic >= 0.5:
            col += base * ndl[..., None] * lc * 0.35 + (spec * 0.9)[..., None] * lc * base * 1.6
        else:
            col += base * ndl[..., None] * lc + (spec * 0.1)[..., None] * lc
    col += ((1 - ndv) ** 4)[..., None] * 0.08
    col = col * lighting.exposure
    col = col / (1.0 + col * 0.55) * 1.35
    return linear_to_srgb(col)


def background(kind: str, w: int, h: int) -> np.ndarray:
    yy = np.broadcast_to(np.linspace(0, 1, h)[:, None], (h, w))
    xx = np.broadcast_to(np.linspace(0, 1, w)[None, :], (h, w))
    n = fabrics._fbm(w, h, 77, base=max(w, h) / 6)
    if kind == "hall":
        top, bot = np.array([0.13, 0.105, 0.09]), np.array([0.045, 0.035, 0.032])
        img = top + (bot - top) * yy[..., None]
        img *= (0.85 + 0.3 * n)[..., None]
    elif kind == "window":
        top, bot = np.array([0.30, 0.25, 0.20]), np.array([0.12, 0.095, 0.075])
        img = top + (bot - top) * yy[..., None]
        glow = np.exp(-(((xx - 0.12) / 0.45) ** 2 + ((yy - 0.25) / 0.6) ** 2))
        img += glow[..., None] * np.array([0.42, 0.33, 0.20])
        img *= (0.92 + 0.16 * n)[..., None]
    elif kind == "sea":
        hor = 0.66
        sky_t = np.clip(yy / hor, 0, 1)
        c0, c1 = np.array([0.20, 0.36, 0.58]), np.array([0.62, 0.72, 0.82])
        sky = c0 + (c1 - c0) * sky_t[..., None]
        sea_t = np.clip((yy - hor) / (1 - hor), 0, 1)
        s0, s1 = np.array([0.10, 0.25, 0.36]), np.array([0.04, 0.12, 0.20])
        sea = s0 + (s1 - s0) * sea_t[..., None]
        img = np.where((yy < hor)[..., None], sky, sea)
        clouds = fabrics._fbm(w, h, 5, base=max(w, h) / 3)
        cl = np.clip((clouds - 0.5) * 2.2, 0, 1) * (yy < hor) * (1 - sky_t * 0.5)
        img = img * (1 - 0.55 * cl[..., None]) + 0.95 * cl[..., None]
        ripple = 0.5 + 0.5 * np.sin(yy * h * 0.9 + np.sin(xx * 40) * 2)
        img += ((yy >= hor) * ripple * 0.035)[..., None]
    elif kind == "theatre":
        img = np.array([0.07, 0.035, 0.045]) * (1 - 0.6 * yy[..., None]) + np.array([0.02, 0.012, 0.016])
        glow = np.exp(-(((xx - 0.5) / 0.55) ** 2 + ((yy - 1.0) / 0.35) ** 2))
        img += glow[..., None] * np.array([0.20, 0.11, 0.05])
        img *= (0.9 + 0.2 * n)[..., None]
    elif kind == "dusk":
        top, mid, bot = np.array([0.12, 0.13, 0.20]), np.array([0.42, 0.25, 0.22]), np.array([0.72, 0.42, 0.22])
        t = yy[..., None]
        img = np.where(t < 0.55, top + (mid - top) * (t / 0.55), mid + (bot - mid) * ((t - 0.55) / 0.45))
        clouds = fabrics._fbm(w, h, 9, base=max(w, h) / 4)
        img *= (0.72 + 0.5 * clouds)[..., None]
    elif kind == "shop":
        top, bot = np.array([0.20, 0.13, 0.085]), np.array([0.10, 0.065, 0.04])
        img = top + (bot - top) * yy[..., None]
        planks = 0.5 + 0.5 * np.sin(yy * h * 0.11 + n * 3)
        grain = fabrics._fbm(w, h, 41, base=max(w, h) / 2)
        img *= (0.82 + 0.18 * planks + 0.12 * (grain - 0.5))[..., None]
        for k in range(1, 7):
            img[np.abs(yy - k / 7) < 0.004] *= 0.55
        glow = np.exp(-(((xx - 0.5) / 0.6) ** 2 + ((yy - 0.2) / 0.5) ** 2))
        img += glow[..., None] * np.array([0.16, 0.10, 0.04])
    else:
        img = np.full((h, w, 3), 0.1)
    r = np.sqrt(((xx - 0.5) * 1.1) ** 2 + (yy - 0.5) ** 2)
    img *= (1 - 0.45 * np.clip(r - 0.25, 0, 1) ** 1.5)[..., None]
    return np.clip(img, 0, 1).astype(np.float32)
