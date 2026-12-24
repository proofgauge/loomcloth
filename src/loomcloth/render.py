"""High-resolution software rasterizer with smooth per-vertex normals and fabric shading."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RGB = tuple[float, float, float]


@dataclass
class Material:
    name: str = "fabric"
    base: RGB = (0.6, 0.1, 0.1)
    back: RGB | None = None  # colour of the reverse side (defaults to base)
    roughness: float = 0.6
    specular: float = 0.08
    sheen: float = 0.0  # velvet retro-reflective rim
    sheen_color: RGB = (1.0, 1.0, 1.0)
    translucency: float = 0.0  # subsurface transmission of backlight
    weave: float = 0.0  # amplitude of the woven thread pattern
    weave_freq: float = 140.0  # threads across the cloth width
    weave_kind: str = "plain"  # plain | satin | linen
    fuzz: float = 0.0  # micro-fibre normal noise
    metallic_thread: float = 0.0


@dataclass
class Light:
    direction: RGB  # direction *toward* the light
    color: RGB = (1.0, 1.0, 1.0)
    intensity: float = 1.0


@dataclass
class Lighting:
    key: Light = field(default_factory=lambda: Light((-0.5, 0.6, 0.65), (1.0, 0.95, 0.86), 1.25))
    fill: Light = field(default_factory=lambda: Light((0.7, 0.1, 0.5), (0.55, 0.62, 0.8), 0.35))
    rim: Light = field(default_factory=lambda: Light((0.4, 0.5, -0.8), (1.0, 0.9, 0.75), 0.5))
    ambient_top: RGB = (0.30, 0.30, 0.34)
    ambient_bottom: RGB = (0.10, 0.09, 0.09)
    exposure: float = 1.0
    intensity: float = 1.0


@dataclass
class Camera:
    eye: tuple[float, float, float] = (0.0, -0.6, 3.2)
    target: tuple[float, float, float] = (0.0, -0.7, 0.0)
    fov: float = 32.0  # vertical field of view in degrees
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)

    def matrices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eye = np.asarray(self.eye, np.float64)
        fwd = np.asarray(self.target, np.float64) - eye
        fwd /= np.linalg.norm(fwd)
        up = np.asarray(self.up, np.float64)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        up2 = np.cross(right, fwd)
        rot = np.stack([right, up2, -fwd])
        return rot, eye, fwd


def _normalize(v: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-12)


# --------------------------------------------------------------------------- subdivision
def subdivide(
    pos: np.ndarray, cols: int, rows: int, uv: np.ndarray, active: np.ndarray, levels: int = 1
) -> tuple[np.ndarray, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Midpoint-subdivide a grid, smoothing positions with a quadratic (subdivision) stencil.

    Returns positions, cols, rows, uv, active mask and the source vertex index of each
    output vertex on the original grid (-1 for inserted vertices).
    """
    P = pos.reshape(rows, cols, 3).astype(np.float64)
    UV = uv.reshape(rows, cols, 2).astype(np.float64)
    A = active.reshape(rows, cols).copy()
    src = np.arange(rows * cols).reshape(rows, cols)
    for _ in range(levels):
        r, c = P.shape[:2]
        P2 = np.zeros((2 * r - 1, 2 * c - 1, 3))
        U2 = np.zeros((2 * r - 1, 2 * c - 1, 2))
        A2 = np.zeros((2 * r - 1, 2 * c - 1), bool)
        S2 = np.full((2 * r - 1, 2 * c - 1), -1, np.int64)
        # original points: smooth slightly (keeps features, removes grid facets)
        Pp = np.pad(P, ((1, 1), (1, 1), (0, 0)), mode="edge")
        Ap = np.pad(A, 1, mode="constant", constant_values=False)
        lap = (
            Pp[:-2, 1:-1] + Pp[2:, 1:-1] + Pp[1:-1, :-2] + Pp[1:-1, 2:] - 4 * P
        ) / 4.0
        nb_ok = Ap[:-2, 1:-1] & Ap[2:, 1:-1] & Ap[1:-1, :-2] & Ap[1:-1, 2:]
        P2[0::2, 0::2] = np.where((A & nb_ok)[..., None], P + 0.0 * lap, P)
        U2[0::2, 0::2] = UV
        A2[0::2, 0::2] = A
        S2[0::2, 0::2] = src
        # horizontal midpoints
        h_ok = A[:, :-1] & A[:, 1:]
        left = np.concatenate([P[:, :1], P[:, :-1]], axis=1)
        right = np.concatenate([P[:, 1:], P[:, -1:]], axis=1)
        hm = 0.5625 * (P[:, :-1] + P[:, 1:]) - 0.0625 * (
            left[:, :-1] + right[:, 1:]
        )
        # use linear where the wider stencil leaves the active region
        lin = 0.5 * (P[:, :-1] + P[:, 1:])
        l_ok = np.concatenate([A[:, :1], A[:, :-1]], axis=1)[:, :-1]
        r_ok = np.concatenate([A[:, 1:], A[:, -1:]], axis=1)[:, 1:]
        hm = np.where((l_ok & r_ok)[..., None], hm, lin)
        P2[0::2, 1::2] = hm
        U2[0::2, 1::2] = 0.5 * (UV[:, :-1] + UV[:, 1:])
        A2[0::2, 1::2] = h_ok
        # vertical midpoints
        v_ok = A[:-1, :] & A[1:, :]
        up_ = np.concatenate([P[:1, :], P[:-1, :]], axis=0)
        dn = np.concatenate([P[1:, :], P[-1:, :]], axis=0)
        vm = 0.5625 * (P[:-1, :] + P[1:, :]) - 0.0625 * (up_[:-1, :] + dn[1:, :])
        lin = 0.5 * (P[:-1, :] + P[1:, :])
        u_ok = np.concatenate([A[:1, :], A[:-1, :]], axis=0)[:-1, :]
        d_ok = np.concatenate([A[1:, :], A[-1:, :]], axis=0)[1:, :]
        vm = np.where((u_ok & d_ok)[..., None], vm, lin)
        P2[1::2, 0::2] = vm
        U2[1::2, 0::2] = 0.5 * (UV[:-1, :] + UV[1:, :])
        A2[1::2, 0::2] = v_ok
        # centres
        c_ok = A[:-1, :-1] & A[:-1, 1:] & A[1:, :-1] & A[1:, 1:]
        P2[1::2, 1::2] = 0.25 * (P[:-1, :-1] + P[:-1, 1:] + P[1:, :-1] + P[1:, 1:])
        U2[1::2, 1::2] = 0.25 * (UV[:-1, :-1] + UV[:-1, 1:] + UV[1:, :-1] + UV[1:, 1:])
        A2[1::2, 1::2] = c_ok
        P, UV, A, src = P2, U2, A2, S2
    return P.reshape(-1, 3), P.shape[1], P.shape[0], UV.reshape(-1, 2), A.reshape(-1), src.reshape(-1)


def grid_triangles(cols: int, rows: int, active: np.ndarray) -> np.ndarray:
    tris = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            b = a + 1
            d = a + cols
            e = d + 1
            if not active[[a, b, d, e]].all():
                continue
            if (r + c) % 2 == 0:
                tris.append((a, d, b))
                tris.append((b, d, e))
            else:
                tris.append((a, d, e))
                tris.append((a, e, b))
    return np.asarray(tris, np.int64).reshape(-1, 3)


def vertex_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return _normalize(n)


def vertex_ao(pos: np.ndarray, normals: np.ndarray, cols: int, rows: int, active: np.ndarray) -> np.ndarray:
    """Cheap fold occlusion: concave neighbourhoods (valleys) are darkened."""
    P = pos.reshape(rows, cols, 3)
    N = normals.reshape(rows, cols, 3)
    A = active.reshape(rows, cols)
    occ = np.zeros((rows, cols))
    cnt = np.zeros((rows, cols))
    scale = np.linalg.norm(P[0, 0] - P[0, min(1, cols - 1)]) + 1e-9
    for dr, dc in ((0, 2), (0, -2), (2, 0), (-2, 0), (3, 3), (-3, -3), (3, -3), (-3, 3), (0, 5), (0, -5), (5, 0), (-5, 0)):
        Q = np.roll(np.roll(P, -dr, axis=0), -dc, axis=1)
        QA = np.roll(np.roll(A, -dr, axis=0), -dc, axis=1)
        d = Q - P
        dist = np.linalg.norm(d, axis=2) + 1e-9
        h = np.sum(d * N, axis=2) / dist
        valid = QA & A
        # zero out wrapped samples
        if dr > 0:
            valid[rows - dr :, :] = False
        elif dr < 0:
            valid[:-dr, :] = False
        if dc > 0:
            valid[:, cols - dc :] = False
        elif dc < 0:
            valid[:, :-dc] = False
        w = np.exp(-dist / (6.0 * scale))
        occ += np.where(valid, np.clip(h, 0, 1) * w, 0)
        cnt += np.where(valid, w, 0)
    ao = 1.0 - 0.85 * occ / np.maximum(cnt, 1e-9)
    return np.clip(ao, 0.25, 1.0).reshape(-1)


# --------------------------------------------------------------------------- rasterizer
def rasterize(
    pos: np.ndarray,
    tris: np.ndarray,
    attrs: np.ndarray,
    cam: Camera,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perspective-correct z-buffered rasterization. Returns (attrs image, coverage mask)."""
    rot, eye, _ = cam.matrices()
    pc = (pos - eye) @ rot.T
    z = -pc[:, 2]
    f = 1.0 / np.tan(np.radians(cam.fov) / 2)
    aspect = width / height
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = (pc[:, 0] * f / aspect) / z
        sy = (pc[:, 1] * f) / z
    px = (sx + 1) * 0.5 * width
    py = (1 - sy) * 0.5 * height
    n_attr = attrs.shape[1]
    out = np.zeros((height, width, n_attr), np.float32)
    zbuf = np.full((height, width), np.inf)
    cov = np.zeros((height, width), bool)
    iw = 1.0 / np.maximum(z, 1e-9)
    for tri in tris:
        i0, i1, i2 = tri
        if z[i0] <= 1e-4 or z[i1] <= 1e-4 or z[i2] <= 1e-4:
            continue
        x0, y0 = px[i0], py[i0]
        x1, y1 = px[i1], py[i1]
        x2, y2 = px[i2], py[i2]
        xmin = max(int(np.floor(min(x0, x1, x2))), 0)
        xmax = min(int(np.ceil(max(x0, x1, x2))), width - 1)
        ymin = max(int(np.floor(min(y0, y1, y2))), 0)
        ymax = min(int(np.ceil(max(y0, y1, y2))), height - 1)
        if xmin > xmax or ymin > ymax:
            continue
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        xs = np.arange(xmin, xmax + 1) + 0.5
        ys = np.arange(ymin, ymax + 1) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((x1 - gx) * (y2 - gy) - (x2 - gx) * (y1 - gy)) / area
        w1 = ((x2 - gx) * (y0 - gy) - (x0 - gx) * (y2 - gy)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        inv_z = w0 * iw[i0] + w1 * iw[i1] + w2 * iw[i2]
        depth = 1.0 / np.maximum(inv_z, 1e-12)
        zb = zbuf[ymin : ymax + 1, xmin : xmax + 1]
        win = inside & (depth < zb)
        if not win.any():
            continue
        b0 = w0 * iw[i0] / inv_z
        b1 = w1 * iw[i1] / inv_z
        b2 = w2 * iw[i2] / inv_z
        a = b0[..., None] * attrs[i0] + b1[..., None] * attrs[i1] + b2[..., None] * attrs[i2]
        sub_out = out[ymin : ymax + 1, xmin : xmax + 1]
        sub_cov = cov[ymin : ymax + 1, xmin : xmax + 1]
        zb[win] = depth[win]
        sub_out[win] = a[win]
        sub_cov[win] = True
    return out, cov, zbuf


# --------------------------------------------------------------------------- shading
def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def sample_texture(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = tex.shape[:2]
    x = np.clip(uv[..., 0], 0, 1) * (w - 1)
    y = np.clip(uv[..., 1], 0, 1) * (h - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    top = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    bot = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def weave_pattern(u: np.ndarray, v: np.ndarray, mat: Material, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (albedo modulation, height) of a woven thread pattern."""
    fu = mat.weave_freq
    fv = mat.weave_freq * aspect
    pu = u * fu * 2 * np.pi
    pv = v * fv * 2 * np.pi
    if mat.weave_kind == "satin":
        warp = np.cos(pu) * 0.5 + 0.5
        weft = np.cos(pv) * 0.5 + 0.5
        over = np.sin(pu / 5.0 + pv / 5.0) > -0.6
        h = np.where(over, 0.7 * warp + 0.1, 0.7 * weft + 0.1)
    elif mat.weave_kind == "linen":
        slub = 1.0 + 0.35 * np.sin(u * fu * 0.37 + np.sin(v * 23.0) * 2.0)
        h = (np.cos(pu) * slub + np.cos(pv) * (2 - slub)) * 0.25 + 0.5
        h += 0.12 * np.sin(u * fu * 0.11 + v * fv * 0.07)
    else:
        checker = np.sign(np.sin(pu) * np.sin(pv) + 1e-9)
        h = 0.5 + 0.25 * np.cos(pu) * (checker > 0) + 0.25 * np.cos(pv) * (checker <= 0)
        h += 0.1 * np.cos(pu) * np.cos(pv)
    return h


def shade(
    attrs: np.ndarray,
    cov: np.ndarray,
    cam: Camera,
    mat: Material,
    lighting: Lighting,
    texture: np.ndarray | None,
    aspect_uv: float,
) -> np.ndarray:
    """Shade a rasterized attribute image. attrs = [nx, ny, nz, u, v, ao, wx, wy, wz]."""
    n = _normalize(attrs[..., 0:3].astype(np.float64))
    uv = attrs[..., 3:5].astype(np.float64)
    ao = attrs[..., 5].astype(np.float64)
    wp = attrs[..., 6:9].astype(np.float64)
    eye = np.asarray(cam.eye)
    view = _normalize(eye[None, None, :] - wp)
    facing = np.sum(n * view, axis=-1) < 0
    n = np.where(facing[..., None], -n, n)
    base = np.ones_like(n) * np.asarray(mat.base)
    if texture is not None:
        t = sample_texture(texture, uv)
        base = _srgb_to_linear(t[..., :3])
    if mat.back is not None:
        backcol = np.asarray(mat.back)[None, None, :]
        base = np.where(facing[..., None], base * 0.0 + backcol, base)
    # weave micro-detail via normal perturbation
    if mat.weave > 0:
        fu = mat.weave_freq
        fv = mat.weave_freq * aspect_uv
        e = 0.002
        h0 = weave_pattern(uv[..., 0], uv[..., 1], mat, aspect_uv)
        hu = weave_pattern(uv[..., 0] + e, uv[..., 1], mat, aspect_uv)
        hv = weave_pattern(uv[..., 0], uv[..., 1] + e, mat, aspect_uv)
        # fade weave with distance to avoid moire: use screen-space frequency
        du = np.gradient(uv[..., 0], axis=1)
        px_per_thread = 1.0 / np.maximum(np.abs(du) * fu, 1e-6)
        fade = np.clip((px_per_thread - 2.0) / 3.0, 0, 1) * cov
        dhu = (hu - h0) / e / fu
        dhv = (hv - h0) / e / fv
        # tangent frame approximation from screen derivatives
        t_u = _normalize(np.gradient(wp, axis=1))
        t_v = _normalize(np.gradient(wp, axis=0))
        n = _normalize(n - mat.weave * fade[..., None] * (dhu[..., None] * t_u + dhv[..., None] * t_v))
        mod = 1.0 + mat.weave * 0.35 * fade * (h0 - 0.5) * 2
        base = base * mod[..., None]
    if mat.fuzz > 0:
        rng = np.sin(uv[..., 0] * 1231.3 + uv[..., 1] * 7717.1) * 43758.5453
        noise = rng - np.floor(rng)
        base = base * (1.0 + mat.fuzz * (noise - 0.5)[..., None])
    ndv = np.clip(np.sum(n * view, axis=-1), 0, 1)
    amb_t = np.asarray(lighting.ambient_top)
    amb_b = np.asarray(lighting.ambient_bottom)
    hemi = 0.5 + 0.5 * n[..., 1:2]
    color = base * (amb_b + (amb_t - amb_b) * hemi) * ao[..., None]
    k = lighting.intensity
    for light, is_key in ((lighting.key, True), (lighting.fill, False), (lighting.rim, False)):
        ld = _normalize(np.asarray(light.direction, np.float64))
        lc = np.asarray(light.color) * light.intensity * k
        ndl_raw = np.sum(n * ld, axis=-1)
        ndl = np.clip(ndl_raw, 0, 1)
        # soft wrap diffuse for cloth
        wrap = np.clip((ndl_raw + 0.35) / 1.35, 0, 1)
        diff = 0.55 * ndl + 0.45 * wrap * wrap
        color += base * diff[..., None] * lc * ao[..., None]
        hv = _normalize(ld[None, None, :] + view)
        ndh = np.clip(np.sum(n * hv, axis=-1), 0, 1)
        shin = max(2.0, 2.0 / max(mat.roughness, 0.05) ** 3)
        spec = ndh**shin * (ndl > 0)
        fres = 0.04 + 0.96 * (1 - ndv) ** 5
        color += (spec * fres * mat.specular * (4.0 if is_key else 1.5))[..., None] * lc
        if mat.sheen > 0:
            sheen = (1 - ndv) ** 3.0 * (0.35 + 0.65 * wrap)
            color += (mat.sheen * sheen)[..., None] * np.asarray(mat.sheen_color) * lc * ao[..., None]
        if mat.translucency > 0:
            back = np.clip(-ndl_raw, 0, 1)
            through = back**1.5 * (0.4 + 0.6 * np.clip(np.sum(view * -ld, axis=-1), 0, 1) ** 2)
            thin = 0.6 + 0.4 * (1 - ndv)
            color += (mat.translucency * through * thin)[..., None] * base * lc * 1.4
    color *= lighting.exposure
    # filmic-ish tonemap
    color = color / (1.0 + color * 0.55) * 1.35
    return _linear_to_srgb(color)
