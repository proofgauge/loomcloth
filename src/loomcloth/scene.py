"""Preset scenes, simulation driving and full-frame compositing for loomcloth."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from loomcloth import fabrics
from loomcloth.physics import Cloth, ClothParams, pin_mask
from loomcloth.props import Prop, background, cylinder_mesh, shade_prop, sphere_mesh
from loomcloth.render import Camera, Light, Lighting, Material, rasterize, shade, vertex_ao, vertex_normals


@dataclass
class Panel:
    cloth: Cloth
    cols: int
    rows: int
    uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


@dataclass
class RenderSpec:
    preset: str = "royal-banner"
    width: int = 960
    height: int = 720
    fps: float = 24.0
    duration: float = 3.0
    wind_speed: float | None = None
    turbulence: float | None = None
    gravity: float | None = None
    stiffness: float | None = None
    light: float | None = None
    pin: str | None = None
    seed: int | None = None
    supersample: int = 2
    quality: str = "high"  # high | preview

    @property
    def frames(self) -> int:
        return max(1, int(round(self.duration * self.fps)))


@dataclass
class Preset:
    name: str
    title: str
    subtitle: str
    pin: str
    build: Callable[[RenderSpec], tuple[list[Panel], list[Prop]]]
    texture: Callable[[], np.ndarray]
    material: Material
    lighting: Lighting
    camera: Camera
    background: str
    aspect_uv: float = 1.0
    warmup: float = 3.0
    shadow: float = 0.45


def _grid_rest(
    cols: int, rows: int, width: float, height: float, origin: tuple[float, float, float] = (0, 0, 0)
) -> np.ndarray:
    u, v = np.meshgrid(np.linspace(-width / 2, width / 2, cols), np.linspace(0, -height, rows))
    p = np.stack([u, v, np.zeros_like(u)], -1).reshape(-1, 3)
    return p + np.asarray(origin)


def _params(base: ClothParams, spec: RenderSpec) -> ClothParams:
    p = replace(base)
    if spec.wind_speed is not None:
        p.wind_speed = spec.wind_speed
    if spec.turbulence is not None:
        p.turbulence = spec.turbulence
    if spec.gravity is not None:
        p.gravity = spec.gravity
    if spec.stiffness is not None:
        s = float(np.clip(spec.stiffness, 0.0, 1.0))
        p.bending = 0.002 + 0.6 * s**2
        p.shear = 0.2 + 0.8 * s
    if spec.seed is not None:
        p.seed = spec.seed
    if spec.quality == "preview":
        p.substeps = max(3, p.substeps - 2)
    return p


def _res(spec: RenderSpec, cols: int, rows: int) -> tuple[int, int]:
    if spec.quality == "preview":
        return max(8, int(cols * 0.7)), max(8, int(rows * 0.7))
    return cols, rows


def _pleats(rest: np.ndarray, count: float, amp: float, gather: float) -> np.ndarray:
    p = rest.copy()
    x = p[:, 0]
    span = max(x.max() - x.min(), 1e-9)
    phase = (x - x.min()) / span
    p[:, 2] += amp * np.sin(phase * 2 * np.pi * count)
    p[:, 0] = x.min() + (x - x.min()) * gather + span * (1 - gather) / 2
    return p


def _isometric_gather(rest: np.ndarray, cols: int, rows: int, count: int, gather: float) -> np.ndarray:
    """Bend a flat rectangular grid into a ruled strip without metric change.

    Each transverse grid edge keeps its original length; the vertical
    ruling stays fixed. Solve only the tangent angle amplitude for the
    requested projected width, never scale the material coordinates.
    """
    grid = np.asarray(rest, dtype=np.float64).reshape(rows, cols, 3)
    if cols < 2 or rows < 2 or count < 1 or not 0 < gather <= 1 or not np.isfinite(grid).all():
        raise ValueError("isometric gather requires a finite rectangular grid and positive fullness")
    x = grid[0, :, 0]
    dx = np.diff(x)
    if (
        not np.all(dx > 0)
        or not np.all(grid[..., 0] == x[None, :])
        or not np.all(grid[..., 1] == grid[:, :1, 1])
        or not np.all(np.diff(grid[:, 0, 1]) < 0)
        or not np.all(grid[..., 2] == grid[0, 0, 2])
    ):
        raise ValueError("isometric gather requires an ordered flat XY grid")
    if gather == 1:
        return grid.copy().reshape(-1, 3)
    span = float(x[-1] - x[0])
    phase = ((x[1:] + x[:-1]) * 0.5 - x[0]) / span
    wave = np.sin(2 * np.pi * count * phase)
    goal = span * gather
    lo, hi = 0.0, np.pi / 2
    if float(dx @ np.cos(hi * wave)) > goal:
        raise ValueError("gather too tight for a single monotone strip")
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if float(dx @ np.cos(mid * wave)) > goal:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi) * wave
    xx = np.r_[0.0, np.cumsum(dx * np.cos(theta))]
    zz = np.r_[0.0, np.cumsum(dx * np.sin(theta))]
    xx += 0.5 * (x[0] + x[-1] - xx[-1])
    zz += float(grid[0, 0, 2]) - 0.5 * (float(zz.min()) + float(zz.max()))
    if not np.all(np.diff(xx) > 0):
        raise ValueError("gather does not give a monotone strip")
    posed = grid.copy()
    posed[..., 0] = xx
    posed[..., 2] = zz
    return posed.reshape(-1, 3)


def _build_royal(spec: RenderSpec) -> tuple[list[Panel], list[Prop]]:
    cols, rows = _res(spec, 40, 60)
    w = 1.15
    rest = _grid_rest(cols, rows, w, 1.75)
    rest[:, 2] += 0.012 * np.sin(rest[:, 0] * 11) + 0.006 * np.sin(rest[:, 1] * 7)
    prm = _params(
        ClothParams(wind=(0.8, 0.1, 1.7), turbulence=0.4, mass=0.5, bending=0.06, damping=1.8),
        spec,
    )
    cloth = Cloth(rest, cols, rows, prm, pinned=pin_mask(cols, rows, spec.pin or "top-edge"))
    props = []
    y = 0.035
    rod, rn, rt = cylinder_mesh((-w / 2 - 0.28, y, 0), (w / 2 + 0.28, y, 0), 0.028)
    props.append(Prop(rod, rn, rt, (0.78, 0.62, 0.30), 1.0, 0.28))
    for sx in (-1, 1):
        sp, sn, st = sphere_mesh((sx * (w / 2 + 0.31), y, 0), 0.055)
        props.append(Prop(sp, sn, st, (0.80, 0.64, 0.32), 1.0, 0.25))
    return [Panel(cloth, cols, rows)], props


def _build_silk(spec: RenderSpec) -> tuple[list[Panel], list[Prop]]:
    cols, rows = _res(spec, 64, 60)
    w = 2.3
    rest = _grid_rest(cols, rows, w, 1.9)
    mode = spec.pin or "top-edge"
    # A continuous pinned heading must consume width in folds, not stretch
    # or shrink the same immutable material edges. Other pin modes unchanged.
    pos = _isometric_gather(rest, cols, rows, 7, 0.72) if mode == "top-edge" else _pleats(rest, 7, 0.075, 0.72)
    prm = _params(
        ClothParams(wind=(0.5, 0.1, 1.1), turbulence=0.4, mass=0.22, bending=0.03, damping=1.8),
        spec,
    )
    cloth = Cloth(rest, cols, rows, prm, pinned=pin_mask(cols, rows, mode))
    cloth.pos = pos.copy()
    cloth.prev = pos.copy()
    rod, rn, rt = cylinder_mesh((-w / 2 - 0.1, 0.03, 0), (w / 2 + 0.1, 0.03, 0), 0.022)
    return [Panel(cloth, cols, rows)], [Prop(rod, rn, rt, (0.36, 0.25, 0.16), 0.0, 0.5)]


def _build_sail(spec: RenderSpec) -> tuple[list[Panel], list[Prop]]:
    cols, rows = _res(spec, 46, 52)
    w, h = 1.7, 1.9
    u, v = np.meshgrid(np.linspace(0, w, cols), np.linspace(0, -h, rows))
    rest = np.stack([u, v, np.zeros_like(u)], -1).reshape(-1, 3)
    prm = _params(
        ClothParams(wind=(0.4, 0.2, 5.2), turbulence=0.45, mass=0.34, bending=0.06, damping=1.3, gravity=3.0),
        spec,
    )
    mode = spec.pin or "corners4"
    pin = np.zeros(cols * rows, bool)
    if mode == "corners4":
        pin[[0, cols - 1, (rows - 1) * cols, rows * cols - 1]] = True
    elif mode in ("two-corner", "drape-arch"):
        pin[[0, cols - 1]] = True
    else:
        pin = pin_mask(cols, rows, mode)
    cloth = Cloth(rest, cols, rows, prm, pinned=pin)
    props = []
    wood = (0.43, 0.29, 0.17)
    mast, mn, mt = cylinder_mesh((-0.05, 0.35, -0.02), (-0.05, -h - 0.35, -0.02), 0.045, radius2=0.035)
    props.append(Prop(mast, mn, mt, wood, 0.0, 0.55))
    yard, yn, yt = cylinder_mesh((-0.2, 0.03, -0.02), (w + 0.15, 0.03, -0.02), 0.03)
    props.append(Prop(yard, yn, yt, wood, 0.0, 0.55))
    boom, bn, bt = cylinder_mesh((-0.2, -h - 0.03, -0.02), (w + 0.15, -h - 0.03, -0.02), 0.032)
    props.append(Prop(boom, bn, bt, wood, 0.0, 0.55))
    return [Panel(cloth, cols, rows)], props


def _build_velvet(spec: RenderSpec) -> tuple[list[Panel], list[Prop]]:
    cols, rows = _res(spec, 88, 52)
    w, h = 2.6, 1.9
    panels = []
    prm = _params(
        ClothParams(wind=(0.35, 0.0, 0.9), turbulence=0.35, mass=0.6, bending=0.08, damping=2.2),
        spec,
    )
    c2 = cols // 2
    for side in (-1, 1):
        rest = _grid_rest(c2, rows, w * 0.56, h, (side * (w * 0.25), 0, 0))
        rest = _pleats(rest, 6, 0.07, 1.0)
        pos = rest
        cloth = Cloth(rest, c2, rows, prm, pinned=pin_mask(c2, rows, spec.pin or "top-edge"))
        cloth.pos = pos.copy()
        cloth.prev = pos.copy()
        u0 = 0.0 if side < 0 else 0.5
        panels.append(Panel(cloth, c2, rows, (u0, 0.0, u0 + 0.5, 1.0)))
    rod, rn, rt = cylinder_mesh((-w / 2 - 0.3, 0.04, -0.02), (w / 2 + 0.3, 0.04, -0.02), 0.03)
    return panels, [Prop(rod, rn, rt, (0.70, 0.55, 0.26), 1.0, 0.3)]


def pennant_active(cols: int, rows: int) -> np.ndarray:
    """Mask for a tapered swallowtail outline on the parameter grid."""
    u, v = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    vv = np.abs(v - 0.5) * 2  # 0 centre, 1 edge
    tail = 1.0 - 0.32 * (1 - vv) ** 1.3
    return u <= tail + 1e-9


def _build_pennant(spec: RenderSpec) -> tuple[list[Panel], list[Prop]]:
    cols, rows = _res(spec, 72, 30)
    length, h = 2.2, 0.8
    u, v = np.meshgrid(np.linspace(0, length, cols), np.linspace(h / 2, -h / 2, rows))
    v = v * (1.0 - 0.45 * (u / length))
    rest = np.stack([u, v, 0.015 * np.sin(u * 6.0)], -1).reshape(-1, 3)
    active = pennant_active(cols, rows).reshape(-1)
    prm = _params(
        ClothParams(
            wind=(8.5, 0.0, 2.2), turbulence=0.6, mass=0.2, bending=0.02, damping=0.9, gravity=2.5, substeps=8
        ),
        spec,
    )
    pin = pin_mask(cols, rows, spec.pin or "left-edge", active)
    cloth = Cloth(rest, cols, rows, prm, active=active, pinned=pin)
    props = []
    pole, pn, pt = cylinder_mesh((-0.035, 0.75, 0), (-0.035, -1.25, 0), 0.028)
    props.append(Prop(pole, pn, pt, (0.30, 0.20, 0.12), 0.0, 0.5))
    tip, tn, tt = sphere_mesh((-0.035, 0.78, 0), 0.045)
    props.append(Prop(tip, tn, tt, (0.80, 0.64, 0.30), 1.0, 0.25))
    return [Panel(cloth, cols, rows)], props


def _build_noren(spec: RenderSpec) -> tuple[list[Panel], list[Prop]]:
    cols, rows = _res(spec, 22, 30)
    panels = []
    n = 3
    pw, gap, h = 0.62, 0.05, 0.95
    total = n * pw + (n - 1) * gap
    prm = _params(
        ClothParams(wind=(0.35, 0.1, 1.5), turbulence=0.55, mass=0.34, bending=0.03, damping=1.3),
        spec,
    )
    for k in range(n):
        cx = -total / 2 + pw / 2 + k * (pw + gap)
        rest = _grid_rest(cols, rows, pw, h, (cx, 0, 0))
        rest[:, 2] += 0.01 * np.sin(rest[:, 0] * 20 + k)
        cloth = Cloth(
            rest, cols, rows, replace(prm, seed=prm.seed + 3 * k), pinned=pin_mask(cols, rows, spec.pin or "top-edge")
        )
        panels.append(Panel(cloth, cols, rows, (k / n, 0.0, (k + 1) / n, 1.0)))
    rod, rn, rt = cylinder_mesh((-total / 2 - 0.25, 0.035, -0.01), (total / 2 + 0.25, 0.035, -0.01), 0.025)
    return panels, [Prop(rod, rn, rt, (0.25, 0.16, 0.10), 0.0, 0.5)]


def _light(key: tuple, fill: tuple, rim: tuple, amb_t: tuple, amb_b: tuple, exposure: float = 1.0) -> Lighting:
    return Lighting(
        key=Light(*key), fill=Light(*fill), rim=Light(*rim), ambient_top=amb_t, ambient_bottom=amb_b, exposure=exposure
    )


PRESETS: dict[str, Preset] = {
    "royal-banner": Preset(
        name="royal-banner",
        title="Royal Banner",
        subtitle="crimson and gold heraldic banner in a steady wind",
        pin="top-edge",
        build=_build_royal,
        texture=lambda: fabrics.royal_banner(768, 1152),
        material=Material(
            base=(0.45, 0.03, 0.05), specular=0.12, roughness=0.55, sheen=0.18, sheen_color=(1.0, 0.75, 0.6)
        ),
        lighting=_light(
            ((-0.6, 0.55, 0.6), (1.0, 0.93, 0.82), 1.9),
            ((0.8, 0.0, 0.5), (0.55, 0.62, 0.85), 0.35),
            ((0.5, 0.4, -0.75), (1.0, 0.85, 0.65), 0.7),
            (0.13, 0.12, 0.13),
            (0.04, 0.035, 0.035),
            1.05,
        ),
        camera=Camera(eye=(1.25, -0.35, 4.1), target=(0.08, -0.82, 0.2), fov=31),
        background="hall",
    ),
    "silk-curtain": Preset(
        name="silk-curtain",
        title="Silk Curtain",
        subtitle="ivory translucent silk swaying in a breeze",
        pin="top-edge",
        build=_build_silk,
        texture=lambda: fabrics.silk_curtain(1024, 900),
        material=Material(
            base=(0.88, 0.82, 0.70),
            specular=0.35,
            roughness=0.38,
            sheen=0.25,
            sheen_color=(1.0, 0.96, 0.88),
            translucency=0.55,
        ),
        lighting=_light(
            ((-0.3, 0.35, -0.85), (1.0, 0.90, 0.72), 2.0),
            ((-0.7, 0.2, 0.6), (1.0, 0.92, 0.80), 0.9),
            ((0.7, 0.3, 0.6), (0.8, 0.85, 1.0), 0.35),
            (0.20, 0.18, 0.15),
            (0.08, 0.07, 0.06),
        ),
        camera=Camera(eye=(0.9, -0.5, 4.3), target=(0.0, -0.9, 0.1), fov=32),
        background="window",
        warmup=3.5,
    ),
    "linen-sail": Preset(
        name="linen-sail",
        title="Linen Sail",
        subtitle="warm canvas sail catching strong gusts",
        pin="corners4",
        build=_build_sail,
        texture=lambda: fabrics.linen_sail(1024, 1024),
        material=Material(base=(0.80, 0.72, 0.56), specular=0.06, roughness=0.75, sheen=0.08, translucency=0.35),
        lighting=_light(
            ((-0.5, 0.7, 0.5), (1.0, 0.96, 0.88), 1.8),
            ((0.6, -0.2, 0.6), (0.6, 0.72, 0.9), 0.4),
            ((0.3, 0.2, -0.9), (1.0, 0.9, 0.7), 0.9),
            (0.22, 0.24, 0.28),
            (0.08, 0.09, 0.10),
        ),
        camera=Camera(eye=(2.6, 0.2, 3.9), target=(0.8, -0.9, 0.35), fov=32),
        background="sea",
    ),
    "velvet-stage": Preset(
        name="velvet-stage",
        title="Velvet Stage",
        subtitle="deep emerald theatrical velvet with rich sheen",
        pin="top-edge",
        build=_build_velvet,
        texture=lambda: fabrics.velvet_stage(1536, 1024),
        material=Material(
            base=(0.03, 0.16, 0.10), specular=0.05, roughness=0.8, sheen=0.85, sheen_color=(0.55, 0.95, 0.72)
        ),
        lighting=_light(
            ((-0.5, 0.6, 0.6), (1.0, 0.92, 0.80), 1.7),
            ((0.7, -0.5, 0.5), (1.0, 0.78, 0.5), 0.55),
            ((0.2, 0.6, -0.7), (0.9, 0.9, 1.0), 0.5),
            (0.10, 0.12, 0.11),
            (0.03, 0.035, 0.03),
            1.1,
        ),
        camera=Camera(eye=(0.6, -0.4, 4.6), target=(0.0, -0.9, 0.0), fov=32),
        background="theatre",
    ),
    "war-pennant": Preset(
        name="war-pennant",
        title="War Pennant",
        subtitle="tapered swallowtail pennant snapping in turbulent wind",
        pin="left-edge",
        build=_build_pennant,
        texture=lambda: fabrics.war_pennant(1280, 512),
        material=Material(base=(0.5, 0.05, 0.06), specular=0.12, roughness=0.55, sheen=0.15),
        lighting=_light(
            ((-0.4, 0.5, 0.75), (1.0, 0.86, 0.70), 1.9),
            ((0.6, 0.1, 0.6), (0.55, 0.60, 0.80), 0.4),
            ((0.6, 0.3, -0.7), (1.0, 0.7, 0.45), 0.9),
            (0.16, 0.15, 0.17),
            (0.06, 0.05, 0.05),
        ),
        camera=Camera(eye=(1.6, 0.25, 3.9), target=(0.95, -0.2, 0.1), fov=31),
        background="dusk",
    ),
    "indigo-noren": Preset(
        name="indigo-noren",
        title="Indigo Noren",
        subtitle="split Japanese shop-curtain panels swaying independently",
        pin="top-edge",
        build=_build_noren,
        texture=lambda: fabrics.indigo_noren(1536, 768),
        material=Material(base=(0.07, 0.12, 0.30), specular=0.06, roughness=0.8, sheen=0.12, translucency=0.15),
        lighting=_light(
            ((-0.5, 0.6, 0.6), (1.0, 0.90, 0.76), 1.9),
            ((0.7, 0.0, 0.5), (0.6, 0.66, 0.85), 0.35),
            ((0.3, 0.3, -0.9), (1.0, 0.8, 0.55), 1.0),
            (0.14, 0.14, 0.17),
            (0.05, 0.045, 0.045),
            1.05,
        ),
        camera=Camera(eye=(0.5, -0.25, 3.6), target=(0.0, -0.48, 0.1), fov=31),
        background="shop",
    ),
}

PRESET_NAMES = tuple(PRESETS)


def get_preset(name: str) -> Preset:
    try:
        return PRESETS[name]
    except KeyError as exc:
        raise ValueError(f"unknown preset {name!r}; choose from {', '.join(PRESETS)}") from exc


class Scene:
    """A built preset: cloth panels plus props, advanced by fixed time steps."""

    def __init__(self, spec: RenderSpec) -> None:
        self.spec = spec
        self.preset = get_preset(spec.preset)
        self.panels, self.props = self.preset.build(spec)
        if spec.pin == "drape-arch":
            self._apply_drape()
        self.texture = self.preset.texture()
        self.time = 0.0

    def _apply_drape(self) -> None:
        """Drape mode: pin only the two top corners and lay a rounded beam under the cloth."""
        from loomcloth.physics import Collider

        for panel in self.panels:
            c = panel.cloth
            cols = panel.cols
            c.pinned[:] = False
            c.pinned[0] = c.active[0]
            c.pinned[cols - 1] = c.active[cols - 1]
            m = 1.0 / np.maximum(c.area * c.params.mass, 1e-6)
            m[c.pinned | ~c.active] = 0.0
            c.inv_mass = m
            top = c.rest[:cols]
            cx = float(top[:, 0].mean())
            width = float(top[:, 0].max() - top[:, 0].min())
            beam_y = float(top[:, 1].mean()) - 0.02
            c.colliders.append(
                Collider("cylinder", (cx, beam_y - 0.10, 0.0), radius=0.10, half=(width, 0.0, 0.0))
            )
            c.pos = c.rest.copy()
            c.prev = c.rest.copy()

    def step(self, dt: float) -> None:
        for p in self.panels:
            p.cloth.step(dt)
        self.time += dt

    def warm(self, seconds: float | None = None) -> None:
        t = self.preset.warmup if seconds is None else seconds
        for _ in range(int(round(t * 30))):
            self.step(1 / 30)

    def render(self, width: int | None = None, height: int | None = None) -> np.ndarray:
        from PIL import Image

        spec = self.spec
        w = width or spec.width
        h = height or spec.height
        ss = max(1, spec.supersample)
        rw, rh = w * ss, h * ss
        preset = self.preset
        lighting = preset.lighting
        if spec.light is not None:
            lighting = replace(lighting, intensity=float(spec.light))
        cam = preset.camera
        color = np.zeros((rh, rw, 3), np.float32)
        depth = np.full((rh, rw), np.inf)
        cover = np.zeros((rh, rw), bool)
        for panel in self.panels:
            c = panel.cloth
            p = c.pos
            n = vertex_normals(p, c.tris)
            ao = vertex_ao(p, n, panel.cols, panel.rows, c.active)
            uu, vv = np.meshgrid(np.linspace(0, 1, panel.cols), np.linspace(0, 1, panel.rows))
            u0, v0, u1, v1 = panel.uv_rect
            uv = np.stack([u0 + uu.ravel() * (u1 - u0), v0 + vv.ravel() * (v1 - v0)], 1)
            attrs = np.concatenate([n, uv, ao[:, None], p], 1).astype(np.float32)
            img, cov, zb = rasterize(p, c.tris, attrs, cam, rw, rh)
            col = shade(img, cov, cam, preset.material, lighting, self.texture, preset.aspect_uv)
            m = cov & (zb < depth)
            color[m] = col[m]
            depth[m] = zb[m]
            cover |= m
        for prop in self.props:
            attrs = np.concatenate([prop.nrm, prop.pos], 1).astype(np.float32)
            img, cov, zb = rasterize(prop.pos, prop.tris, attrs, cam, rw, rh)
            col = shade_prop(img, prop, cam, lighting)
            m = cov & (zb < depth)
            color[m] = col[m]
            depth[m] = zb[m]
            cover |= m
        out = background(preset.background, rw, rh)
        if preset.shadow > 0:
            out = drop_shadow(out, cover, rw, rh, preset.shadow)
        out[cover] = color[cover]
        if ss > 1:
            im = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
            return np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255.0
        return np.clip(out, 0, 1)


def drop_shadow(bg: np.ndarray, cover: np.ndarray, w: int, h: int, strength: float) -> np.ndarray:
    from PIL import Image, ImageFilter

    mask = Image.fromarray((cover * 255).astype(np.uint8))
    blur = mask.filter(ImageFilter.GaussianBlur(max(w, h) * 0.025))
    sh = np.asarray(blur, np.float32) / 255.0
    dx, dy = int(w * 0.018), int(h * 0.025)
    shifted = np.zeros_like(sh)
    shifted[dy:, dx:] = sh[: h - dy, : w - dx]
    return bg * (1 - strength * shifted[..., None] * 0.8)


def render_still(spec: RenderSpec, at: float | None = None) -> np.ndarray:
    sc = Scene(spec)
    sc.warm(at)
    return sc.render()


def iter_animation(spec: RenderSpec, loop: bool = True) -> Iterator[np.ndarray]:
    """Yield frames; with loop the head is crossfaded with frames past the end for a seamless loop."""
    sc = Scene(spec)
    sc.warm()
    n = spec.frames
    fade = min(n // 3, int(round(spec.fps * 0.6))) if loop else 0
    dt = 1.0 / spec.fps
    frames = []
    for _ in range(n):
        frames.append(sc.render())
        sc.step(dt)
    if fade > 0:
        for k in range(fade):
            extra = sc.render()
            sc.step(dt)
            a = (k + 1) / (fade + 1)
            frames[k] = (1 - a) * extra + a * frames[k]
    yield from frames
