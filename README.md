# loomcloth

**Procedural cloth, silk and banner physics renderer** — a CPU-only Python toolkit that simulates fabric with a vectorized NumPy XPBD solver and renders it with smooth per-vertex normals, soft Blinn-Phong lighting, velvet sheen and subsurface translucency. Six curated fabric presets, PNG/GIF/MP4 export and a local dark-mode studio UI.

![loomcloth demo: six fabric presets animating in the wind](docs/demo.gif)

---

## Proof Sheet

All six fabric presets after warm-up, showing soft billowing folds and lighting.

![loomcloth proof sheet: royal banner, silk curtain, linen sail, velvet stage, war pennant, indigo noren](docs/proof-sheet.png)

---

## Fabric Presets

| # | Preset | Pinning | Look |
| --- | --- | --- | --- |
| 01 | `royal-banner` | top edge | crimson and gold heraldic banner with fleur-de-lis, billowing in a steady wind on a brass rod |
| 02 | `silk-curtain` | top edge | ivory translucent silk drapery with gathered pleats, swaying in a breeze |
| 03 | `linen-sail` | four corners | warm canvas sail with panel seams, catching strong gusts against sea and sky |
| 04 | `velvet-stage` | top edge | deep emerald theatrical velvet with pleated folds and rich retro-reflective sheen |
| 05 | `war-pennant` | left edge | tapered medieval swallowtail pennant snapping in turbulent wind |
| 06 | `indigo-noren` | top edge | split Japanese shop-curtain panels that sway independently |

## Features

- **XPBD cloth solver**: structural, shear and bending distance constraints solved in conflict-free coloured batches, with configurable stiffness, damping, gravity and mass.
- **Wind**: base flow modulated by travelling gusts plus a divergence-free curl-noise swirl; aerodynamic force acts along the cloth normal.
- **Pinning modes**: `top-edge` (curtain), `left-edge` (flag/banner), `two-corner` (tapestry), `drape-arch` (two corners over a rounded beam), `corners4` (sail) and `free`.
- **Shading**: smooth 3D vertex normals, perspective-correct rasterization, z-buffer, 2× supersampling, Blinn-Phong specular, velvet sheen, backlit translucency, fold occlusion, procedural fabric prints, rods, poles and finials, soft drop shadows.
- **Output**: PNG stills, looping GIF and H.264 MP4 (via ffmpeg). Animations are crossfaded into a seamless loop by default.
- **Pure CPU**: NumPy + Pillow for simulation and pixels, ffmpeg for encoding. No GPU, no network.

## Installation

```bash
pip install -e .
# with dev tools (pytest, ruff):
pip install -e ".[dev]"
```

Requires Python 3.11+. Install `ffmpeg` on `PATH` for GIF/MP4 output.

## Quick Start

```bash
# Royal banner, 3 s looping MP4 at 960x720
loomcloth render -p royal-banner -o banner.mp4

# Gusty pennant as a GIF
loomcloth render -p war-pennant -o pennant.gif --turbulence 1.0 --wind-speed 1.3

# Still frame at simulation time 3.5 s
loomcloth render -p silk-curtain -o silk.png --time 3.5 --resolution 1280x960

# Draped tapestry over a beam
loomcloth render -p royal-banner -o drape.png --pin drape-arch

# Proof sheet and demo montage
loomcloth sheet -o docs/proof-sheet.png
loomcloth demo -o docs/demo.gif

# Interactive studio
loomcloth studio --open
```

## CLI Reference

```
loomcloth render [-p PRESET] [-o OUTPUT] [-f png|gif|mp4] [--wind-speed X] [--turbulence X]
                 [--gravity G] [--stiffness S] [--light L] [--pin MODE] [--duration SEC]
                 [--fps FPS] [--resolution WxH] [--time SEC] [--seed N] [--no-loop]
                 [--supersample 1|2|3] [--json]
loomcloth sheet  [-o docs/proof-sheet.png] [--cell-width 640] [--cell-height 500]
loomcloth demo   [-o docs/demo.gif] [--fps 15] [--duration 3]
loomcloth studio [--host 127.0.0.1] [--port 8765] [--open]
loomcloth list
```

| Option | Default | Notes |
| --- | --- | --- |
| `-p, --preset` | `royal-banner` | one of the six fabric presets |
| `-f, --format` | inferred from extension | `png`, `gif`, `mp4` |
| `--wind-speed` | preset | multiplier on the preset wind (1.0 = default) |
| `--turbulence` | preset | 0 = steady wind, 1+ = gusty curl-noise wind |
| `--gravity` | preset | m/s² |
| `--stiffness` | preset | 0..1, higher = crisper folds (bending/shear) |
| `--light` | 1.0 | lighting intensity multiplier |
| `--pin` | preset | `top-edge`, `left-edge`, `two-corner`, `drape-arch`, `corners4`, `free` |
| `--duration` / `--fps` | `3.0` / `24` | animation length and frame rate |
| `--resolution` | `960x720` | output size |
| `--time` | preset warm-up | simulation time of a PNG still |

## Python API

```python
from loomcloth import RenderSpec, render_still, iter_animation
from loomcloth.export import save_png, write_animation

spec = RenderSpec(
    preset="war-pennant",
    width=1280,
    height=720,
    fps=24,
    duration=4.0,
    wind_speed=1.2,
    turbulence=0.9,
)

still = render_still(spec)                  # float32 RGB frame in [0, 1]
save_png(still, "pennant.png")

write_animation(iter_animation(spec), "pennant.mp4", spec.fps, "mp4")
```

For custom cloth, use the solver directly:

```python
import numpy as np
from loomcloth import Cloth, ClothParams, pin_mask

cols, rows = 40, 56
u, v = np.meshgrid(np.linspace(-0.6, 0.6, cols), np.linspace(0, -1.5, rows))
rest = np.stack([u.ravel(), v.ravel(), np.zeros(u.size)], 1)
cloth = Cloth(rest, cols, rows, ClothParams(wind=(1.0, 0, 2.0)), pinned=pin_mask(cols, rows, "top-edge"))
for _ in range(90):
    cloth.step(1 / 30)
normals = cloth.vertex_normals()
```

## loomcloth studio

`loomcloth studio --open` starts a local dark-mode web UI (Python standard library `http.server`, bound to `127.0.0.1`):

- preset picker for all six fabrics
- wind speed, turbulence, stiffness, gravity and lighting sliders, plus a pinning-mode selector
- live frame preview with play, reset and a time scrubber
- export of GIF, MP4 and PNG at selectable resolution, FPS and duration

## Development

```bash
ruff check .
pytest
```

## License

MIT License — Copyright (c) 2026 proofgauge.
