"""Proof sheet: a 3x2 showcase of all six fabric presets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from loomcloth.scene import PRESET_NAMES, PRESETS, RenderSpec, Scene

_FONT_DIRS = [Path("/usr/share/fonts/truetype"), Path("/usr/share/fonts"), Path("/Library/Fonts")]


def load_font(size: int, bold: bool = False, serif: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = []
    if serif:
        names += ["Cinzel/Cinzel-Regular.ttf", "Cinzel[wght].ttf"]
        names += ["DejaVuSerif-Bold.ttf"] if bold else ["DejaVuSerif.ttf"]
    names += ["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSans.ttf"]
    for d in _FONT_DIRS:
        if not d.exists():
            continue
        for n in names:
            hits = list(d.rglob(n))
            if hits:
                try:
                    return ImageFont.truetype(str(hits[0]), size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _find_variable(name: str) -> Path | None:
    for d in _FONT_DIRS:
        if d.exists():
            hits = sorted(d.rglob(name))
            if hits:
                return hits[0]
    return None


def display_font(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    p = _find_variable("Cinzel-VariableFont_wght.ttf")
    if p is not None:
        try:
            f = ImageFont.truetype(str(p), size)
            f.set_variation_by_name(weight)
            return f
        except (OSError, ValueError):
            pass
    return load_font(size, bold=True)


def _tracked(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font, fill, tracking: float, center=True):
    widths = [draw.textlength(ch, font=font) for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    x = xy[0] - total / 2 if center else xy[0]
    for ch, w in zip(text, widths, strict=True):
        draw.text((x, xy[1]), ch, font=font, fill=fill)
        x += w + tracking


def render_sheet(
    output: str | Path = "docs/proof-sheet.png",
    cell_width: int = 640,
    cell_height: int = 500,
    at: dict[str, float] | None = None,
) -> Path:
    cols, rows = 3, 2
    margin, gap = 44, 30
    header, caption, footer = 150, 78, 54
    W = margin * 2 + cols * cell_width + (cols - 1) * gap
    H = header + rows * (cell_height + caption) + (rows - 1) * gap + footer
    canvas = Image.new("RGB", (W, H), (14, 12, 11))
    # subtle vignette on the canvas
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.sqrt(((xx / W - 0.5) * 1.2) ** 2 + (yy / H - 0.5) ** 2)
    arr = np.asarray(canvas, np.float32) / 255.0
    arr *= (1.15 - 0.5 * np.clip(r, 0, 1))[..., None]
    canvas = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)
    gold = (214, 176, 104)
    ivory = (236, 228, 212)
    muted = (150, 140, 126)
    _tracked(draw, (W / 2, 40), "LOOMCLOTH", display_font(58), ivory, 14)
    _tracked(draw, (W / 2, 112), "SIX PROCEDURAL FABRICS  ·  XPBD CLOTH IN WIND", load_font(19), gold, 5)
    at = at or {}
    for i, name in enumerate(PRESET_NAMES):
        preset = PRESETS[name]
        spec = RenderSpec(preset=name, width=cell_width, height=cell_height, supersample=2)
        sc = Scene(spec)
        sc.warm(at.get(name))
        frame = sc.render()
        cell = Image.fromarray((np.clip(frame, 0, 1) * 255 + 0.5).astype(np.uint8))
        cx = margin + (i % cols) * (cell_width + gap)
        cy = header + (i // cols) * (cell_height + caption + gap)
        canvas.paste(cell, (cx, cy))
        draw.rectangle([cx - 1, cy - 1, cx + cell_width, cy + cell_height], outline=(70, 58, 40), width=1)
        ty = cy + cell_height + 14
        draw.text((cx + 2, ty - 2), f"0{i + 1}", font=display_font(26), fill=gold)
        draw.text((cx + 52, ty), preset.title.upper(), font=display_font(24), fill=ivory)
        draw.text((cx + 52, ty + 34), preset.subtitle, font=load_font(16, serif=False), fill=muted)
        label = f"pin: {preset.pin}"
        lw = draw.textlength(label, font=load_font(15, serif=False))
        draw.text((cx + cell_width - lw - 2, ty + 6), label, font=load_font(15, serif=False), fill=(170, 140, 90))
    _tracked(
        draw,
        (W / 2, H - footer + 14),
        "PROOFGAUGE  ·  PROCEDURAL CLOTH, SILK & BANNER PHYSICS  ·  CPU ONLY",
        load_font(14),
        (120, 108, 92),
        4,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return output


def _demo_frames(args: tuple[str, int, int, float, float, int]) -> list[np.ndarray]:
    """Warm up one preset and return its seamless-loop frames for the demo montage."""
    name, width, height, fps, duration, supersample = args
    sc = Scene(RenderSpec(preset=name, width=width, height=height, fps=fps, duration=duration,
                          supersample=supersample))
    sc.warm()
    n = int(round(duration * fps))
    fade = min(n // 3, int(round(fps * 0.6)))
    frames = []
    for _ in range(n + fade):
        frames.append(sc.render())
        sc.step(1.0 / fps)
    for k in range(fade):
        a = (k + 1) / (fade + 1)
        frames[k] = (1 - a) * frames[n + k] + a * frames[k]
    return frames[:n]


def render_demo(output: str | Path = "docs/demo.gif", width: int = 360, height: int = 270, fps: float = 15.0,
                duration: float = 3.0, supersample: int = 1, workers: int | None = None) -> Path:
    """Animated demo: the six presets animate side by side in a 3x2 montage."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    from loomcloth.export import write_animation

    jobs = [(name, width, height, fps, duration, supersample) for name in PRESET_NAMES]
    if workers is None:
        workers = max(1, min(len(jobs), (os.cpu_count() or 1) // 2 or 1))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            per_scene = list(pool.map(_demo_frames, jobs))
    else:
        per_scene = [_demo_frames(j) for j in jobs]
    n = len(per_scene[0])
    gap = 8
    label_h = 34
    W = 3 * width + 4 * gap
    H = 2 * (height + label_h) + 3 * gap
    font = load_font(18)
    montage = []
    for f in range(n):
        canvas = Image.new("RGB", (W, H), (14, 12, 11))
        d = ImageDraw.Draw(canvas)
        for i, frames in enumerate(per_scene):
            x = gap + (i % 3) * (width + gap)
            y = gap + (i // 3) * (height + label_h + gap)
            canvas.paste(Image.fromarray((np.clip(frames[f], 0, 1) * 255 + 0.5).astype(np.uint8)), (x, y))
            title = PRESETS[PRESET_NAMES[i]].title.upper()
            tw = d.textlength(title, font=font)
            d.text((x + (width - tw) / 2, y + height + 7), title, font=font, fill=(214, 176, 104))
        montage.append(np.asarray(canvas, np.float32) / 255.0)
    return write_animation(montage, output, fps, "gif")
