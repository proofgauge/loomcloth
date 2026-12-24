"""Procedural fabric textures (printed dyes, woven colour variation) for each preset."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _grid(w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    return np.meshgrid(u, v)


def _noise(w: int, h: int, scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sw, sh = max(2, int(w / scale)), max(2, int(h / scale))
    small = rng.random((sh, sw)).astype(np.float32)
    im = Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255.0


def _fbm(w: int, h: int, seed: int, octaves: int = 4, base: float = 64.0) -> np.ndarray:
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * _noise(w, h, base / (2**o), seed + o * 17)
        tot += amp
        amp *= 0.5
    return out / tot


def _lerp(a: tuple[float, ...], b: tuple[float, ...], t: np.ndarray) -> np.ndarray:
    a_ = np.asarray(a, np.float32)
    b_ = np.asarray(b, np.float32)
    return a_ + (b_ - a_) * t[..., None]


def _fleur_mask(size: int) -> Image.Image:
    """A heraldic fleur-de-lis drawn from cubic Bezier outlines, supersampled."""
    SS = 4
    def bez(p0,p1,p2,p3,n=40):
        t=np.linspace(0,1,n)[:,None]
        p0,p1,p2,p3=[np.array(p,float) for p in (p0,p1,p2,p3)]
        return (1-t)**3*p0 + 3*(1-t)**2*t*p1 + 3*(1-t)*t**2*p2 + t**3*p3
    def fleur(size):
        S=size*SS
        im = Image.new("L", (S, S), 0)
        d = ImageDraw.Draw(im)
        cx=S/2
        def T(pts): return [(cx+x*S, (y+0.5)*S) for x,y in pts]
        # central petal
        right = np.vstack([
            bez((0.0,-0.46),(0.07,-0.36),(0.10,-0.22),(0.075,-0.08)),
            bez((0.075,-0.08),(0.06,-0.02),(0.045,0.02),(0.035,0.06)),
        ])
        left = right[::-1]*np.array([-1,1])
        d.polygon(T(np.vstack([right,left])), fill=255)
        # side petals: curl outward and down
        for sgn in (1,-1):
            outer = np.vstack([
                bez((0.03,-0.06),(0.10,-0.10),(0.24,-0.12),(0.31,-0.02)),
                bez((0.31,-0.02),(0.37,0.07),(0.33,0.20),(0.22,0.22)),
                bez((0.22,0.22),(0.15,0.23),(0.13,0.16),(0.18,0.13)),
            ])
            inner = np.vstack([
                bez((0.18,0.13),(0.25,0.15),(0.27,0.06),(0.22,0.02)),
                bez((0.22,0.02),(0.16,-0.02),(0.08,0.0),(0.035,0.06)),
            ])
            pts = np.vstack([outer, inner])
            pts[:, 0] *= sgn
            d.polygon(T(pts), fill=255)
        # band
        d.rounded_rectangle(T([(-0.13,0.065),(0.13,0.115)]), radius=S*0.01, fill=255)
        # lower tails
        for sgn in (1,-1):
            pts=np.vstack([
                bez((0.035,0.115),(0.04,0.20),(0.07,0.27),(0.15,0.31)),
                bez((0.15,0.31),(0.10,0.30),(0.06,0.30),(0.0,0.36)),
            ])
            inner = np.vstack([
                bez((0.0,0.36),(0.035,0.27),(0.02,0.19),(0.0,0.115)),
            ])
            poly=np.vstack([pts, inner])
            poly[:,0]*=sgn
            d.polygon(T(poly), fill=255)
        return im.resize((size,size), Image.LANCZOS)
    return fleur(size)


def royal_banner(w: int = 768, h: int = 1152) -> np.ndarray:
    u, v = _grid(w, h)
    dye = _fbm(w, h, 11, base=90)
    col = _lerp((0.36, 0.025, 0.045), (0.50, 0.045, 0.065), dye)
    # subtle vertical tone bands from the loom
    col *= (1.0 + 0.035 * np.sin(u * 2 * np.pi * 9.0))[..., None]
    img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    gold = (214, 170, 78)
    gold_d = (160, 118, 44)
    m = int(w * 0.055)
    bw = max(3, int(w * 0.018))
    d.rectangle([m, m, w - m, h - m], outline=gold, width=bw)
    d.rectangle([m + bw * 2, m + bw * 2, w - m - bw * 2, h - m - bw * 2], outline=gold_d, width=max(2, bw // 2))
    # corner diamonds
    for cx, cy in ((m, m), (w - m, m), (m, h - m), (w - m, h - m)):
        r = int(w * 0.03)
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=gold)
    # lion
    ls = int(w * 0.62)
    lion = _fleur_mask(ls)
    shadow = lion.filter(ImageFilter.GaussianBlur(ls * 0.012))
    ox, oy = (w - ls) // 2, int(h * 0.27)
    sh_col = Image.new("RGB", (ls, ls), (70, 10, 14))
    img.paste(sh_col, (ox + int(ls * 0.012), oy + int(ls * 0.016)), shadow)
    gtex = np.zeros((ls, ls, 3), np.float32)
    gy = np.linspace(0, 1, ls)[:, None]
    gtex[:] = _lerp((0.93, 0.78, 0.42), (0.70, 0.52, 0.20), np.broadcast_to(gy, (ls, ls)))
    img.paste(Image.fromarray((gtex * 255).astype(np.uint8)), (ox, oy), lion)
    # small gold stars
    for cx, cy in ((0.2, 0.15), (0.8, 0.15), (0.2, 0.86), (0.8, 0.86)):
        _star(d, cx * w, cy * h, w * 0.035, gold)
    return np.asarray(img, np.float32) / 255.0


def _star(d: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill: tuple[int, int, int]) -> None:
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.42
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=fill)


def silk_curtain(w: int = 1024, h: int = 1024) -> np.ndarray:
    u, v = _grid(w, h)
    dye = _fbm(w, h, 5, base=120)
    col = _lerp((0.86, 0.80, 0.69), (0.93, 0.88, 0.78), dye)
    # fine vertical silk threads: slight warm/cool alternation
    col *= (1 + 0.012 * np.sin(u * 2 * np.pi * 220))[..., None]
    # faint damask motif: ogee lattice
    og = np.sin(u * 2 * np.pi * 6) * np.sin(v * 2 * np.pi * 4.5) + 0.5 * np.cos(u * 2 * np.pi * 12 + v * 2 * np.pi * 9)
    motif = np.clip((og - 0.75) * 3, 0, 1)
    col = col * (1 - 0.05 * motif[..., None]) + np.asarray((0.80, 0.70, 0.52)) * 0.05 * motif[..., None]
    # embroidered hem band
    band = ((v > 0.93) & (v < 0.955)) | ((v > 0.965) & (v < 0.972))
    col[band] = col[band] * 0.6 + np.asarray((0.72, 0.58, 0.34)) * 0.4
    return np.clip(col, 0, 1)


def linen_sail(w: int = 1024, h: int = 1024) -> np.ndarray:
    u, v = _grid(w, h)
    dye = _fbm(w, h, 9, base=70)
    col = _lerp((0.74, 0.66, 0.50), (0.86, 0.79, 0.63), dye)
    # canvas panels with seams
    panels = 5
    pu = (u * panels) % 1.0
    seam = np.minimum(pu, 1 - pu) < 0.018
    stitch = seam & (np.sin(v * 2 * np.pi * 160) > 0)
    col[seam] *= 0.86
    col[stitch] *= 0.8
    # weathering streaks
    streak = _fbm(w, h, 21, base=200)
    col *= (0.94 + 0.08 * streak)[..., None]
    # bolt rope edge darkening
    edge = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))
    col *= (0.8 + 0.2 * np.clip(edge / 0.03, 0, 1))[..., None]
    # a simple painted mark
    img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    cx, cy, r = w * 0.55, h * 0.45, w * 0.13
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(120, 42, 36), width=int(w * 0.012))
    _star(d, cx, cy, r * 0.7, (128, 46, 38))
    return np.asarray(img, np.float32) / 255.0


def velvet_stage(w: int = 1024, h: int = 1024) -> np.ndarray:
    u, v = _grid(w, h)
    dye = _fbm(w, h, 3, base=140)
    col = _lerp((0.025, 0.13, 0.085), (0.045, 0.19, 0.12), dye)
    # gold embroidered border near the bottom hem and a valance line at top
    img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    gold = (196, 156, 70)
    for y0, t in ((0.90, 0.012), (0.925, 0.005), (0.06, 0.006)):
        d.rectangle([0, int(h * y0), w, int(h * (y0 + t))], fill=gold)
    # repeating gold tassels motif along the hem band
    for k in range(24):
        cx = (k + 0.5) / 24 * w
        cy = h * 0.955
        r = w * 0.008
        d.ellipse([cx - r, cy - r * 1.6, cx + r, cy + r * 1.6], fill=gold)
    return np.asarray(img, np.float32) / 255.0


def war_pennant(w: int = 1280, h: int = 640) -> np.ndarray:
    u, v = _grid(w, h)
    dye = _fbm(w, h, 13, base=80)
    # vertical bands: deep red, gold, black
    band = np.floor(u * 6).astype(int)
    palette = [(0.50, 0.04, 0.05), (0.78, 0.60, 0.22), (0.08, 0.07, 0.08), (0.50, 0.04, 0.05), (0.78, 0.60, 0.22), (0.08, 0.07, 0.08)]
    col = np.zeros((h, w, 3), np.float32)
    for i, c in enumerate(palette):
        col[band == i] = c
    col *= (0.88 + 0.2 * dye)[..., None]
    img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # hoist sleeve shading
    d.rectangle([0, 0, int(w * 0.035), h], fill=(40, 30, 26))
    _star(d, w * 0.25, h * 0.5, h * 0.2, (236, 214, 150))
    return np.asarray(img, np.float32) / 255.0


def indigo_noren(w: int = 1024, h: int = 768) -> np.ndarray:
    u, v = _grid(w, h)
    dye = _fbm(w, h, 7, base=60)
    col = _lerp((0.05, 0.09, 0.24), (0.10, 0.16, 0.36), dye)
    # uneven indigo dye mottling
    mott = _fbm(w, h, 31, base=18)
    col = col * (0.85 + 0.3 * mott)[..., None]
    img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    white = (226, 222, 208)
    cx, cy, r = w * 0.5, h * 0.52, h * 0.27
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=white)
    # kanji-like brush strokes inside the circle (abstract crest, not real text)
    ink = (22, 36, 84)
    sw = int(r * 0.16)
    d.line([(cx - r * 0.5, cy - r * 0.25), (cx + r * 0.5, cy - r * 0.25)], fill=ink, width=sw)
    d.line([(cx, cy - r * 0.55), (cx, cy + r * 0.55)], fill=ink, width=sw)
    d.line([(cx - r * 0.45, cy + r * 0.35), (cx + r * 0.45, cy + r * 0.35)], fill=ink, width=sw)
    # top hem band (the sleeve the rod passes through)
    d.rectangle([0, 0, w, int(h * 0.07)], fill=(30, 44, 96))
    return np.asarray(img, np.float32) / 255.0
