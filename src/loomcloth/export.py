"""Frame encoding: PNG stills, GIF and MP4 (via ffmpeg)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

FORMATS = ("png", "gif", "mp4")


def to_uint8(frame: np.ndarray) -> np.ndarray:
    return (np.clip(frame, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_png(frame: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(frame)).save(path)
    return path


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _require_ffmpeg() -> None:
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg was not found on PATH; install ffmpeg for GIF/MP4 output")


def infer_format(path: str | Path, fmt: str | None = None) -> str:
    if fmt:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}; choose from {', '.join(FORMATS)}")
        return fmt
    ext = Path(path).suffix.lower().lstrip(".")
    if ext in ("jpg", "jpeg"):
        return "png"
    if ext not in FORMATS:
        raise ValueError(f"cannot infer format from {path!r}; pass --format png|gif|mp4")
    return ext


def write_animation(frames: Iterable[np.ndarray], path: str | Path, fps: float, fmt: str) -> Path:
    _require_ffmpeg()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="loomcloth-") as tmp:
        seq = Path(tmp)
        count = 0
        for i, fr in enumerate(frames):
            Image.fromarray(to_uint8(fr)).save(seq / f"frame_{i:05d}.png")
            count += 1
        if count == 0:
            raise ValueError("no frames to encode")
        src = str(seq / "frame_%05d.png")
        if fmt == "mp4":
            cmd = [
                "ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", src,
                "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(path),
            ]
        elif fmt == "gif":
            vf = "split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle"
            cmd = [
                "ffmpeg", "-v", "error", "-y", "-framerate", f"{fps}", "-i", src,
                "-vf", vf, "-loop", "0", str(path),
            ]
        else:
            raise ValueError(f"write_animation supports gif/mp4, got {fmt!r}")
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')[:400]}")
    return path
