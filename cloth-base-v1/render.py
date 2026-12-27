"""Offline H.264 previews and macroscopic detail from verified vertex sequences."""

import argparse
import os
import subprocess
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from display import image
from sequence import Track

# take, component, u, v, vertical span in metres, azimuth in degrees, tilt in radians
DETAIL = {
    "drop": (0.058, "falling-linen", 0.749, 0.976, 0.265, 8, 0.01),
    "table": (0.985, "turn-and-roll", 0.514, 0.982, 0.54, -17, 0.284),
    "curtain": (0.02, "divider1", 0.325, 0.044, 0.315, 34, 0.055),
    "tent": (0.337, "hair-roof", 0.042, 0.951, 0.424, -33, 0.367),
    "sail": (0.958, "square-course", 0.74, 0.471, 0.754, 38, -0.087),
    "bed": (0.857, "wool-throw", 0.693, 0.803, 0.221, -19, 0.445),
    "wash": (0.257, "air-0", 0.353, 0.989, 0.153, -14, 0.05),
    "carry": (0.68, "forearm", 0.511, 0.497, 0.272, -29, 0.296),
}


def plate(track, i=None, zoom=True, width=1280):
    key = track.meta["key"]
    t, name, u, v, size, yaw, tilt = DETAIL[key]
    at = round(t * (len(track) - 1)) if i is None else i
    scene, view = track.frame(at)
    if zoom:
        item = next(x for x in scene.parts if x.name == name)
        uv = item.uv[:, :2]
        idx = np.argmin(np.sum((uv / uv.max(0) - [u, v]) ** 2, axis=1))
        view = (item.p[idx], size, yaw, tilt)
    return image(scene, view, key, width, round(width * (0.625 if zoom else 0.5625)), 1)


def video(path, out, width=864, quality=2, crf=17):
    track = Track(path)
    key = track.meta["key"]
    height = width * 9 // 16
    if width % 32:
        raise ValueError("choose a multiple of 32")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    t0 = time.perf_counter()
    args = [
        "ffmpeg",
        "-n",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-filter_threads",
        "1",
        "-an",
        "-threads",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        for i in range(len(track)):
            scene, view = track.frame(i)
            im = image(scene, view, key, width, height, quality)
            enc.stdin.write(im.tobytes())
            if i % 24 == 0:
                print(key, i, round(time.perf_counter() - t0, 2), flush=True)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("video encoder")
    print("encoded", key, out.stat().st_size, round(time.perf_counter() - t0, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frame", type=int)
    p.add_argument("--detail", action="store_true")
    p.add_argument("--width", type=int)
    p.add_argument("--quality", type=int, choices=(0, 1, 2), default=2)
    p.add_argument("--crf", type=int, default=17)
    a = p.parse_args()
    if a.frame is not None or a.detail:
        if a.output.exists():
            raise FileExistsError(a.output)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        plate(Track(a.source), a.frame, a.detail, a.width or 1280).save(
            a.output, quality=94, subsampling=0
        )
    else:
        video(a.source, a.output, a.width or 864, a.quality, a.crf)
