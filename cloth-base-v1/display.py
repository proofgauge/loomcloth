"""Draw exactly the stored triangles. Use Y up and a vertical orthographic span."""

import ctypes as ct
from pathlib import Path

import numpy as np
from numpy import cos, sin
from PIL import Image

lib = ct.CDLL(str(Path(__file__).with_name("light.so")))
ptr = ct.c_void_p
lib.render.argtypes = (
    [ct.c_int] * 2
    + [ct.c_float] * 3
    + [ct.c_int] * 2
    + [ptr, ptr, ct.c_int, ptr, ptr, ptr, ptr, ct.c_int, ct.c_float]
)
lib.render.restype = None


def image(scene, view, key, width=864, height=486, quality=0):
    at, size, yaw, t = view
    p = []
    c = []
    f = []
    a = []
    m = []
    n = 0
    for item in scene.parts:
        p.append(item.p)
        c.append(item.dye)
        f.append(item.f + n)
        n += len(item.p)
        a.append(item.uv[item.f])
        m.append(item.mat)
    v = np.deg2rad(yaw)
    cam = np.array(
        [
            [cos(v), 0, -sin(v)],
            [-sin(v) * sin(t), cos(t), -cos(v) * sin(t)],
            [sin(v) * cos(t), sin(t), cos(v) * cos(t)],
        ]
    )
    x = np.ascontiguousarray((np.concatenate(p) - at) @ cam.T, "f")
    color, f, uv, mat = [
        np.ascontiguousarray(np.concatenate(arr), k)
        for arr, k in zip((c, f, a, m), ("f", "i", "f", "i"))
    ]
    out = np.empty((height, width, 3), "u1")
    mode = 2 if key == "sail" else 1 if key in ("tent", "wash") else 0
    lib.render(
        width,
        height,
        size,
        at[1],
        t,
        quality,
        len(x),
        x.ctypes.data,
        color.ctypes.data,
        len(f),
        f.ctypes.data,
        uv.ctypes.data,
        mat.ctypes.data,
        out.ctypes.data,
        mode,
        v,
    )
    return Image.fromarray(out)
