"""Test the exact diagonal (0,2) used by the preview rasterizer."""

import ctypes as ct
from pathlib import Path

import numpy as np

lib = ct.CDLL(str(Path(__file__).with_name("contact.so")))
ptr = ct.c_void_p
lib.make_tree.argtypes = (ct.c_int, ptr)
lib.make_tree.restype = ptr
lib.release.argtypes = (ptr,)
lib.release.restype = None
lib.refit.argtypes = (ptr, ptr)
lib.refit.restype = None
lib.audit.argtypes = (ptr, ptr, ptr, ct.c_int)
lib.audit.restype = ct.c_int


def triangles(faces):
    faces = np.asarray(faces)
    if (
        faces.ndim != 2
        or len(faces) == 0
        or faces.shape[1] not in (3, 4)
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() > np.iinfo(np.int32).max
    ):
        raise ValueError("expected indexed triangles or quads")
    if faces.shape[1] == 3:
        return np.ascontiguousarray(faces, np.int32)
    return np.ascontiguousarray(faces[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3), np.int32)


class Surface:
    def __init__(self, faces):
        self.tree = None
        self.v = None
        self.faces = triangles(faces).copy()
        self.max_index = self.faces.max()
        self.tree = lib.make_tree(len(self.faces), self.faces.ctypes.data)

    def update(self, points):
        v = np.ascontiguousarray(points, np.float32)
        if v.shape[1:] != (3,) or len(v) <= self.max_index or not np.isfinite(v).all():
            raise ValueError("bad vertices")
        self.v = v
        lib.refit(self.tree, self.v.ctypes.data)
        return self

    def hits(self, other, cap=0):
        if self.v is None or other.v is None:
            raise ValueError("update both meshes first")
        ids = np.empty((cap, 2), np.int32)
        n = lib.audit(self.tree, other.tree, ids.ctypes.data, cap)
        return n, ids[:n]

    def __del__(self):
        if self.tree:
            lib.release(self.tree)
