"""Read by frame or component without loading the complete vertex sequence."""

import json
from pathlib import Path

import numpy as np

from weave import Part, Scene


class Writer:
    def __init__(self, path, sample, count):
        self.path = path
        self.parts = sample.parts
        n = sum(len(p.p) for p in self.parts)
        self.vertex = np.lib.format.open_memmap(
            path / "vertices.npy", "w+", "<f4", shape=(count, n, 3)
        )
        data = {}
        for j, p in enumerate(self.parts):
            for attr in ["f", "uv", "dye", "mat"]:
                data[f"{attr}{j}"] = getattr(p, attr)
        np.savez(path / "mesh.npz", **data)
        self.layout = []
        start = 0
        for p in self.parts:
            self.layout.append(
                {"name": p.name, "cloth": p.cloth, "start": start, "stop": start + len(p.p)}
            )
            start += len(p.p)
        self.views = []

    def write(self, scene, view, i):
        if len(scene.parts) != len(self.layout):
            raise ValueError("lost part")
        for p, base, k in zip(scene.parts, self.parts, self.layout):
            if p.name != k["name"] or not np.array_equal(p.f, base.f):
                raise ValueError(f"Vertex order changed at frame {i}")
            self.vertex[i, k["start"] : k["stop"]] = p.p
        self.views.append(view)

    def close(self):
        self.vertex.flush()
        np.save(
            self.path / "view.npy", np.array([[*t, s, a, b] for t, s, a, b in self.views], "<f8")
        )


class Track:
    def __init__(self, path):
        self.root = Path(path)
        self.meta = json.loads((self.root / "info.json").read_text())
        self.layout = self.meta["parts"]
        self.vertex = np.load(self.root / "vertices.npy", mmap_mode="r", allow_pickle=False)
        self.view = np.load(self.root / "view.npy", allow_pickle=False)
        with np.load(self.root / "mesh.npz", allow_pickle=False) as data:
            self.static = [
                tuple(data[f"{a}{j}"] for a in ("f", "uv", "dye", "mat"))
                for j in range(len(self.layout))
            ]
        if self.vertex.shape != (self.meta["frames"], self.layout[-1]["stop"], 3) or len(
            self.view
        ) != len(self.vertex):
            raise ValueError("bad cache layout")

    def part(self, name):
        for k, (faces, uv, *_) in zip(self.layout, self.static):
            if k["name"] == name:
                return self.vertex[:, k["start"] : k["stop"]], faces, uv
        raise KeyError(name)

    def frame(self, i):
        v = self.view[i]
        scene = Scene()
        for item, (f, uv, dye, mat) in zip(self.layout, self.static):
            p = self.vertex[i, item["start"] : item["stop"]]
            scene.parts.append(Part(item["name"], p, f, uv, dye, mat, item["cloth"]))
        return scene, (v[:3], *v[3:])

    def __len__(self):
        return len(self.vertex)


def inspect(root):
    import csv

    from checks import Audit

    track = Track(root)
    with (track.root / "checks.csv").open() as f:
        old = list(csv.DictReader(f))
    if len(track) != len(old):
        raise ValueError("check length")
    check = Audit()
    for i in range(len(track)):
        sample, _ = track.frame(i)
        row = check.step(sample, i)
        if any(float(old[i][k]) != v for k, v in row.items()):
            raise ValueError(f"check mismatch at {i}")
        if any(row[k] for k in ("self_hits", "object_hits", "floor_hits", "jump")):
            raise ValueError(f"geometry failed at {i}")
    print("Rechecked", len(track), "frames,", track.meta["key"])


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        inspect(name)
