"""Re-open every cached study, compare the geometry checks and collect timings."""

import csv
import sys
from pathlib import Path

import numpy as np

from fabric import DEFAULTS, FABRICS
from sequence import Track, inspect


def gather(paths, folder):
    rows = []
    frames = []
    folder.mkdir(exist_ok=True, parents=True)
    found = set()
    for path in paths:
        t = Track(path)
        meta = t.meta
        key = meta["key"]
        name = (
            "drop-5s"
            if meta["frames"] == 120
            else ("drop-" + meta["weight"] if key == "drop" and meta["weight"] != "linen" else key)
        )
        if name in found:
            raise ValueError("duplicate " + name)
        found.add(name)
        inspect(path)
        with (path / "checks.csv").open() as f:
            r = list(csv.DictReader(f))
        for sample in r:
            frames.append({"study": name, **sample})
        data = {
            "study": name,
            "fabric": meta["weight"],
            "frames": len(t),
            "vertices": meta["vertices"],
            "elapsed_s": meta["elapsed_s"],
        }
        for k in ("self_hits", "object_hits", "floor_hits", "jump"):
            data[k] = sum(int(x[k]) for x in r)
        for k in ("reversal_mm", "midpoint_mm"):
            data[k] = max(float(x[k]) for x in r)
        data["floor_mm"] = min(float(x["min_y_mm"]) for x in r)
        data["end_mm"] = meta["last_five_max_mm"]
        if len(t) not in (96, 120) or data["elapsed_s"] > 600:
            raise ValueError(data)
        if key == "wash":
            for j in [0, 1]:
                p, _, uv = t.part(f"air-{j}")
                idx = np.argmin(np.linalg.norm(uv[:, :2] - [0.525, 1.05], axis=1))
                data[f"hem{j}_mm"] = round(float(np.ptp(p[:, idx, 2])) * 1000, 3)
        rows.append(data)
    assert found == set(DEFAULTS) | {"drop-5s"} | {"drop-" + k for k in FABRICS if k != "linen"}
    for f, table in [("summary", rows), ("all-frames", frames)]:
        with (folder / (f + ".csv")).open("w") as dest:
            fields = list(dict.fromkeys(k for item in table for k in item))
            writer = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    gather(list(map(Path, sys.argv[2:])), Path(sys.argv[1]))
