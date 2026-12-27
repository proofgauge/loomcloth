#!/usr/bin/env python3
"""Compute and validate constant-topology cloth caches in metres."""

import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import interior
import moving
import openair
from checks import Audit
from fabric import DEFAULTS, FABRICS, shot
from sequence import Writer
from weave import Scene


def generate(s, out):
    t0 = perf_counter()
    out = Path(out).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("Choose a new or empty output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    actor = moving.load(s) if s.key in ("curtain", "carry") else None
    fn = next(getattr(mod, s.key) for mod in [interior, openair, moving] if hasattr(mod, s.key))
    check = Audit()
    rows = []
    with TemporaryDirectory(prefix=".loom-", dir=out.parent) as temp:
        path = Path(temp) / "clip"
        path.mkdir()
        for i in range(s.count):
            scene = Scene()
            view = fn(scene, s, i, actor)
            if not i:
                writer = Writer(path, scene, s.count)
            row = check.step(scene, i)
            if any(row[k] for k in ["self_hits", "object_hits", "floor_hits", "jump"]):
                check.step(scene, i, True)
                raise ValueError(f"{s.key} invalid frame {i} or midpoint {i - 1}: {row}")
            rows.append(row)
            writer.write(scene, view, i)
        writer.close()
        rest = max(r["travel_mm"] for r in rows[-5:])
        if s.key in {"drop", "bed", "table", "sail"} and rest > 0.02:
            raise ValueError(f"cloth has not settled ({rest} mm/frame)")
        with (path / "checks.csv").open("w") as f:
            d = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            d.writeheader()
            d.writerows(rows)
        meta = {
            "key": s.key,
            "size_m": s.size,
            "weight": s.mat.key,
            "wind": s.wind,
            "seed": s.seed,
            "seconds": s.count / 24,
            "fps": 24,
            "frames": s.count,
            "units": "m",
            "up": "Y",
            "forward": "Z",
            "parts": writer.layout,
            "elapsed_s": round(perf_counter() - t0, 3),
            "last_five_max_mm": rest,
            "vertices": writer.vertex.shape[1],
        }
        (path / "info.json").write_text(json.dumps(meta, indent=2) + "\n")
        path.rename(out)
    print(
        s.key,
        meta["frames"],
        "checked in",
        meta["elapsed_s"],
        "s;",
        meta["vertices"],
        "vertices;",
        rest,
        "mm last five",
    )
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=DEFAULTS)
    p.add_argument("output", type=Path)
    p.add_argument("--size", type=float, nargs=2, metavar=("WIDTH", "LENGTH"))
    p.add_argument("--weight", choices=FABRICS)
    p.add_argument("--wind", type=float, default=0.53)
    p.add_argument("--seconds", type=float, default=4)
    p.add_argument("--seed", type=int, default=2)
    args = p.parse_args()
    generate(
        shot(args.action, args.size, args.weight, args.wind, args.seed, args.seconds), args.output
    )


if __name__ == "__main__":
    main()
