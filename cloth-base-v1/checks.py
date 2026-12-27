"""Audit the actual indexed triangle sets including all hems and loose threads."""

from collections import deque

import numpy as np

from check import Surface


class Audit:
    def __init__(self):
        self.trees = {}
        self.history = deque(maxlen=3)
        self.parts = {}

    def step(self, scene, i, verbose=False):
        rows = {}
        for p in scene.parts:
            if p.name in rows:
                raise ValueError("duplicate part " + p.name)
            if p.name not in self.trees:
                if i != 0:
                    raise ValueError("late addition")
                self.trees[p.name] = Surface(p.f)
                self.parts[p.name] = p
            tree = self.trees[p.name]
            if not np.array_equal(tree.faces, p.f):
                raise ValueError("face order")
            if self.parts[p.name].p.shape != p.p.shape:
                raise ValueError("point order")
            rows[p.name] = tree.update(p.p)
        if len(self.trees) != len(rows):
            raise ValueError("lost part")
        self.history.append({p.name: p.p for p in scene.parts if p.cloth})
        hits = 0
        other = 0
        floor = 0
        lo = 1e8
        pairs = []
        for j, a in enumerate(scene.parts):
            if not a.cloth:
                continue
            lo = min(lo, float(a.p[:, 1].min()))
            floor += np.count_nonzero(a.p[:, 1] < 0)
            for k, b in enumerate(scene.parts):
                if b.cloth and k > j:
                    continue
                num, t = rows[a.name].hits(rows[b.name], 4 if verbose else 0)
                if not num:
                    continue
                if a.cloth and b.cloth:
                    hits += num
                else:
                    other += num
                pairs.append((a.name, b.name, num))
                if verbose:
                    print(
                        i, a.name, b.name, num, t[0], a.p[a.f[t[0, 0]]].mean(0).round(4), flush=True
                    )
        bow = rev = 0.0
        peak = ""
        if len(self.history) == 3:
            p, q, r = self.history
            for k in q:
                a = q[k] - p[k]
                b = r[k] - q[k]
                norm = lambda x: np.sqrt(np.einsum("ij,ij->i", x, x))
                curve = 0.5 * np.max(norm(b - a))
                if curve > bow:
                    peak = k
                rev = max(rev, 0.5 * np.max(norm(a) + norm(b) - norm(r[k] - p[k])))
                bow = max(bow, curve)
        delta = 0.0
        if len(self.history) >= 2:
            p, q = list(self.history)[-2:]
            delta = max(np.linalg.norm(q[k] - p[k], axis=1).max() for k in q)
        if verbose and (rev > 0.03 or bow > 0.065):
            print("jump", i - 1, peak, rev, bow, flush=True)
        return {
            "frame": i,
            "self_hits": hits,
            "object_hits": other,
            "floor_hits": int(floor),
            "min_y_mm": round(lo * 1000, 5),
            "reversal_mm": round(float(rev) * 1000, 5),
            "midpoint_mm": round(float(bow) * 1000, 5),
            "travel_mm": round(float(delta) * 1000, 5),
            "jump": int(rev > 0.03 or bow > 0.065),
        }
