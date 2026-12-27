"""Small regression tests. Use sequence.py on a full set for frame-by-frame audits."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import interior
import openair
from checks import Audit
from fabric import FABRICS, shot
from sequence import Track, Writer
from weave import Scene


class Tests(unittest.TestCase):
    def test_fail_on_crossing(self):
        a = np.array([[0, 1.0, 0], [1, 1.0, 0], [0, 2.0, 0]])
        cross = np.array([[0.2, 1.2, -0.5], [0.2, 1.2, 0.5], [0.6, 1.2, 0.0]])
        f = np.array([[0, 1, 2]])
        p = Scene()
        p.add("cloth", np.vstack((a, cross)), np.vstack([f, f + 3]), "ffffff", cloth=True)
        p.add("beam", cross, f, "181818")
        r = Audit().step(p, 0)
        self.assertGreater(r["self_hits"], 0)
        self.assertGreater(r["object_hits"], 0)

    def test_coplanar(self):
        a = np.array([[0, 1.0, 0], [1, 1.0, 0], [0, 2.0, 0]])
        p = Scene()
        p.add(
            "cloth",
            np.vstack((a, a + [0.31, 0.15, 0])),
            np.array([[0, 1, 2], [3, 4, 5]]),
            "888888",
            cloth=True,
        )
        self.assertEqual(Audit().step(p, 0)["self_hits"], 1)

    def test_jump_and_floor(self):
        check = Audit()
        for i, k in enumerate([0.0, -0.31, 0.0]):
            g = Scene()
            g.add(
                "fold",
                np.array([[0.0, 0.01 + k, 0], [0.2, 0.01 + k, 0], [0, 0.13 + k, 0.1]]),
                np.array([[0, 1, 2]]),
                "555555",
                cloth=True,
            )
            a = check.step(g, i)
            self.assertEqual(a["floor_hits"] > 0, i == 1)
            self.assertEqual(a["jump"], int(i == 2))

    def test_motion(self):
        z = shot("wash")
        low = []
        high = []
        for i in range(0, z.count, 5):
            g = Scene()
            openair.wash(g, z, i)
            cloths = [x for x in g.parts if x.cloth]
            for l, c in zip([low, high], cloths):
                idx = np.argmin(np.linalg.norm(c.uv[:, :2] - [0.525, 1.05], axis=1))
                l.append(c.p[idx, 2])
        self.assertGreater(np.ptp(low), 2.3 * np.ptp(high))

    def test_quiet(self):
        for name in ("table", "drop", "sail", "bed"):
            s = shot(name)
            fn = getattr(interior, name, None) or getattr(openair, name)
            a = Scene()
            b = Scene()
            fn(a, s, 90)
            fn(b, s, 95)
            for p, q in zip(a.parts, b.parts):
                if p.cloth:
                    np.testing.assert_array_equal(p.p, q.p)
                    self.assertTrue(np.any(p.mat == 4) and np.any(p.mat == 5))

    def test_different_materials(self):
        for name in FABRICS:
            s = shot("drop", weight=name)
            for i in [0, 24, 31, 95]:
                g = Scene()
                interior.drop(g, s, i)
                a = Audit().step(g, 0)
                for k in ["self_hits", "object_hits", "floor_hits"]:
                    self.assertEqual(a[k], 0, (name, i, k))

    def test_round_trip(self):
        s = shot("drop")
        with TemporaryDirectory() as d:
            root = Path(d)
            g = Scene()
            cam = interior.drop(g, s, 32)
            a = Writer(root, g, 1)
            a.write(g, cam, 0)
            a.close()
            (root / "info.json").write_text(json.dumps({"frames": 1, "parts": a.layout}))
            t = Track(root)
            p, f, uv = t.part(g.parts[0].name)
            np.testing.assert_array_equal(p[0], g.parts[0].p)
            np.testing.assert_array_equal(f, g.parts[0].f)
            np.testing.assert_array_equal(uv, g.parts[0].uv)


if __name__ == "__main__":
    unittest.main()
