"""Metric-preserving initial gather for the civilian top-pinned curtain."""
import numpy as np
import pytest

from loomcloth.scene import RenderSpec, _build_silk, _grid_rest, _isometric_gather, _pleats


def _cloth(quality="preview", pin=None):
    panels, props = _build_silk(RenderSpec(preset="silk-curtain", quality=quality, pin=pin))
    return panels[0].cloth, props


def _ratios(c, group):
    return np.concatenate([
        np.linalg.norm(c.pos[pairs[:, 1]] - c.pos[pairs[:, 0]], axis=1) / rest_len
        for pairs, rest_len in c.constraints[group]
    ])


def _top_ratios(c):
    return np.concatenate([
        np.linalg.norm(c.pos[pairs[:, 1]] - c.pos[pairs[:, 0]], axis=1)[c.pinned[pairs].all(1)]
        / rest_len[c.pinned[pairs].all(1)]
        for pairs, rest_len in c.constraints["struct"]
        if c.pinned[pairs].all(1).any()
    ])


@pytest.mark.parametrize("quality", ["preview", "high"])
def test_default_silk_gather_preserves_original_material_metric(quality):
    c, _ = _cloth(quality)
    np.testing.assert_array_equal(c.rest, _grid_rest(c.cols, c.rows, 2.3, 1.9))
    np.testing.assert_array_equal(c.prev, c.pos)
    np.testing.assert_array_equal(c.pos[:, 1], c.rest[:, 1])
    assert c.pinned[:c.cols].all() and not c.pinned[c.cols:].any()
    posed = c.pos.reshape(c.rows, c.cols, 3)
    # Single-valued vertical strip: no initial overfolding in x.
    assert np.all(np.diff(posed[..., 0], axis=1) > 0)
    assert np.ptp(posed[0, :, 2]) > 0
    assert abs(np.ptp(posed[0, :, 0]) / 2.3 - 0.72) < 1e-12
    for group in ("struct", "shear"):
        assert np.max(np.abs(np.log(_ratios(c, group)))) < 1e-12
    tri = c.tris
    nr = np.cross(c.rest[tri[:, 1]] - c.rest[tri[:, 0]], c.rest[tri[:, 2]] - c.rest[tri[:, 0]])
    np_ = np.cross(c.pos[tri[:, 1]] - c.pos[tri[:, 0]], c.pos[tri[:, 2]] - c.pos[tri[:, 0]])
    assert np.all(np_[:, 2] > 0)
    assert np.max(np.abs(np.log(np.linalg.norm(np_, axis=1) / np.linalg.norm(nr, axis=1)))) < 1e-12
    # A two-hop chord is a bending proxy, not a material edge; do not
    # conceal the deliberately nonzero bending residual by changing rest.
    assert np.min(_ratios(c, "bend")) < 0.99


def test_explicit_top_pin_matches_default_and_other_modes_preserved():
    a, _ = _cloth()
    b, _ = _cloth(pin="top-edge")
    np.testing.assert_array_equal(a.pos, b.pos)
    np.testing.assert_array_equal(a.rest, b.rest)
    for pin in ("left-edge", "two-corner", "free", "drape-arch"):
        c, _ = _cloth(pin=pin)
        np.testing.assert_array_equal(c.pos, _pleats(c.rest, 7, 0.075, 0.72))


def test_fixed_top_keeps_material_edge_lengths_through_actual_steps():
    c, _ = _cloth()
    pins = c.pos[c.pinned].copy()
    for _ in range(6):
        c.step(1 / 30)
        np.testing.assert_array_equal(c.pos[c.pinned], pins)
        assert np.max(np.abs(np.log(_top_ratios(c)))) < 1e-12
        assert np.isfinite(c.pos).all() and np.isfinite(c.vel).all()


def test_isometric_helper_does_not_squash_invalid_or_overfolded_grid():
    cols, rows = 44, 42
    rest = _grid_rest(cols, rows, 2.3, 1.9)
    np.testing.assert_array_equal(_isometric_gather(rest, cols, rows, 7, 1.0), rest)
    for gather in (0.0, -0.1, 1.1, 0.2, float("nan")):
        with pytest.raises(ValueError):
            _isometric_gather(rest, cols, rows, 7, gather)
    invalid = rest.copy()
    invalid[1, 2] = 0.1
    with pytest.raises(ValueError):
        _isometric_gather(invalid, cols, rows, 7, 0.72)
