import numpy as np
import pytest

from loomcloth.physics import PIN_MODES, Cloth, ClothParams, Collider, pin_mask


def grid(cols=12, rows=16, w=1.0, h=1.4):
    u, v = np.meshgrid(np.linspace(-w / 2, w / 2, cols), np.linspace(0, -h, rows))
    return np.stack([u.ravel(), v.ravel(), np.zeros(u.size)], 1)


def make(mode="top-edge", cols=12, rows=16, **kw):
    return Cloth(grid(cols, rows), cols, rows, ClothParams(**kw), pinned=pin_mask(cols, rows, mode))


def test_pin_modes_shapes():
    for mode in PIN_MODES:
        m = pin_mask(10, 8, mode)
        assert m.shape == (80,)
    assert pin_mask(10, 8, "top-edge").reshape(8, 10)[0].all()
    assert pin_mask(10, 8, "left-edge").reshape(8, 10)[:, 0].all()
    tc = pin_mask(10, 8, "two-corner")
    assert tc.sum() == 2 and tc[0] and tc[9]
    assert pin_mask(10, 8, "free").sum() == 0


def test_unknown_pin_mode():
    with pytest.raises(ValueError):
        pin_mask(4, 4, "middle")


def test_triangle_count_full_grid():
    c = make()
    assert len(c.tris) == 2 * (12 - 1) * (16 - 1)


def test_constraint_groups_exist():
    c = make()
    for name in ("struct", "shear", "bend"):
        assert len(c.constraints[name]) > 0
        for pairs, _ in c.constraints[name]:
            ids = np.concatenate([pairs[:, 0], pairs[:, 1]])
            assert len(np.unique(ids)) == len(ids)  # coloured batches are conflict-free


def test_pinned_vertices_do_not_move():
    c = make("top-edge", wind=(3, 0, 3))
    top = c.pos[:12].copy()
    for _ in range(20):
        c.step(1 / 30)
    assert np.allclose(c.pos[:12], top)


def test_left_edge_pins_hold():
    c = make("left-edge", wind=(6, 0, 2))
    idx = np.arange(16) * 12
    before = c.pos[idx].copy()
    for _ in range(20):
        c.step(1 / 30)
    assert np.allclose(c.pos[idx], before)


def test_gravity_makes_free_cloth_fall():
    c = make("free", wind=(0, 0, 0))
    y0 = c.pos[:, 1].mean()
    for _ in range(15):
        c.step(1 / 30)
    assert c.pos[:, 1].mean() < y0 - 0.1


def test_zero_gravity_still_air_is_static():
    c = make("free", wind=(0, 0, 0), gravity=0.0)
    p0 = c.pos.copy()
    for _ in range(10):
        c.step(1 / 30)
    assert np.allclose(c.pos, p0, atol=1e-6)


def test_structural_constraints_limit_stretch():
    c = make("top-edge", wind=(2, 0, 3), turbulence=0.6)
    for _ in range(60):
        c.step(1 / 30)
    assert np.isfinite(c.pos).all()
    assert c.max_stretch() < 1.35


def test_wind_pushes_cloth_downwind():
    c = make("top-edge", wind=(0, 0, 3), turbulence=0.0)
    for _ in range(45):
        c.step(1 / 30)
    assert c.pos[:, 2].mean() > 0.05


def test_deterministic_with_seed():
    a = make("top-edge", wind=(1, 0, 2), seed=5)
    b = make("top-edge", wind=(1, 0, 2), seed=5)
    for _ in range(20):
        a.step(1 / 30)
        b.step(1 / 30)
    assert np.array_equal(a.pos, b.pos)


def test_seed_changes_turbulence():
    a = make("top-edge", wind=(1, 0, 2), seed=1, turbulence=1.0)
    b = make("top-edge", wind=(1, 0, 2), seed=2, turbulence=1.0)
    for _ in range(20):
        a.step(1 / 30)
        b.step(1 / 30)
    assert not np.allclose(a.pos, b.pos)


def test_wind_field_is_finite_and_varies():
    c = make(turbulence=1.0, wind=(4, 0, 1))
    w = c.wind_field(c.pos, 0.7)
    assert w.shape == c.pos.shape
    assert np.isfinite(w).all()
    assert w[:, 0].std() > 0


def test_vertex_normals_unit_length():
    c = make()
    n = c.vertex_normals()
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    assert np.allclose(np.abs(n[:, 2]), 1.0)


def test_masked_outline_skips_inactive_vertices():
    cols, rows = 14, 8
    active = np.ones((rows, cols), bool)
    active[:, -3:][0:2] = False
    c = Cloth(grid(cols, rows), cols, rows, ClothParams(), active=active.ravel())
    assert len(c.tris) < 2 * (cols - 1) * (rows - 1)
    assert not c.active[~active.ravel()].any()


def test_cylinder_collider_pushes_out():
    cols, rows = 10, 12
    c = Cloth(
        grid(cols, rows), cols, rows, ClothParams(wind=(0, 0, 0)),
        pinned=pin_mask(cols, rows, "two-corner"),
        colliders=[Collider("cylinder", (0.0, -0.1, 0.0), radius=0.1, half=(2.0, 0, 0))],
    )
    for _ in range(40):
        c.step(1 / 30)
    free = c.inv_mass > 0
    dy = c.pos[free, 1] + 0.1
    dz = c.pos[free, 2]
    assert np.all(np.sqrt(dy**2 + dz**2) >= 0.1 - 1e-6)


def test_box_collider():
    cols, rows = 8, 8
    c = Cloth(
        grid(cols, rows, 0.6, 0.6), cols, rows, ClothParams(wind=(0, 0, 0)),
        colliders=[Collider("box", (0.0, -1.0, 0.0), half=(2.0, 0.2, 2.0))],
    )
    for _ in range(60):
        c.step(1 / 30)
    assert np.isfinite(c.pos).all()
