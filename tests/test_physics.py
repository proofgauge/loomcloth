import numpy as np
import pytest

from loomcloth.physics import PIN_MODES, Cloth, ClothParams, Collider, compliance, pin_mask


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


def _trace_wind_times(cloth):
    """Observe the real wind-field inputs, without changing the field."""
    seen = []
    original = cloth.wind_field

    def trace(pos, t):
        seen.append(t)
        return original(pos, t)

    cloth.wind_field = trace
    return seen


def _clock_starts(start, h, count):
    times = []
    for _ in range(count):
        times.append(start)
        start += h
    return times, start


def _assert_same_state(a, b):
    for name in ("pos", "prev", "vel"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert a.time == b.time


def test_wind_samples_each_physical_substep_start():
    c = make(cols=8, rows=10, wind=(0, 0, 3), turbulence=0.6, substeps=6)
    seen = _trace_wind_times(c)
    dt = 1 / 30
    h = dt / 6
    expected, final = _clock_starts(0.0, h, 12)
    c.step(dt)
    c.step(dt)
    assert seen == expected
    assert c.time == final


def test_equal_internal_steps_are_outer_partition_invariant():
    settings = dict(cols=8, rows=10, wind=(0.4, 0.1, 3), turbulence=0.6, gravity=0.0, seed=3)
    a = make(substeps=6, **settings)
    b = make(substeps=3, **settings)
    at, bt = _trace_wind_times(a), _trace_wind_times(b)
    h = (1 / 30) / 6
    assert h == (1 / 60) / 3
    for _ in range(4):
        a.step(1 / 30)
        b.step(1 / 60)
        b.step(1 / 60)
        _assert_same_state(a, b)
    expected, final = _clock_starts(0.0, h, 24)
    assert at == bt == expected
    assert a.time == b.time == final


def test_constant_wind_is_partition_control():
    # This is the negative control: without time-varying wind, even the old
    # frozen-time sampling gave equal coordinates for these same substeps.
    settings = dict(cols=8, rows=10, wind=(0, 0, 3), turbulence=0.0, gravity=0.0)
    a = make(substeps=6, **settings)
    b = make(substeps=3, **settings)
    a.step(1 / 30)
    b.step(1 / 60)
    b.step(1 / 60)
    for name in ("pos", "prev", "vel"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def _assert_rejected_step_preserves_state(cloth, dt, match=None):
    time0 = cloth.time
    data = {key: getattr(cloth, key).copy() for key in ("pos", "prev", "vel")}
    with pytest.raises(ValueError, match=match):
        cloth.step(dt)
    assert cloth.time == time0
    for key, value in data.items():
        assert np.array_equal(getattr(cloth, key), value), key


def test_bad_duration_rejected_before_state_change():
    c = make(cols=4, rows=4)
    c.step(1 / 30)  # reject while state is nontrivial, not only initial rest
    for dt in (0, -1, float("nan"), float("inf"), -float("inf"), True, "0.01",
               np.array(0.01), np.nextafter(0.0, 1.0), 1e200, 10**400):
        _assert_rejected_step_preserves_state(c, dt)


def test_bad_substep_type_rejected_before_state_change():
    c = make(cols=4, rows=4)
    for bad in (True, np.bool_(True), 1.5, np.float64(2), float("nan"), "6", 10**400):
        c.params.substeps = bad
        _assert_rejected_step_preserves_state(c, 1 / 30)


def test_clock_rounding_cannot_leave_partly_advanced_state():
    c = make(cols=4, rows=4, substeps=2)
    c.time = float(2**53 - 1)
    assert c.time + 1 > c.time and (c.time + 1) + 1 == c.time + 1
    # The first tick is representable, but the second rounds away. Reject
    # the complete input before solving either tick.
    _assert_rejected_step_preserves_state(c, 2.0)


def test_integer_substep_minimum_and_numpy_numeric_inputs():
    c = make(cols=4, rows=4, substeps=np.int64(0))
    seen = _trace_wind_times(c)
    c.step(np.float64(1 / 60))
    assert seen == [0.0]
    assert c.time == 1 / 60
    c.params.substeps = -2
    c.step(1 / 60)
    assert seen == [0.0, 1 / 60]
    assert c.time == 1 / 30


def test_scaled_compliance_overflow_rejected_before_state_change():
    # h² is representable but subnormal, while default bending/shear / h²
    # overflows. This previously reached _solve and wrote NaN positions.
    dt = 1e-160
    assert 0 < dt * dt < np.finfo(float).tiny
    c = make(cols=4, rows=4, gravity=0.0, wind=(0.4, 0.1, 3), turbulence=0.6, substeps=1)
    assert not np.isfinite(compliance(c.params.bending) / (dt * dt))
    _assert_rejected_step_preserves_state(c, dt, match="XPBD scaled compliance")
    c.step(1 / 30)
    assert np.isfinite(c.vel).all() and np.any(c.vel != 0)
    _assert_rejected_step_preserves_state(c, dt, match="XPBD scaled compliance")


def test_subnormal_squared_substep_can_be_valid_with_finite_alpha():
    # Reject the unrepresentable alpha, not the entire subnormal h² range.
    for dt, stiffness in ((1e-155, {}), (1e-160, dict(structural=1.0, shear=1.0, bending=1.0))):
        assert 0 < dt * dt < np.finfo(float).tiny
        c = make(cols=4, rows=4, gravity=0.0, wind=(0.4, 0.1, 3), turbulence=0.6, substeps=1, **stiffness)
        assert all(np.isfinite(compliance(s) / (dt * dt)) for s in
                   (c.params.structural, c.params.shear, c.params.bending))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            c.step(dt)
        assert c.time == dt
        for key in ("pos", "prev", "vel"):
            assert np.isfinite(getattr(c, key)).all(), key


def test_nonfinite_scaled_compliance_in_each_group_is_atomic():
    for name in ("structural", "shear", "bending"):
        c = make(cols=4, rows=4)
        c.step(1 / 30)
        setattr(c.params, name, float("nan"))
        _assert_rejected_step_preserves_state(c, 1 / 30, match="XPBD scaled compliance")
