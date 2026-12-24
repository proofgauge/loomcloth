"""Real small civilian-curtain renders and cache state, without sockets."""
import io
from dataclasses import replace
from http import HTTPStatus
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from loomcloth import studio


def _small():
    return patch.multiple(studio, PREVIEW_W=160, PREVIEW_H=120)


def _spec(light, **kwargs):
    return studio.RenderSpec(
        preset=kwargs.pop("preset", "silk-curtain"),
        quality="preview", supersample=1, light=light, **kwargs,
    )


def _png(frame):
    buf = io.BytesIO()
    pixels = (np.clip(frame, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(pixels).save(buf, "PNG")
    return buf.getvalue()


def _snapshot(cache):
    sc = cache.scene
    arrays = []
    for panel in sc.panels:
        cloth = panel.cloth
        arrays.extend(a.copy() for a in (
            cloth.pos, cloth.prev, cloth.vel, cloth.rest, cloth.pinned,
            cloth.active, cloth.tris, cloth.inv_mass,
        ))
    return (cache.time, sc.time, tuple(p.cloth.time for p in sc.panels),
            tuple(arrays))


def _same_state(a, b):
    assert a[:3] == b[:3]
    assert len(a[3]) == len(b[3])
    for x, y in zip(a[3], b[3], strict=True):
        np.testing.assert_array_equal(x, y)


def test_same_tick_light_changes_pixels_not_cloth_and_can_restore_default():
    t = 2 / 30
    dim = _spec(.3)
    bright = replace(dim, light=2.0)
    default = replace(dim, light=None)
    with _small():
        cache = studio._SimCache()
        low = cache.frame(dim, t)
        sc = cache.scene
        key = cache.key
        before = _snapshot(cache)
        panels, props, texture = sc.panels, sc.props, sc.texture
        with patch.object(sc, "step", wraps=sc.step) as step:
            high = cache.frame(bright, t)
            assert _png(high) != _png(low)
            assert cache.scene is sc and cache.key == key
            _same_state(before, _snapshot(cache))
            assert sc.spec.light == 2.0 and sc.spec is not bright
            assert dim.light == .3 and bright.light == 2.0
            restored = cache.frame(default, t)
            assert sc.spec.light is None and sc.spec is not default
            fresh = studio._SimCache()
            np.testing.assert_array_equal(restored, fresh.frame(default, t))
            _same_state(before, _snapshot(fresh))
            step.assert_not_called()
        assert sc.panels is panels and sc.props is props and sc.texture is texture
        assert _png(restored) != _png(high)
        assert _png(restored) != _png(low)


def test_forward_light_only_reuses_multi_panel_motion_and_matches_fresh_render():
    t0, t1 = 2 / 30, 4 / 30
    dim = _spec(.3, preset="indigo-noren", wind_speed=.8, turbulence=.25)
    bright = replace(dim, light=2.0)
    with _small():
        cache = studio._SimCache()
        cache.frame(dim, t0)
        sc = cache.scene
        assert len(sc.panels) > 1
        with patch.object(sc, "step", wraps=sc.step) as step:
            high = cache.frame(bright, t1)
            assert step.call_count == 2
        assert cache.scene is sc and sc.spec.light == bright.light
        fresh = studio._SimCache()
        np.testing.assert_array_equal(high, fresh.frame(bright, t1))
        _same_state(_snapshot(cache), _snapshot(fresh))
        control = studio._SimCache()
        low = control.frame(dim, t1)
        _same_state(_snapshot(cache), _snapshot(control))
        assert _png(low) != _png(high)


def test_unchanged_light_and_existing_seek_and_physics_cache_contract():
    # Use a stub render (not a stub simulation) for identity/clock checks.
    spec = _spec(None)
    frame = np.zeros((2, 2, 3), np.float32)
    with patch.object(studio.Scene, "render", return_value=frame):
        cache = studio._SimCache()
        cache.frame(spec, 2 / 30)
        sc = cache.scene
        owned_spec = sc.spec
        cache.frame(replace(spec), 2 / 30)
        assert cache.scene is sc and sc.spec is owned_spec
        cache.frame(replace(spec, light=2.0), 1 / 30)
        assert cache.scene is not sc and cache.scene.spec.light == 2.0
        sc = cache.scene
        cache.frame(replace(spec, light=.3, wind_speed=.7), 1 / 30)
        assert cache.scene is not sc and cache.scene.spec.wind_speed == .7
        sc = cache.scene
        off_grid = replace(spec, light=1.5, wind_speed=.7)
        cache.frame(off_grid, .05)
        assert cache.scene is sc and cache.time > .05
        cache.frame(off_grid, .05)  # pre-existing off-grid backwards scrub behavior
        assert cache.scene is not sc and cache.scene.spec.light == 1.5


def test_http_preview_light_only_updates_existing_image_and_releases_render_slot():
    def request(light):
        handler = object.__new__(studio.StudioHandler)
        handler.path = "/api/frame?preset=silk-curtain&t=0&light=" + str(light)
        handler._send = Mock()
        handler.do_GET()
        handler._send.assert_called_once()
        code, body, mime = handler._send.call_args.args
        assert code == HTTPStatus.OK and mime == "image/jpeg"
        with Image.open(io.BytesIO(body)) as image:
            assert image.size == (160, 120)
            return np.asarray(image).copy()

    cache = studio._SimCache()
    with _small(), patch.object(studio, "_CACHE", cache):
        low = request(.3)
        sc = cache.scene
        before = _snapshot(cache)
        high = request(2.0)
        assert cache.scene is sc and sc.spec.light == 2.0
        _same_state(before, _snapshot(cache))
        assert not np.array_equal(low, high)
        # The slot must be available after both actual render/send calls.
        np.testing.assert_array_equal(low, request(.3))
        _same_state(before, _snapshot(cache))
