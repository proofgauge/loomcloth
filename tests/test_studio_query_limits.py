"""Validate Studio inputs before rendering, without a socket or heavy request."""
import threading
from http import HTTPStatus
from unittest.mock import Mock, patch

import numpy as np

from loomcloth import studio


_FRAME = "/api/frame?"
_EXPORT = "/api/export?format=png&width=120&height=90&"


def _request(path):
    h = object.__new__(studio.StudioHandler)
    h.path = path
    h._send = Mock()
    h.do_GET()
    h._send.assert_called_once()
    return h._send.call_args.args


def _blocked():
    return Mock(side_effect=AssertionError("invalid query entered render work"))


def _assert_invalid(route, query):
    cache, scene, iterator, writer, temp = (_blocked() for _ in range(5))
    with (
        patch.object(studio._CACHE, "frame", cache),
        patch.object(studio, "Scene", scene),
        patch.object(studio, "iter_animation", iterator),
        patch.object(studio, "write_animation", writer),
        patch.object(studio.tempfile, "TemporaryDirectory", temp),
    ):
        response = _request(route + query)
    assert response[0] == HTTPStatus.BAD_REQUEST
    assert response[2] == "text/plain"
    for m in (cache, scene, iterator, writer, temp):
        m.assert_not_called()


def test_missing_controls_keep_existing_preset_defaults():
    for name in ("royal-banner", "silk-curtain", "linen-sail", "velvet-stage", "indigo-noren"):
        for preview in (True, False):
            spec, t = studio.spec_from_query({"preset": [name]}, preview)
            assert spec.preset == name
            assert spec.pin is None
            assert all(getattr(spec, k) is None for k in (
                "wind_speed", "turbulence", "gravity", "stiffness", "light"
            ))
            assert t == studio.PRESETS[name].warmup
            assert spec.quality == ("preview" if preview else "high")
            assert spec.supersample == (1 if preview else 2)
    spec, _ = studio.spec_from_query({}, True)
    assert spec.preset == "royal-banner"


def test_ui_slider_endpoints_and_finite_time_clamp_preserved():
    cases = (
        ({"wind": ["0"], "turb": ["0"], "stiff": ["0"], "grav": ["0"], "light": [".3"]}, (0, 0, 0, 0, .3)),
        ({"wind": ["2.5"], "turb": ["1.5"], "stiff": ["1"], "grav": ["15"], "light": ["2"]}, (2.5, 1.5, 1, 15, 2)),
    )
    for query, expected in cases:
        for preview in (True, False):
            spec, _ = studio.spec_from_query({"preset": ["silk-curtain"], **query}, preview)
            assert (spec.wind_speed, spec.turbulence, spec.stiffness, spec.gravity, spec.light) == expected
    # Preserve the documented old finite 0..30 local simulation-time clamp.
    for text, expected in (("-1e300", 0), ("-1", 0), ("0", 0), ("6", 6), ("30", 30), ("1e300", 30), ("0.375", .375)):
        for preview in (True, False):
            _, t = studio.spec_from_query({"preset": ["silk-curtain"], "t": [text]}, preview)
            assert t == expected


def test_invalid_numeric_controls_400_before_preview_or_export_work():
    for key in ("wind", "turb", "stiff", "grav", "light", "t"):
        for bad in ("", "NaN", "inf", "-inf", "1e309", "bad", "true"):
            for route in (_FRAME, _EXPORT):
                _assert_invalid(route, f"preset=silk-curtain&{key}={bad}")
        for route in (_FRAME, _EXPORT):
            _assert_invalid(route, f"preset=silk-curtain&{key}=1&{key}=1")
            _assert_invalid(route, f"preset=silk-curtain&{key}=1&{key}=")
    for key, low, high in (
        ("wind", "-0.001", "2.5001"),
        ("turb", "-0.001", "1.5001"),
        ("stiff", "-0.001", "1.0001"),
        ("grav", "-0.001", "15.0001"),
        ("light", ".2999", "2.0001"),
    ):
        for route in (_FRAME, _EXPORT):
            _assert_invalid(route, f"preset=silk-curtain&{key}={low}")
            _assert_invalid(route, f"preset=silk-curtain&{key}={high}")
    _assert_invalid("/api/export?format=mp4&", "preset=silk-curtain&wind=NaN")
    _assert_invalid("/api/export?format=gif&", "preset=silk-curtain&t=inf")


def test_bad_preset_and_pin_400_before_preview_or_export_work():
    for query in (
        "preset=",
        "preset=unknown",
        "preset=silk-curtain&preset=silk-curtain",
        "preset=silk-curtain&preset=",
        "preset=silk-curtain&pin=unknown",
        "preset=silk-curtain&pin=top-edge&pin=top-edge",
        "preset=silk-curtain&pin=top-edge&pin=",
        "preset=silk-curtain&pin=corners4",
        "preset=velvet-stage&pin=corners4",
        "preset=royal-banner&pin=corners4",
        "preset=indigo-noren&pin=corners4",
    ):
        for route in (_FRAME, _EXPORT):
            _assert_invalid(route, query)


def test_valid_pin_modes_and_preset_sentinels_preserved():
    for name in ("royal-banner", "silk-curtain", "linen-sail", "velvet-stage", "indigo-noren"):
        for pin in ("", "preset", *studio.PIN_MODES):
            for preview in (True, False):
                spec, _ = studio.spec_from_query({"preset": [name], "pin": [pin]}, preview)
                assert spec.pin == (None if pin in ("", "preset") else pin)
    for preview in (True, False):
        spec, _ = studio.spec_from_query({"preset": ["linen-sail"], "pin": ["corners4"]}, preview)
        assert spec.pin == "corners4"


def test_normal_preview_and_png_forward_valid_controls():
    query = "preset=silk-curtain&wind=2.5&turb=0&stiff=1&grav=0&light=.3&t=0.4&pin=top-edge"
    frame = np.zeros((2, 2, 3), np.float32)
    with patch.object(studio._CACHE, "frame", return_value=frame) as cache:
        response = _request(_FRAME + query)
        assert response[0] == HTTPStatus.OK and response[2] == "image/jpeg"
        spec, t = cache.call_args.args
        assert t == 0.4 and spec.quality == "preview"
        assert (spec.wind_speed, spec.turbulence, spec.stiffness, spec.gravity, spec.light, spec.pin) == (2.5, 0, 1, 0, .3, "top-edge")
    with patch.object(studio, "Scene") as scene:
        scene.return_value.render.return_value = frame
        response = _request(_EXPORT + query)
        assert response[0] == HTTPStatus.OK and response[2] == "image/png"
        spec = scene.call_args.args[0]
        scene.return_value.warm.assert_called_once_with(.4)
        assert (spec.width, spec.height, spec.quality, spec.pin) == (120, 90, "high", "top-edge")
        assert (spec.wind_speed, spec.turbulence, spec.stiffness, spec.gravity, spec.light) == (2.5, 0, 1, 0, .3)


def test_ui_preserves_preset_pin_compatibility_without_new_server():
    response = _request("/")
    assert response[0] == HTTPStatus.OK
    html = response[1]
    assert b'"pin": "corners4"' in html
    assert b'four.disabled = preset.pin !== "corners4"' in html
    assert b'four.disabled && state.pin === "corners4"' in html
    assert b'state.pin = "preset";' in html


def test_bad_controls_precede_busy_slot_and_valid_followup_releases_it():
    slot = threading.BoundedSemaphore(1)
    preview = Mock(return_value=np.zeros((2, 2, 3), np.float32))
    valid = _FRAME + "preset=silk-curtain&t=0.4"
    with patch.object(studio, "_RENDER_SLOT", slot), patch.object(studio._CACHE, "frame", preview):
        assert slot.acquire(blocking=False)
        try:
            _assert_invalid(_FRAME, "preset=silk-curtain&t=NaN")
            _assert_invalid(_EXPORT, "preset=silk-curtain&pin=corners4")
            assert not slot.acquire(blocking=False)
            busy = _request(valid)
            assert busy[0] == HTTPStatus.SERVICE_UNAVAILABLE
            assert busy[3] == {"Retry-After": "1"}
            preview.assert_not_called()
        finally:
            slot.release()
        assert _request(valid)[0] == HTTPStatus.OK
        preview.side_effect = ValueError("valid query, renderer error")
        assert _request(valid)[0] == HTTPStatus.BAD_REQUEST
        preview.side_effect = None
        assert _request(valid)[0] == HTTPStatus.OK
