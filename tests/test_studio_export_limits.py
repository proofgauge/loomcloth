"""Local Studio export request limits, tested without sockets or expensive rendering."""
import io
from http import HTTPStatus
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlencode

import numpy as np
import pytest
from PIL import Image

from loomcloth import studio


def _request(path):
    # Exercise the actual routing/parser without a socket or HTTP server.
    handler = object.__new__(studio.StudioHandler)
    handler.path = path
    handler._send = Mock()
    handler.do_GET()
    handler._send.assert_called_once()
    return handler._send.call_args.args


def _blocked_work():
    return Mock(side_effect=AssertionError("rejected request reached export work"))


def _assert_rejected(query):
    scene, iterator, writer, temporary = (_blocked_work() for _ in range(4))
    with (
        patch.object(studio, "Scene", scene),
        patch.object(studio, "iter_animation", iterator),
        patch.object(studio, "write_animation", writer),
        patch.object(studio.tempfile, "TemporaryDirectory", temporary),
    ):
        response = _request("/api/export?preset=silk-curtain&" + query)
    assert response[0] == HTTPStatus.BAD_REQUEST
    assert response[2] == "text/plain"
    for blocked in (scene, iterator, writer, temporary):
        blocked.assert_not_called()


def test_export_rejects_malformed_numbers_before_any_work():
    for key in ("width", "height", "fps", "duration"):
        for value in ("", "0", "-1", "NaN", "inf", "-inf", "1e309", "1e300", "bad", "true"):
            _assert_rejected(f"format=mp4&{key}={value}")
        _assert_rejected(f"format=png&{key}=&{key}=24")
        _assert_rejected(f"format=mp4&{key}=24&{key}=24")


def test_export_rejects_dimension_and_duration_bounds():
    for query in (
        "format=png&width=15",
        "format=png&height=15",
        "format=png&width=120.5",
        "format=png&height=120.5",
        "format=png&width=1921",
        "format=png&height=1921",
        "format=png&width=1920&height=1081",
        "format=gif&fps=0.5",
        "format=gif&fps=30.01",
        "format=mp4&duration=8.01",
        "format=mp4&format=gif",
        "format=",
        "format=unknown",
    ):
        _assert_rejected(query)


def test_export_budget_counts_loop_fade_and_rejects_before_work():
    # At 1500x1000 and 30 fps, 102 stored + 18 loop-blend frames is
    # exactly 180,000,000 pixel-frames. 103 + 18 exceeds it.
    assert studio._export_settings(
        {"width": ["1500"], "height": ["1000"], "fps": ["30"], "duration": ["3.4"]}, "mp4"
    ) == (1500, 1000, 30.0, 3.4)
    _assert_rejected("format=mp4&width=1500&height=1000&fps=30&duration=3.433333333333333")
    _assert_rejected("format=gif&width=1920&height=1080&fps=30&duration=8")
    _assert_rejected("format=mp4&width=1920&height=1080&fps=30&duration=8")


def test_export_defaults_and_useful_ui_settings():
    assert studio._export_settings({}, "mp4") == (960, 720, 24.0, 3.0)
    for width, height, fps, duration in (
        (640, 480, 30, 8),
        (960, 720, 30, 8),
        (1280, 960, 30, 4),
        (1920, 1080, 24, 3),
        (1080, 1920, 24, 3),
        (128, 96, 8, 0.5),
        (16, 16, 1, 0.1),
    ):
        q = {k: [str(v)] for k, v in zip(("width", "height", "fps", "duration"), (width, height, fps, duration), strict=True)}
        assert studio._export_settings(q, "mp4") == (width, height, fps, duration)
    assert studio._export_settings(
        {"width": ["120.0"], "height": ["9e1"], "fps": ["12.5"], "duration": ["0.5"]}, "gif"
    ) == (120, 90, 12.5, 0.5)


def test_export_png_does_not_charge_unused_animation_frames():
    scene = Mock()
    scene.return_value.render.return_value = np.zeros((2, 2, 3), np.float32)
    iterator, writer, temporary = (_blocked_work() for _ in range(3))
    with (
        patch.object(studio, "Scene", scene),
        patch.object(studio, "iter_animation", iterator),
        patch.object(studio, "write_animation", writer),
        patch.object(studio.tempfile, "TemporaryDirectory", temporary),
    ):
        response = _request(
            "/api/export?preset=silk-curtain&format=png&width=1920&height=1080&fps=30&duration=8&t=0.4"
        )
        scene.assert_called_once()
        spec = scene.call_args.args[0]
        assert (spec.width, spec.height, spec.fps, spec.duration, spec.supersample) == (1920, 1080, 30.0, 8.0, 2)
        scene.return_value.warm.assert_called_once_with(0.4)
    assert response[0] == HTTPStatus.OK and response[2] == "image/png"
    assert Image.open(io.BytesIO(response[1])).size == (2, 2)
    for blocked in (iterator, writer, temporary):
        blocked.assert_not_called()


@pytest.mark.parametrize("fmt,ctype", [("gif", "image/gif"), ("mp4", "video/mp4")])
def test_export_animation_forwards_valid_settings_without_real_encoding(fmt, ctype):
    scene = _blocked_work()
    frames = iter(())
    iterator = Mock(return_value=frames)
    writer = Mock()
    writer.return_value.read_bytes.return_value = b"mock encoded media"
    with (
        patch.object(studio, "Scene", scene),
        patch.object(studio, "iter_animation", iterator),
        patch.object(studio, "write_animation", writer),
        patch.object(studio.tempfile, "TemporaryDirectory") as temporary,
    ):
        temporary.return_value.__enter__.return_value = "/not-created"
        query = urlencode({"preset": "silk-curtain", "format": fmt, "width": 128, "height": 96, "fps": 8, "duration": 0.5})
        response = _request("/api/export?" + query)
        iterator.assert_called_once()
        spec = iterator.call_args.args[0]
        assert (spec.width, spec.height, spec.fps, spec.duration, spec.frames, spec.supersample) == (128, 96, 8.0, 0.5, 4, 2)
        writer.assert_called_once_with(frames, Path("/not-created") / f"loomcloth-silk-curtain.{fmt}", 8.0, fmt)
    assert response[0] == HTTPStatus.OK and response[1] == b"mock encoded media" and response[2] == ctype
    scene.assert_not_called()


def test_fixed_preview_and_budget_hint_remain_available():
    with patch.object(studio._CACHE, "frame", return_value=np.zeros((2, 2, 3), np.float32)) as preview:
        response = _request("/api/frame?preset=silk-curtain&t=0.4&width=999999&duration=999999")
        assert response[0] == HTTPStatus.OK and response[2] == "image/jpeg"
        spec, t = preview.call_args.args
        assert spec.quality == "preview" and t == 0.4
    response = _request("/")
    assert response[0] == HTTPStatus.OK
    assert b"const EXPORT_MAX_PIXEL_FRAMES = 180000000;" in response[1]
    assert b"Export too large. Reduce resolution, FPS or duration." in response[1]
