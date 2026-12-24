"""Process-local Studio render exclusivity, no sockets, files or real encoding."""
import threading
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from loomcloth import studio

_FRAME = "/api/frame?preset=silk-curtain&t=0.1"
_PNG = "/api/export?preset=silk-curtain&format=png&width=120&height=90"
_MP4 = "/api/export?preset=silk-curtain&format=mp4&width=128&height=96&fps=8&duration=0.5"
_GIF = "/api/export?preset=silk-curtain&format=gif&width=128&height=96&fps=8&duration=0.5"


def _request(path, send=None):
    # Use the real routing and response calls, without constructing a socket.
    h = object.__new__(studio.StudioHandler)
    h.path = path
    h._send = Mock() if send is None else send
    h.do_GET()
    h._send.assert_called_once()
    return h._send.call_args.args


def _assert_busy(response):
    assert response[0] == HTTPStatus.SERVICE_UNAVAILABLE
    assert response[2] == "text/plain"
    assert response[3] == {"Retry-After": "1"}
    assert b"busy" in response[1].lower()


def _frame():
    return np.zeros((2, 2, 3), np.float32)


def _fake_scene():
    m = Mock()
    m.return_value.render.return_value = _frame()
    return m


def _fake_temporary():
    m = MagicMock()
    m.return_value.__enter__.return_value = "/not-created"
    return m


def _fake_path():
    m = Mock()
    m.read_bytes.return_value = b"encoded"
    return m


def test_export_blocks_overlapping_preview_and_export_without_work():
    entered, release = threading.Event(), threading.Event()
    scene = _fake_scene()
    preview = Mock(return_value=_frame())
    iterator = Mock(return_value=iter(()))
    temporary = _fake_temporary()

    def blocked_writer(*args):
        entered.set()
        assert release.wait(10)
        return _fake_path()

    writer = Mock(side_effect=blocked_writer)
    with (
        patch.object(studio, "_RENDER_SLOT", threading.BoundedSemaphore(1)),
        patch.object(studio, "Scene", scene),
        patch.object(studio._CACHE, "frame", preview),
        patch.object(studio, "iter_animation", iterator),
        patch.object(studio, "write_animation", writer),
        patch.object(studio.tempfile, "TemporaryDirectory", temporary),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        first = pool.submit(_request, _MP4)
        try:
            assert entered.wait(10)
            _assert_busy(_request(_FRAME))
            _assert_busy(_request(_PNG))
            _assert_busy(_request(_GIF))
            # A disconnected loser must not release the winner's slot.
            with pytest.raises(BrokenPipeError):
                _request(_FRAME, Mock(side_effect=BrokenPipeError))
            _assert_busy(_request(_FRAME))
            # Invalid output settings are rejected before the slot and
            # trivial non-render endpoints remain available.
            assert _request(_PNG + "&width=0")[0] == HTTPStatus.BAD_REQUEST
            assert _request("/")[0] == HTTPStatus.OK
            assert _request("/api/presets")[0] == HTTPStatus.OK
            assert _request("/missing")[0] == HTTPStatus.NOT_FOUND
            scene.assert_not_called()
            preview.assert_not_called()
            assert iterator.call_count == writer.call_count == temporary.call_count == 1
        finally:
            release.set()
        result = first.result(timeout=10)
        assert result[:3] == (HTTPStatus.OK, b"encoded", "video/mp4")
        assert _request(_FRAME)[0] == HTTPStatus.OK
        assert preview.call_count == 1


def test_preview_blocks_overlapping_preview_and_export_without_work():
    entered, release = threading.Event(), threading.Event()
    scene = _fake_scene()
    temporary = _fake_temporary()
    iterator, writer = Mock(), Mock()

    def blocked_preview(*args):
        entered.set()
        assert release.wait(10)
        return _frame()

    preview = Mock(side_effect=blocked_preview)
    with (
        patch.object(studio, "_RENDER_SLOT", threading.BoundedSemaphore(1)),
        patch.object(studio, "Scene", scene),
        patch.object(studio._CACHE, "frame", preview),
        patch.object(studio.tempfile, "TemporaryDirectory", temporary),
        patch.object(studio, "iter_animation", iterator),
        patch.object(studio, "write_animation", writer),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        first = pool.submit(_request, _FRAME)
        try:
            assert entered.wait(10)
            _assert_busy(_request(_FRAME))
            _assert_busy(_request(_PNG))
            _assert_busy(_request(_MP4))
            assert preview.call_count == 1
            scene.assert_not_called()
            temporary.assert_not_called()
            iterator.assert_not_called()
            writer.assert_not_called()
        finally:
            release.set()
        assert first.result(timeout=10)[0] == HTTPStatus.OK
        assert _request(_PNG)[0] == HTTPStatus.OK
        assert scene.call_count == 1


def test_slot_is_held_during_send_and_released_after_success():
    entered, release = threading.Event(), threading.Event()
    scene = _fake_scene()
    preview = Mock(return_value=_frame())

    def slow_send(*args):
        entered.set()
        assert release.wait(10)

    sender = Mock(side_effect=slow_send)
    with (
        patch.object(studio, "_RENDER_SLOT", threading.BoundedSemaphore(1)),
        patch.object(studio, "Scene", scene),
        patch.object(studio._CACHE, "frame", preview),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        first = pool.submit(_request, _PNG, sender)
        try:
            assert entered.wait(10)
            _assert_busy(_request(_FRAME))
            preview.assert_not_called()
        finally:
            release.set()
        assert first.result(timeout=10)[0] == HTTPStatus.OK
        assert _request(_FRAME)[0] == HTTPStatus.OK


def test_slot_released_after_render_errors_and_disconnected_sender():
    scene = _fake_scene()
    preview = Mock(return_value=_frame())
    with (
        patch.object(studio, "_RENDER_SLOT", threading.BoundedSemaphore(1)),
        patch.object(studio, "Scene", scene),
        patch.object(studio._CACHE, "frame", preview),
    ):
        scene.side_effect = ValueError("invalid render")
        assert _request(_PNG)[0] == HTTPStatus.BAD_REQUEST
        scene.side_effect = None
        assert _request(_FRAME)[0] == HTTPStatus.OK
        preview.side_effect = ValueError("invalid preview")
        assert _request(_FRAME)[0] == HTTPStatus.BAD_REQUEST
        preview.side_effect = None
        assert _request(_PNG)[0] == HTTPStatus.OK
        with pytest.raises(BrokenPipeError):
            _request(_PNG, Mock(side_effect=BrokenPipeError))
        assert _request(_FRAME)[0] == HTTPStatus.OK


def test_slot_released_after_encoder_exception_and_cleanup():
    preview = Mock(return_value=_frame())
    temporary = _fake_temporary()
    with (
        patch.object(studio, "_RENDER_SLOT", threading.BoundedSemaphore(1)),
        patch.object(studio._CACHE, "frame", preview),
        patch.object(studio, "iter_animation", Mock(return_value=iter(()))),
        patch.object(studio, "write_animation", Mock(side_effect=RuntimeError("encoder failed"))),
        patch.object(studio.tempfile, "TemporaryDirectory", temporary),
    ):
        # Preserve existing RuntimeError handling (not an HTTP error
        # redesign); the render slot must be released even on propagation.
        with pytest.raises(RuntimeError, match="encoder failed"):
            _request(_MP4)
        temporary.return_value.__exit__.assert_called_once()
        assert _request(_FRAME)[0] == HTTPStatus.OK
