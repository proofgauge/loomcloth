import json
import threading
import urllib.request

import numpy as np
import pytest
from PIL import Image

from loomcloth.cli import main
from loomcloth.export import infer_format
from loomcloth.scene import RenderSpec, iter_animation
from loomcloth.studio import make_server, spec_from_query


def test_infer_format():
    assert infer_format("a.mp4") == "mp4"
    assert infer_format("a.gif") == "gif"
    assert infer_format("a.png") == "png"
    assert infer_format("a.bin", "gif") == "gif"
    with pytest.raises(ValueError):
        infer_format("a.bin")


def test_cli_list(capsys):
    assert main(["list"]) == 0
    assert "royal-banner" in capsys.readouterr().out


def test_cli_render_png(tmp_path, capsys):
    out = tmp_path / "still.png"
    rc = main(["render", "-p", "war-pennant", "-o", str(out), "--resolution", "160x120", "--supersample", "1",
               "--time", "0.6", "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["format"] == "png" and rep["frames"] == 1
    assert Image.open(out).size == (160, 120)


def test_cli_render_with_options(tmp_path):
    out = tmp_path / "still.png"
    rc = main(["render", "-p", "silk-curtain", "-o", str(out), "--resolution", "120x90", "--supersample", "1",
               "--wind-speed", "1.4", "--turbulence", "0.8", "--gravity", "6", "--stiffness", "0.5",
               "--light", "1.2", "--pin", "two-corner", "--seed", "9", "--time", "0.5"])
    assert rc == 0 and out.exists()


def test_cli_bad_resolution():
    with pytest.raises(SystemExit):
        main(["render", "--resolution", "big"])


def test_cli_gif_and_mp4(tmp_path):
    gif = tmp_path / "a.gif"
    mp4 = tmp_path / "a.mp4"
    args = ["--resolution", "128x96", "--supersample", "1", "--duration", "0.5", "--fps", "8"]
    assert main(["render", "-p", "indigo-noren", "-o", str(gif), *args]) == 0
    assert main(["render", "-p", "linen-sail", "-o", str(mp4), *args, "--no-loop"]) == 0
    assert gif.stat().st_size > 1000 and mp4.stat().st_size > 1000
    assert getattr(Image.open(gif), "n_frames", 1) == 4


def test_cli_sheet(tmp_path):
    out = tmp_path / "sheet.png"
    assert main(["sheet", "-o", str(out), "--cell-width", "120", "--cell-height", "96"]) == 0
    w, h = Image.open(out).size
    assert w > 360 and h > 192


def test_animation_loop_frames():
    spec = RenderSpec(preset="royal-banner", width=96, height=72, fps=8, duration=1.0, supersample=1, quality="preview")
    frames = list(iter_animation(spec, loop=True))
    assert len(frames) == 8
    assert all(f.shape == (72, 96, 3) for f in frames)
    assert np.isfinite(frames[0]).all()


def test_studio_query_parsing():
    spec, t = spec_from_query({"preset": ["silk-curtain"], "wind": ["1.5"], "t": ["2"]}, preview=True)
    assert spec.preset == "silk-curtain" and spec.wind_speed == 1.5 and t == 2
    assert spec.quality == "preview"
    with pytest.raises(ValueError):
        spec_from_query({"preset": ["nope"]}, preview=True)


@pytest.fixture
def studio():
    httpd = make_server("127.0.0.1", 0)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_studio_index_and_presets(studio):
    html = urllib.request.urlopen(studio + "/").read().decode()
    assert "LOOMCLOTH" in html and "Export MP4" in html
    data = json.loads(urllib.request.urlopen(studio + "/api/presets").read())
    assert len(data) == 6


def test_studio_frame_and_png_export(studio):
    r = urllib.request.urlopen(studio + "/api/frame?preset=velvet-stage&t=0.5&wind=1.2")
    assert r.headers["Content-Type"] == "image/jpeg" and len(r.read()) > 1000
    r = urllib.request.urlopen(studio + "/api/frame?preset=velvet-stage&t=0.2")
    assert r.status == 200
    r = urllib.request.urlopen(studio + "/api/export?preset=royal-banner&format=png&width=120&height=90&t=0.4")
    assert r.headers["Content-Type"] == "image/png"


def test_studio_errors(studio):
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(studio + "/api/frame?preset=bad")
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(studio + "/missing")
    assert e.value.code == 404
