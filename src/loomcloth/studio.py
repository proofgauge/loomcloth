"""Local dark-mode web UI for loomcloth (loomcloth studio), stdlib http.server only."""

from __future__ import annotations

import io
import json
import math
import tempfile
import threading
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from loomcloth.export import write_animation
from loomcloth.physics import PIN_MODES
from loomcloth.scene import PRESET_NAMES, PRESETS, RenderSpec, Scene, iter_animation

PREVIEW_W, PREVIEW_H = 640, 480
PIN_CHOICES = ("preset", *PIN_MODES, "corners4")

# Local HTTP export policy, separate from CLI and fixed-size preview.
# iter_animation retains float32 RGB frames and renders extra loop-blend frames.
EXPORT_MIN_SIDE = 16
EXPORT_MAX_SIDE = 1920
EXPORT_MAX_PIXELS = 1920 * 1080
EXPORT_MIN_FPS = 1.0
EXPORT_MAX_FPS = 30.0
EXPORT_MAX_DURATION = 8.0
EXPORT_MAX_PIXEL_FRAMES = 180_000_000

_STUDIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>loomcloth studio - Procedural Cloth &amp; Banner Physics</title>
<style>
  :root { --bg:#0c0a09; --panel:#141110; --card:#1b1715; --border:#2e2722; --text:#f0e9dc;
          --muted:#9c9184; --gold:#d6b068; --gold2:#f0d49a; }
  * { box-sizing:border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         background:var(--bg); color:var(--text); }
  header { display:flex; justify-content:space-between; align-items:center; padding:16px 26px;
           background:var(--panel); border-bottom:1px solid var(--border); }
  .brand { display:flex; align-items:baseline; gap:12px; }
  h1 { margin:0; font-size:20px; letter-spacing:.22em; font-weight:600; }
  .brand small { color:var(--muted); font-size:12px; letter-spacing:.04em; }
  .badge { font-size:12px; color:var(--gold2); background:#221c11; padding:5px 12px; border-radius:999px;
           border:1px solid #4a3b1e; letter-spacing:.04em; }
  main { display:grid; grid-template-columns: 330px 1fr; gap:20px; padding:20px 26px; max-width:1500px; margin:0 auto; }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; }
  h2 { margin:0 0 10px; font-size:11px; letter-spacing:.16em; color:var(--muted); text-transform:uppercase; font-weight:600; }
  .plist { display:flex; flex-direction:column; gap:6px; margin-bottom:18px; }
  .pbtn { text-align:left; padding:9px 12px; border-radius:9px; border:1px solid var(--border); background:var(--card);
          color:var(--text); cursor:pointer; font-size:13px; display:flex; gap:10px; align-items:center; }
  .pbtn .n { color:var(--gold); font-variant-numeric: tabular-nums; font-size:11px; width:18px; }
  .pbtn small { display:block; color:var(--muted); font-size:11px; margin-top:2px; }
  .pbtn:hover { border-color:#4a4038; }
  .pbtn.active { border-color:var(--gold); background:#241d12; box-shadow: inset 0 0 0 1px #5a4722; }
  .control { margin-bottom:13px; }
  .control label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-bottom:5px; }
  .control label strong { color:var(--text); font-weight:600; font-variant-numeric: tabular-nums; }
  input[type=range] { width:100%; accent-color: var(--gold); }
  select { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--border); background:var(--card); color:var(--text); }
  .stage { display:flex; flex-direction:column; gap:14px; }
  .viewport { position:relative; background:#050404; border:1px solid var(--border); border-radius:14px; overflow:hidden;
              aspect-ratio: 4 / 3; display:flex; align-items:center; justify-content:center; }
  .viewport img { width:100%; height:100%; object-fit:contain; display:block; }
  .status { position:absolute; left:14px; bottom:12px; font-size:12px; color:var(--gold2); background:rgba(10,8,6,.7);
            padding:4px 10px; border-radius:999px; border:1px solid #3a2f1c; }
  .transport { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  button.act { padding:9px 16px; border-radius:9px; border:1px solid var(--border); background:var(--card); color:var(--text);
               cursor:pointer; font-size:13px; }
  button.act:hover { border-color:var(--gold); }
  button.primary { background:linear-gradient(180deg,#3a2d16,#2a2010); border-color:#6a5226; color:var(--gold2); }
  .time { flex:1; min-width:160px; }
  .row { display:grid; grid-template-columns: 1fr 1fr; gap:10px; }
  .hint { color:var(--muted); font-size:12px; line-height:1.5; }
</style>
</head>
<body>
<header>
  <div class="brand"><h1>LOOMCLOTH</h1><small>studio · procedural cloth, silk &amp; banner physics</small></div>
  <div class="badge">CPU · NumPy XPBD solver</div>
</header>
<main>
  <aside class="panel">
    <h2>Fabric presets</h2>
    <div class="plist" id="presets"></div>
    <h2>Physics</h2>
    <div class="control"><label>Wind speed <strong id="v_wind">1.00×</strong></label><input type="range" id="wind" min="0" max="2.5" step="0.05" value="1"></div>
    <div class="control"><label>Turbulence <strong id="v_turb">preset</strong></label><input type="range" id="turb" min="0" max="1.5" step="0.05" value="0.5"></div>
    <div class="control"><label>Stiffness <strong id="v_stiff">preset</strong></label><input type="range" id="stiff" min="0" max="1" step="0.02" value="0.3"></div>
    <div class="control"><label>Gravity <strong id="v_grav">preset</strong></label><input type="range" id="grav" min="0" max="15" step="0.1" value="9.8"></div>
    <div class="control"><label>Lighting <strong id="v_light">1.00×</strong></label><input type="range" id="light" min="0.3" max="2" step="0.05" value="1"></div>
    <div class="control"><label>Pinning</label><select id="pin"></select></div>
    <h2>Output</h2>
    <div class="row">
      <div class="control"><label>Resolution</label><select id="res"><option>640x480</option><option selected>960x720</option><option>1280x960</option><option>1920x1080</option></select></div>
      <div class="control"><label>FPS</label><select id="fps"><option>12</option><option>20</option><option selected>24</option><option>30</option></select></div>
    </div>
    <div class="control"><label>Duration <strong id="v_dur">3.0 s</strong></label><input type="range" id="dur" min="1" max="8" step="0.5" value="3"></div>
    <p class="hint">Sliders marked “preset” use the fabric’s tuned defaults until you move them. For longer animations select 960x720 or smaller; 1080p at 24 FPS for 3 s fits the local export budget.</p>
  </aside>
  <section class="stage">
    <div class="viewport"><img id="view" alt="cloth preview" /><div class="status" id="status">ready</div></div>
    <div class="panel transport">
      <button class="act primary" id="play">▶ Play</button>
      <button class="act" id="reset">⟲ Reset</button>
      <input class="time" type="range" id="scrub" min="0" max="6" step="0.1" value="3">
      <button class="act" id="gif">Export GIF</button>
      <button class="act" id="mp4">Export MP4</button>
      <button class="act" id="png">Save PNG</button>
    </div>
  </section>
</main>
<script>
const PRESETS = __PRESETS__;
const PINS = __PINS__;
const EXPORT_MAX_PIXEL_FRAMES = __EXPORT_PIXEL_FRAMES__;
let state = { preset: PRESETS[0].name, wind: 1.0, turb: null, stiff: null, grav: null, light: 1.0, pin: "preset", t: 3.0 };
let playing = false, timer = null, pending = false, dirty = false;
const $ = (id) => document.getElementById(id);
const list = $("presets");
PRESETS.forEach((p, i) => {
  const b = document.createElement("button");
  b.className = "pbtn" + (i === 0 ? " active" : "");
  b.innerHTML = '<span class="n">0' + (i + 1) + '</span><span>' + p.title + '<small>' + p.subtitle + '</small></span>';
  b.onclick = () => { state.preset = p.name; document.querySelectorAll(".pbtn").forEach(x => x.classList.toggle("active", x === b)); syncPinChoices(); refresh(); };
  list.appendChild(b);
});
PINS.forEach(p => { const o = document.createElement("option"); o.value = p; o.textContent = p; $("pin").appendChild(o); });
function syncPinChoices() {
  const preset = PRESETS.find(p => p.name === state.preset);
  const four = Array.from($("pin").options).find(o => o.value === "corners4");
  four.disabled = preset.pin !== "corners4";
  if (four.disabled && state.pin === "corners4") {
    state.pin = "preset";
    $("pin").value = "preset";
  }
}
syncPinChoices();
function query(extra) {
  const q = new URLSearchParams({ preset: state.preset, wind: state.wind, light: state.light, t: state.t.toFixed(2) });
  if (state.turb !== null) q.set("turb", state.turb);
  if (state.stiff !== null) q.set("stiff", state.stiff);
  if (state.grav !== null) q.set("grav", state.grav);
  if (state.pin !== "preset") q.set("pin", state.pin);
  Object.entries(extra || {}).forEach(([k, v]) => q.set(k, v));
  return q.toString();
}
function refresh() {
  if (pending) { dirty = true; return; }
  pending = true;
  $("status").textContent = "simulating…";
  const img = new Image();
  const t0 = performance.now();
  img.onload = () => {
    $("view").src = img.src;
    $("status").textContent = "t = " + state.t.toFixed(1) + " s · " + Math.round(performance.now() - t0) + " ms";
    pending = false;
    if (dirty) { dirty = false; refresh(); }
  };
  img.onerror = () => { $("status").textContent = "render failed"; pending = false; };
  img.src = "/api/frame?" + query() + "&_=" + Date.now();
}
function bind(id, key, fmt) {
  $(id).oninput = (e) => {
    state[key] = parseFloat(e.target.value);
    $("v_" + id).textContent = fmt(state[key]);
    refresh();
  };
}
bind("wind", "wind", v => v.toFixed(2) + "×");
bind("turb", "turb", v => v.toFixed(2));
bind("stiff", "stiff", v => v.toFixed(2));
bind("grav", "grav", v => v.toFixed(1));
bind("light", "light", v => v.toFixed(2) + "×");
$("dur").oninput = e => $("v_dur").textContent = parseFloat(e.target.value).toFixed(1) + " s";
$("pin").onchange = e => { state.pin = e.target.value; refresh(); };
$("scrub").oninput = e => { state.t = parseFloat(e.target.value); refresh(); };
$("reset").onclick = () => { state.t = 0; $("scrub").value = 0; refresh(); };
$("play").onclick = () => {
  playing = !playing;
  $("play").textContent = playing ? "❚❚ Pause" : "▶ Play";
  if (playing) {
    timer = setInterval(() => {
      if (pending) return;
      state.t = state.t + 0.1;
      if (state.t > 6) state.t = 0;
      $("scrub").value = state.t;
      refresh();
    }, 120);
  } else clearInterval(timer);
};
function exportAs(fmt) {
  const [w, h] = $("res").value.split("x");
  const fps = Number($("fps").value), duration = Number($("dur").value);
  // UI selections produce whole frame counts; server validation remains authoritative.
  const n = Math.max(1, Math.round(duration * fps));
  const fade = Math.min(Math.floor(n / 3), Math.round(fps * 0.6));
  if (fmt !== "png" && Number(w) * Number(h) * (n + fade) > EXPORT_MAX_PIXEL_FRAMES) {
    $("status").textContent = "Export too large. Reduce resolution, FPS or duration.";
    return;
  }
  const q = query({ format: fmt, width: w, height: h, fps, duration });
  $("status").textContent = "exporting " + fmt.toUpperCase() + "… (this can take a minute)";
  window.location.href = "/api/export?" + q;
}
$("gif").onclick = () => exportAs("gif");
$("mp4").onclick = () => exportAs("mp4");
$("png").onclick = () => exportAs("png");
refresh();
</script>
</body>
</html>
"""


def _query_value(q: dict[str, list[str]], key: str, default: str | None) -> str | None:
    if key not in q:
        return default
    values = q[key]
    if len(values) != 1:
        raise ValueError(f"{key} must be supplied at most once")
    return values[0]


def _float(q: dict[str, list[str]], key: str, default: float | None) -> float | None:
    if key not in q:
        return default
    raw = _query_value(q, key, None)
    try:
        value = float(raw)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{key} must be a finite number") from None
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    return value


def _slider(q: dict[str, list[str]], key: str, lower: float, upper: float) -> float | None:
    value = _float(q, key, None)
    if value is not None and not lower <= value <= upper:
        raise ValueError(f"{key} must be from {lower:g} to {upper:g}")
    return value


class _SimCache:
    """Keeps simulated scenes so scrubbing forward in time does not restart from rest."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.key: tuple | None = None
        self.scene: Scene | None = None
        self.time = 0.0

    def frame(self, spec: RenderSpec, t: float) -> np.ndarray:
        key = (
            spec.preset, spec.wind_speed, spec.turbulence, spec.gravity, spec.stiffness, spec.pin, spec.seed,
            spec.quality,
        )
        with self.lock:
            if self.scene is None or key != self.key or t < self.time - 1e-9:
                self.scene = Scene(spec)
                self.key = key
                self.time = 0.0
            elif self.scene.spec.light != spec.light:
                # Lighting is render-only: reuse the simulated state, including
                # its clock, and restore the preset's light for a None override.
                self.scene.spec = replace(self.scene.spec, light=spec.light)
            while self.time < t - 1e-9:
                self.scene.step(1 / 30)
                self.time += 1 / 30
            return self.scene.render(PREVIEW_W, PREVIEW_H)


_CACHE = _SimCache()
# One process-local heavy render/export at once, without queuing request threads.
_RENDER_SLOT = threading.BoundedSemaphore(1)


def spec_from_query(q: dict[str, list[str]], preview: bool) -> tuple[RenderSpec, float]:
    preset = _query_value(q, "preset", "royal-banner")
    if preset not in PRESET_NAMES:
        raise ValueError(f"unknown preset {preset!r}")
    pin = _query_value(q, "pin", None)
    if pin in (None, "", "preset"):
        pin = None
    elif pin not in PIN_MODES and not (pin == "corners4" and PRESETS[preset].pin == "corners4"):
        raise ValueError("pin is not supported by this preset")
    spec = RenderSpec(
        preset=preset,
        wind_speed=_slider(q, "wind", 0.0, 2.5),
        turbulence=_slider(q, "turb", 0.0, 1.5),
        gravity=_slider(q, "grav", 0.0, 15.0),
        stiffness=_slider(q, "stiff", 0.0, 1.0),
        light=_slider(q, "light", 0.3, 2.0),
        pin=pin,
        quality="preview" if preview else "high",
        supersample=1 if preview else 2,
    )
    t = _float(q, "t", PRESETS[preset].warmup)
    return spec, float(np.clip(0.0 if t is None else t, 0.0, 30.0))


def _export_number(q: dict[str, list[str]], key: str, default: float) -> float:
    values = q.get(key)
    if values is None:
        return default
    if len(values) != 1:
        raise ValueError(f"{key} must be supplied at most once")
    try:
        value = float(values[0])
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{key} must be a finite number") from None
    if not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number")
    return value


def _export_settings(q: dict[str, list[str]], fmt: str) -> tuple[int, int, float, float]:
    """Bound one local export before creating a scene, iterator or files."""
    sides = (_export_number(q, "width", 960.0), _export_number(q, "height", 720.0))
    if not all(EXPORT_MIN_SIDE <= v <= EXPORT_MAX_SIDE and v.is_integer() for v in sides):
        raise ValueError(f"width and height must be whole pixels from {EXPORT_MIN_SIDE} to {EXPORT_MAX_SIDE}")
    width, height = map(int, sides)
    pixels = width * height
    if pixels > EXPORT_MAX_PIXELS:
        raise ValueError(f"export resolution exceeds {EXPORT_MAX_PIXELS:,} pixels")
    fps = _export_number(q, "fps", 24.0)
    duration = _export_number(q, "duration", 3.0)
    if not EXPORT_MIN_FPS <= fps <= EXPORT_MAX_FPS:
        raise ValueError(f"fps must be from {EXPORT_MIN_FPS:g} to {EXPORT_MAX_FPS:g}")
    if not 0 < duration <= EXPORT_MAX_DURATION:
        raise ValueError(f"duration must be positive and at most {EXPORT_MAX_DURATION:g} seconds")
    if fmt != "png":
        # Match RenderSpec.frames and iter_animation(loop=True), including
        # its additional rendered crossfade frames. Both factors are already bounded.
        frames = max(1, int(round(duration * fps)))
        fade = min(frames // 3, int(round(fps * 0.6)))
        if pixels * (frames + fade) > EXPORT_MAX_PIXEL_FRAMES:
            raise ValueError(
                f"animation exceeds the {EXPORT_MAX_PIXEL_FRAMES:,} local pixel-frame budget; "
                "reduce resolution, fps or duration"
            )
    return width, height, fps, duration


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "loomcloth-studio/1.0"

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    @contextmanager
    def _render_slot(self) -> Iterator[bool]:
        """Protect the full expensive request, including cleanup and send."""
        if not _RENDER_SLOT.acquire(blocking=False):
            self._send(
                HTTPStatus.SERVICE_UNAVAILABLE,
                b"Studio is busy rendering or exporting; retry in a moment",
                "text/plain",
                {"Retry-After": "1"},
            )
            yield False
            return
        try:
            yield True
        finally:
            _RENDER_SLOT.release()

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        url = urlparse(self.path)
        # Retain explicit blanks so bad numeric controls cannot become defaults.
        q = parse_qs(url.query, keep_blank_values=url.path in ("/api/frame", "/api/export"))
        try:
            if url.path in ("/", "/index.html"):
                presets = [{"name": p.name, "title": p.title, "subtitle": p.subtitle, "pin": p.pin} for p in PRESETS.values()]
                html = (
                    _STUDIO_HTML.replace("__PRESETS__", json.dumps(presets))
                    .replace("__PINS__", json.dumps(list(PIN_CHOICES)))
                    .replace("__EXPORT_PIXEL_FRAMES__", str(EXPORT_MAX_PIXEL_FRAMES))
                )
                self._send(HTTPStatus.OK, html.encode(), "text/html; charset=utf-8")
            elif url.path == "/api/presets":
                data = [{"name": p.name, "title": p.title, "pin": p.pin} for p in PRESETS.values()]
                self._send(HTTPStatus.OK, json.dumps(data).encode(), "application/json")
            elif url.path == "/api/frame":
                spec, t = spec_from_query(q, preview=True)
                with self._render_slot() as acquired:
                    if not acquired:
                        return
                    frame = _CACHE.frame(spec, t)
                    buf = io.BytesIO()
                    Image.fromarray((np.clip(frame, 0, 1) * 255 + 0.5).astype(np.uint8)).save(buf, "JPEG", quality=90)
                    self._send(HTTPStatus.OK, buf.getvalue(), "image/jpeg")
            elif url.path == "/api/export":
                self._export(q)
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
        except ValueError as exc:
            self._send(HTTPStatus.BAD_REQUEST, str(exc).encode(), "text/plain")

    def _export(self, q: dict[str, list[str]]) -> None:
        formats = q.get("format", ["mp4"])
        if len(formats) != 1 or formats[0] not in ("png", "gif", "mp4"):
            raise ValueError("format must be one of png, gif or mp4")
        fmt = formats[0]
        width, height, fps, duration = _export_settings(q, fmt)
        spec, t = spec_from_query(q, preview=False)
        spec.width, spec.height, spec.fps, spec.duration = width, height, fps, duration
        with self._render_slot() as acquired:
            if not acquired:
                return
            name = f"loomcloth-{spec.preset}.{fmt}"
            disp = {"Content-Disposition": f'attachment; filename="{name}"'}
            if fmt == "png":
                sc = Scene(spec)
                sc.warm(t)
                buf = io.BytesIO()
                Image.fromarray((np.clip(sc.render(), 0, 1) * 255 + 0.5).astype(np.uint8)).save(buf, "PNG")
                self._send(HTTPStatus.OK, buf.getvalue(), "image/png", disp)
                return
            with tempfile.TemporaryDirectory(prefix="loomcloth-studio-") as tmp:
                path = write_animation(iter_animation(spec), Path(tmp) / name, spec.fps, fmt)
                data = path.read_bytes()
            self._send(HTTPStatus.OK, data, "image/gif" if fmt == "gif" else "video/mp4", disp)


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    httpd = make_server(host, port)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"loomcloth studio running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
