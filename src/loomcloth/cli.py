"""Command-line interface for loomcloth."""

from __future__ import annotations

import argparse
import json
import sys
import time

from loomcloth import __version__
from loomcloth.export import infer_format, save_png, write_animation
from loomcloth.physics import PIN_MODES
from loomcloth.scene import PRESET_NAMES, PRESETS, RenderSpec, iter_animation, render_still

PIN_CHOICES = (*PIN_MODES, "corners4")


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        w, h = value.lower().split("x")
        wi, he = int(w), int(h)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"resolution must look like 1280x720, got {value!r}") from exc
    if wi < 16 or he < 16:
        raise argparse.ArgumentTypeError("resolution must be at least 16x16")
    return wi, he


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loomcloth",
        description="Procedural cloth, silk and banner physics renderer (CPU-only).",
    )
    parser.add_argument("--version", action="version", version=f"loomcloth {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("render", help="render a fabric preset to PNG, GIF or MP4")
    r.add_argument("-p", "--preset", default="royal-banner", choices=PRESET_NAMES)
    r.add_argument("-o", "--output", default="cloth.mp4", help="output path (.png, .gif or .mp4)")
    r.add_argument("-f", "--format", choices=("png", "gif", "mp4"), help="inferred from the extension by default")
    r.add_argument("--wind-speed", type=float, help="wind multiplier (1.0 = preset default)")
    r.add_argument("--turbulence", type=float, help="0 = steady wind, 1 = strongly gusty")
    r.add_argument("--gravity", type=float, help="gravity in m/s^2 (preset default otherwise)")
    r.add_argument("--stiffness", type=float, help="bending/shear stiffness 0..1 (higher = crisper folds)")
    r.add_argument("--light", type=float, help="lighting intensity multiplier")
    r.add_argument("--pin", choices=PIN_CHOICES, help="override the pinning mode")
    r.add_argument("--duration", type=float, default=3.0, help="animation length in seconds")
    r.add_argument("--fps", type=float, default=24.0)
    r.add_argument("--resolution", type=parse_resolution, default=(960, 720), help="WxH, e.g. 1920x1080")
    r.add_argument("--time", type=float, help="simulation time of the still (PNG); default is the preset warm-up")
    r.add_argument("--seed", type=int, help="wind field seed")
    r.add_argument("--no-loop", action="store_true", help="disable the seamless loop crossfade")
    r.add_argument("--supersample", type=int, default=2, choices=(1, 2, 3))
    r.add_argument("--json", action="store_true", help="print a JSON report")

    s = sub.add_parser("sheet", help="render the 3x2 proof sheet of all six presets")
    s.add_argument("-o", "--output", default="docs/proof-sheet.png")
    s.add_argument("--cell-width", type=int, default=640)
    s.add_argument("--cell-height", type=int, default=500)

    d = sub.add_parser("demo", help="render the animated 3x2 demo montage GIF")
    d.add_argument("-o", "--output", default="docs/demo.gif")
    d.add_argument("--fps", type=float, default=15.0)
    d.add_argument("--duration", type=float, default=3.0)

    st = sub.add_parser("studio", help="launch the local dark-mode web UI")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--open", action="store_true", help="open the UI in a browser")

    sub.add_parser("list", help="list presets and pinning modes")
    return parser


def _render(args: argparse.Namespace) -> int:
    fmt = infer_format(args.output, args.format)
    w, h = args.resolution
    spec = RenderSpec(
        preset=args.preset,
        width=w,
        height=h,
        fps=args.fps,
        duration=args.duration,
        wind_speed=args.wind_speed,
        turbulence=args.turbulence,
        gravity=args.gravity,
        stiffness=args.stiffness,
        light=args.light,
        pin=args.pin,
        seed=args.seed,
        supersample=args.supersample,
    )
    t0 = time.time()
    if fmt == "png":
        out = save_png(render_still(spec, args.time), args.output)
        frames = 1
    else:
        frames = spec.frames
        out = write_animation(iter_animation(spec, loop=not args.no_loop), args.output, args.fps, fmt)
    report = {
        "preset": args.preset,
        "output": str(out),
        "format": fmt,
        "frames": frames,
        "resolution": [w, h],
        "seconds": round(time.time() - t0, 2),
    }
    print(json.dumps(report) if args.json else f"wrote {out} ({fmt}, {frames} frame{'s' if frames != 1 else ''})")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "render":
            return _render(args)
        if args.command == "sheet":
            from loomcloth.sheet import render_sheet

            out = render_sheet(args.output, args.cell_width, args.cell_height)
            print(f"wrote {out}")
            return 0
        if args.command == "demo":
            from loomcloth.sheet import render_demo

            out = render_demo(args.output, fps=args.fps, duration=args.duration)
            print(f"wrote {out}")
            return 0
        if args.command == "studio":
            from loomcloth.studio import serve

            serve(args.host, args.port, open_browser=args.open)
            return 0
        if args.command == "list":
            for name in PRESET_NAMES:
                p = PRESETS[name]
                print(f"{name:14s} {p.title:14s} pin={p.pin:11s} {p.subtitle}")
            print("pinning modes:", ", ".join(PIN_CHOICES))
            return 0
    except (ValueError, RuntimeError) as exc:
        print(f"loomcloth: error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
