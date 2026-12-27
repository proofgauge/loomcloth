"""Validate local media and rebuild the offline study booklet."""

import csv
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image

from fabric import DEFAULTS


def pack(media, checks, out):
    here = Path(__file__).resolve().parent
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in DEFAULTS:
            jpg = media / (name + ".jpg")
            with Image.open(jpg) as img:
                assert img.size == (1280, 800)
                img.verify()
            z.write(jpg, jpg.name)
            path = media / (name + ".mp4")
            data = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_streams",
                        "-count_frames",
                        "-of",
                        "json",
                        str(path),
                    ]
                )
            )
            (v,) = data["streams"]
            assert v["codec_type"] == "video" and v["codec_name"] == "h264"
            assert (
                v["r_frame_rate"] == "24/1"
                and float(v["duration"]) == 4
                and v["nb_read_frames"] == "96"
            )
            assert v["width"] == 864 and v["height"] == 486
            z.write(path, path.name)
        for f in ["summary.csv", "all-frames.csv"]:
            with (checks / f).open() as data:
                cases = list(csv.DictReader(data))
            assert len(cases) == (14 if f == "summary.csv" else 1368)
            assert all(
                not int(r[k])
                for r in cases
                for k in ["self_hits", "object_hits", "floor_hits", "jump"]
            )
            assert {r["study"] for r in cases}.issuperset(DEFAULTS)
            z.write(checks / f, f)
        for f in [
            "index.html",
            "notes.md",
            "sources.md",
            "NOTICE.md",
            "Apache-2.0.txt",
            "直し方.md",
        ]:
            z.write(here / f, f)
        z.write(here.parent / "LICENSE", "LICENSE")
    if buf.tell() > 25_000_000:
        raise ValueError("ZIP size")
    with zipfile.ZipFile(buf) as z:
        if z.testzip():
            raise ValueError("ZIP integrity")
        print("ZIP", len(z.namelist()), "entries", len(buf.getvalue()), "bytes")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(buf.getbuffer())


if __name__ == "__main__":
    pack(*map(Path, sys.argv[1:]))
