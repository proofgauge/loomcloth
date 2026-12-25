"""S5D one actual, silent 48-frame gust comparison from passed numeric poses.
Uses unchanged S5C encoder/renderer/verification. No new pose generation.
"""
from __future__ import annotations
import argparse,json,resource,time
from pathlib import Path
import numpy as np
from render_s5b_motion_review import file_sha
from probe_s5c_time import render_video
EXPECTED="d45ff51124921e6163e35237b0471a205d5e61355238dbdfcdb7f060af0d5fc6"
EVIDENCE="fd4373efa52876ad864792e9a5d05b86fb09d7d885ea5af13d270e0f13f47e49"
def run():
    ap=argparse.ArgumentParser();ap.add_argument("--actual",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False);start=time.monotonic();cpu0=time.process_time()
    assert file_sha(args.actual/"actual.npz")==EXPECTED and file_sha(args.actual/"evidence.json")==EVIDENCE
    e=json.loads((args.actual/"evidence.json").read_text())
    assert e["summary"]["allow_single_video"] and e["summary"]["complete_geometry"] and e["summary"]["retention_pass"]
    with np.load(args.actual/"actual.npz",allow_pickle=False) as z:
        P=z["positions"].copy();F=z["faces"].copy();UV=z["uv"].copy();ix=z["source_display_indices"].copy()
    assert P.shape==(48,6141,3) and F.shape==(12000,3) and np.array_equal(ix,np.arange(96,144))
    report=render_video(out,P,F,UV,start)
    old=out/"s5c-gust-review.mp4";new=out/"s5d-gust-review.mp4"
    if old.exists():old.rename(new)
    report.update(status="authored transport preview; no physics/art acceptance",input_numeric_sha256=EXPECTED,
                  input_evidence_sha256=EVIDENCE,wall_s=time.monotonic()-start,python_cpu_s=time.process_time()-cpu0,
                  maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if report["complete"]:
        assert file_sha(new)==report["proof"]["encoded_sha256"]
    (out/"evidence.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("RESULT",json.dumps({k:v for k,v in report.items() if k!="manifest"},allow_nan=False),flush=True)
if __name__=="__main__":run()
