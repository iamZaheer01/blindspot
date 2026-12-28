"""A dry run on a few real CQ500 scans in data/cq500/CT-N/scan.zip, to check the machinery on real heads.

The stand-in detector is not a real AI, and its threshold is set on these same clear scans, so the limits
printed here say nothing about any product. Run:  python studies/first_real_scans.py 2 3 5 7 --bleeds 1
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from blindspot import Scan, find_brain, scan_limits
from blindspot.detector import BrightSpotDetector
from blindspot.dicom import list_series, shrink, thickest, to_volume
from blindspot.scan import crop

DATA = Path(__file__).parents[1] / "data" / "cq500"


def load(number):
    hu, spacing = shrink(*to_volume(thickest(list_series(DATA / f"CT-{number}" / "scan.zip"))))
    return crop(Scan(hu, spacing, find_brain(hu, spacing)))


def score(number):
    scan = load(number)
    return BrightSpotDetector()(scan)(scan.hu)


def limits(job):
    number, threshold = job
    start = time.time()
    found = scan_limits(load(number), BrightSpotDetector(), threshold, seed=number)
    return {
        "scan": number,
        "seconds": round(time.time() - start),
        "limit": {r: v.ml if np.isfinite(v.ml) else None for r, v in found.items()},
        "typical": {r: float(np.median(v.needed)) for r, v in found.items()},
        "never": {r: int(np.isinf(v.needed).sum()) for r, v in found.items()},
    }


if __name__ == "__main__":
    ask = argparse.ArgumentParser()
    ask.add_argument("clear", nargs="+", type=int)
    ask.add_argument("--bleeds", nargs="*", type=int, default=[])
    args = ask.parse_args()
    with ProcessPoolExecutor(8) as pool:
        scores = dict(zip(args.clear + args.bleeds, pool.map(score, args.clear + args.bleeds), strict=True))
        print("scores", {k: round(v, 2) for k, v in scores.items()})
        threshold = max(scores[n] for n in args.clear)
        results = list(pool.map(limits, [(n, threshold) for n in args.clear]))
    for r in results:
        print(json.dumps(r))
    (DATA / "first-run.json").write_text(json.dumps({"scores": scores, "results": results}), encoding="utf8")
