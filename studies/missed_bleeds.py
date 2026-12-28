"""Run the real AI on CQ500 scans with a bleed, to find the ones it misses:  python studies/missed_bleeds.py 10 11

Fetch the scans first with studies/fetch_plain.py. Scoring rules are in studies/missed_bleeds_summary.py.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from blindspot.dicom import Visit, list_series
from blindspot.midl2020 import intel_look, load_network, to_pictures

DATA = Path(__file__).parents[1] / "data"


def study(number, network, look):
    import torch

    ((name, files),) = list_series(DATA / "cq500" / f"CT-{number}" / "plain.zip").items()
    try:
        visit = Visit(files)
        slices, spacing = visit.slices, visit.spacing
    except ValueError:  # Blindspot needs evenly spaced slices, but this AI only needs them in order
        files = sorted(files, key=lambda f: float(f.ImagePositionPatient[2]))
        slices = np.stack([f.pixel_array * float(f.RescaleSlope) + float(f.RescaleIntercept) for f in files])
        slices, spacing = np.maximum(slices, -1000).astype(np.float32), None
    with torch.no_grad():
        per_slice = network.decide(look(to_pictures(slices)))
    scores = per_slice[:, 0].tolist()
    out = {"scan": number, "series": name.rsplit("/", 1)[-1], "spacing": spacing, "slices": len(scores)}
    return out | {"score": max(scores), "highest_slice": scores.index(max(scores)), "per_slice": scores}


if __name__ == "__main__":
    results = DATA / "missed"
    results.mkdir(exist_ok=True)
    network = load_network(DATA / "model" / "resnet50_lstm.pt")
    look = intel_look(network)
    waiting, quiet = [int(n) for n in sys.argv[1:]], 0
    while waiting and quiet < 90:  # scans can still be arriving; give up after 15 minutes without a new one
        ready = [n for n in waiting if (DATA / "cq500" / f"CT-{n}" / "plain.zip").exists()]
        for number in ready:
            try:
                found = study(number, network, look)
            except Exception as problem:  # one odd scan must not stop the rest, but it is recorded
                found = {"scan": number, "failed": f"{type(problem).__name__}: {problem}"}
            (results / f"scan-{number}.json").write_text(json.dumps(found), encoding="utf8")
            print(number, found.get("series"), found.get("failed") or round(found["score"], 2), flush=True)
            waiting.remove(number)
        quiet = 0 if ready else quiet + 1
        if waiting and not ready:
            time.sleep(10)
    print("not found:", waiting)
