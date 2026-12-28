"""Blindspot on real CQ500 scans with a real AI (see blindspot/midl2020.py).  python studies/real_ai.py 2 3

For each clear scan: the limit per region, then two checks. "fake": the same shapes at 10 ml, filled with ordinary
brain instead of blood, which the AI should ignore. "new": kinds of bleed the limits never saw, planted at the limit.
The alarm goes off at 50%, my choice, as the authors do not give a setting for whole scans.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from blindspot import REGIONS, scan_limits
from blindspot.dicom import Visit, list_series, thickest
from blindspot.limit import random_bleed
from blindspot.midl2020 import RealDetector, intel_look, load_network

DATA = Path(__file__).parents[1] / "data"
ALARM = 0.0  # log-odds, so 50%


def study(number, network, look):
    start = time.time()
    visit = Visit(thickest(list_series(DATA / "cq500" / f"CT-{number}" / "scan.zip")))
    scan = visit.scan()
    read = RealDetector(network, visit, look)(scan)
    out = {"scan": number, "spacing": visit.spacing, "clean": read(scan.hu), "regions": {}}
    for k, region in enumerate(REGIONS):
        limit = scan_limits(scan, lambda _: read, ALARM, regions=(region,), seed=number)[region]

        rng = np.random.default_rng([number, k])  # the same bleeds again, refilled with plain brain
        fake, kinds = [], []
        for _ in limit.sites:
            bleed = random_bleed(scan, region, rng)
            kinds.append(bleed.kind)
            inside = bleed.share(10) > 0.5
            bleed.blood_hu = float(np.median(scan.background[bleed.box][inside]))
            fake.append(read(bleed.plant(10)))

        new = []
        if np.isfinite(limit.ml):
            rng = np.random.default_rng([number, k, 1])
            new = [read(random_bleed(scan, region, rng, held_out=True).plant(limit.ml)) for _ in range(12)]
        out["regions"][region] = {
            "limit": limit.ml if np.isfinite(limit.ml) else None,
            "needed": [v if np.isfinite(v) else None for v in limit.needed],
            "sites": limit.sites.tolist(),
            "kinds": kinds,
            "fake": fake,
            "new": new,
        }
        out["seconds"] = round(time.time() - start)
        (DATA / "cq500" / f"real-ai-{number}.json").write_text(json.dumps(out), encoding="utf8")
        fooled, caught = sum(f > ALARM for f in fake), sum(s > ALARM for s in new)
        print(number, limit, f"| fakes flagged {fooled}/{len(fake)} | new caught {caught}/{len(new)}", flush=True)


if __name__ == "__main__":
    network = load_network(DATA / "model" / "resnet50_lstm.pt")
    look = intel_look(network)
    for number in sys.argv[1:]:
        study(int(number), network, look)
