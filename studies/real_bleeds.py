"""Are planted bleeds as hard to see as real ones?  python studies/real_bleeds.py [scan numbers]

For each CQ500 scan with a bleed outlined by radiologists (Seg-CQ500): erase the bleed, check the AI now says "clear",
grow the real bleed back from its thickest point until the AI notices, then do the same with three planted bleeds at
that spot. A layer is planted if most of the real bleed lies within 10 mm of the skull, otherwise a ball.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from fetch_plain import is_plain

from blindspot import REGIONS, Bleed
from blindspot.dicom import Visit, list_series, nifti_affine
from blindspot.limit import size_needed
from blindspot.midl2020 import RealDetector, intel_look, load_network
from blindspot.real import RealBleed

DATA = Path(__file__).parents[1] / "data"
OUTLINES = DATA / "seg-cq500" / "data" / "volumes"
ALARM = 0.0  # log-odds, so 50%


def centre(files):
    count = [files[0].Columns / 2, files[0].Rows / 2, len(files) / 2, 1]
    return (nifti_affine(files) @ count)[:3]


def load(number):
    import nibabel as nib

    series = {k: f for k, f in list_series(DATA / "cq500" / f"CT-{number}" / "scan.zip").items() if is_plain(k)}
    drawn = nib.load(OUTLINES / f"CQ500-CT-{number}" / "ICH_mask.nii.gz")
    mask = np.asarray(drawn.dataobj) > 0
    middle = np.array([*(np.array(mask.shape) / 2), 1])

    def gap(name):
        return float(np.linalg.norm((nifti_affine(series[name]) @ middle - drawn.affine @ middle)[:3]))

    same = [k for k, f in series.items() if (len(f), f[0].Columns, f[0].Rows) == (mask.shape[2], *mask.shape[:2])]
    if not same:
        raise ValueError("cannot tell which version of the scan was outlined")
    source = min(same, key=gap)
    # Some zips hold two visits, so stay with versions that cover the same piece of space as the outlined one.
    series = {k: f for k, f in series.items() if np.linalg.norm(centre(f) - centre(series[source])) < 40}
    # Then the thickest slices, as doctors read them; on a tie, the version that was outlined.
    chosen = max(series, key=lambda k: (float(series[k][0].SliceThickness), k == source))
    visit = Visit(series[chosen])
    scan = visit.scan()
    share = visit.outline(mask, nifti_affine(series[source]))
    return visit, scan, share, chosen.rsplit("/", 1)[-1], source.rsplit("/", 1)[-1]


def study(number, network, look):
    start = time.time()
    visit, scan, share, name, source = load(number)
    out = {"scan": number, "series": name, "outlined_on": source, "spacing": visit.spacing, "slices": len(visit.slices)}
    out["brain_ml"] = float(scan.brain.sum() * np.prod(scan.spacing) / 1000)
    solid = share > 0.95
    out["outline_ml"] = float(share.sum() * np.prod(scan.spacing) / 1000)
    out["outline_in_brain"] = float((share * scan.brain).sum() / share.sum())
    out["blood_hu"] = [float(v) for v in np.percentile(scan.hu[solid], [10, 50, 90])] if solid.any() else None

    out["whole"] = RealDetector(network, visit, look)(scan)(scan.hu)
    real = RealBleed(scan, share)
    visit.slices = visit.put_back(real.clear.hu)  # from here on, the patient's "clear" scan
    read = RealDetector(network, visit, look)(real.clear)
    out["erased"] = read(real.clear.hu)
    where = real.centre
    out |= {"largest_ml": real.ml, "region": REGIONS[real.clear.region[where]], "depth": float(scan.depth[where])}
    if out["erased"] <= ALARM:
        out["real_needed"] = float(size_needed(read, ALARM, real)) if real.max_ml > 0.1 else None
        out["real_at_full"] = read(real.plant(real.max_ml))
        out["by_skull"] = float(real.share[scan.depth < 10].sum() / real.share.sum())
        kind = "sheet" if out["by_skull"] > 0.5 else "blob"
        if kind == "sheet" and scan.depth[where] >= 6:  # layers are planted at the skull, as when setting limits
            spots = np.argwhere((real.share > 0.5) & (scan.depth < 6))
            where = tuple(spots[np.argmin((((spots - where) * scan.spacing) ** 2).sum(1))])
        out["kind"], out["planted_needed"], out["planted_at_full"] = kind, [], []
        for seed in range(3):
            try:
                bleed = Bleed(real.clear, where, kind, 30.0, seed=1000 * number + seed)
            except ValueError as problem:
                out["problem"] = str(problem)
                break
            out["planted_needed"].append(float(size_needed(read, ALARM, bleed)))
            out["planted_at_full"].append(read(bleed.plant(real.max_ml)))
    out["seconds"] = round(time.time() - start)
    return out


if __name__ == "__main__":
    results = DATA / "real-bleeds"
    results.mkdir(exist_ok=True)
    network = load_network(DATA / "model" / "resnet50_lstm.pt")
    look = intel_look(network)
    for number in sys.argv[1:]:
        try:
            found = study(int(number), network, look)
        except Exception as problem:  # one odd scan must not stop the rest, but it is recorded
            found = {"scan": int(number), "failed": f"{type(problem).__name__}: {problem}"}
        (results / f"{number}.json").write_text(json.dumps(found), encoding="utf8")
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in found.items()}), flush=True)
