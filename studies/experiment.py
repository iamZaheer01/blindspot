"""Do Blindspot's limits hold up on bleeds they were not built from? Everything here is made up.

For each made-up patient the AI calls clear, we set the limits by planting balls and thin layers. Then we
plant new bleeds and see which are missed: some of the same kinds, and some of kinds the limits have never
seen (clusters and uneven bands). Run it with:  python studies/experiment.py
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from blindspot import REGIONS, scan_limits
from blindspot.detector import BrightSpotDetector
from blindspot.limit import random_bleed
from blindspot.phantom import make_head

OUT = Path(__file__).with_name("results.json")
DETECTOR = BrightSpotDetector()
AT_LIMIT, NEW = 40, 40  # bleeds per region per patient


def clear_score(seed):
    head = make_head(seed)
    return DETECTOR(head)(head.hu)


def one_patient(job):
    seed, threshold = job
    head = make_head(seed)
    read = DETECTOR(head)
    if read(head.hu) > threshold:
        return None
    limits = scan_limits(head, DETECTOR, threshold, seed=seed)
    rng = np.random.default_rng([seed, 99])
    out = {"seed": seed, "limits": {}, "needed": {}, "at_limit": {}, "new": []}
    for region, limit in limits.items():
        out["limits"][region] = limit.ml if np.isfinite(limit.ml) else None
        out["needed"][region] = [x if np.isfinite(x) else None for x in limit.needed.tolist()]
        if np.isfinite(limit.ml):
            out["at_limit"][region] = {
                name: sum(
                    read(random_bleed(head, region, rng, held_out=held).plant(limit.ml)) > threshold
                    for _ in range(AT_LIMIT)
                )
                for name, held in (("same kinds", False), ("new kinds", True))
            }
        for _ in range(NEW):
            ml = float(np.exp(rng.uniform(np.log(0.1), np.log(30))))
            found = read(random_bleed(head, region, rng, held_out=True).plant(ml)) > threshold
            out["new"].append([region, ml, bool(found)])
    return out


def auc(score, found):
    """Chance that a found bleed was rated above a missed one; ties count half."""
    score, found = np.asarray(score, float), np.asarray(found, bool)
    gap = score[found][:, None] - score[~found][None, :]
    return float((gap > 0).mean() + 0.5 * (gap == 0).mean())


def compare(patients):
    """Predict which new bleeds are found from size alone, from other patients, and from this patient's scan."""
    needed = {
        (i, r): np.array([np.inf if v is None else v for v in p["needed"][r]])
        for i, p in enumerate(patients)
        for r in REGIONS
    }
    rows = []
    for i, p in enumerate(patients):
        others = {r: np.concatenate([needed[j, r] for j in range(len(patients)) if j != i]) for r in REGIONS}
        everything = np.concatenate(list(others.values()))
        for region, ml, found in p["new"]:
            rows.append(
                [
                    i,
                    found,
                    (everything <= ml).mean(),
                    (others[region] <= ml).mean(),
                    (needed[i, region] <= ml).mean(),
                ]
            )
    rows = np.array(rows, float)
    who, found, guesses = rows[:, 0], rows[:, 1], rows[:, 2:]
    names = ("size only", "size + region, other patients", "this patient's own scan")

    def scores(pick):
        return [(auc(g[pick], found[pick]), float(((g[pick] - found[pick]) ** 2).mean())) for g in guesses.T]

    rng = np.random.default_rng(0)
    index = [np.flatnonzero(who == i) for i in range(len(patients))]
    boot = np.array(
        [scores(np.concatenate([index[j] for j in rng.integers(len(index), size=len(index))])) for _ in range(300)]
    )
    out = {n: {"auc": a, "brier": b} for n, (a, b) in zip(names, scores(slice(None)), strict=True)}
    gain = boot[:, 1, 1] - boot[:, 2, 1]
    out["own scan beats other patients by (brier, 95% range)"] = np.percentile(gain, [2.5, 97.5]).tolist()
    # Reliability: when this scan says "x% would be found", how many were?
    bins = np.clip((guesses[:, 2] * 5).astype(int), 0, 4)
    out["reliability"] = [
        [float(guesses[bins == b, 2].mean()), float(found[bins == b].mean()), int((bins == b).sum())] for b in range(5)
    ]
    return out


def main(patients=24, workers=9):
    with ProcessPoolExecutor(workers) as pool:
        scores = list(pool.map(clear_score, range(10_000, 10_200), chunksize=10))
        threshold = float(np.sort(scores)[int(np.ceil(0.95 * 201)) - 1])
        done = [r for r in pool.map(one_patient, [(s, threshold) for s in range(patients)]) if r]
    result = {"threshold": threshold, "asked": patients, "flagged": patients - len(done), "patients": done}
    result["summary"] = compare(done)
    pooled = {}
    for name in ("same kinds", "new kinds"):
        hits = [v[name] for p in done for v in p["at_limit"].values()]
        pooled[name] = {"found": sum(hits), "planted": AT_LIMIT * len(hits)}
    result["at_limit"] = pooled
    OUT.write_text(json.dumps(result), encoding="utf8", newline="\n")
    for region in REGIONS:
        values = [p["limits"][region] for p in done]
        finite = sorted(v for v in values if v is not None)
        print(f"{region}: {len(finite)}/{len(values)} have a limit; {finite[:1]} to {finite[-1:]}")
    print(json.dumps({k: result[k] for k in ("threshold", "flagged", "at_limit", "summary")}, indent=1))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
