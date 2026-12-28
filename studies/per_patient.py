"""Does a patient's own scan predict misses better than other patients' scans?  python studies/per_patient.py

Leave-one-spot-out: guess whether the bleed at each spot is seen at each size, from the other spots in the same
scan or from the same region in other scans. "Layers" are bleeds against the skull, "balls" are everything else.
"""

import json
from pathlib import Path

import numpy as np

SIZES = np.geomspace(0.1, 30, 33)
SIZES[-1] = 30.0
PULL = 10  # how many spots' worth of belief the other patients carry in the mix


def load():
    folder = Path(__file__).parents[1] / "data" / "cq500"
    rows = []
    for path in sorted(folder.glob("real-ai-*.json")):
        study = json.loads(path.read_text(encoding="utf8"))
        for region, found in study["regions"].items():
            for needed, kind in zip(found["needed"], found["kinds"], strict=True):
                rows.append((study["scan"], region, kind, np.inf if needed is None else needed))
    return rows


def errors(patient, group, seen):
    """Squared error per spot for: other patients, own scan, and a mix."""
    out = np.full((len(seen), 3), np.nan)
    for i in range(len(seen)):
        same = group == group[i]
        own = same & (patient == patient[i])
        own[i] = False
        others = same & (patient != patient[i])
        if own.sum() < 5 or not others.any():
            continue
        a = seen[own].mean(0)
        b = np.mean([seen[others & (patient == p)].mean(0) for p in np.unique(patient[others])], axis=0)
        mix = (own.sum() * a + PULL * b) / (own.sum() + PULL)
        out[i] = [((guess - seen[i]) ** 2).mean() for guess in (b, a, mix)]
    return out


if __name__ == "__main__":
    rows = load()
    patient = np.array([r[0] for r in rows])
    group = np.array([f"{r[1]}/{r[2]}" for r in rows])
    kind = np.array([r[2] for r in rows])
    seen = np.array([r[3] for r in rows])[:, None] <= SIZES * 1.0001
    rng = np.random.default_rng(0)
    for name, pick in (("all", kind != ""), ("layers", kind == "sheet"), ("balls", kind == "blob")):
        p, g, s = patient[pick], group[pick], seen[pick]
        e = errors(p, g, s)
        per = {int(n): np.round(np.nanmean(e[p == n], 0), 4).tolist() for n in np.unique(p)}
        print(name, len(p), "others/own/mix", np.round(np.nanmean(e, 0), 4), per)
        # If patients were interchangeable, shuffling who is who within a region would not matter.
        real = np.nanmean(e[:, 0] - e[:, 1])
        chance = []
        for _ in range(300):
            shuffled = p.copy()
            for one in np.unique(g):
                where = np.flatnonzero(g == one)
                shuffled[where] = p[rng.permutation(where)]
            f = errors(shuffled, g, s)
            chance.append(np.nanmean(f[:, 0] - f[:, 1]))
        print("   own scan better by", round(real, 4), "| shuffled as good:", np.mean(np.array(chance) >= real))
