"""Score the real-bleed test:  python studies/real_bleeds_summary.py

This scoring was written before any results were seen. A first run was then thrown away, because outlines on tilted
scans were misplaced and erasing left faint rings; both were fixed by looking at pictures, and all scans were rerun.

1. Size: how much bigger or smaller must a planted bleed be than a real one at the same spot?
2. Promise: is the real bleed noticed by the size limit set from planted bleeds in the four clear patients?
"""

import json
from pathlib import Path

import numpy as np
from per_patient import load as clear_patients
from scipy.stats import spearmanr, wilcoxon

from blindspot import upper_limit

DATA = Path(__file__).parents[1] / "data"


def middle(ratio, rng):
    """Typical ratio with a 95% range, from resampling patients."""
    logs = np.log(ratio)
    again = [np.median(rng.choice(logs, len(logs))) for _ in range(4000)]
    return [round(float(np.exp(v)), 2) for v in (np.median(logs), *np.percentile(again, [2.5, 97.5]))]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    found = [json.loads(p.read_text(encoding="utf8")) for p in (DATA / "real-bleeds").glob("*.json")]
    failed = [f for f in found if "failed" in f]
    ran = [f for f in found if "failed" not in f]
    print(len(found), "scans;", len(failed), "failed:", [(f["scan"], f["failed"][:80]) for f in failed])
    print("whole scan flagged:", sum(f["whole"] > 0 for f in ran), "of", len(ran))
    print(
        "missed whole:", [(f["scan"], round(f["outline_ml"], 1), round(f["whole"], 2)) for f in ran if f["whole"] <= 0]
    )
    grey = [f["scan"] for f in ran if f["blood_hu"] and f["blood_hu"][1] < 25]
    print("outline is not blood (typical brightness under 25 HU):", grey)
    ran = [f for f in ran if f["scan"] not in grey]
    clear = [f for f in ran if f["erased"] <= 0]
    print("clear once erased:", len(clear), "| still flagged:", sorted(f["scan"] for f in ran if f["erased"] > 0))
    use = [f for f in clear if f.get("real_needed") is not None and len(f.get("planted_needed", [])) == 3]
    print("usable:", len(use), "| dropped:", [(f["scan"], f.get("problem")) for f in clear if f not in use])

    for name in ("all", "blob", "sheet"):
        some = [f for f in use if name in ("all", f["kind"])]
        if not some:
            continue
        real = np.array([f["real_needed"] for f in some])
        fake = np.array([np.median(f["planted_needed"]) for f in some])
        both = np.isfinite(real) & np.isfinite(fake)
        print(f"\n{name}: {len(some)} patients, both noticed in {both.sum()}")
        print(
            "  real never noticed:",
            [
                (f["scan"], round(f["max"], 1))
                for f in [{**f, "max": min(f["largest_ml"], 30)} for f in some]
                if np.isinf(f["real_needed"])
            ],
        )
        print("  planted never noticed:", [f["scan"] for f, p in zip(some, fake, strict=True) if np.isinf(p)])
        if both.sum() > 5:
            print("  middle size, real and planted:", np.round([np.median(real[both]), np.median(fake[both])], 2))
            print(
                "  real / planted size:",
                middle(real[both] / fake[both], rng),
                "p",
                round(float(wilcoxon(np.log(real[both] / fake[both])).pvalue), 4),
            )
            print(
                "  within 3x of each other:",
                int((np.abs(np.log(real[both] / fake[both])) <= np.log(3)).sum()),
                "of",
                both.sum(),
            )
            print("  rank agreement:", round(float(spearmanr(real, fake).statistic), 2))

    rows = clear_patients()
    print("\npromise, by region and kind:")
    kept = tested = 0
    for region in ("skull base", "top", "edge", "deep"):
        limit = upper_limit([r[3] for r in rows if r[1] == region])
        here = [f for f in use if f["region"] == region]
        ok = [f["real_needed"] <= limit for f in here if min(f["largest_ml"], 30) >= limit]
        print(
            f"  {region}: limit {limit:.1f} ml, {len(here)} real bleeds,",
            f"{len(ok)} big enough to test, {sum(ok)} noticed by the limit",
        )
        kept, tested = kept + sum(ok), tested + len(ok)
    print("  total", kept, "of", tested)
