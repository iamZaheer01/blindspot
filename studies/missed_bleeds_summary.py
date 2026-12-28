"""Do the AI's real misses sit where Blindspot says they should?  python studies/missed_bleeds_summary.py

Written before the AI was run on the 155 new scans. Rules fixed in advance:

- A scan has a bleed if at least 2 of the 3 CQ500 radiologists said so; kinds of bleed are decided the same way.
- A miss is a scan score of 50% or less, the same alarm level as in every earlier study.
- Main question: are bleeds against the skull (subdural or epidural, nothing inside the brain) missed more often than
  bleeds inside the brain (in the tissue or ventricles, nothing subdural or epidural)? One-sided Fisher test on the
  155 new scans only, because the other 50 or so had been seen already.
- Side checks: the same on all 205; without old (chronic) blood, which is darker than what Blindspot plants; without
  bleeds that one radiologist did not see; and scores compared by rank, in case there are too few misses.
- Bleeds only in the folds of the brain (subarachnoid) and mixed cases are listed separately. Blindspot never plants
  the first, so it makes no prediction there.

Added after seeing the results: misses compared with how many doctors saw the bleed. Two scans were first read from a
version with contrast dye and one from a chest scan in the same zip; all three were replaced and scored again.
"""

import csv
import json
from pathlib import Path

from scipy.stats import fisher_exact, mannwhitneyu

DATA = Path(__file__).parents[1] / "data"
GROUPS = ("against the skull", "inside the brain", "both", "only in the folds", "kind not agreed")


def votes(row, sign):
    return sum(int(row[f"R{i}:{sign}"]) for i in (1, 2, 3))


def group(row):
    outer = votes(row, "SDH") >= 2 or votes(row, "EDH") >= 2
    inner = votes(row, "IPH") >= 2 or votes(row, "IVH") >= 2
    if outer or inner:
        return GROUPS[2] if outer and inner else GROUPS[0] if outer else GROUPS[1]
    return GROUPS[3] if votes(row, "SAH") >= 2 else GROUPS[4]


def bleeds():
    with open(DATA / "cq500" / "labels" / "reads.csv", encoding="utf8") as file:
        rows = {int(row["name"].rsplit("-", 1)[-1]): row for row in csv.DictReader(file)}
    return {n: row for n, row in rows.items() if votes(row, "ICH") >= 2}


def compare(title, scans, rows):
    outer, inner = ([s["score"] for s in scans if group(rows[s["scan"]]) == g] for g in GROUPS[:2])
    if not outer or not inner:
        return print(f"{title}: not enough scans")
    missed = [sum(v <= 0 for v in side) for side in (outer, inner)]
    p = fisher_exact([[missed[0], len(outer) - missed[0]], [missed[1], len(inner) - missed[1]]], "greater").pvalue
    rank = mannwhitneyu(outer, inner, alternative="less")
    lower = 1 - rank.statistic / len(outer) / len(inner)
    print(f"{title}: skull {missed[0]}/{len(outer)}, inside {missed[1]}/{len(inner)}, p {p:.3g};", end=" ")
    print(f"a skull bleed scores lower {lower:.0%} of the time, p {rank.pvalue:.3g}")


if __name__ == "__main__":
    rows = bleeds()
    new = [json.loads(p.read_text(encoding="utf8")) for p in (DATA / "missed").glob("scan-*.json")]
    failed = {s["scan"]: s["failed"] for s in new if "failed" in s}
    new = [s for s in new if "failed" not in s]
    seen = [json.loads(p.read_text(encoding="utf8")) for p in (DATA / "real-bleeds").glob("*.json")]
    seen = [{"scan": s["scan"], "score": s["whole"]} for s in seen if s["scan"] in rows and "whole" in s]
    print(len(rows), "scans with a bleed;", len(new), "new,", len(seen), "seen before; could not be read:", failed)
    for name in GROUPS:
        some = [s for s in new if group(rows[s["scan"]]) == name]
        print(f"  {name}: missed {sum(s['score'] <= 0 for s in some)} of {len(some)}")
    compare("MAIN, new scans", new, rows)
    compare("all scans", new + seen, rows)
    compare("no old blood", [s for s in new if votes(rows[s["scan"]], "ChronicBleed") == 0], rows)
    compare("all 3 doctors agree", [s for s in new if votes(rows[s["scan"]], "ICH") == 3], rows)
    split = {v: [s["score"] <= 0 for s in new if votes(rows[s["scan"]], "ICH") == v] for v in (3, 2)}
    table = [[sum(split[v]), len(split[v]) - sum(split[v])] for v in (2, 3)]
    print("AFTERTHOUGHT, missed by doctors who saw it:", end=" ")
    print({v: f"{sum(m)}/{len(m)}" for v, m in split.items()}, f"p {fisher_exact(table).pvalue:.2g}")
    print("misses:")
    for s in sorted(new + seen, key=lambda s: s["score"]):
        if s["score"] <= 0:
            row = rows[s["scan"]]
            kinds = {k: votes(row, k) for k in ("ICH", "IPH", "IVH", "SDH", "EDH", "SAH", "ChronicBleed")}
            print(" ", s["scan"], round(s["score"], 2), group(row), kinds, s.get("series", "seen before"))
