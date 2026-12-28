"""Chart the AI's score on every new bleed scan, by kind of bleed:  python studies/missed_bleeds_figure.py"""

import json

import numpy as np
from figures import BLUE, IMAGES, PAGE, QUIET, plt
from missed_bleeds_summary import DATA, GROUPS, bleeds, group, votes

rows = bleeds()
found = [json.loads(p.read_text(encoding="utf8")) for p in (DATA / "missed").glob("scan-*.json")]
found = sorted((s for s in found if "score" in s), key=lambda s: s["scan"])
fig, ax = plt.subplots(figsize=(8.2, 5.4))
rng = np.random.default_rng(2)
labels = []
for x, name in enumerate(GROUPS):
    some = [s for s in found if group(rows[s["scan"]]) == name]
    missed = sum(s["score"] <= 0 for s in some)
    labels.append(f"{name.capitalize()}\nmissed {missed} of {len(some)}")
    for seen, colour, mark in ((3, BLUE, "o"), (2, "#d95926", "D")):
        y = [s["score"] for s in some if votes(rows[s["scan"]], "ICH") == seen]
        side = x + rng.uniform(-0.28, 0.28, len(y))
        text = {3: "All 3 doctors saw a bleed", 2: "Only 2 of 3 did"}[seen] if x == 1 else None
        ax.scatter(side, y, s=44, color=colour, marker=mark, alpha=0.85, edgecolor=PAGE, label=text)
ax.axhline(0, color="#8b949e", lw=1, ls="--")
ax.text(4.45, -0.25, "missed below this line", color=QUIET, ha="right", va="top")
chances = [0.01, 0.1, 0.5, 0.9, 0.99]
ax.set_yticks([np.log(c / (1 - c)) for c in chances], [f"{c:.0%}" for c in chances])
ax.set_xticks(range(len(GROUPS)), labels)
ax.set_xlim(-0.5, 4.5)
ax.set_ylabel("The AI's certainty that there is a bleed")
ax.grid(axis="y", color="#21262d")
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.spines[["top", "right"]].set_visible(False)
fig.legend(frameon=False, loc="upper center", ncols=2)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(IMAGES / "missed-bleeds.png", dpi=130)
