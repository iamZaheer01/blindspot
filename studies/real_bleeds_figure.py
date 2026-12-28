"""Chart real against planted bleeds at the same spots:  python studies/real_bleeds_figure.py"""

import json

import numpy as np
from figures import BLUE, IMAGES, PAGE, QUIET, plt
from real_bleeds_summary import DATA

NEVER = 70
found = [json.loads(p.read_text(encoding="utf8")) for p in (DATA / "real-bleeds").glob("*.json")]
use = [f for f in found if f.get("planted_needed")]
use = [f for f in use if not (f["blood_hu"] and f["blood_hu"][1] < 25)]
fig, ax = plt.subplots(figsize=(7.2, 6.2))
ax.plot([0.07, 40], [0.07, 40], color="#57606a", lw=1)
rng = np.random.default_rng(1)
for kind, colour, mark, name in (("blob", BLUE, "o", "Ball in the brain"), ("sheet", "#d95926", "D", "Near the skull")):
    some = [f for f in use if f["kind"] == kind]
    spread = np.exp(rng.uniform(-0.07, 0.07, (2, len(some))))  # so dots on the same grid point can be told apart
    x = np.minimum([np.median(f["planted_needed"]) for f in some], NEVER) * spread[0]
    y = np.minimum([f["real_needed"] for f in some], NEVER) * spread[1]
    ax.scatter(x, y, s=60, color=colour, marker=mark, alpha=0.85, edgecolor=PAGE, label=f"{name} ({len(some)})")
ax.set(xscale="log", yscale="log", xlim=(0.07, 40), ylim=(0.07, 100))
ticks = [0.1, 0.3, 1, 3, 10, 30]
ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
ax.set_yticks([*ticks, NEVER], [*[f"{t:g}" for t in ticks], "never"])
ax.minorticks_off()
ax.set_xlabel("Planted bleed: size needed before the AI noticed (ml)")
ax.set_ylabel("Real bleed, same spot (ml)")
ax.text(0.09, 14, "real one harder to see", color=QUIET)
ax.text(4.2, 0.22, "planted one\nharder to see", color=QUIET)
ax.grid(color="#21262d")
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(IMAGES / "real-bleeds.png", dpi=130)
print(len(use), "drawn;", sum(f["real_needed"] == 0.1 for f in use), "real ones at the smallest size tried")
