"""Chart what each planted bleed needed in the real scans:  python studies/real_figure.py"""

import numpy as np
from figures import BLUE, IMAGES, INK, PAGE, QUIET, plt
from per_patient import load

NEVER = 60  # where "never caught" is drawn on the size axis

rows = load()
scans = sorted({r[0] for r in rows})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, kind, title in zip(axes, ("blob", "sheet"), ("Balls in the brain", "Thin layers on the skull"), strict=True):
    for y, scan in enumerate(scans):
        sizes = np.array([r[3] for r in rows if r[0] == scan and r[2] == kind])
        x = np.where(np.isinf(sizes), NEVER, sizes)
        jitter = np.random.default_rng(y).uniform(-0.27, 0.27, len(x))
        ax.scatter(x, y + jitter, s=26, color=BLUE, alpha=0.6, edgecolor=PAGE, linewidth=0.5)
        ax.plot([np.median(x)] * 2, [y - 0.36, y + 0.36], color=INK, lw=2.5)
    ax.axvline(42, color="#30363d", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 85)
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, NEVER], ["0.1", "0.3", "1", "3", "10", "30", "never"])
    ax.minorticks_off()
    ax.set_yticks(range(len(scans)), [f"Patient {'ABCD'[i]}" for i in range(len(scans))])
    ax.set_title(title, loc="left", fontsize=13)
    ax.set_xlabel("Size needed before the AI noticed (ml)")
    ax.grid(axis="x", color="#21262d")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
axes[0].invert_yaxis()
fig.text(0.99, 0.01, "Each dot is one planted bleed. White bar: the middle one.", ha="right", color=QUIET)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(IMAGES / "real-ai.png", dpi=130)
