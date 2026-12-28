"""Draw the README pictures from made-up heads and studies/results.json:  python studies/figures.py"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from drawn_head import MIDDLE, drawn_head, two_bleeds
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from blindspot import blind_map, scan_limits
from blindspot.detector import BrightSpotDetector
from blindspot.phantom import make_head

ROOT = Path(__file__).parents[1]
IMAGES = ROOT / "images"
PAGE, INK, QUIET, BLUE = "#0d1117", "#f0f3f6", "#9aa4af", "#3987e5"
HEAT = LinearSegmentedColormap.from_list("heat", ["#2a1408", "#7a3412", "#d95926", "#ffb27a", "#fff0e2"])
plt.rcParams.update(
    {
        "figure.facecolor": PAGE,
        "axes.facecolor": PAGE,
        "savefig.facecolor": PAGE,
        "text.color": INK,
        "axes.labelcolor": QUIET,
        "xtick.color": QUIET,
        "ytick.color": QUIET,
        "axes.edgecolor": "#30363d",
        "font.family": "DejaVu Sans",
        "font.size": 11,
    }
)


def show(ax, hu, z):
    ax.imshow(np.clip(hu[z], 0, 80), cmap="gray", vmin=0, vmax=80, interpolation="bicubic")
    ax.set_axis_off()
    ax.set_xlim(12, 99)
    ax.set_ylim(104, 7)


def planted():
    head = drawn_head()
    ball, layer = two_bleeds(head)
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.5))
    for row, (name, bleed) in enumerate((("Ball inside the brain", ball), ("Thin layer along the skull", layer))):
        for ax, ml in zip(axes[row], (0, 1, 5, 20), strict=True):
            ax.imshow(bleed.plant(ml)[MIDDLE], cmap="gray", vmin=0, vmax=80, interpolation="bicubic")
            ax.set_axis_off()
            ax.set_title("no bleed" if ml == 0 else f"{ml} ml", fontsize=12)
        axes[row, 0].text(-0.06, 0.5, name, rotation=90, va="center", transform=axes[row, 0].transAxes, color=QUIET)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.01, wspace=0.03, hspace=0.1)
    fig.savefig(IMAGES / "planted.png", dpi=130)


def blind(results, seed):
    head = make_head(seed)
    limits = scan_limits(head, BrightSpotDetector(), results["threshold"], seed=seed)
    sizes = blind_map(head, limits)
    slices = [z for z in (9, 13, 18, 23)]
    fig, axes = plt.subplots(2, 4, figsize=(12, 7))
    for column, z in enumerate(slices):
        show(axes[0, column], head.hu, z)
        show(axes[1, column], head.hu, z)
        drawn = axes[1, column].imshow(sizes[z], cmap=HEAT, norm=LogNorm(0.3, 30), alpha=0.85)
        axes[0, column].set_title(
            ("lowest slice shown", "", "", "highest slice shown")[column], fontsize=11, color=QUIET
        )
    fig.subplots_adjust(left=0.01, right=0.9, top=0.94, bottom=0.01, wspace=0.03, hspace=0.04)
    bar = fig.colorbar(drawn, cax=fig.add_axes([0.915, 0.05, 0.014, 0.4]), ticks=[0.3, 1, 3, 10, 30])
    bar.ax.set_yticklabels(["0.3 ml", "1 ml", "3 ml", "10 ml", "30 ml"])
    bar.outline.set_visible(False)
    fig.savefig(IMAGES / "blind-map.png", dpi=130)
    print(seed, [str(limit) for limit in limits.values()])


def reliability(results):
    points = np.array(results["summary"]["reliability"])
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot([0, 100], [0, 100], color="#57606a", lw=1)
    ax.text(62, 52, "perfect match", color=QUIET, va="top")
    ax.plot(points[:, 0] * 100, points[:, 1] * 100, "o-", color=BLUE, lw=2, ms=9, mec=PAGE, mew=2)
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Blindspot said this many would be found (%)")
    ax.set_ylabel("New kinds of bleed actually found (%)")
    ax.grid(color="#21262d")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(IMAGES / "reliability.png", dpi=130)


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    results = json.loads((ROOT / "studies" / "results.json").read_text(encoding="utf8"))
    planted()
    reliability(results)
    blind(results, results["patients"][0]["seed"])
