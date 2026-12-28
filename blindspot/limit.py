"""The smallest bleed an AI can be trusted to catch in one particular scan.

For each region we plant many bleeds, one at a time, and find how big each has to be before the AI reacts.
The limit is a high value among those sizes, chosen by counting alone, so that with the stated confidence
at least the stated share of planted bleeds of that size would be caught. No bell curve is assumed.

The promise covers bleeds like the planted ones. Whether real bleeds behave the same has to be checked.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import binom

from .bleed import Bleed
from .scan import REGIONS, Scan


@dataclass(frozen=True)
class Limit:
    region: str
    ml: float  # infinity when even the largest planted bleed is missed too often
    sites: np.ndarray  # (n, 3) voxel positions
    needed: np.ndarray  # (n,) millilitres each site needed; infinity when never caught
    share: float
    confidence: float
    max_ml: float

    def __str__(self):
        size = f"above {self.ml:.1f} ml" if np.isfinite(self.ml) else f"no size up to {self.max_ml:g} ml is safe"
        return f"{self.region}: {size}"


def upper_limit(needed, share=0.9, confidence=0.95) -> float:
    """A size that covers at least `share` of bleeds, with the given confidence.

    The k-th smallest of n values lies above the true `share` point with probability P(Binomial(n, share) < k).
    We take the smallest k for which that is high enough.
    """
    needed = np.sort(np.asarray(needed, float))
    ok = np.flatnonzero(binom.cdf(np.arange(len(needed)), len(needed), share) >= confidence)
    if ok.size == 0:
        least = int(np.ceil(np.log(1 - confidence) / np.log(share)))
        raise ValueError(f"{len(needed)} sites are too few: {share:.0%} at {confidence:.0%} confidence needs {least}")
    return float(needed[ok[0]])


def size_needed(read, threshold, bleed: Bleed, min_ml=0.1, steps=5) -> float:
    """How big this bleed must be before the AI reacts, by repeated halving on a log scale.

    Rounded up to the grid, never down. Assumes a bigger version of the same bleed is no harder to see.
    """
    sizes = np.geomspace(min_ml, bleed.max_ml, 2**steps + 1)
    sizes[-1] = bleed.max_ml
    if read(bleed.plant(bleed.max_ml)) <= threshold:
        return np.inf
    low, high = -1, len(sizes) - 1
    while high - low > 1:
        middle = (low + high) // 2
        if read(bleed.plant(sizes[middle])) > threshold:
            high = middle
        else:
            low = middle
    return float(sizes[high])


def random_bleed(scan: Scan, region: str, rng, max_ml=30.0, held_out=False) -> Bleed:
    """A bleed at a random spot in a region: a layer if it is by the skull, otherwise a ball."""
    spots = np.argwhere(scan.region == REGIONS.index(region))
    if len(spots) == 0:
        raise ValueError(f"this scan has no {region} region")
    for _ in range(50):
        centre = spots[rng.integers(len(spots))]
        by_skull = scan.depth[tuple(centre)] < 6
        kind = ("band" if by_skull else "cluster") if held_out else ("sheet" if by_skull else "blob")
        try:
            return Bleed(scan, centre, kind, max_ml, int(rng.integers(2**32)))
        except ValueError:
            continue  # no room for the largest size here, try another spot
    raise ValueError(f"no room for a {max_ml:g} ml bleed in the {region} region")


def scan_limits(
    scan: Scan, detector, threshold, sites=46, share=0.9, confidence=0.95, max_ml=30.0, regions=REGIONS, seed=0
) -> dict[str, Limit]:
    """The limit for each region of a scan the AI has called clear."""
    upper_limit(np.ones(sites), share, confidence)  # fail early if there are too few sites
    read = detector(scan)
    if read(scan.hu) > threshold:
        raise ValueError("the AI flagged this scan, so there is no all-clear to put a limit on")
    out = {}
    for region in regions:
        rng = np.random.default_rng([seed, REGIONS.index(region)])
        bleeds = [random_bleed(scan, region, rng, max_ml) for _ in range(sites)]
        needed = np.array([size_needed(read, threshold, b) for b in bleeds])
        where = np.array([b.centre for b in bleeds])
        out[region] = Limit(region, upper_limit(needed, share, confidence), where, needed, share, confidence, max_ml)
    return out


def blind_map(scan: Scan, limits: dict[str, Limit], reach_mm=14.0) -> np.ndarray:
    """The typical size needed around each voxel, in ml. For looking at: the promise is in the limits.

    Bleeds that were never caught count as twice the largest size tried.
    """
    total, weight = np.zeros(scan.hu.shape), np.zeros(scan.hu.shape)
    for limit in limits.values():
        for site, ml in zip(limit.sites, limit.needed, strict=True):
            total[tuple(site)] += np.log(ml if np.isfinite(ml) else 2 * limit.max_ml)
            weight[tuple(site)] += 1
    sigma = [reach_mm / s for s in scan.spacing]
    total, weight = (ndi.gaussian_filter(a, sigma, truncate=6, mode="constant") for a in (total, weight))
    return np.where(scan.brain & (weight > 0), np.exp(total / np.maximum(weight, 1e-300)), np.nan)
