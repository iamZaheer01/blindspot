"""What Blindspot needs from an AI, and a simple stand-in used until a real one is plugged in.

A detector is anything that can be called with a Scan and gives back a reader; the reader takes HU values
for that same head and returns a score, higher meaning "more likely a bleed". The two steps let a detector
do slow set-up work once per patient.
"""

import numpy as np
from scipy import ndimage as ndi

from .scan import Scan


class BrightSpotDetector:
    """Looks for spots brighter than healthy brain, judged against the graininess around them.

    It is not a neural network and is not meant to be good. It has honest weaknesses to find: it loses
    small bleeds, thin layers against the skull, and anything in a grainy or streaky part of the scan.
    """

    HEALTHY_HU = 36.0

    def __init__(self, sizes_mm=(2.0, 4.0, 8.0)):
        self.sizes_mm = sizes_mm

    def __call__(self, scan: Scan):
        # Voxels touching bone are smeared by it, so they are left out.
        clean = scan.brain & (scan.depth > 1.5 * scan.spacing[1])
        where = np.argwhere(clean)
        box = tuple(slice(a, b + 1) for a, b in zip(where.min(0), where.max(0), strict=True))
        mask = clean[box]
        spacing = np.asarray(scan.spacing)

        def smooth(values, sigma):
            return ndi.gaussian_filter(values, sigma / spacing, truncate=2.5)

        solid = mask.astype(np.float32)
        weight = {s: np.maximum(smooth(solid, s), 1e-3) for s in self.sizes_mm}
        enough = {s: mask & (weight[s] > 0.3) for s in self.sizes_mm}

        # The noise level changes slowly across a head, so it is measured on a grid three times coarser.
        rows, cols = (np.arange(0, n, 3) for n in mask.shape[1:])
        back = np.ix_(range(mask.shape[0]), np.arange(mask.shape[1]) // 3, np.arange(mask.shape[2]) // 3)

        def coarse(values):
            sums = np.add.reduceat(np.add.reduceat(values, rows, axis=1), cols, axis=2)
            return ndi.gaussian_filter(sums, 12.0 / (spacing * [1, 3, 3]), truncate=2.5)

        count = np.maximum(coarse(solid), 1e-3)

        def coarse_rms(values):
            return np.sqrt(np.maximum(coarse(values**2) / count, 0))[back]

        def read(hu) -> float:
            values = np.where(mask, np.clip(hu[box], -20, 100), 0).astype(np.float32)
            layer = {s: smooth(values, s) / weight[s] for s in self.sizes_mm}
            fine = np.where(mask, np.clip(values - layer[self.sizes_mm[0]], -25, 25), 0)
            grain = coarse_rms(fine)
            best = -np.inf
            for size, seen in enough.items():
                # Averaging over a wider spot cancels more noise; 1.5 HU stands for normal tissue variation.
                doubt = 1.5 + grain * min(1.3 / size, 1)
                best = max(best, float(((layer[size] - self.HEALTHY_HU) / doubt)[seen].max()))
            return best

        return read


def pick_threshold(detector, clear_scans, false_alarms=0.05) -> float:
    """The score above which the detector calls a bleed, set so few clear scans are flagged."""
    scores = np.sort([detector(s)(s.hu) for s in clear_scans])
    keep = int(np.ceil((1 - false_alarms) * (len(scores) + 1)))
    if keep > len(scores):
        raise ValueError(f"{len(scores)} clear scans are too few for a {false_alarms:.0%} false-alarm rate")
    return float(scores[keep - 1])
