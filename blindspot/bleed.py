"""Plant a made-up bleed of an exact volume into a scan.

A bleed is a field of "arrival times": blood fills the lowest values first. Raising the cut-off grows the
same bleed, so each size contains every smaller one. Blood never enters bone, so a bleed at the edge of
the brain moulds itself against the skull.
"""

import numpy as np
from scipy import ndimage as ndi

from .scan import Scan

KINDS = ("blob", "sheet", "cluster", "band")
BLOOD_HU = (62.0, 6.0)  # mean and spread; fresh clotted blood reads roughly 50 to 75


def _refine(values, split):
    """Straight-line interpolation onto a grid with `split` pieces per voxel along each axis."""
    out = values.astype(np.float32)
    for axis, pieces in enumerate(split):
        n = out.shape[axis]
        at = np.clip((np.arange(n * pieces) + 0.5) / pieces - 0.5, 0, n - 1)
        low = np.minimum(at.astype(int), max(n - 2, 0))
        part = (at - low).astype(np.float32).reshape([-1 if i == axis else 1 for i in range(3)])
        out = out.take(low, axis) * (1 - part) + out.take(np.minimum(low + 1, n - 1), axis) * part
    return out


class Bleed:
    """One bleed at one place in one scan, which can be planted at any size up to max_ml.

    blob     a lumpy ball, for bleeding within the brain
    sheet    a thin layer spreading along the skull
    cluster  several balls run together (kept for validation, never used to set a limit)
    band     a thicker, uneven layer along the skull (also validation only)
    """

    def __init__(self, scan: Scan, centre, kind="blob", max_ml=30.0, seed=0, blood_hu=None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if not scan.brain[tuple(centre)]:
            raise ValueError("the centre must be inside the skull")
        rng = np.random.default_rng(seed)
        self.scan, self.kind, self.centre, self.max_ml = scan, kind, tuple(int(c) for c in centre), max_ml
        self.blood_hu = float(np.clip(rng.normal(*BLOOD_HU), 48, 78)) if blood_hu is None else float(blood_hu)

        spacing = np.asarray(scan.spacing)
        flat = {"sheet": 5.0, "band": rng.uniform(2, 3.5)}.get(kind)
        if flat:
            reach = 1.4 * flat * (max_ml * 1000 / (2 / 3 * np.pi * flat**2)) ** (1 / 3)
        else:
            reach = 2.0 * (max_ml * 1000 / (4 / 3 * np.pi)) ** (1 / 3)
        half = np.ceil(reach / spacing).astype(int)
        lo = np.maximum(np.array(self.centre) - half, 0)
        hi = np.minimum(np.array(self.centre) + half + 1, scan.hu.shape)
        self.box = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))

        # Split each voxel into pieces of about 1 mm, so a voxel can be partly blood.
        self._split = np.maximum(np.ceil(spacing - 1e-9), 1).astype(int)
        piece = spacing / self._split
        coarse = scan.brain[self.box].shape
        fine = tuple(np.array(coarse) * self._split)
        axes = [
            (lo[i] + (np.arange(fine[i]) + 0.5) / self._split[i] - 0.5 - self.centre[i]) * spacing[i] for i in range(3)
        ]
        z, y, x = np.meshgrid(*[a.astype(np.float32) for a in axes], indexing="ij", sparse=True)
        lumps = ndi.gaussian_filter(rng.standard_normal(coarse).astype(np.float32), 6 / spacing, truncate=2)
        lumps = _refine(np.clip(lumps / max(lumps.std(), 1e-9), -2, 2), self._split)

        if kind == "blob":
            a, b, c = rng.uniform(0.8, 1.25, 3)
            field = np.sqrt((z / a) ** 2 + (y / b) ** 2 + (x / c) ** 2) * (1 + 0.15 * lumps)
        elif kind == "cluster":
            big = (max_ml * 1000 / (4 / 3 * np.pi)) ** (1 / 3)
            field = np.sqrt(z**2 + y**2 + x**2)
            for shift in rng.normal(0, 0.45 * big, (rng.integers(2, 5), 3)):
                other = np.sqrt((z - shift[0]) ** 2 + (y - shift[1]) ** 2 + (x - shift[2]) ** 2)
                field = np.minimum(field, other + 0.15 * big)
        else:
            depth = _refine(scan.depth[self.box], self._split)
            across = np.sqrt(z**2 + y**2 + x**2) / flat
            field = np.sqrt(depth**2 + across**2) * (1 + (0.1 if kind == "sheet" else 0.25) * lumps)

        allowed = scan.brain[self.box]
        for axis in range(3):
            allowed = np.repeat(allowed, self._split[axis], axis)
        self._field = np.where(allowed, field, np.inf).astype(np.float32)
        self._order = np.sort(self._field[allowed])
        self._piece_ml = float(np.prod(piece)) / 1000
        if self._order.size * self._piece_ml < max_ml:
            raise ValueError("there is no room here for a bleed of max_ml")

    def share(self, ml):
        """How much of each voxel in the box is blood, from 0 to 1."""
        if not 0 <= ml <= self.max_ml:
            raise ValueError(f"ml must be between 0 and {self.max_ml}")
        count = round(ml / self._piece_ml)
        if count == 0:
            return np.zeros(self.scan.brain[self.box].shape, np.float32)
        filled = self._field <= self._order[count - 1]
        s, n = self._split, self.scan.brain[self.box].shape
        share = filled.reshape(n[0], s[0], n[1], s[1], n[2], s[2]).mean(axis=(1, 3, 5), dtype=np.float32)
        # The scanner's own blur, kept inside the skull and rescaled so no blood is lost.
        blur = [0, 0.6 / self.scan.spacing[1], 0.6 / self.scan.spacing[2]]
        soft = ndi.gaussian_filter(share, blur) * self.scan.brain[self.box]
        return np.clip(soft * share.sum() / soft.sum(), 0, 1)

    def plant(self, ml):
        """The scan's HU values with this bleed in it.

        Blood replaces whatever was there, fluid included, but keeps the scan's own noise, so the bleed is
        about as grainy as its surroundings. The original scan is never changed.
        """
        out = self.scan.hu.copy()
        share = self.share(ml)
        out[self.box] += share * (self.blood_hu + self.scan.grain[self.box] - out[self.box])
        return out
