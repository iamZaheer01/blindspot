"""A head CT, the space inside its skull, and the regions we report on.

Arrays are ordered (slice, row, column), slice 0 at the skull base. Values are Hounsfield units (HU):
water is 0, brain about 30, fresh blood about 60, bone several hundred.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import ndimage as ndi

REGIONS = ("skull base", "top", "edge", "deep")


@dataclass(frozen=True)
class Scan:
    hu: np.ndarray
    spacing: tuple[float, float, float]  # millimetres per voxel: slice, row, column
    brain: np.ndarray  # True inside the skull

    def __post_init__(self):
        if self.hu.shape != self.brain.shape or self.hu.ndim != 3:
            raise ValueError("hu and brain must be 3D arrays of the same shape")
        if min(self.spacing) <= 0:
            raise ValueError("spacing must be positive")
        if not self.brain.any():
            raise ValueError("the brain mask is empty")

    @property
    def voxel_ml(self) -> float:
        return float(np.prod(self.spacing)) / 1000

    @cached_property
    def depth(self) -> np.ndarray:
        """Millimetres from each voxel inside the skull to the nearest voxel outside it."""
        return ndi.distance_transform_edt(np.pad(self.brain, 1), sampling=self.spacing)[1:-1, 1:-1, 1:-1]

    @cached_property
    def background(self) -> np.ndarray:
        """The local tissue value, with the noise smoothed away and no bone leaking in."""
        return smooth_inside(self.hu, self.brain, self.spacing, 4.0)

    @cached_property
    def grain(self) -> np.ndarray:
        """Just the scanner noise: fine detail, capped so edges between tissues don't count as noise."""
        fine = np.where(self.brain, self.hu - smooth_inside(self.hu, self.brain, self.spacing, 2.0), 0)
        usual = 1.4826 * np.median(np.abs(fine[self.brain]))
        return np.clip(fine, -2.5 * usual, 2.5 * usual).astype(np.float32)

    @cached_property
    def region(self) -> np.ndarray:
        """Index into REGIONS for each voxel, -1 outside the skull.

        These are plain geometry, not anatomy: the lowest 30 mm, the highest 25 mm, then whatever lies
        within 10 mm of the skull, then the rest.
        """
        z = np.arange(self.hu.shape[0]) * self.spacing[0]
        used = z[self.brain.any(axis=(1, 2))]
        height = z[:, None, None]
        out = np.where(self.depth < 10, 2, 3)
        out = np.where(height > used.max() - 25, 1, out)
        out = np.where(height < used.min() + 30, 0, out)
        return np.where(self.brain, out, -1).astype(np.int8)


def brain_box(brain, spacing, margin_mm=10.0):
    """The smallest box around the inside of the skull, plus a margin."""
    where = np.argwhere(brain)
    pad = np.ceil(margin_mm / np.asarray(spacing)).astype(int)
    low, high = np.maximum(where.min(0) - pad, 0), np.minimum(where.max(0) + pad + 1, brain.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))


def crop(scan: Scan, margin_mm=10.0) -> Scan:
    """Cut away the empty space around the head's inside, so everything after runs faster."""
    box = brain_box(scan.brain, scan.spacing, margin_mm)
    return Scan(scan.hu[box], scan.spacing, scan.brain[box])


def smooth_inside(values, mask, spacing, sigma_mm):
    """Gaussian smoothing that only averages over voxels inside the mask."""
    sigma = [sigma_mm / s for s in spacing]
    weight = ndi.gaussian_filter(mask.astype(np.float32), sigma, truncate=3)
    total = ndi.gaussian_filter(np.where(mask, values, 0).astype(np.float32), sigma, truncate=3)
    return np.where(mask, total / np.maximum(weight, 1e-6), 0).astype(np.float32)


def find_brain(hu, spacing):
    """Find the space inside the skull: soft tissue, cut off from the scalp by bone.

    Shrinking first breaks thin links through gaps in the skull base; growing back restores the edge.
    Slices below the first one with a fifth of the widest slice's area hold mostly spinal canal, so they go.
    """
    calm = ndi.gaussian_filter(hu.astype(np.float32), [0, 1.0 / spacing[1], 1.0 / spacing[2]])
    soft = (calm > -25) & (calm < 110)
    core = ndi.distance_transform_edt(np.pad(soft, 1), sampling=spacing)[1:-1, 1:-1, 1:-1] > 5
    labels, count = ndi.label(core)
    if count == 0:
        raise ValueError("no soft tissue found: are the values in Hounsfield units?")
    largest = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    grown = ndi.distance_transform_edt(~largest, sampling=spacing) <= 5.5
    brain = ndi.binary_fill_holes(grown & soft)
    area = brain.sum(axis=(1, 2))
    brain[: np.argmax(area > 0.2 * area.max())] = False
    return brain
