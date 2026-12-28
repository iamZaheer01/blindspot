"""Take a real bleed out of a scan, and put it back at any size, to compare it with a planted one."""

import numpy as np
from scipy import ndimage as ndi

from .scan import Scan


def erase(scan: Scan, share) -> Scan:
    """The same scan with the outlined bleed replaced by brain like that around it.

    The noise is borrowed from the mirror-image spot on the other side of the head. Reusing the noise at the
    bleed itself would leave a faint ring, because the bleed's edge is mixed into it.
    """
    spacing = np.asarray(scan.spacing)
    near = ndi.distance_transform_edt(share < 0.05, sampling=spacing) <= 3.0  # outlines often stop a little short
    near &= scan.brain
    healthy = scan.brain & ~near & (scan.hu > 15) & (scan.hu < 48)
    weight = ndi.gaussian_filter(healthy.astype(np.float32), 8 / spacing)
    fill = ndi.gaussian_filter(np.where(healthy, scan.hu, 0).astype(np.float32), 8 / spacing)
    usual = np.median(scan.hu[healthy])
    fill = (fill + 0.01 * usual) / (weight + 0.01)
    mirrored, usable = scan.grain[:, :, ::-1], healthy[:, :, ::-1]
    spare = np.random.default_rng(0).choice(scan.grain[healthy], scan.hu.shape)
    noise = np.where(usable, mirrored, spare)
    blend = ndi.gaussian_filter(near.astype(np.float32), [0, 0.6 / spacing[1], 0.6 / spacing[2]]) * scan.brain
    blend = np.maximum(blend, near)
    return Scan(scan.hu + blend * (fill + noise - scan.hu), scan.spacing, scan.brain)


class RealBleed:
    """The largest outlined bleed, which can be put back at any size, growing from its thickest point.

    It keeps its own shape, brightness and texture. Works wherever a planted Bleed does.
    """

    def __init__(self, scan: Scan, share, max_ml=30.0):
        self.scan, self.clear = scan, erase(scan, share)
        spacing = np.asarray(scan.spacing)
        share = share * scan.brain
        parts, count = ndi.label(share > 0.3, np.ones((3, 3, 3)))
        if count == 0:
            raise ValueError("no bleed inside the skull in this outline")
        part = 1 + int(np.argmax(ndi.sum_labels(share, parts, np.arange(1, count + 1))))
        inside = parts == part
        self.share = np.where(ndi.binary_dilation(inside, np.ones((3, 3, 3))), share, 0)
        self.voxel_ml = float(np.prod(spacing)) / 1000
        self.ml = float(self.share.sum()) * self.voxel_ml
        self.max_ml = min(self.ml, max_ml)
        thick = ndi.distance_transform_edt(np.pad(inside, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
        self.centre = tuple(int(v) for v in np.unravel_index(np.argmax(thick), thick.shape))
        away = [((np.arange(n) - c) * s) ** 2 for n, c, s in zip(inside.shape, self.centre, spacing, strict=True)]
        self._away = np.sqrt(away[0][:, None, None] + away[1][:, None] + away[2]).astype(np.float32)
        filled = self.share > 0
        order = np.argsort(self._away[filled])
        self._reach = self._away[filled][order]
        self._volume = np.cumsum(self.share[filled][order]) * self.voxel_ml
        self._soft = [0, 0.6 / spacing[1], 0.6 / spacing[2]]

    def plant(self, ml):
        if ml <= 0:
            return self.clear.hu.copy()
        reach = self._reach[min(np.searchsorted(self._volume, ml * (1 - 1e-6)), len(self._reach) - 1)]
        keep = (self.share > 0) & (self._away <= reach)
        soft = np.maximum(ndi.gaussian_filter(keep.astype(np.float32), self._soft), keep) * self.scan.brain
        return self.clear.hu + soft * (self.scan.hu - self.clear.hu)
