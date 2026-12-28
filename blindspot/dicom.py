"""Load a head CT from a zip of DICOM files, without unpacking it to disk."""

import io
import zipfile
from collections import defaultdict

import numpy as np

from .scan import Scan, brain_box, find_brain

AIR = -1000.0


def list_series(path):
    """The scans inside a zip, as {folder name: [DICOM files]}. One visit often holds several versions."""
    import pydicom

    series = defaultdict(list)
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if name.lower().endswith(".dcm"):
                folder = name.rsplit("/", 1)[0] if "/" in name else ""
                series[folder].append(pydicom.dcmread(io.BytesIO(archive.read(name))))
    if not series:
        raise ValueError("no DICOM files in this zip")
    return dict(series)


def thickest(series):
    """The version doctors usually read: the thickest slices, up to 5 mm or so."""
    return max(series.values(), key=lambda files: float(files[0].SliceThickness))


def nifti_affine(files):
    """Where each voxel of a NIfTI copy of this series really sits (first axis along rows, second upwards).

    Converters often write tilted scans as if the slices were stacked square, which shifts anything drawn on
    them by centimetres. This takes the positions from the scan itself.
    """
    first = files[0]
    row_way, col_way = np.array(first.ImageOrientationPatient, float).reshape(2, 3)
    down, across = (way * float(mm) for way, mm in zip((col_way, row_way), first.PixelSpacing, strict=True))
    up = np.cross(row_way, col_way)
    places = np.array([f.ImagePositionPatient for f in files], float)
    places = places[np.argsort(places @ (up if up[2] > 0 else -up))]
    affine = np.eye(4)
    affine[:3, 0], affine[:3, 1] = across, -down
    affine[:3, 2] = (places[-1] - places[0]) / (len(places) - 1)
    affine[:3, 3] = places[0] + down * (first.Rows - 1)
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine


class Visit:
    """One head CT, kept both as the hospital saved it and as a straight 3D block.

    Head scans are often taken with the scanner tilted, so each slice sits a little further along than the
    one below. For the 3D block, slices are slid back into line by whole pixels, which leaves every pixel
    value untouched and can be undone exactly: an AI can be shown the original slices with a bleed added.
    """

    def __init__(self, files):
        first = files[0]
        row_way, col_way = np.array(first.ImageOrientationPatient, float).reshape(2, 3)
        up = np.cross(row_way, col_way)
        if up[2] < 0:
            up = -up
        places = np.array([f.ImagePositionPatient for f in files], float)
        order = np.argsort(places @ up)
        files, places = [files[i] for i in order], places[order]

        gaps = np.diff(places @ up)
        if len(gaps) < 4 or gaps.min() <= 0.01 or gaps.max() > 1.2 * np.median(gaps):
            raise ValueError("slices are missing, repeated or unevenly spaced")
        row_mm, col_mm = map(float, first.PixelSpacing)
        self.spacing = (float(np.median(gaps)), row_mm, col_mm)
        self.places, self.up = places, up
        self.down, self.across = col_way * row_mm, row_way * col_mm  # one row down, one column across, in mm
        drift = np.stack([places @ col_way / row_mm, places @ row_way / col_mm], 1)
        self.drift = np.round(drift - drift.min(0)).astype(int)
        self.slices = np.stack(
            [np.maximum(f.pixel_array * float(f.RescaleSlope) + float(f.RescaleIntercept), AIR) for f in files]
        ).astype(np.float32)
        self._box = tuple(slice(0, n) for n in self.slices.shape)

    def straight(self, values=None, empty=AIR):
        """The slices slid into line, lowest first. Pass values to treat another set of slices the same way."""
        values = self.slices if values is None else values
        rows, cols = values.shape[1:]
        out = np.full((len(values), *(values.shape[1:] + self.drift.max(0))), empty, np.float32)
        for z, (r, c) in enumerate(self.drift):
            out[z, r : r + rows, c : c + cols] = values[z]
        return out

    def outline(self, mask, affine, cuts=5):
        """How much of each voxel of scan() lies inside a mask drawn on another version of the same visit.

        mask and affine are as in a NIfTI file, whose x and y axes point the opposite way to DICOM's. A thick
        slice is averaged over several cuts through its thickness. Call scan() first.
        """
        to_mask = np.linalg.inv(affine) @ np.diag([-1.0, -1.0, 1.0, 1.0])
        turn, shift = to_mask[:3, :3], to_mask[:3, 3]
        rows, cols = (np.arange(n) for n in self.slices.shape[1:])
        share = np.zeros(self.slices.shape, np.float32)
        plane = (turn @ self.down)[:, None, None] * rows[:, None] + (turn @ self.across)[:, None, None] * cols
        for z, place in enumerate(self.places):
            for t in (np.arange(cuts) + 0.5) / cuts - 0.5:
                at = turn @ (place + self.up * t * self.spacing[0]) + shift
                i, j, k = np.rint(plane + at[:, None, None]).astype(int)
                ok = (i >= 0) & (j >= 0) & (k >= 0) & (i < mask.shape[0]) & (j < mask.shape[1]) & (k < mask.shape[2])
                share[z][ok] += mask[i[ok], j[ok], k[ok]] / cuts
        return self.straight(share, 0)[self._box]

    def scan(self, margin_mm=10.0) -> Scan:
        """The straight block at full detail, cut down to the inside of the skull."""
        hu = self.straight()
        brain = find_brain(hu, self.spacing)
        box = brain_box(brain, self.spacing, margin_mm)
        self._box = box
        return Scan(hu[box], self.spacing, brain[box])

    def put_back(self, hu):
        """The original slices, with the part covered by scan() replaced by hu."""
        out = self.slices.copy()
        rows, cols = out.shape[1:]
        z0, r0, c0 = (b.start for b in self._box)
        for k, block in enumerate(hu):
            r, c = r0 - self.drift[z0 + k, 0], c0 - self.drift[z0 + k, 1]
            top, left = max(-r, 0), max(-c, 0)
            bottom, right = min(rows - r, block.shape[0]), min(cols - c, block.shape[1])
            out[z0 + k, r + top : r + bottom, c + left : c + right] = block[top:bottom, left:right]
        return out


def to_volume(files):
    """Stack slices into (HU, spacing), lowest slice first, with any gantry tilt straightened out."""
    visit = Visit(files)
    return visit.straight(), visit.spacing


def shrink(hu, spacing, to_mm=1.5):
    """Average neighbouring pixels within each slice until they are close to to_mm wide."""
    by = max(round(to_mm / spacing[1]), 1)
    rows, cols = (n // by * by for n in hu.shape[1:])
    small = hu[:, :rows, :cols].reshape(len(hu), rows // by, by, cols // by, by).mean((2, 4))
    return small, (spacing[0], spacing[1] * by, spacing[2] * by)
