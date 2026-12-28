import io
import zipfile

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid  # noqa: E402

from blindspot.dicom import Visit, list_series, nifti_affine, shrink, thickest, to_volume  # noqa: E402


def make_slice(stored, place, tilt=0.0, thick=5.0):
    d = Dataset()
    d.file_meta = FileMetaDataset()
    d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    d.file_meta.MediaStorageSOPClassUID = d.SOPClassUID = CTImageStorage
    d.file_meta.MediaStorageSOPInstanceUID = d.SOPInstanceUID = generate_uid()
    d.Rows, d.Columns = stored.shape
    d.PixelSpacing, d.SliceThickness = [0.5, 0.5], thick
    d.ImagePositionPatient = [float(v) for v in place]
    d.ImageOrientationPatient = [1, 0, 0, 0, round(float(np.cos(tilt)), 8), round(float(-np.sin(tilt)), 8)]
    d.RescaleSlope, d.RescaleIntercept = 1, -1024
    d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
    d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 0
    d.PixelData = stored.astype("<u2").tobytes()
    return d


def make_stack(count=8, tilt=0.0, gap=5.0, thick=5.0):
    """Scan an upright rod: with the scanner tilted, it lands on a different row in every slice."""
    files = []
    for k in range(count):
        z = k * gap / np.cos(tilt)
        rows = np.arange(80) * 0.5  # distance along the slice from its first row
        # A rod that is at right angles to the slices, so straightening should line it up.
        centre = 20 - z * np.sin(-tilt)
        stored = np.where(np.abs(rows - centre) < 2, 1084, 0)[:, None] * np.ones(40)
        files.append(make_slice(stored, (0, 0, z), tilt, thick))
    return files


def test_values_order_and_spacing():
    hu, spacing = to_volume(make_stack()[::-1])
    assert hu.shape == (8, 80, 40) and spacing == (5.0, 0.5, 0.5)
    assert set(np.unique(hu)) == {-1000.0, 60.0}


def test_lowest_slice_comes_first():
    files = [make_slice(np.full((8, 8), 1024 + k), (0, 0, 5 * k)) for k in range(6)]
    hu, _ = to_volume([files[i] for i in (3, 0, 5, 1, 4, 2)])
    assert hu[:, 0, 0].tolist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("degrees", [-18, 8, 19.5])
def test_tilt_is_straightened(degrees):
    hu, spacing = to_volume(make_stack(tilt=np.deg2rad(degrees)))
    assert spacing[0] == pytest.approx(5, abs=0.01)
    middles = [np.flatnonzero(s[:, 0] > 0).mean() for s in hu]
    assert np.ptp(middles) <= 1.5  # pixels; unstraightened it would be over 9


def test_missing_slices_are_refused():
    files = make_stack()
    with pytest.raises(ValueError, match="missing"):
        to_volume(files[:3] + files[4:])
    with pytest.raises(ValueError, match="missing"):
        to_volume(files + files[:1])


def test_zip_is_read_and_the_thick_version_is_picked(tmp_path):
    with zipfile.ZipFile(tmp_path / "scan.zip", "w") as archive:
        for name, thick in (("thin", 0.6), ("plain", 5.0)):
            for i, f in enumerate(make_stack(5, thick=thick)):
                buffer = io.BytesIO()
                pydicom.dcmwrite(buffer, f, enforce_file_format=True)
                archive.writestr(f"visit/{name}/{i}.dcm", buffer.getvalue())
        archive.writestr("visit/notes.txt", "not an image")
    series = list_series(tmp_path / "scan.zip")
    assert set(series) == {"visit/thin", "visit/plain"}
    assert float(thickest(series)[0].SliceThickness) == 5.0
    with zipfile.ZipFile(tmp_path / "empty.zip", "w") as archive:
        archive.writestr("a.txt", "")
    with pytest.raises(ValueError, match="no DICOM"):
        list_series(tmp_path / "empty.zip")


def test_shrinking_keeps_the_average():
    hu = np.random.default_rng(0).normal(size=(3, 13, 12))
    small, spacing = shrink(hu, (5.0, 0.5, 0.5))
    assert small.shape == (3, 4, 4) and spacing == (5.0, 1.5, 1.5)
    assert small[0, 0, 0] == pytest.approx(hu[0, :3, :3].mean())


@pytest.mark.parametrize("degrees", [0, 15])
def test_a_planted_change_lands_in_the_original_slices(degrees):
    """Straighten a tilted head, change it, put it back: only the changed pixels may differ."""
    from blindspot.phantom import make_head

    head = make_head(1, shape=(30, 80, 80), spacing=(5.0, 2.5, 2.5))
    tilt = np.deg2rad(degrees)
    files = []
    for k, image in enumerate(head.hu):
        f = make_slice(np.round(np.maximum(image, -1000) + 1024), (0, 0, k * 5 / np.cos(tilt)), tilt)
        f.PixelSpacing = [2.5, 2.5]
        files.append(f)
    visit = Visit(files)
    scan = visit.scan()
    assert np.array_equal(visit.put_back(scan.hu), visit.slices)

    changed = scan.hu.copy()
    spot = tuple(np.argwhere(scan.brain)[scan.brain.sum() // 2])
    changed[spot] += 500
    moved = np.argwhere(visit.put_back(changed) != visit.slices)
    assert len(moved) == 1
    assert visit.slices[tuple(moved[0])] == scan.hu[spot]


@pytest.mark.parametrize("degrees", [0, 15])
def test_an_outline_lands_on_the_right_voxels(degrees):
    """A ball drawn in patient space on a fine, untilted grid must land on the same ball in a tilted scan."""
    from blindspot.phantom import make_head

    head = make_head(1, shape=(30, 80, 80), spacing=(5.0, 2.5, 2.5))
    tilt = np.deg2rad(degrees)
    files = []
    for k, image in enumerate(head.hu):
        f = make_slice(np.round(np.maximum(image, -1000) + 1024), (0, 0, k * 5 / np.cos(tilt)), tilt)
        f.PixelSpacing = [2.5, 2.5]
        files.append(f)
    visit = Visit(files)
    scan = visit.scan()
    middle = visit.places[15] + visit.down * 40 + visit.across * 30  # patient position, DICOM axes

    affine = np.diag([-1.0, 1.0, 1.0, 1.0])  # 1 mm voxels; first axis runs towards the patient's left
    affine[:3, 3] = middle * [-1, -1, 1] + [40, -40, -40]
    grid = np.indices((81, 81, 81)) - 40
    share = visit.outline((grid**2).sum(0) <= 15**2, affine)
    assert share.sum() * np.prod(scan.spacing) == pytest.approx(4 / 3 * np.pi * 15**3, rel=0.05)
    row, col = visit.drift[15] + [40, 30]
    expected = np.array([15, row, col]) - [b.start for b in visit._box]
    assert np.allclose(np.average(np.argwhere(share > 0.5), axis=0), expected, atol=0.6)


def test_nifti_positions_follow_the_tilt():
    tilt = np.deg2rad(15)
    files = make_stack(tilt=tilt)
    visit = Visit(files)
    affine = nifti_affine(files[::-1])  # file order must not matter
    col, row, z = 7, 20, 5
    expected = visit.places[z] + visit.down * row + visit.across * col
    found = affine @ [col, files[0].Rows - 1 - row, z, 1]
    assert np.allclose(found[:3], expected * [-1, -1, 1], atol=1e-3)
