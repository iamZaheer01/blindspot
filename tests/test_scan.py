import numpy as np
import pytest

from blindspot import REGIONS, Scan, find_brain
from blindspot.phantom import make_head
from blindspot.scan import crop


def test_same_seed_gives_the_same_head():
    assert np.array_equal(make_head(5).hu, make_head(5).hu)
    assert not np.array_equal(make_head(5).hu, make_head(6).hu)


def test_head_has_believable_values(head):
    assert 900 < head.brain.sum() * head.voxel_ml < 1700
    assert 25 < np.median(head.hu[head.brain]) < 40


def test_every_brain_voxel_gets_one_region(head):
    assert np.array_equal(head.region >= 0, head.brain)
    assert set(np.unique(head.region)) == {-1, 0, 1, 2, 3}
    base = np.argwhere(head.region == REGIONS.index("skull base"))[:, 0]
    top = np.argwhere(head.region == REGIONS.index("top"))[:, 0]
    assert base.max() < top.min()


@pytest.mark.parametrize("seed", range(4))
def test_brain_is_found_without_being_told(seed):
    head = make_head(seed)
    found = find_brain(head.hu, head.spacing)
    overlap = 2 * (found & head.brain).sum() / (found.sum() + head.brain.sum())
    assert overlap > 0.95


def test_smoothing_does_not_let_bone_leak_in(head):
    assert head.background[head.brain].max() < 100


def test_bad_scans_are_refused(head):
    with pytest.raises(ValueError, match="same shape"):
        Scan(head.hu, head.spacing, head.brain[1:])
    with pytest.raises(ValueError, match="empty"):
        Scan(head.hu, head.spacing, np.zeros_like(head.brain))
    with pytest.raises(ValueError, match="spacing"):
        Scan(head.hu, (5, 0, 1), head.brain)
    with pytest.raises(ValueError, match="Hounsfield"):
        find_brain(np.full((5, 20, 20), 5000.0), (5, 2, 2))


def test_spinal_canal_is_not_counted_as_brain(head):
    neck = np.full((6, *head.hu.shape[1:]), 600.0, np.float32)
    neck[:, 45:62, 45:62] = 30
    found = find_brain(np.concatenate([neck, head.hu]), head.spacing)
    assert not found[:6].any() and found[6:].any()


def test_cropping_keeps_everything_inside_the_skull(head):
    small = crop(head)
    assert small.hu.size < head.hu.size
    assert small.brain.sum() == head.brain.sum()
    assert np.array_equal(small.hu[small.brain], head.hu[head.brain])
