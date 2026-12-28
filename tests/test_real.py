"""Taking a real bleed out and putting it back, tried on a made-up head where the truth is known."""

from types import SimpleNamespace

import numpy as np
import pytest

from blindspot import Bleed, Scan
from blindspot.phantom import make_head
from blindspot.real import RealBleed, erase


@pytest.fixture(scope="module")
def case():
    head = make_head(3)
    spots = np.argwhere(head.brain & (head.depth > 28))
    bleed = Bleed(head, spots[len(spots) // 2], "blob", seed=1, blood_hu=65)
    share = np.zeros(head.hu.shape, np.float32)
    share[bleed.box] = bleed.share(8)
    return SimpleNamespace(head=head, sick=Scan(bleed.plant(8), head.spacing, head.brain), share=share)


def test_erasing_removes_the_blood_and_nothing_else(case):
    clear = erase(case.sick, case.share)
    core = case.share > 0.95
    assert case.sick.hu[core].mean() > 60
    assert clear.hu[core].mean() == pytest.approx(case.head.hu[core].mean(), abs=4)
    where = np.argwhere(case.share > 0)
    rim = (case.share > 0.02) & (case.share < 0.5)  # no ring left behind where the edge was
    assert clear.hu[rim].mean() == pytest.approx(case.head.hu[rim].mean(), abs=3)
    far = np.ones(core.shape, bool)
    far[tuple(slice(max(a - 5, 0), b + 6) for a, b in zip(where.min(0), where.max(0), strict=True))] = False
    assert np.array_equal(clear.hu[far], case.sick.hu[far])
    assert np.array_equal(clear.hu[~case.head.brain], case.sick.hu[~case.head.brain])


def test_the_whole_bleed_put_back_is_the_original(case):
    real = RealBleed(case.sick, case.share)
    assert real.ml == pytest.approx(8, rel=0.05)
    core = real.share > 0.5
    assert np.allclose(real.plant(real.max_ml)[core], case.sick.hu[core], atol=0.01)


def test_it_grows_by_the_right_volume(case):
    real = RealBleed(case.sick, case.share)
    sizes = [((real.plant(ml) - real.clear.hu)[real.share > 0.9] > 15).sum() * real.voxel_ml for ml in (1, 2, 4)]
    assert sizes[0] < sizes[1] < sizes[2]
    assert np.array_equal(real.plant(0), real.clear.hu)


def test_an_empty_outline_is_refused(case):
    with pytest.raises(ValueError, match="no bleed"):
        RealBleed(case.sick, np.zeros_like(case.share))
