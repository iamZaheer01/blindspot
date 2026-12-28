import numpy as np
import pytest

from blindspot import REGIONS, Bleed
from blindspot.bleed import KINDS
from blindspot.limit import random_bleed
from blindspot.phantom import make_head


def place(head, region, seed=0):
    spots = np.argwhere(head.region == REGIONS.index(region))
    return spots[np.random.default_rng(seed).integers(len(spots))]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("ml", [0.1, 0.5, 2, 10, 30])
def test_volume_is_what_was_asked_for(head, kind, ml):
    bleed = Bleed(head, place(head, "edge", 4), kind, seed=1)
    assert bleed.share(ml).sum() * head.voxel_ml == pytest.approx(ml, rel=0.03)


@pytest.mark.parametrize("kind", KINDS)
def test_blood_never_enters_bone(head, kind):
    for seed in range(4):
        bleed = Bleed(head, place(head, "skull base", seed), kind, seed=seed)
        changed = bleed.plant(30) != head.hu
        assert changed.any() and not (changed & ~head.brain).any()


def test_bigger_contains_smaller(head):
    bleed = Bleed(head, place(head, "deep"), "blob", seed=2)
    shares = [bleed.share(ml) for ml in (1, 3, 9, 27)]
    for small, big in zip(shares, shares[1:], strict=False):
        assert (big - small).min() > -0.02


def test_blood_reads_as_blood_and_noise_survives(head):
    bleed = Bleed(head, place(head, "deep", 1), "blob", seed=3, blood_hu=65)
    core = bleed.share(20) > 0.999
    inside = bleed.plant(20)[bleed.box][core]
    assert inside.mean() == pytest.approx(65, abs=1)
    noise = (head.hu - head.background)[bleed.box][core].std()
    assert 0.5 * noise < inside.std() < 1.1 * noise


def test_blood_hides_the_fluid_it_covers():
    calm = make_head(3, noise=0.5, streaks=0)
    fluid = np.argwhere(calm.brain & (calm.depth > 25) & (calm.hu < 9))
    bleed = Bleed(calm, fluid[len(fluid) // 2], "blob", seed=0, blood_hu=65)
    core = bleed.share(20) > 0.999
    assert calm.hu[bleed.box][core].min() < 10  # there was fluid here
    assert bleed.plant(20)[bleed.box][core].min() > 60


def test_nothing_planted_changes_nothing(head):
    copy = head.hu.copy()
    bleed = Bleed(head, place(head, "deep"), seed=0)
    assert np.array_equal(bleed.plant(0), copy)
    bleed.plant(30)
    assert np.array_equal(head.hu, copy)


def test_sheets_hug_the_skull(head):
    spots = np.argwhere((head.region == REGIONS.index("edge")) & (head.depth < 3))
    where = spots[len(spots) // 2]
    depth = {}
    for kind in ("sheet", "blob"):
        bleed = Bleed(head, where, kind, seed=0)
        depth[kind] = np.average(head.depth[bleed.box], weights=bleed.share(20))
    assert depth["sheet"] < 0.7 * depth["blob"]


def test_held_out_kinds_never_overlap_with_the_ones_that_set_limits(head):
    rng = np.random.default_rng(0)
    used = {random_bleed(head, r, rng).kind for r in REGIONS for _ in range(8)}
    kept = {random_bleed(head, r, rng, held_out=True).kind for r in REGIONS for _ in range(8)}
    assert used == {"blob", "sheet"} and kept == {"cluster", "band"}


def test_bad_requests_are_refused(head):
    with pytest.raises(ValueError, match="inside the skull"):
        Bleed(head, (0, 0, 0))
    with pytest.raises(ValueError, match="kind"):
        Bleed(head, place(head, "deep"), "puddle")
    with pytest.raises(ValueError, match="no room"):
        Bleed(head, place(head, "deep"), max_ml=2000)
    with pytest.raises(ValueError, match="between 0"):
        Bleed(head, place(head, "deep"), max_ml=10).share(11)
