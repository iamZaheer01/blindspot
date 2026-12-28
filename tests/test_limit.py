import numpy as np
import pytest

from blindspot import REGIONS, Bleed, blind_map, scan_limits, size_needed, upper_limit
from blindspot.detector import BrightSpotDetector, pick_threshold


class KnownDetector:
    """An AI whose blind spots we choose: it reacts once the blood passes a set size for that place."""

    def __init__(self, cutoff_ml):
        self.cutoff_ml = cutoff_ml  # one number per region

    def __call__(self, scan):
        cutoff = np.append(self.cutoff_ml, np.inf)[scan.region]
        rise = np.where(scan.brain, np.maximum(62 + scan.grain - scan.hu, 1), 1)

        def read(hu):
            blood = np.clip((hu - scan.hu) / rise, 0, None)
            if not blood.any():
                return 0.0
            middle = tuple(np.round(np.average(np.argwhere(blood > 0), axis=0, weights=blood[blood > 0])).astype(int))
            return float(blood.sum() * scan.voxel_ml / cutoff[middle])

        return read


@pytest.mark.parametrize("truth", [0.4, 2.0, 11.0])
def test_size_needed_finds_a_known_cutoff(head, truth):
    where = np.argwhere(head.region == REGIONS.index("deep"))[5000]
    bleed = Bleed(head, where, "blob", seed=0, blood_hu=62)
    read = KnownDetector([truth] * 4)(head)
    grid_step = (30 / 0.1) ** (1 / 32)
    assert truth * 0.95 <= size_needed(read, 1.0, bleed) <= truth * grid_step * 1.05


def test_never_caught_means_infinity(head):
    where = np.argwhere(head.region == REGIONS.index("deep"))[5000]
    assert size_needed(lambda hu: 0.0, 1.0, Bleed(head, where)) == np.inf


def test_regions_with_different_blind_spots_are_told_apart(small_head):
    limits = scan_limits(
        small_head, KnownDetector([12.0, 6.0, 4.0, 1.0]), 1.0, sites=29, regions=("skull base", "deep")
    )
    assert limits["skull base"].ml > 9 and limits["deep"].ml < 6
    assert "ml" in str(limits["deep"])


@pytest.mark.parametrize("sites", [29, 46, 100])
def test_the_promise_holds_as_often_as_it_says(sites):
    """The true share below the limit should reach 90% in at least 95% of repeats."""
    rng = np.random.default_rng(0)
    draws = rng.uniform(size=(8000, sites))  # for uniform values, the limit is itself the share covered
    kept = np.mean([upper_limit(row) >= 0.9 for row in draws])
    assert 0.945 <= kept <= 0.99


def test_infinite_sizes_push_the_limit_to_infinity():
    assert upper_limit([1.0] * 45 + [np.inf]) == 1.0
    assert upper_limit([1.0] * 44 + [np.inf] * 2) == np.inf


def test_too_few_sites_is_an_error():
    with pytest.raises(ValueError, match="needs 29"):
        upper_limit(np.ones(28))


def test_no_limit_for_a_scan_the_ai_flagged(small_head):
    with pytest.raises(ValueError, match="flagged"):
        scan_limits(small_head, lambda scan: lambda hu: 5.0, 1.0)


def test_same_seed_same_limits(small_head):
    run = [scan_limits(small_head, BrightSpotDetector(), 4.5, sites=29, regions=("deep",), seed=1) for _ in range(2)]
    assert np.array_equal(run[0]["deep"].needed, run[1]["deep"].needed)


def test_blind_map_is_darkest_where_the_ai_is_blind(small_head):
    limits = scan_limits(small_head, KnownDetector([15.0, 1.0, 1.0, 1.0]), 1.0, sites=29)
    sizes = blind_map(small_head, limits)
    assert np.array_equal(np.isfinite(sizes), small_head.brain)
    base = small_head.region == REGIONS.index("skull base")
    top = small_head.region == REGIONS.index("top")
    assert np.median(sizes[base]) > 3 * np.median(sizes[top])


def test_stand_in_detector_sees_big_better_than_small(head):
    read = BrightSpotDetector()(head)
    where = np.argwhere(head.region == REGIONS.index("deep"))[9000]
    bleed = Bleed(head, where, "blob", seed=0)
    scores = [read(bleed.plant(ml)) for ml in (0, 0.5, 3, 20)]
    assert scores[-1] > scores[-2] > scores[0]


def test_threshold_flags_about_the_right_share():
    class Fake:
        def __init__(self, value):
            self.hu = value

    scans = [Fake(v) for v in range(100)]
    threshold = pick_threshold(lambda scan: float, scans)
    assert sum(s.hu > threshold for s in scans) == 4
    with pytest.raises(ValueError, match="too few"):
        pick_threshold(lambda scan: float, scans[:10])
