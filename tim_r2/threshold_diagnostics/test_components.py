import itertools
import math

import numpy as np
import pytest

from bounds import smallest_n, upper
from components import diagnose, first_incident_count, label, match, passes


def grid(*boxes, shape=(40, 40)):
    out = np.zeros(shape, bool)
    for r0, r1, c0, c1 in boxes:
        out[r0:r1, c0:c1] = True
    return out


def test_small_part_without_overrun_is_retained():
    d = diagnose(grid((10, 30, 10, 30)), grid((12, 14, 12, 14)))  # 4 of 400 pixels
    assert d["retained"].tolist() == [True] and d["overlap"].tolist() == [True]
    assert not passes(d["true_positive"], d["mask_pixels"], 5)  # retained below every floor


def test_large_call_mostly_outside_is_not_retained():
    d = diagnose(grid((10, 14, 10, 14)), grid((8, 30, 8, 30)))  # covers all of the defect
    assert d["true_positive"] == d["mask_pixels"]
    assert d["overlap"].tolist() == [True] and d["retained"].tolist() == [False]


def test_exactly_half_inside_is_retained_and_just_below_is_not():
    mask = grid((10, 11, 10, 20))
    assert diagnose(mask, grid((10, 11, 15, 25)))["retained"].tolist() == [True]
    assert diagnose(mask, grid((10, 11, 15, 26)))["retained"].tolist() == [False]


def test_thin_scratch_found_with_a_one_pixel_overrun_fails():
    d = diagnose(grid((5, 35, 20, 21)), grid((5, 35, 19, 22)))
    assert d["overlap"].all() and not d["retained"].any() and d["matched_iou"][0] == pytest.approx(1 / 3)


def test_no_overlap_no_call_no_mask():
    mask = grid((5, 10, 5, 10))
    assert not diagnose(mask, grid((20, 25, 20, 25)))["overlap"].any()
    empty = diagnose(mask, grid())
    assert empty["retained"].tolist() == [False] and empty["predicted"] == 0 and empty["matched_iou"].tolist() == [0]
    assert diagnose(grid(), mask)["annotated"] == 0


def test_components_are_eight_connected():
    m = np.eye(6, dtype=bool)
    assert label(m)[1] == 1
    assert diagnose(m, m)["matched_iou"].tolist() == [1.0]


def test_any_and_all_with_two_components():
    d = diagnose(grid((2, 8, 2, 8), (20, 30, 20, 30)), grid((3, 6, 3, 6)))
    assert d["retained"].tolist() == [True, False]


def test_one_call_over_two_components_is_judged_against_the_whole_mask():
    d = diagnose(grid((10, 12, 2, 10), (10, 12, 12, 20)), grid((10, 12, 2, 20)))
    assert d["retained"].tolist() == [True, True]
    assert (d["matched_iou"] > 0).sum() == 1  # one-to-one


def test_iou_cannot_exceed_recall_with_one_component():
    rng = np.random.default_rng(0)
    for _ in range(500):
        r, c = rng.integers(0, 20, 2)
        mask = grid((r, r + rng.integers(1, 20), c, c + rng.integers(1, 20)))
        call = rng.random(mask.shape) < rng.choice([0.05, 0.3, 0.7])
        d = diagnose(mask, call)
        assert d["annotated"] == 1
        assert d["matched_iou"].max() <= d["true_positive"] / d["mask_pixels"] + 1e-12


def test_component_iou_can_exceed_image_recall_with_two_components():
    d = diagnose(grid((2, 4, 2, 4), (10, 30, 10, 30)), grid((2, 4, 2, 4)))
    assert d["matched_iou"].max() == 1.0 and d["true_positive"] / d["mask_pixels"] < 0.05


def test_matching_reaches_the_largest_total_and_is_repeatable():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, m = rng.integers(1, 5, 2)
        iou = rng.integers(0, 5, (n, m)) / 10  # many ties
        small, large = (iou, m) if n <= m else (iou.T, n)
        best = max(sum(small[i, j] for i, j in enumerate(p))
                   for p in itertools.permutations(range(large), small.shape[0]))
        assert match(iou).sum() == pytest.approx(best)
        assert (match(iou) == match(iou.copy())).all()


def test_ties_prefer_pairs_at_the_limits():
    iou = np.array([[0.125, 0.25], [0.25, 0.375]])  # both assignments total 0.5
    assert sorted(match(iou)) == [0.25, 0.25]


def test_counts_for_full_clean_grids():
    assert first_incident_count(256 * 256) == 132 and first_incident_count(640 * 256) == 328
    for n in (1, 499, 500, 501, 1000, 65536, 163840):
        k = int(first_incident_count(n))
        assert k * 1000 > 2 * n >= (k - 1) * 1000


def test_floor_is_inclusive():
    assert passes(1, 4, 25) and not passes(24, 100, 25)


def test_zero_event_minima():
    assert [smallest_n(0, 0.1 / 16, a) for a in (0.15, 0.10)] == [32, 49]
    assert [smallest_n(0, 0.1 / 12, a) for a in (0.15, 0.10)] == [30, 46]
    for m, a in itertools.product((1, 6, 8), (0.15, 0.10)):
        g = 0.1 / (2 * m)
        assert smallest_n(0, g, a) == math.ceil(math.log(g) / math.log(1 - a))
        assert upper(0, 40, g) == pytest.approx(1 - g ** (1 / 40))
