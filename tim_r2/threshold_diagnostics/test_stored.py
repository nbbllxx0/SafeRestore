"""The counting rule of stored_retention.py against full maps, and the exact cost multiplier."""
from fractions import Fraction

import numpy as np

from components import diagnose
from stored_retention import settle


def test_rule_agrees_with_full_maps():
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(4000):
        mask, call = rng.random((9, 9)) < rng.choice([0.05, 0.2, 0.5]), rng.random((9, 9)) < rng.choice([0.03, 0.1, 0.3])
        if not mask.any():
            continue
        d = diagnose(mask, call)
        tp, c = int((mask & call).sum()), int(call.sum())
        for k in (d["predicted"], -1):
            verdict = int(settle(tp, c, k))
            seen.add(verdict)
            assert verdict == -1 or verdict == int(d["retained"].any())
    assert seen == {-1, 0, 1}


def test_multiplier_is_twenty_thirds_not_its_rounding():
    alpha, saving = Fraction(15, 100), Fraction(1)
    limit = saving / alpha
    assert limit == Fraction(20, 3) and Fraction("6.67") > limit
    cost = Fraction("6.669")  # below 6.67, above 20/3
    assert cost < Fraction("6.67") and not alpha * cost < saving
