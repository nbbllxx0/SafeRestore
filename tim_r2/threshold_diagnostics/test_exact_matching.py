"""The exact matching against brute force, and a case in which the frozen bonus overturns a real difference."""
import itertools
from fractions import Fraction

import numpy as np

from components import match
from exact_matching import ZERO, add, certify, optimum, pair_values


def brute(pairs, n, m):
    best = ZERO
    for p in itertools.permutations(range(max(n, m)), min(n, m)):
        total = ZERO
        for a, b in enumerate(p):
            total = add(total, pairs.get((a, b) if n <= m else (b, a), ZERO))
        best = max(best, total)
    return best


def test_optimum_equals_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(400):
        n, m = rng.integers(1, 6, 2).tolist()
        inter = rng.integers(0, 4, (n, m)) * (rng.random((n, m)) < 0.6)
        m_area, p_area = inter.sum(1) + rng.integers(1, 4, n), inter.sum(0) + rng.integers(1, 4, m)
        pairs = pair_values(inter, m_area, p_area)
        assert optimum(pairs) == brute(pairs, n, m)
        assert certify(inter, m_area, p_area)[1:3] == [0, 0]


def test_the_bonus_can_overturn_a_difference_below_its_size():
    iou = np.array([[0.25, 0.30], [0.20 + 5e-10, 0.25]])  # the off-diagonal total is larger by 5e-10
    assert match(iou).tolist() == [0.25, 0.25]
    pairs = {(i, j): (Fraction(iou[i, j]), int(iou[i, j] >= 0.25)) for i in range(2) for j in range(2)}
    assert optimum(pairs)[0] == Fraction(iou[0, 1]) + Fraction(iou[1, 0]) > Fraction(1, 2)
