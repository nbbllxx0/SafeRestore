"""Exact formulas against brute force."""
import itertools

import numpy as np

from agreement import Groups


def brute(group, y):
    a = []
    for g in np.unique(group):
        v = [y[i] for i in range(len(y)) if group[i] == g]
        if len(v) > 1:
            a.append(np.mean([p == q for p, q in itertools.combinations(v, 2)]))
    return np.mean(a)


def test_exact_shuffle_reference_by_enumeration():
    group = np.array([0, 0, 0, 1, 1, 2, 2, 3])
    cls = np.array([0, 0, 1, 1, 1, 0, 1, 0])  # group 3 is not informative
    y = np.array([1, 0, 1, 0, 0, 1, 1, 1])
    g = Groups(group, cls, y)
    o, p, _, ref = g.evaluate()
    assert np.isclose(o[0], brute(group, y)) and g.G == 3 and np.isclose(p[0], np.mean([2 / 3, 0, 1]))
    keep = np.arange(7)
    first, second = keep[cls[:7] == 0], keep[cls[:7] == 1]
    vals = []
    for s in itertools.combinations(first, y[first].sum()):
        for t in itertools.combinations(second, y[second].sum()):
            z = np.zeros(7, int)
            z[list(s + t)] = 1
            vals.append(brute(group[:7], z))
    assert np.isclose(ref[0], np.mean(vals))
    sample = g.shuffles(np.random.default_rng(1), 40000)
    assert abs(sample.mean() - ref[0]) < 0.005


def test_repeated_copies_are_separate_groups():
    a = Groups(np.array([0, 0, 0, 1, 1]), np.zeros(5, int), np.array([1, 0, 0, 1, 1])).evaluate(np.array([[2, 1]]))
    b = Groups(np.array([0, 0, 0, 1, 1, 2, 2, 2]), np.zeros(8, int), np.array([1, 0, 0, 1, 1, 1, 0, 0])).evaluate()
    assert all(np.isclose(u[0], v[0]) for u, v in zip(a, b))
