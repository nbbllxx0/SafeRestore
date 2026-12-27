"""Numerical check of the inequalities in DERIVATION.md on random joint distributions."""
import numpy as np


def draw(rng):
    p = rng.dirichlet(np.ones(6) * rng.choice([0.2, 1, 5]))  # positives: none, L, A, both; cleans: none, A
    q = p[:4].sum()
    loss, act, both = p[1] + p[3], p[2] + p[3] + p[5], p[3]
    return q, loss / q, act, both


def test_additive_nonadditive_and_joint_bounds():
    rng = np.random.default_rng(0)
    for _ in range(20000):
        q, r_loss, r_act, both = draw(rng)
        a_loss, a_act = r_loss + rng.random() * (1 - r_loss), r_act + rng.random() * (1 - r_act)
        c0, c_l, c_a = rng.random(3) * [1, 20, 20]
        exact = c0 + q * c_l * r_loss + c_a * r_act
        bound = c0 + q * c_l * a_loss + c_a * a_act
        assert exact <= bound + 1e-12 <= c0 + c_l * a_loss + c_a * a_act + 2e-12
        assert max(0, q * r_loss + r_act - 1) - 1e-12 <= both <= min(q * r_loss, r_act) + 1e-12
        extra = rng.uniform(-(c_l + c_a) / 2, 10)
        assert exact + extra * both <= bound + max(extra, 0) * min(q * a_loss, a_act) + 1e-9


def test_same_marginal_risks_can_have_different_nonadditive_costs():
    # q = 1, both risks 0.15: incidents never together, or always together
    c0, c_l, c_a, extra = 0.0, 1.0, 1.0, 5.0
    apart, together = c0 + 0.15 * (c_l + c_a), c0 + 0.15 * (c_l + c_a + extra)
    assert apart == 0.3 and together == 0.15 * 7
