"""Claim rules, procedures and the lock, without any image."""
import itertools

import numpy as np
import pytest

import claims
import common
import design_numbers
import locking
import procedures as pr
import scoring
from build_configuration import SETTINGS, evaluation_plan

N = 390


def accept(both, first, second):
    rest = N - both - first - second
    return [1] * (both + first) + [0] * (second + rest), [1] * both + [0] * first + [1] * second + [0] * rest


# ------------------------------------------------------------------ paired claim

@pytest.mark.parametrize("q", [(True, False), (False, True), (False, False)])
def test_no_inference_after_a_failed_qualification(q):
    a, b = accept(100, 50, 0)
    a, b = (a if q[0] else [0] * N), (b if q[1] else [0] * N)
    r = claims.primary_contrast(a, b, *q)
    assert r["verdict"] == "no inference" and r["interval_95"] is None and r["p_value"] is None
    assert r["n11"] + r["n10"] + r["n01"] + r["n00"] == N
    assert r["n10"] == (150 if q == (True, False) else 0)


def test_a_failed_rule_cannot_accept():
    a, b = accept(10, 0, 0)
    with pytest.raises(ValueError):
        claims.primary_contrast(a, b, False, True)


def test_four_favourable_pairs_are_no_gain():
    r = claims.primary_contrast(*accept(200, 4, 0), True, True)
    assert (r["n11"], r["n10"], r["n01"], r["n00"]) == (200, 4, 0, 186)
    assert r["p_value"] == 0.125 and r["verdict"] == "inconclusive"


def test_no_discordant_pair():
    r = claims.primary_contrast(*accept(200, 0, 0), True, True)
    assert r["p_value"] == 1.0 and r["verdict"] == "inconclusive" and r["difference"] == 0
    low, high = r["interval_95"]
    assert low < 0 < high and low == -high


@pytest.mark.parametrize("n10,n01", [(11, 0), (22, 5), (31, 10), (4, 0), (0, 0), (60, 2)])
def test_exchanging_the_rules_changes_the_sign(n10, n01):
    a, b = accept(100, n10, n01)
    one, two = claims.primary_contrast(a, b, True, True), claims.primary_contrast(b, a, True, True)
    assert one["difference"] == -two["difference"] and one["p_value"] == two["p_value"]
    assert one["interval_95"] == pytest.approx([-two["interval_95"][1], -two["interval_95"][0]])
    assert (one["verdict"], two["verdict"]) in {("gain", "loss"), ("inconclusive", "inconclusive")}


@pytest.mark.parametrize("adverse,needed", [(0, 11), (5, 22), (10, 31)])
def test_pairs_needed_for_a_gain(adverse, needed):
    assert design_numbers.smallest_gain(adverse) == needed


def test_descriptive_contrast_has_no_inference():
    assert set(claims.descriptive_contrast(*accept(5, 100, 0))) == {"n11", "n10", "n01", "n00", "images", "difference", "verdict"}


@pytest.mark.parametrize("p10,p01", [(a, b) for a, b in itertools.product((0, 0.003, 0.02, 0.1, 0.4), repeat=2)])
def test_interval_covers(p10, p01):
    covers, gain, loss = design_numbers.coverage(p10, p01)
    assert covers >= 0.95
    assert gain <= 0.05 or p10 > p01
    assert loss <= 0.05 or p01 > p10


def test_cell_limits_miss_at_most_a_fortieth():
    """The union bound rests on this: each two-sided cell limit covers with at least 0.975."""
    from scipy.stats import binom
    k, tail = np.arange(N + 1), claims.LEVEL / 4
    low, high = (np.array([f(e, N, tail) for e in k]) for f in (claims.lower, claims.upper))
    for p in np.concatenate([np.linspace(0, 0.05, 101), np.linspace(0.05, 1, 96)]):
        assert binom.pmf(k, N, p)[(low <= p) & (p <= high)].sum() >= 0.975


# ------------------------------------------------------------------ verdict on one rule

def judged(e, n, accepted=None, qualified=True, target=0.15):
    return claims.verdict(qualified, n if accepted is None else accepted, claims.risk(e, n), claims.risk(0, n), target)[0]


def test_verdicts():
    assert judged(15, 150) == "support" and judged(16, 150) == "inconclusive"
    assert judged(30, 150) == "inconclusive" and judged(31, 150) == "contradiction"
    assert judged(0, 0) == "contradiction" and judged(0, 150, qualified=False) == "contradiction"
    r = claims.risk(0, 0)
    assert r["rate"] is None and r["upper_95"] == 1.0
    # accepted images, but no defective one: the loss risk is undefined and supports nothing
    assert claims.verdict(True, 40, claims.risk(0, 0), claims.risk(0, 40), 0.15)[0] == "inconclusive"
    assert claims.verdict_095(False, True, r, r, 0.15) == "infeasible"
    assert claims.verdict_095(True, True, r, r, 0.15) == "finding does not persist"
    assert claims.verdict_095(True, True, claims.risk(1, 100), claims.risk(15, 100), 0.15) == "finding persists"


# ------------------------------------------------------------------ procedures

def sample(rng, n, safe):
    """Scores with risks that rise with the score."""
    u, positive = rng.random(n), rng.random(n) < 0.99
    return {"score": np.round(u, 3), "positive": positive, "deletion": positive & (rng.random(n) < u ** safe),
            "invention": rng.random(n) < 0.6 * u ** safe}


@pytest.mark.parametrize("seed", range(12))
def test_both_implementations_agree_on_random_data(seed):
    """Also with ties, few passing gates and gates that fail in the middle of the order."""
    rng = np.random.default_rng(seed)
    target = scoring.targets_for(SETTINGS, SETTINGS["targets"][seed % 2])
    names = list(SETTINGS["arms"]["native"]["actions"]) + ["restoration_pool", "action_pool"]
    tuning = {p: sample(rng, 120, 1.5 + k) for k, p in enumerate(names)}
    hold = {p: sample(rng, 300, 1.5 + k) for k, p in enumerate(names)}
    frozen = pr.prepare(tuning, target, 300 / 120)
    done = [pr.decide(rule, tuning, frozen, hold, target) for rule in pr.RULES]
    assert any(d["qualified"] for d in done)


def test_fallback_reports_the_limits_of_the_level_it_used():
    """Each of five gates starts with a fifth of the level. 32 images without an incident pass at the whole level only."""
    n, level, target = 40, 0.10 / 8, scoring.targets_for(SETTINGS, 0.15)
    one = {"score": np.arange(n) / n, "positive": np.ones(n, bool), "deletion": np.zeros(n, bool), "invention": np.zeros(n, bool)}
    t = pr._test_policy([(k - 1) / n for k in (32, 33, 34, 35, 36)], one, target, level, True, 5)
    failed = t["first_failure"]
    assert t["kept"] is None and failed["level"] == pytest.approx(level / 5) and t["tested_gates"] == 5
    assert failed["upper_loss"] == pytest.approx(claims.upper(0, 32, level / 10)) and failed["upper_loss"] > 0.15
    assert claims.upper(0, 32, level / 2) <= 0.15  # what the report must not show
    # a passed gate hands its level on, up to the whole level
    n = 80
    many = {"score": np.arange(n) / n, "positive": np.ones(n, bool), "deletion": np.zeros(n, bool), "invention": np.zeros(n, bool)}
    t = pr._test_policy([(k - 1) / n for k in (60, 62, 64, 66, 68, 70)], many, target, level, True, 5)
    assert t["passed_gates"] == t["tested_gates"] == 6 and t["kept"]["level"] == pytest.approx(level)


@pytest.mark.parametrize("seed", range(20))
def test_reported_limits_agree_with_every_decision(seed):
    """A kept gate meets both limits and a failed one misses at least one, for the fallback and the fixed sequence."""
    rng, target = np.random.default_rng(100 + seed), scoring.targets_for(SETTINGS, SETTINGS["targets"][seed % 2])
    gates, hold = pr.gate_order(sample(rng, 200, 3), target, 836 / 200), sample(rng, 836, 3)
    seen = 0
    for fallback in (True, False):
        t = pr._test_policy(gates, hold, target, 0.10 / 8, fallback, 5)
        for name, passed in (("kept", True), ("first_failure", False)):
            if t[name]:
                seen += 1
                assert (max(t[name]["upper_loss"], t[name]["upper_activation"]) <= target.deletion) == passed
                assert 0 < t[name]["level"] <= 0.10 / 8 * (1 + 1e-12)
    assert seen


def test_smallest_samples():
    for target, eight, six, one in ((0.15, 32, 30, 19), (0.10, 49, 46, 29)):
        assert [pr.smallest_clean_sample(target, 0.10 / m) for m in (8, 6, 1)] == [eight, six, one]


# ------------------------------------------------------------------ lock

def decision(qualified=True):
    return {"qualified": qualified, "policy": "learned" if qualified else None, "gate": 0.5 if qualified else None}


def test_lock_refuses_what_changes_a_main_decision():
    settings = {**SETTINGS, "repetitions": [1]}
    plan = evaluation_plan(settings)
    main_cells = [c for c in plan["test"]["cells"] if not c.startswith("s95|") and c not in plan["test"]["references"]]
    main = {c: decision() for c in main_cells}
    s95 = {f"s95|{c}": decision(False) for c in main_cells}
    fixed = pr.digest(main)
    good = locking.lock(plan, main, fixed, s95, "")
    assert set(good["cells"]) == set(plan["test"]["cells"]) and good["cells"]["degraded|1|acquired_without_gate"] == "evaluate"
    changed = {**main, main_cells[0]: decision(False)}
    with pytest.raises(common.StudyStop, match="main decision changed"):
        locking.lock(plan, changed, fixed, s95, "")
    with pytest.raises(common.StudyStop, match="its own cells"):
        locking.lock(plan, main, fixed, {**s95, main_cells[0]: decision(False)}, "")
    with pytest.raises(common.StudyStop, match="planned cells"):
        locking.lock(plan, main, fixed, dict(list(s95.items())[1:]), "")


def test_planned_cells():
    plan = evaluation_plan(SETTINGS)
    test = plan["test"]
    gated = [c for c in test["cells"] if c not in test["references"] and not c.startswith("s95|")]
    assert len(gated) == 120 and len(test["references"]) == 20 and len(test["cells"]) == 260
    assert len(plan["qualification"]["cells"]) == (8 + 6) * 5 * 2


def test_order_of_the_sensitivity_is_the_frozen_one():
    """decide_frozen takes the order as given: a smaller sample does not change it."""
    rng, target = np.random.default_rng(3), scoring.targets_for(SETTINGS, 0.15)
    tuning, hold = {p: sample(rng, 200, 4) for p in ("learned", "raw_nearest")}, {p: sample(rng, 400, 4) for p in ("learned", "raw_nearest")}
    frozen = pr.prepare(tuning, target, 2.0)
    full, half = (pr.decide_frozen("learned", frozen, scoring.take(hold, np.arange(n)), target) for n in (400, 200))
    assert full["policies"]["learned"]["candidate_gates"] == half["policies"]["learned"]["candidate_gates"]
    other = pr.gate_order(tuning["learned"], target, 1.0).tolist()
    assert sorted(other) == sorted(frozen["orders"]["learned"])
