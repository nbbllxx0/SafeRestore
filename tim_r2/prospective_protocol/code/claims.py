"""Test limits, verdicts and the one paired comparison with inference."""
from __future__ import annotations

from scipy.stats import beta, binomtest

LEVEL = 0.05  # one-sided test limits, and the interval and test of the paired comparison


def upper(errors, count, level=LEVEL):
    return 1.0 if count <= 0 or errors >= count else float(beta.ppf(1 - level, errors + 1, count - errors))


def lower(errors, count, level=LEVEL):
    return 0.0 if count <= 0 or errors <= 0 else float(beta.ppf(level, errors, count - errors + 1))


def risk(errors, count):
    """Rate with exact one-sided 95% limits. An empty denominator gives an undefined rate, never zero."""
    errors, count = int(errors), int(count)
    return {"incidents": errors, "of": count, "rate": errors / count if count else None,
            "upper_95": upper(errors, count), "lower_95": lower(errors, count)}


def verdict(qualified, accepted, loss, activation, target):
    """Verdict on one gated rule and its reason. ``loss`` and ``activation`` come from ``risk``."""
    if not qualified:
        return "contradiction", "not qualified"
    if not accepted:
        return "contradiction", "qualified, but no test image accepted"
    if loss["lower_95"] > target or activation["lower_95"] > target:
        return "contradiction", "an exact lower limit is above the target"
    if loss["upper_95"] <= target and activation["upper_95"] <= target:
        return "support", "both exact upper limits are at most the target"
    above = any(r["rate"] is not None and r["rate"] > target for r in (loss, activation))
    return "inconclusive", "an observed rate exceeds the target" if above else "no observed rate exceeds the target"


def paired_counts(first, second):
    """Acceptance of the same images by two rules. A rule that did not qualify passes a list of zeros."""
    if len(first) != len(second) or not len(first):
        raise ValueError("the two rules were not applied to the same images")
    pairs = [(bool(a), bool(b)) for a, b in zip(first, second)]
    n11, n10, n01, n00 = (pairs.count(p) for p in ((True, True), (True, False), (False, True), (False, False)))
    return {"n11": n11, "n10": n10, "n01": n01, "n00": n00, "images": len(pairs), "difference": (n10 - n01) / len(pairs)}


def paired_interval(n10, n01, images, level=LEVEL):
    """Limits for the difference of two cell probabilities. The two-sided limits of each cell miss it with
    probability at most level/2, so by the union bound the interval misses with probability at most level."""
    tail = level / 4
    return (lower(n10, images, tail) - upper(n01, images, tail), upper(n10, images, tail) - lower(n01, images, tail))


def primary_contrast(first, second, first_qualified, second_qualified):
    """The only inferential comparison. Unless both rules qualified there are counts and nothing else."""
    if (any(first) and not first_qualified) or (any(second) and not second_qualified):
        raise ValueError("a rule that did not qualify accepts nothing")
    out = {"first_qualified": bool(first_qualified), "second_qualified": bool(second_qualified),
           **paired_counts(first, second)}
    if not (first_qualified and second_qualified):
        return {**out, "verdict": "no inference", "interval_95": None, "p_value": None}
    low, high = paired_interval(out["n10"], out["n01"], out["images"])
    discordant = out["n10"] + out["n01"]
    p = float(binomtest(out["n10"], discordant, 0.5).pvalue) if discordant else 1.0
    result = "gain" if low > 0 and p < LEVEL else "loss" if high < 0 and p < LEVEL else "inconclusive"
    return {**out, "verdict": result, "interval_95": [low, high], "p_value": p}


def descriptive_contrast(first, second):
    """Counts and the difference. No interval, no test, no claim."""
    return {**paired_counts(first, second), "verdict": "descriptive only"}


def verdict_095(feasible, qualified, loss, activation, target):
    if not feasible:
        return "infeasible"
    kept = qualified and all(r["rate"] is not None and r["rate"] <= target for r in (loss, activation))
    return "finding persists" if kept else "finding does not persist"
