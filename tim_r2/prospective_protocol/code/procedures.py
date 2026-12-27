"""The six gated rules.

``decide`` runs the authors' functions and repeats every decision from the frozen gate order; both must agree.
``decide_frozen`` uses the frozen order alone. The 0.95 analysis needs it, because its smaller sample must not
change the order, and the preview needs its speed.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.stats import beta, binom

from common import StudyStop
import familywise_certification as fc
from wp3_methods import deploy_counts, proc_fallback

RULES = ("portfolio_fixed_sequence", "tuning_selected", "portfolio_fallback", "acquired", "learned", "restoration_pool")
SINGLE = {"acquired": "raw_nearest", "learned": "learned", "restoration_pool": "restoration_pool"}
KEYS = ("score", "positive", "deletion", "invention")


def upper_limit(errors, count, level):
    """One-sided exact upper limit, for arrays; the rule of the authors' clopper_pearson_upper."""
    e, n = np.asarray(errors, dtype=np.float64), np.asarray(count, dtype=np.float64)
    whole = (n <= 0) | (e >= n)
    return np.where(whole, 1.0, beta.ppf(1.0 - level, np.where(whole, 1, e + 1), np.where(whole, 1, n - e)))


def _cumulative(arrays):
    """Sorted scores and running totals: images, defective, losses among defective, activations."""
    order = np.argsort(arrays["score"], kind="stable")
    positive = arrays["positive"][order]
    columns = (np.ones(len(order), int), positive, arrays["deletion"][order] & positive, arrays["invention"][order])
    return arrays["score"][order], np.stack([np.concatenate([[0], np.cumsum(c)]) for c in columns])


def counts_at(arrays, gates):
    score, total = _cumulative(arrays)
    return total[:, np.searchsorted(score, gates, side="right")]


def gate_order(tuning, targets, scale):
    """The authors' candidate_sequence, computed for all gates at once."""
    score, total = _cumulative(tuning)
    eligible = (total[0, 1:] >= targets.min_accept) & (total[1, 1:] >= targets.min_positive_accept)
    if not eligible.any():
        return np.empty(0)
    gates = np.unique(score[int(np.argmax(eligible)):])
    n, positive, loss, activation = total[:, np.searchsorted(score, gates, side="right")]
    margins = []
    for errors, count, limit in ((loss, positive, targets.deletion), (activation, n, targets.invention)):
        size = np.maximum(np.rint(count * scale), 1)
        rate = np.where(count > 0, (errors + 1.0) / (count + 2.0), 1.0)
        margins.append(limit - upper_limit(np.minimum(np.rint(rate * size), size), size, targets.delta / 2))
    return gates[np.lexsort((-(n / len(score)), -np.minimum(*margins)))]


def tuning_promise(tuning, targets):
    """Largest accepted share of a score prefix that meets both targets on the tuning images."""
    n, positive, loss, activation = _cumulative(tuning)[1][:, 1:]
    good = (n >= targets.min_accept) & (positive >= targets.min_positive_accept)
    good &= (loss / np.maximum(positive, 1) <= targets.deletion) & (activation / n <= targets.invention)
    return float(n[good].max() / len(n)) if good.any() else 0.0


def prepare(tuning, targets, scale):
    """What is fixed before qualification: the gate orders and the policy chosen on tuning images."""
    promise = {p: tuning_promise(a, targets) for p, a in tuning.items()}
    return {"orders": {p: gate_order(a, targets, scale).tolist() for p, a in tuning.items()}, "tuning_promise": promise,
            "tuning_selected": max(sorted(promise), key=lambda p: (promise[p], p))}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _pvalues(n, positive, loss, activation, targets):
    p = np.maximum(np.where(positive > 0, binom.cdf(loss, positive, targets.deletion), 1.0),
                   np.where(n > 0, binom.cdf(activation, n, targets.invention), 1.0))
    return np.minimum(1.0, 2.0 * p)


def fallback_levels(p_gate, level, k):
    """The level at which the fallback procedure tests each gate, in testing order; 0 means the gate is not tested.
    Shares of the first k gates, and the whole level of a passed gate goes on to the next one, as in proc_fallback."""
    first, carry, out = min(k, len(p_gate)), 0.0, np.zeros(len(p_gate))
    for j, p in enumerate(p_gate):
        share = (1.0 / first if j < first else 0.0) + carry
        out[j] = share * level
        carry = share if share > 0 and p <= out[j] else 0.0
    return out


def _test_policy(gates, sample, targets, level, fallback, k):
    """Test the gates of one policy in their order. Reports the kept gate, if any, and what was tested."""
    gates = np.asarray(gates, dtype=np.float64)
    if not len(gates):
        return {"candidate_gates": 0, "passed_gates": 0, "level": level, "tested_gates": 0, "first_failure": None,
                "kept": None, "largest_accepted_defective": 0}
    n, positive, loss, activation = counts_at(sample, gates)
    p_gate = _pvalues(n, positive, loss, activation, targets)
    levels = fallback_levels(p_gate, level, k) if fallback else np.full(len(gates), level)
    # the limits of a gate belong to the level at which that gate is tested
    limits = upper_limit(loss, positive, levels / 2), upper_limit(activation, n, levels / 2)
    if fallback:
        passed = proc_fallback(p_gate[None], np.arange(len(gates)), level, k)[0]
        if not np.array_equal(passed, (levels > 0) & (p_gate <= levels)):
            raise StudyStop("the levels of the fallback gates do not give the decisions of the authors' procedure")
    else:
        passed = np.logical_and.accumulate((limits[0] <= targets.deletion) & (limits[1] <= targets.invention))
    failed = np.flatnonzero(~passed)

    def gate(j):
        return {"position": int(j) + 1, "gate": float(gates[j]), "accepted": int(n[j]), "accepted_defective": int(positive[j]),
                "evidence_loss": int(loss[j]), "activation": int(activation[j]), "level": float(levels[j]),
                "upper_loss": float(limits[0][j]), "upper_activation": float(limits[1][j])}
    if fallback:  # goes on after a failure while the first k gates hold a share of their own
        tested = int((levels > 0).sum())
    else:  # a fixed sequence stops at its first failure
        tested = int(failed[0]) + 1 if len(failed) else len(gates)
    kept = int(np.argmax(np.where(passed, n, -1)))  # most accepted images, then the earlier-tested gate
    return {"candidate_gates": len(gates), "passed_gates": int(passed.sum()), "level": level, "tested_gates": tested,
            "first_failure": gate(failed[0]) if len(failed) else None, "kept": gate(kept) if passed.any() else None,
            "largest_accepted_defective": int(positive.max())}


def decide_frozen(rule, frozen, sample, targets, k=5):
    """One of the six rules from the frozen gate orders."""
    family = sorted(sample)
    if rule.startswith("portfolio"):
        policies, level = family, targets.delta / len(family)
    else:
        policies, level = [SINGLE.get(rule) or frozen["tuning_selected"]], targets.delta
    tested = {p: _test_policy(frozen["orders"][p], sample[p], targets, level, rule == "portfolio_fallback", k)
              for p in policies}
    policy = None
    for p in policies:
        if tested[p]["kept"] and (policy is None or tested[p]["kept"]["accepted"] > tested[policy]["kept"]["accepted"]):
            policy = p
    return {"rule": rule, "qualified": policy is not None, "policy": policy,
            "gate": tested[policy]["kept"]["gate"] if policy else None, "level_per_policy": level,
            "images": len(sample[family[0]]["score"]), "policies": tested}


def _fallback_authors(tuning, sample, targets, k):
    best = None, None, None
    for p in sorted(tuning):
        t, s = tuning[p], sample[p]
        gates = fc.candidate_sequence(t["score"], t["positive"], targets, tuning_deletion=t["deletion"],
                                      tuning_invention=t["invention"], certification_scale=len(s["score"]) / len(t["score"]))
        if not len(gates):
            continue
        grid = np.sort(gates)
        accepted = s["score"][None] <= grid[:, None]
        defective = accepted & s["positive"]
        n = accepted.sum(1)
        p_gate = _pvalues(n, defective.sum(1), (defective & s["deletion"]).sum(1), (accepted & s["invention"]).sum(1), targets)
        order = np.searchsorted(grid, gates)
        passed = proc_fallback(p_gate[None], order, targets.delta / len(tuning), k)
        rank = np.empty(len(order), dtype=int)
        rank[order] = np.arange(len(order))
        j = int(deploy_counts(passed, n[None], rank)[0])
        if j >= 0 and (best[0] is None or n[j] > best[2]):
            best = p, float(grid[j]), int(n[j])
    return best


def decide_authors(rule, tuning, sample, targets, k=5):
    """(policy, gate, accepted images) from the authors' functions, which work out the gate order themselves."""
    if rule == "portfolio_fallback":
        return _fallback_authors(tuning, sample, targets, k)
    if rule in SINGLE:
        policy, t, s = SINGLE[rule], tuning[SINGLE[rule]], sample[SINGLE[rule]]
        r = fc.fixed_sequence_certify(
            tuning_scores=t["score"], tuning_positive=t["positive"], tuning_deletion=t["deletion"],
            tuning_invention=t["invention"], certification_scores=s["score"], certification_positive=s["positive"],
            certification_deletion=s["deletion"], certification_invention=s["invention"], targets=targets,
            delta_alloc=targets.delta).to_dict()
    else:
        joined = {p: {c: np.concatenate([tuning[p][c], sample[p][c]]) for c in KEYS} for p in tuning}
        first = next(iter(tuning))
        mask = np.arange(len(joined[first]["score"])) < len(tuning[first]["score"])
        if rule == "tuning_selected":
            r = fc.tuning_selected_certify(joined, mask, targets)
            policy, r = r["selected_policy"], r["certificate"]
        else:
            r = fc.portfolio_certify(joined, mask, targets)
            policy = r["selected_policy"]
            r = r["policies"][policy] if policy else {"certified_threshold": None}
    gate = r["certified_threshold"]
    return (policy, gate, r["accepted"]) if gate is not None else (None, None, None)


def decide(rule, tuning, frozen, sample, targets, k=5):
    """A decision of the main study: the authors' code, confirmed by the frozen order."""
    decision = decide_frozen(rule, frozen, sample, targets, k)
    kept = decision["policies"][decision["policy"]]["kept"]["accepted"] if decision["qualified"] else None
    if decide_authors(rule, tuning, sample, targets, k) != (decision["policy"], decision["gate"], kept):
        raise StudyStop(f"the two implementations of {rule} disagree")
    return decision


def smallest_clean_sample(target, level):
    """Accepted images without an incident that one policy needs at least: (1 - target)^n <= level / 2."""
    n = 1
    while upper_limit(0, n, level / 2) > target:
        n += 1
    return n


def gate_can_pass(decision, target):
    """Whether some candidate gate accepts enough defective images to pass at all, even without an incident."""
    reach = max(p["largest_accepted_defective"] for p in decision["policies"].values())
    return reach >= smallest_clean_sample(target, decision["level_per_policy"])
