"""Part C: the published qualifications and test evaluations on reduced hold-out and test roles. Development mode."""
import hashlib
from collections import Counter

import numpy as np

from published import ALPHA, DELTA, LINKS, NAMES, POLICIES, SEEDS, W, load, write

DRAWS = 2000
rng = np.random.default_rng(7003)
VARIANTS = {"original": (), "representatives": ("one",), "without development links": ("dev",),
            "without groups in both roles": ("both",), "without either": ("dev", "both"),
            "without either, representatives": ("dev", "both", "one")}
upper = W.clopper_pearson_upper


def allowed(n_max, level):
    """Largest incident count whose exact bound at this level is within the target, for each n; -1 if none."""
    out, e = np.full(n_max + 1, -1), 0
    for n in range(1, n_max + 1):
        while e < n and upper(e, n, level) <= ALPHA:
            e += 1
        out[n] = e - 1
    return out


LEVELS = {"portfolio": DELTA / len(POLICIES), "single": DELTA}
ALLOWED = {k: allowed(500, v / 2) for k, v in LEVELS.items()}


def rank(i):
    return hashlib.sha256(f"T7-representative|{i}".encode()).hexdigest(), i


def kept(ids, t, steps, pick=rank):
    """Images that stay. pick orders the members of a group; the first one represents it."""
    column = f"component_{t}"
    keep = np.ones(len(ids), bool)
    for n, i in enumerate(ids):
        r = LINKS[i]
        if "dev" in steps and r[f"component_with_development_{t}"] == "1" or \
                "both" in steps and r[f"component_with_holdout_and_test_{t}"] == "1":
            keep[n] = False
    if "one" in steps:
        best = {}
        for n in np.flatnonzero(keep):
            c = LINKS[ids[n]][column]
            if c not in best or pick(ids[n]) < pick(ids[best[c]]):
                best[c] = n
        keep[:] = False
        keep[list(best.values())] = True
    return keep


class Sequence:
    """One policy's published gate sequence and the hold-out images each gate accepts."""

    def __init__(self, tune, hold):
        self.gates = W.fc.candidate_sequence(tune["score"], tune["positive"], W.make_targets(ALPHA, DELTA),
                                             tuning_deletion=tune["deletion"], tuning_invention=tune["invention"],
                                             certification_scale=len(hold["score"]) / len(tune["score"]))
        acc = hold["score"][:, None] <= self.gates[None, :]
        pos = hold["positive"][:, None]
        self.parts = [x.astype(float) for x in (acc & pos & hold["deletion"][:, None], acc & pos, acc & hold["invention"][:, None], acc)]

    def test(self, masks, budget):
        """masks: subsets x images. Returns counts (subsets x gates) and which gates qualify before the first failure."""
        e1, n1, e2, n2 = (np.rint(masks @ x).astype(int) for x in self.parts)
        ok = (e1 <= ALLOWED[budget][n1]) & (e2 <= ALLOWED[budget][n2])
        return (e1, n1, e2, n2), ok, np.cumprod(ok, 1).astype(bool)

    def best(self, masks, budget):
        """Accepted number and index of the qualified gate with the most accepted images (first in order on a tie)."""
        (_, _, _, n2), _, q = self.test(masks, budget)
        if not len(self.gates):
            return np.full(len(masks), -1), np.full(len(masks), -1)
        score = np.where(q, n2, -1)
        j = score.argmax(1)
        return score[np.arange(len(masks)), j], j


def portfolio(seqs, masks):
    """Selected policy index (-1: none) and gate index for each subset; ties go to the first name, as in the authors' code."""
    best = [seqs[p].best(masks, "portfolio") for p in POLICIES]
    n = np.stack([b[0] for b in best], 1)
    k = n.argmax(1)
    rows = np.arange(len(masks))
    return np.where(n[rows, k] < 0, -1, k), np.stack([b[1] for b in best], 1)[rows, k]


def describe(prefix, a, keep, gate, t):
    """Counts among the kept images that this gate accepts. No gate: nothing accepted."""
    acc = keep & (a["score"] <= gate) if gate is not None else np.zeros(len(keep), bool)
    pos = a["positive"]
    m = np.array(list(Counter(LINKS[i][f"component_{t}"] for i in a["sample_id"][acc]).values()), float)
    d, c = int((acc & pos).sum()), int((acc & ~pos).sum())
    e, x, xc = int((acc & a["deletion"]).sum()), int((acc & a["invention"]).sum()), int((acc & a["invention"] & ~pos).sum())
    return {f"{prefix}_images": int(keep.sum()), f"{prefix}_positive": int((keep & pos).sum()), f"{prefix}_clean": int((keep & ~pos).sum()),
            f"{prefix}_accepted": d + c, f"{prefix}_acceptance": (d + c) / keep.sum(), f"{prefix}_accepted_positive": d,
            f"{prefix}_accepted_clean": c, f"{prefix}_loss_incidents": e, f"{prefix}_loss_rate": e / d if d else None,
            f"{prefix}_activation_incidents": x, f"{prefix}_activation_on_clean": xc,
            f"{prefix}_activation_rate": x / (d + c) if d + c else None, f"{prefix}_accepted_groups": len(m),
            f"{prefix}_effective_groups": float(m.sum() ** 2 / (m ** 2).sum()) if len(m) else 0.0}


rows, size_only, choice, policies_out = [], [], [], []
for rep, seed in enumerate(SEEDS, 1):
    result, arrays = load(seed)
    hold, test = arrays["hold-out"], arrays["test"]
    ids = {"hold-out": hold["learned"]["sample_id"], "test": test["learned"]["sample_id"]}
    positive = hold["learned"]["positive"]
    seqs = {p: Sequence(arrays["tuning"][p], hold[p]) for p in POLICIES}
    pf, ts = result["familywise_portfolio"], result["familywise_tuning_selected"]
    published = {"portfolio": (pf["selected_policy"], pf["selected_threshold"], "portfolio"),
                 "tuning-selected": (ts["selected_policy"], ts["certificate"]["certified_threshold"], "single")}
    published.update({f"single: {NAMES[p]}": (p, result["familywise_single_policy"][p]["certified_threshold"], "single") for p in POLICIES})
    pf_policy, pf_gate, _ = published["portfolio"]
    pf_index = int(np.flatnonzero(seqs[pf_policy].gates == pf_gate)[0])

    def shares(masks):
        """Share of subsets in which the portfolio qualifies, and in which the published pair does."""
        k, _ = portfolio(seqs, masks)
        return float((k >= 0).mean()), float(seqs[pf_policy].test(masks, "portfolio")[2][:, pf_index].mean())

    for t in ("98", "95"):
        for variant, steps in VARIANTS.items():
            keep = {r: kept(ids[r], t, steps) for r in ids}
            mask = keep["hold-out"][None, :].astype(float)
            for name, (old_policy, old_gate, budget) in published.items():
                if name == "portfolio":
                    k, j = (int(v[0]) for v in portfolio(seqs, mask))
                    policy, gate = (POLICIES[k], float(seqs[POLICIES[k]].gates[j])) if k >= 0 else (None, None)
                    delta = LEVELS["portfolio"]
                else:
                    n, j = (int(v[0]) for v in seqs[old_policy].best(mask, budget))
                    policy, gate, delta = (old_policy, float(seqs[old_policy].gates[j]), DELTA) if n >= 0 else (None, None, DELTA)
                if variant == "original":
                    assert (policy, gate) == (old_policy if old_gate is not None else None, old_gate), (rep, name)
                row = {"threshold": f"0.{t}", "repetition": rep, "variant": variant, "procedure": name,
                       "published_policy": NAMES[old_policy if old_gate is not None else None],
                       "published_qualified": "yes" if old_gate is not None else "no",
                       "qualified": "yes" if policy else "no", "selected_policy": NAMES[policy],
                       "same_selection": "" if old_gate is None else "yes" if (policy, gate) == (old_policy, old_gate) else "no"}
                pair = dict.fromkeys(("published_pair_qualifies", "reason_lost", "pair_loss_incidents", "pair_accepted_positive", "pair_loss_bound",
                                      "pair_activation_incidents", "pair_accepted", "pair_activation_bound"))
                if old_gate is not None:
                    s = seqs[old_policy]
                    g = int(np.flatnonzero(s.gates == old_gate)[0])
                    counts, ok, q = s.test(mask, budget)
                    e1, n1, e2, n2 = (int(c[0, g]) for c in counts)
                    u1, u2 = upper(e1, n1, delta / 2), upper(e2, n2, delta / 2)
                    assert bool(ok[0, g]) == (u1 <= ALPHA and u2 <= ALPHA)
                    reason = "" if q[0, g] else "stopped earlier in the sequence" if ok[0, g] else \
                        "rate above target" if e1 > ALPHA * n1 or e2 > ALPHA * n2 else "bound above target"
                    pair.update(published_pair_qualifies="yes" if q[0, g] else "no", reason_lost=reason, pair_loss_incidents=e1,
                                pair_accepted_positive=n1, pair_loss_bound=u1, pair_activation_incidents=e2, pair_accepted=n2,
                                pair_activation_bound=u2)
                row.update(pair)
                shown = policy or old_policy or "learned"
                for r, arr in (("holdout", hold), ("test", test)):
                    row.update(describe(r, arr[shown], keep["hold-out" if r == "holdout" else "test"], gate, t))
                old = describe("p", test[old_policy or "learned"], keep["test"], old_gate, t)
                row.update({f"published_gate_test_{k[2:]}": old[k] for k in ("p_accepted", "p_acceptance", "p_loss_incidents", "p_accepted_positive", "p_activation_incidents")})
                rows.append(row)
            for p in POLICIES:  # what every policy of the portfolio does
                counts, ok, q = seqs[p].test(mask, "portfolio")
                stop = int(np.argmin(ok[0])) if len(ok[0]) and not ok[0].all() else None
                f = [None] * 4 if stop is None else [int(c[0, stop]) for c in counts]
                policies_out.append({"threshold": f"0.{t}", "repetition": rep, "variant": variant, "policy": NAMES[p],
                                     "gates": len(seqs[p].gates), "qualified_gates": int(q.sum()),
                                     "first_failure_position": None if stop is None else stop + 1, "failure_loss_incidents": f[0],
                                     "failure_accepted_positive": f[1], "failure_activation_incidents": f[2], "failure_accepted": f[3]})
            if variant == "original":
                continue
            k = keep["hold-out"]
            masks = np.zeros((DRAWS, len(k)))
            for cls in (positive, ~positive):
                where, count = np.flatnonzero(cls), int((k & cls).sum())
                order = rng.random((DRAWS, len(where))).argsort(1)[:, :count]
                np.put_along_axis(masks, where[order], 1.0, axis=1)
            q, s = shares(masks)
            q1, s1 = shares(mask)
            size_only.append({"threshold": f"0.{t}", "repetition": rep, "variant": variant, "holdout_images": int(k.sum()),
                              "portfolio_qualifies": "yes" if q1 else "no", "published_pair_qualifies": "yes" if s1 else "no",
                              "random_subsets_portfolio_share": q, "random_subsets_published_pair_share": s})
            if "one" in steps:
                pool = kept(ids["hold-out"], t, [x for x in steps if x != "one"])
                comp = np.array([LINKS[i][f"component_{t}"] for i in ids["hold-out"]])
                masks = np.zeros((DRAWS, len(k)))
                for c in np.unique(comp[pool]):
                    where = np.flatnonzero(pool & (comp == c))
                    masks[np.arange(DRAWS), rng.choice(where, DRAWS)] = 1
                assert (masks.sum(1) == k.sum()).all()
                q, s = shares(masks)
                choice.append({"threshold": f"0.{t}", "repetition": rep, "variant": variant, "other_representatives_portfolio_share": q,
                               "other_representatives_published_pair_share": s})
    print("repetition", rep, "done", flush=True)
write("survival.csv", rows)
write("survival_policies.csv", policies_out)
write("survival_size_only.csv", size_only)
write("survival_other_representatives.csv", choice)
flags = []
for r in ("hold-out", "test"):
    who = np.array(sorted(i for i in LINKS if LINKS[i]["role"] == r))
    cols = {f"{v}, 0.{t}": kept(who, t, s) for t in ("98", "95") for v, s in VARIANTS.items() if s}
    flags += [{"sample_id": i, "role": r, **{c: int(m[n]) for c, m in cols.items()}} for n, i in enumerate(who)]
write("kept_images.csv", flags)
