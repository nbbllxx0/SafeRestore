"""Second computation of the T5 results from the per-image records. Reads finished outputs only: no image, no mask,
no network. Scores, policy choices, gates, limits and counts are worked out here without the study's decision code.

  python check_results.py          writes out/check_results.json
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

HERE = Path(__file__).resolve().parent
TASKS = HERE.parent
FEATURES = ("entropy", "forward_consistency", "detector_disagreement", "evidence_shift", "restoration_residual",
            "high_probability_area")
SINGLE = {"acquired": "raw_nearest", "learned": "learned", "restoration_pool": "restoration_pool"}
problems, checked = [], Counter()


def need(ok, text):
    checked["comparisons"] += 1
    if not ok:
        problems.append(text)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows_of(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def up(e, n, a):
    return 1.0 if n <= 0 or e >= n else float(beta.ppf(1 - a, e + 1, n - e))


def low(e, n, a):
    return 0.0 if n <= 0 or e <= 0 else float(beta.ppf(a, e, n - e + 1))


settings = load(TASKS / "T3_gpt" / "configuration.json")["settings"]
frozen = load(TASKS / "T4_gpt" / "study" / "frozen_decisions.json")
locked = load(HERE / "study" / "locked_decisions.json")
roles = defaultdict(list)
for r in load(TASKS / "T3_gpt" / "role_manifest.json")["records"]:
    roles[r["role"]].append(r["sample_id"])
comp = {r["sample_id"]: r for r in rows_of(TASKS / "T2" / "grouping" / "components.csv")}
Q, T = "eligible_qualification", "eligible_test"


def predict(spec, x):
    if "constant" in spec:
        return np.full(len(x), spec["constant"])
    z = ((x - np.array(spec["mean"])) / np.array(spec["scale"])) @ np.array(spec["coef"]) + spec["intercept"]
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def same_number(a, b, rtol=1e-9):
    """Relative agreement only. An absolute tolerance would accept any two very small p-values."""
    return bool(np.allclose(a, b, rtol=rtol, atol=0.0))


def choose(worst, places, last=False):
    """Position of the chosen action per image. Tie rule of the frozen plan: among the actions with exactly the
    smallest score, the one that comes first in the frozen action order. ``last`` is the opposite rule."""
    tied = worst == worst.min(0)
    rank = np.where(tied, np.array(places)[:, None], -1 if last else len(places) + max(places) + 1)
    return (rank.argmax(0) if last else rank.argmin(0)), tied.sum(0) > 1


# the tie rule itself, on made-up scores: actions listed out of order, ties of two and of three, no tie
made_up = np.array([[1.0, 2.0, 3.0, 1.0], [1.0, 1.0, 3.0, 2.0], [2.0, 1.0, 3.0, 3.0]])
need(choose(made_up, [4, 1, 3])[0].tolist() == [1, 1, 1, 0] and choose(made_up, [4, 1, 3])[1].tolist() == [True, True, True, False], "tie rule on made-up scores")
need(choose(made_up, [4, 1, 3], last=True)[0].tolist() == [0, 2, 0, 0], "opposite tie rule on made-up scores")

# what the study itself recorded per image: chosen action in both stages, and the score in qualification
recorded = {}
for stage in ("qualification", "test"):
    recorded[stage] = defaultdict(dict)
    for row in rows_of(HERE / "study" / stage / "observations.csv"):
        recorded[stage][row["cell"]][row["sample_id"]] = row


def policies(folder, arm, r, ids, target):
    """Per policy and image: score, and the outcomes recomputed from pixel counts, under the frozen tie rule and
    under the opposite one."""
    records = defaultdict(dict)
    for row in rows_of(HERE / "study" / folder / f"records_{arm}_{r}.csv"):
        records[row["action"]][row["sample_id"]] = row
    scores, spec = load(TASKS / "T4_gpt" / "study" / f"repetition_{r}" / "scores.json")[arm], settings["arms"][arm]
    out, opposite, order = {}, {}, list(spec["actions"])
    risk, bad = {}, {}
    for a in order:
        need(set(records[a]) == set(ids), f"{folder} {arm} {r} {a}: images incomplete")
        rs = [records[a][i] for i in ids]
        x = np.array([[float(q[f]) for f in FEATURES] for q in rs])
        risk[a] = np.stack([predict(scores[a][e], x) for e in ("evidence_loss", "activation")]) / target
        m, inside, outside = (np.array([int(q[k]) for q in rs]) for k in ("mask_pixels", "called_in_mask", "called_outside"))
        size = settings["working_size"] ** 2
        positive = m > 0
        loss = positive & (inside / np.maximum(m, 1) < settings["recall_floor"])
        activation = outside / np.maximum(size - m, 1) > settings["activation_limit"]
        for name, v in (("has_defect", positive), ("evidence_loss", loss), ("activation", activation)):
            need(all(int(q[name]) == int(b) for q, b in zip(rs, v)), f"{folder} {arm} {r} {a}: {name} differs from the pixel counts")
        bad[a] = positive, loss, activation
    for p, acts in {**{a: (a,) for a in order}, **{k: tuple(v) for k, v in spec["pools"].items()}}.items():
        # largest predicted risk of each action relative to its target
        worst = np.stack([risk[a].max(0) for a in acts])
        places = [order.index(a) for a in acts]
        for last, into in ((False, out), (True, opposite)):
            k, tied = choose(worst, places, last)
            into[p] = {"score": worst.min(0), "action": np.array([places[j] for j in k]),
                       **{n: np.array([bad[acts[j]][c][i] for i, j in enumerate(k)])
                          for c, n in enumerate(("positive", "loss", "activation"))}}
        checked[f"score ties between actions, {folder}"] += int(tied.sum())
        x, y = out[p], opposite[p]
        checked["ties in which the tied actions have different outcomes"] += int((tied & ((x["loss"] != y["loss"]) | (x["activation"] != y["activation"]))).sum())
        if folder == "qualification":
            theirs = recorded[folder][f"{arm}|{r}|{target}|{p}"]
            need(set(theirs) == set(ids), f"{arm} {r} {target} {p}: recorded images")
            need([int(theirs[i]["action"]) for i in ids] == x["action"].tolist(), f"{folder} {arm} {r} {target} {p}: chosen actions differ")
            need(same_number([float(theirs[i]["score"]) for i in ids], x["score"], 1e-12), f"{folder} {arm} {r} {target} {p}: scores differ")
            checked["chosen actions compared, qualification"] += len(ids)
    return out, opposite


def counts(a, gate, keep):
    acc = keep & (a["score"] <= gate)
    return int(acc.sum()), int((acc & a["positive"]).sum()), int((acc & a["positive"] & a["loss"]).sum()), int((acc & a["activation"]).sum())


def walk(gates, a, keep, target, level, fallback):
    """(accepted, gate) of the kept gate, or None."""
    best, carry = None, 0.0
    for j, g in enumerate(gates):
        n, d, l, v = counts(a, g, keep)
        if fallback:
            share = (1 / min(5, len(gates)) if j < 5 else 0.0) + carry
            p = min(1.0, 2 * max(binom.cdf(l, d, target) if d else 1.0, binom.cdf(v, n, target) if n else 1.0))
            ok = share > 0 and p <= share * level
            carry = share if ok else 0.0
            if j >= 5 and not ok:
                break
        else:
            ok = up(l, d, level / 2) <= target and up(v, n, level / 2) <= target
            if not ok:
                break
        if ok and (best is None or n > best[0]):
            best = n, g
    return best


def decide(rule, order, sel, table, keep, target, delta):
    fam = sorted(table)
    pols, level = (fam, delta / len(fam)) if rule.startswith("portfolio") else ([SINGLE.get(rule) or sel], delta)
    best = None
    for p in pols:
        b = walk(order[p], table[p], keep, target, level, rule == "portfolio_fallback")
        if b and (best is None or b[0] > best[1]):
            best = p, *b
    return best


ids = {role: sorted(roles[role]) for role in (Q, T)}
rep = {}
for role in (Q, T):  # one image per component is recovered from the study's own support and checked for size and uniqueness
    import sys
    sys.path.insert(0, str(TASKS / "T3_gpt" / "code"))
    from common import first_of_each
    c98, c95 = ({i: comp[i][k] for i in ids[role]} for k in ("component_098", "component_095"))
    r98 = first_of_each(c98, settings["representative"])
    kept95 = set(settings["sensitivity"]["components"][role])
    r95 = first_of_each({i: c95[i] for i in r98 if c95[i] in kept95}, settings["representative"])
    need(len({c98[i] for i in r98}) == len(r98) == len(set(c98.values())), f"{role}: 0.98 representatives")
    need(len({c95[i] for i in r95}) == len(r95) == len(kept95), f"{role}: 0.95 representatives")
    rep[role] = {"main": np.isin(ids[role], list(r98)), "s95": np.isin(ids[role], list(r95)), "all": np.ones(len(ids[role]), bool)}
# a 0.95 component survives in a role exactly if every one of its images, over all 4,591, has that role: none in
# development (images without any role included), none quarantined, none in the other reserved role
role_of = {i: role for role, members in roles.items() for i in members}


def surviving(role_of):
    where = defaultdict(set)
    for i, c in comp.items():
        where[c["component_095"]].add(role_of.get(i, "development, no role"))
    return {role: {c for c, found in where.items() if found == {role}} for role in (Q, T)}, where


alone, where = surviving(role_of)
for role in (Q, T):
    kept = {str(c) for c in settings["sensitivity"]["components"][role]}
    for c in kept - alone[role]:
        need(False, f"0.95 component {c} kept in {role} but holds {sorted(where[c])}")
    need(kept == alone[role], f"{role}: kept 0.95 components are not the eligible ones")
    checked[f"0.95 components kept in {role}"] = len(kept)
checked["0.95 components holding qualification and test images"] = sum({Q, T} <= found for found in where.values())
checked["of these, without a development or quarantined image"] = sum({Q, T} == found for found in where.values())
# the check itself must notice a crossing: one image of a kept component with several images is moved to the other role
sizes = Counter(c["component_095"] for c in comp.values())
for role, other in ((Q, T), (T, Q)):
    c = next((c for c in sorted(alone[role]) if sizes[c] > 1), None)
    if c is not None:
        i = next(i for i, x in comp.items() if x["component_095"] == c)
        need(c not in surviving({**role_of, i: other})[0][role], f"a planted crossing in {role} was not noticed")
        checked["planted crossings tested"] += 1
need(not set(roles["quarantined"]) & (set(ids[Q]) | set(ids[T])), "quarantined image in an inferential role")

by_class = {(r["arm"], r["repetition"], r["target"], r["rule"], r["stratum"]): r for r in rows_of(HERE / "test_by_class.csv")}
sens = {(r["arm"], r["repetition"], r["target"], r["rule"]): r for r in rows_of(HERE / "dependence_sensitivity.csv")}
accepted, qualified = {}, {}
for arm in settings["arms"]:
    for r in range(1, 6):
        for target in settings["targets"]:
            (q, q_opposite), (t, t_opposite) = policies("qualification", arm, r, ids[Q], target), policies("test", arm, r, ids[T], target)
            f = frozen[f"{arm}|{r}|{target}"]
            for rule in settings["rules"]:
                cell = f"{arm}|{r}|{target}|{rule}"
                for name, store, prefix in (("main", locked["main"], ""), ("s95", locked["sensitivity"], "s95|")):
                    d = store[prefix + cell]
                    b = decide(rule, f["orders"], f["tuning_selected"], q, rep[Q][name], target, settings["delta"])
                    need((b is not None) == d["qualified"], f"{prefix}{cell}: qualification differs")
                    if b and d["qualified"]:
                        kept = d["policies"][d["policy"]]["kept"]["accepted"]
                        need((b[0], b[2], b[1]) == (d["policy"], d["gate"], kept), f"{prefix}{cell}: decision differs {b} {d['policy']} {d['gate']} {kept}")
                    n, dn, l, v = counts(t[b[0]], b[2], rep[T][name]) if b else (0, 0, 0, 0)
                    # would the opposite tie rule change the decision or a test count?
                    b2 = decide(rule, f["orders"], f["tuning_selected"], q_opposite, rep[Q][name], target, settings["delta"])
                    counts2 = counts(t_opposite[b2[0]], b2[2], rep[T][name]) if b2 else (0, 0, 0, 0)
                    checked["decisions changed by the opposite tie rule"] += b != b2
                    checked["test counts changed by the opposite tie rule"] += (n, dn, l, v) != counts2
                    if b:
                        theirs, x = recorded["test"][prefix + cell], t[b[0]]
                        need(set(theirs) == set(ids[T]), f"{prefix}{cell}: recorded images")
                        mine = zip((x["score"] <= b[2]), x["action"], x["loss"], x["activation"], x["positive"])
                        need(all([int(theirs[i][k]) for k in ("accepted", "action", "evidence_loss", "activation", "positive")] == [int(z) for z in m]
                                 for i, m in zip(ids[T], mine)), f"{prefix}{cell}: test record per image differs")
                        checked["chosen actions compared, test"] += len(ids[T])
                    if name == "main":
                        qualified[cell] = b is not None
                        accepted[cell] = (rep[T]["main"] & (t[b[0]]["score"] <= b[2])) if b else np.zeros(len(ids[T]), bool)
                        w = by_class[arm, str(r), str(target), rule, "pooled"]
                        need([n, l, dn, v, n] == [int(w[k]) for k in ("accepted", "loss_incidents", "loss_of", "activation_incidents", "activation_of")], f"{cell}: test counts")
                        if n:
                            need(all(abs(x - float(w[k])) < 1e-12 for x, k in ((up(l, dn, .05), "loss_upper_95"), (up(v, n, .05), "activation_upper_95"))), f"{cell}: limits")
                    else:
                        w = sens[arm, str(r), str(target), rule]
                        need([n, l, v] == [int(w[k]) for k in ("requalified_rule_accepted", "requalified_rule_loss_incidents", "requalified_rule_activation_incidents")], f"s95 {cell}: test counts")
            if (arm, r, target) != ("degraded", 1, 0.15):
                continue
            # does the portfolio keep the policy of the simpler rule?
            same = locked["main"]["degraded|1|0.15|portfolio_fixed_sequence"]["policy"] == locked["main"]["degraded|1|0.15|tuning_selected"]["policy"]
        for name, action in settings["references"].items():
            n, dn, l, v = counts(t[action], np.inf, rep[T]["main"])
            w = by_class[arm, str(r), "", name, "pooled"]
            need([n, l, dn, v] == [int(w[k]) for k in ("accepted", "loss_incidents", "loss_of", "activation_incidents")], f"{arm} {r} {name}: reference")
paired = rows_of(HERE / "paired_acceptance.csv")
pairs = {}
first = accepted["degraded|1|0.15|portfolio_fixed_sequence"]
for row, second in zip(paired, ("tuning_selected", "acquired")):
    s, m = accepted[f"degraded|1|0.15|{second}"], rep[T]["main"]
    c = [int((m & x).sum()) for x in (first & s, first & ~s, ~first & s, ~first & ~s)]
    need(c == [int(row[k]) for k in ("n11", "n10", "n01", "n00")] and sum(c) == 390, f"paired {second}")
    pairs[second] = c
n10, n01 = pairs["tuning_selected"][1:3]
k = min(n10, n01)
p = min(1.0, 2 * binom.cdf(k, n10 + n01, 0.5))
exact = min(1.0, float(Fraction(2 * sum(comb(n10 + n01, j) for j in range(k + 1)), 2 ** (n10 + n01))))  # whole numbers
iv = low(n10, 390, .0125) - up(n01, 390, .0125), up(n10, 390, .0125) - low(n01, 390, .0125)
need(same_number(iv, [float(paired[0][k]) for k in ("interval_95_low", "interval_95_high")]), "primary interval")
need(same_number(p, float(paired[0]["p_value"])) and same_number(exact, float(paired[0]["p_value"])), "primary p-value")
need(not same_number(2 * p, float(paired[0]["p_value"])) and not same_number(0.0, float(paired[0]["p_value"])), "a wrong p-value was not noticed")
need(sum(s["qualified"] for s in locked["main"].values()) == sum(qualified.values()), "number of qualified rules")
for name in ("qualification_tables.json", "test_tables.json"):
    for f, d in load(HERE / name).items():
        need(hashlib.sha256((HERE / f).read_bytes()).hexdigest() == d, f"{f} changed")
need((HERE / "locked_decisions.json").read_bytes() == (HERE / "study" / "locked_decisions.json").read_bytes(), "locked decisions copy")
for role in (Q, T):
    any_records = {x["sample_id"]: int(x["has_defect"]) for x in rows_of(HERE / "study" / {Q: "qualification", T: "test"}[role] / "records_native_1.csv")}
    checked[f"clean representatives in {role}"] = sum(not any_records[i] for i, m in zip(ids[role], rep[role]["main"]) if m)
    checked[f"clean representatives at 0.95 in {role}"] = sum(not any_records[i] for i, m in zip(ids[role], rep[role]["s95"]) if m)
out = {"problems": problems, **checked, "qualified_main": sum(qualified.values()), "planned_main": len(qualified),
       "qualified_095": sum(d["qualified"] for d in locked["sensitivity"].values()), "infeasible_095": sum(not d["feasible"] for d in locked["sensitivity"].values()),
       "outcomes_095": dict(Counter(r["outcome"] for r in sens.values())), "not_qualified_main": [c for c, x in qualified.items() if not x],
       "verdicts_portfolio": {f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v["verdict"] for k, v in by_class.items() if v["verdict"]},
       "paired_counts": pairs, "interval_95": iv, "p_value": p, "p_value_whole_numbers": exact, "same_policy_in_primary_contrast": same,
       "policy": {c: locked["main"][c]["policy"] for c in qualified if c.startswith("degraded|1|0.15")}}
(HERE / "out" / "check_results.json").write_text(json.dumps(out, indent=1, default=lambda x: x.item()), encoding="utf-8")
print(json.dumps(out, indent=1, default=lambda x: x.item()))
