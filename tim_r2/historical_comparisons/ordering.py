"""Gate-by-gate traces on the KolektorSDD2 records, for both error allocations and the three endpoint definitions.

The gate order, counts and exact bounds are computed here and then compared with the authors' stored first failures.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

from common import HERE, LABEL, OUT, POLICIES, REP, RERUN, SEEDS, STORED, T1, upper

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, str(RERUN / "tim_rr" / "wp3"))
import compare_records as C  # noqa: E402
import wp3_data as D  # noqa: E402
import wp3_methods as M  # noqa: E402

ALPHA, DELTA = 0.15, 0.10
FULL, EIGHTH = "single policy, full delta", "portfolio, delta/8"
ALLOC = {FULL: DELTA, EIGHTH: DELTA / 8}
TOLERANT = "8-px features, tolerant labels"
ENDPOINTS = {"0-px features, strict labels": (0, "strict"), "8-px features, strict labels": (8, "strict"),
             TOLERANT: (8, "standard")}
_read = D.read_rows


def reader(label):
    def read(path):
        rows = _read(path)
        if label == "strict":
            for r in rows:
                r["invention_error"] = int(r["strict_invention_error"])
        return rows
    return read


def order(tune, scale):
    """Tuning-margin order with smoothed rates, as the supplement describes it; always at the full error level."""
    s, pos = tune["score"], tune["positive"]
    keys = {}
    for t in np.unique(s):
        a = s <= t
        n, p = int(a.sum()), int((a & pos).sum())
        if n < 15 or p < 15:
            continue
        margin = []
        for e, k in ((int((a & pos & tune["deletion"]).sum()), p), (int((a & tune["invention"]).sum()), n)):
            size = max(round(k * scale), 1)
            margin.append(ALPHA - upper(min(round((e + 1) / (k + 2) * size), size), size, DELTA / 2))
        keys[float(t)] = (-min(margin), -n / len(s))
    return keys


def trace(seq, hold, test, level):
    walk = []
    for i, t in enumerate(seq, 1):
        a, b = hold["score"] <= t, test["score"] <= t
        p, q = a & hold["positive"], b & test["positive"]
        e1, n1 = int(hold["deletion"][p].sum()), int(p.sum())
        e2, n2 = int(hold["invention"][a].sum()), int(a.sum())
        u1, u2 = upper(e1, n1, level), upper(e2, n2, level)
        walk.append(dict(position=i, feasible=int(u1 <= ALPHA and u2 <= ALPHA), loss_e=e1, loss_n=n1, loss_bound=u1,
                         activation_e=e2, activation_n=n2, activation_bound=u2, holdout_acceptance=n2 / len(a),
                         test_acceptance=float(b.mean()), test_loss_e=int(test["deletion"][q].sum()), test_loss_n=int(q.sum()),
                         test_activation_e=int(test["invention"][b].sum()), test_activation_n=int(b.sum())))
    return walk


gates, summary, endpoint = [], [], []
checks = {"first_failures_compared": 0, "mismatches": []}
for comparison, (radius, label) in ENDPOINTS.items():
    D.read_rows = reader(label)
    D.DOMAINS["kolektor_sdd2"] = T1 / "corrected_records" / f"ksdd2_tol{radius}_seed{{seed}}"
    for seed in SEEDS:
        sd = D.load_seed("kolektor_sdd2", seed)
        ts = C.tuning_selected_name(sd)
        stored = json.loads((STORED / "tim_upgrade/experiments/tim_analysis" / f"kolektor_sdd2_seed{seed}_floor0.25.json")
                            .read_text(encoding="utf-8")) if comparison == TOLERANT else None
        mine = []
        for name in POLICIES:
            pol = sd.policies[name]
            seq = pol.grid[pol.order]
            keys = order(pol.tune, len(pol.hold["score"]) / len(pol.tune["score"]))
            assert set(keys) == set(seq.tolist())
            k = np.array([keys[t] for t in seq.tolist()])
            step = np.diff(k[:, 0])   # equal up to rounding in the last digits of the margins
            assert (step > -1e-12).all() and (np.diff(k[:, 1])[np.abs(step) < 1e-12] > 0).all()
            for allocation, d in ALLOC.items():
                walk = trace(seq, pol.hold, pol.test, d / 2)
                fail = next((g for g in walk if not g["feasible"]), None)
                stop = fail["position"] if fail else len(walk) + 1
                passed = [g for g in walk if g["feasible"] and g["position"] < stop]
                later = [g for g in walk if g["feasible"] and g["position"] > stop]
                lowest = min(max(g["loss_bound"], g["activation_bound"]) for g in walk)
                base = dict(comparison=comparison, repetition=REP[seed], policy=LABEL[name], allocation=allocation,
                            level_per_endpoint=d / 2)
                failed = [w for w in ("loss", "activation") if fail and fail[f"{w}_bound"] > ALPHA]
                mine.append({**base, "tuning_selected_policy": int(name == ts), "gates_in_sequence": len(walk),
                             "gates_passed_before_failure": len(passed), "first_failure_position": fail["position"] if fail else "",
                             "first_failure_endpoint": " and ".join(failed), "later_feasible_gates": len(later),
                             "later_feasible_positions": " ".join(str(g["position"]) for g in later),
                             "ordering_miss": int(not passed and bool(later)), "minimum_level": lowest,
                             "largest_later_holdout_acceptance": max((g["holdout_acceptance"] for g in later), default="")})
                gates += [{**base, "gate": "first failure", **fail}] if fail else []
                gates += [{**base, "gate": "later, feasible in hindsight", **g} for g in later]
                if stored:
                    ref = (stored["familywise_single_policy"] if allocation == FULL else stored["familywise_portfolio"]["policies"])[name]
                    f = ref["first_failure"]
                    checks["first_failures_compared"] += 1
                    ok = ((f["deletion_errors"], f["deletion_denominator"], f["invention_errors"], f["invention_denominator"],
                           ref["tested_count"]) == (fail["loss_e"], fail["loss_n"], fail["activation_e"], fail["activation_n"], fail["position"])
                          and max(abs(f["deletion_ucb"] - fail["loss_bound"]), abs(f["invention_ucb"] - fail["activation_bound"]),
                                  abs(ref["min_certifiable_alpha_descriptive"] - lowest)) < 1e-9)
                    if not ok:
                        checks["mismatches"].append([seed, name, allocation])
        summary += mine
        full, eighth = ([m for m in mine if m["allocation"] == a] for a in ALLOC)
        res = M.run_methods(sd.policies, DELTA, D.POLICY_NAMES_SORTED, ts, *C.prepare(sd))
        low = min(m["minimum_level"] for m in full)

        def port(m):
            return int(res[m]["sel"][0][0] >= 0)

        def single(m):
            return sum(int(res[m]["single"][n][1][0] >= 0) for n in POLICIES)

        endpoint.append(dict(
            comparison=comparison, repetition=REP[seed], minimum_level_full_delta=low,
            minimum_level_policies=" / ".join(m["policy"] for m in full if m["minimum_level"] - low < 1e-12),
            minimum_level_delta_over_8=min(m["minimum_level"] for m in eighth),
            portfolio_qualified=port("fs"), sgr_portfolio_qualified=port("sgr"), fallback_portfolio_qualified=port("fallback"),
            tuning_selected_qualified=port("fs_tuning_sel"), tuning_selected_policy=LABEL[ts],
            tuning_selected_later_feasible_gates=next(m["later_feasible_gates"] for m in full if m["tuning_selected_policy"]),
            single_policy_qualified_of_8=sum(m["gates_passed_before_failure"] > 0 for m in full),
            marginal_qualified_of_8=single("marginal"), sgr_single_policy_of_8=single("sgr"), fallback_single_policy_of_8=single("fallback"),
            single_policy_ordering_misses_of_8=sum(m["ordering_miss"] for m in full),
            portfolio_policies_with_a_later_feasible_gate=sum(m["later_feasible_gates"] > 0 for m in eighth)))

summary, g, e = pd.DataFrame(summary), pd.DataFrame(gates), pd.DataFrame(endpoint)
summary.to_csv(OUT / "ordering_summary.csv", index=False)
g.to_csv(OUT / "gate_traces_all.csv", index=False)
g[(g.comparison == TOLERANT) & g.repetition.isin([1, 2])].to_csv(HERE / "ordering_failures.csv", index=False)

inc = pd.read_csv(T1 / "analysis_corrected" / "exp_a_incidence.csv")
inc = inc[inc.role == "calibration"].set_index(["radius", "seed"])
level = pd.read_csv(T1 / "min_levels_and_qualification.csv").set_index(["radius", "label", "seed"]).alpha_star
seed_of = {v: k for k, v in REP.items()}
extra, gap = [], 0.0
for r in e.itertuples():
    radius, label = ENDPOINTS[r.comparison]
    q, pre = inc.loc[(radius, seed_of[r.repetition])], "strict_" if label == "strict" else ""
    gap = max(gap, abs(level[(radius, label, seed_of[r.repetition])] - r.minimum_level_full_delta))
    extra.append({"raw_activation_defective_e": int(q[pre + "act_pos_e"]), "raw_activation_defective_n": int(q.n_pos),
                  "raw_activation_clean_e": int(q[pre + "act_clean_e"]), "raw_activation_clean_n": int(q.n_clean)})
e = pd.concat([e, pd.DataFrame(extra)], axis=1)
e.to_csv(HERE / "endpoint_comparisons.csv", index=False)
checks["largest_gap_to_T1_minimum_levels"] = gap
# Every radius and label of T1: could any gate have met the limits at the portfolio allocation?
low = {}
for f in sorted((T1 / "analysis_corrected" / "exp_a_results").glob("r*_seed*.json")):
    pol = json.loads(f.read_text(encoding="utf-8"))["familywise_portfolio"]["policies"]
    radius, _, label = f.stem.split("_")
    key = f"{radius[1:]} px, {'tolerant' if label == 'standard' else label}"
    low.setdefault(key, []).append(min(p["min_certifiable_alpha_descriptive"] for p in pol.values()))
checks["minimum_level_at_delta_over_8"] = low
(OUT / "ordering_checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
print(json.dumps(checks, indent=1))
print(summary[(summary.comparison == TOLERANT) & (summary.repetition <= 2)].drop(columns=["comparison", "level_per_endpoint"]).to_string())
print(e.T.to_string())
