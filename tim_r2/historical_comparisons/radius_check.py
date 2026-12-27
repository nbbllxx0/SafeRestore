"""Later feasible gates at every ring radius and label: single policies, tuning-selected rule and portfolio allocation.

Uses the traces of ordering.py and compares each one with the refitted T1 analysis.
"""
import contextlib
import io
import json

import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import ordering as O
from common import HERE, LABEL, OUT, POLICIES, REP, SEEDS, T1

RESULTS = T1 / "analysis_corrected" / "exp_a_results"
rows, tuned, bad, compared = [], [], [], 0
for radius in (0, 2, 4, 6, 8, 12, 16):
    for label in ("standard", "strict"):
        O.D.read_rows = O.reader(label)
        O.D.DOMAINS["kolektor_sdd2"] = T1 / "corrected_records" / f"ksdd2_tol{radius}_seed{{seed}}"
        for seed in SEEDS:
            sd = O.D.load_seed("kolektor_sdd2", seed)
            ts = O.C.tuning_selected_name(sd)
            ref = json.loads((RESULTS / f"r{radius}_seed{seed}_{label}.json").read_text(encoding="utf-8"))
            if ref["familywise_tuning_selected"]["selected_policy"] != ts:
                bad.append([radius, label, seed, "tuning-selected policy"])
            for name in POLICIES:
                pol = sd.policies[name]
                for allocation, d in O.ALLOC.items():
                    walk = O.trace(pol.grid[pol.order], pol.hold, pol.test, d / 2)
                    stop = next((g["position"] for g in walk if not g["feasible"]), len(walk) + 1)
                    later = [g for g in walk if g["feasible"] and g["position"] > stop]
                    r = (ref["familywise_single_policy"] if allocation == O.FULL else ref["familywise_portfolio"]["policies"])[name]
                    level = min(max(g["loss_bound"], g["activation_bound"]) for g in walk)
                    compared += 1
                    if (r["certified_count"] != stop - 1 or r["tested_count"] != min(stop, len(walk))
                            or abs(r["min_certifiable_alpha_descriptive"] - level) > 1e-9):
                        bad.append([radius, label, seed, name, allocation])
                    base = dict(radius=radius, labels="tolerant" if label == "standard" else label, repetition=REP[seed],
                                policy=LABEL[name], allocation=allocation, tuning_selected_policy=int(name == ts))
                    rows.append({**base, "qualifies": int(stop > 1), "first_failure_position": stop, "minimum_level": level,
                                 "later_feasible_gates": len(later), "ordering_miss": int(stop == 1 and bool(later))})
                    if name == ts and allocation == O.FULL and later:
                        first = walk[stop - 1]
                        tuned += [{**base, "gate": "first failure", **first}]
                        tuned += [{**base, "gate": "later, feasible in hindsight", **g} for g in later]
t = pd.DataFrame(rows)
t.to_csv(OUT / "radius_gate_summary.csv", index=False)
u = pd.DataFrame(tuned)
u.to_csv(HERE / "tuning_selected_ordering_failures.csv", index=False)
full, port = t[t.allocation == O.FULL], t[t.allocation == O.EIGHTH]
key = ["radius", "labels"]
s = full.groupby(key).agg(single_policy_qualified=("qualifies", "sum"), single_policy_ordering_misses=("ordering_miss", "sum"))
s["repetitions_with_single_policy_miss"] = full[full.ordering_miss == 1].groupby(key).repetition.nunique()
sel = full[full.tuning_selected_policy == 1]
s["tuning_selected_qualified"] = sel.groupby(key).qualifies.sum()
s["tuning_selected_ordering_misses"] = sel.groupby(key).ordering_miss.sum()
s["portfolio_policies_qualified"] = port.groupby(key).qualifies.sum()
s["portfolio_policies_with_later_feasible_gate"] = (port.later_feasible_gates > 0).groupby([port.radius, port.labels]).sum()
s = s.fillna(0).astype(int).reset_index()
s.to_csv(OUT / "radius_miss_counts.csv", index=False)
checks = {"traces_compared_with_T1": compared, "mismatches": bad,
          "tuning_selected_misses": sel[sel.ordering_miss == 1][["radius", "labels", "repetition", "policy", "minimum_level"]].to_dict("records")}
(OUT / "radius_checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
print(json.dumps(checks, indent=1))
print(s.to_string())
print(u.T.to_string())
assert not bad
