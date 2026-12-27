"""Carinthia-S, study limits: does the delta/8 allocation change the gate of the policy that the portfolio selects?"""
import json

import pandas as pd

from common import LABEL, OUT, REP, SEEDS, STORED, upper

rows = []
for s in SEEDS:
    d = json.loads((STORED / "tim_upgrade/experiments/tim_analysis" / f"carinthia_s_seed{s}_floor0.25.json").read_text(encoding="utf-8"))
    name = d["familywise_portfolio"]["selected_policy"]
    p, f, m = d["familywise_portfolio"]["policies"][name], d["familywise_single_policy"][name], d["legacy_marginal"]["policies"][name]
    c = m["certificate"]
    row = dict(repetition=REP[s], policy=LABEL[name], portfolio_gate=p["certified_threshold"], full_delta_gate=f["certified_threshold"],
               same_gate=int(p["certified_threshold"] == f["certified_threshold"]), portfolio_test_acceptance=d["familywise_portfolio"]["selected_test"]["coverage"],
               full_delta_test_acceptance=f["test"]["coverage"] if f["certified_threshold"] is not None else None,
               marginal_gate=m["threshold"], marginal_passes=int(c["passes"]), marginal_test_acceptance=m["test"]["coverage"])
    for tag, q in (("portfolio", p), ("full_delta", f)):
        x = q["first_failure"]
        row[f"{tag}_first_failure_position"] = q["tested_count"]
        row[f"{tag}_first_failure"] = f"loss {x['deletion_errors']}/{x['deletion_denominator']}, activation {x['invention_errors']}/{x['invention_denominator']}"
    k = {a: c[a] for a in ("deletion_errors", "deletion_denominator", "invention_errors", "invention_denominator") if a in c}
    row["marginal_holdout_counts"] = json.dumps(k)
    if len(k) == 4:
        for tag, a in (("full_delta", .05), ("delta_over_8", .00625)):
            u = [upper(k["deletion_errors"], k["deletion_denominator"], a), upper(k["invention_errors"], k["invention_denominator"], a)]
            row[f"marginal_gate_bounds_{tag}"] = " ".join(f"{v:.4f}" for v in u)
    rows.append(row)
t = pd.DataFrame(rows)
t.to_csv(OUT / "allocation_check.csv", index=False)
print(t.T.to_string())
