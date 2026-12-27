"""Target sweep, 0.50 floor, all grid cells, and the procedure table, rebuilt from the per-repetition rows."""
import json

import numpy as np
import pandas as pd

from common import DOMAIN, HERE, LABEL, OUT, POLICIES, RERUN, SEEDS, STORED

KEYS = ["domain", "r0", "f0", "alpha", "delta"]
report = {}


def same(a, b, name, keys):
    """Stored against recomputed rows: exact for text and decisions, largest gap for numbers."""
    a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
    assert list(a.columns) == list(b.columns) and len(a) == len(b), name
    gap, other = 0.0, 0
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_float_dtype(x) and pd.api.types.is_float_dtype(y):
            other += int((x.isna() != y.isna()).sum())
            gap = max(gap, float((x - y).abs().max()) if x.notna().any() else 0.0)
        else:
            other += int(((x != y) & ~(x.isna() & y.isna())).sum())
    report[name] = {"rows": len(a), "columns": len(a.columns), "largest_numeric_gap": gap, "other_differences": other}


def load(kind):
    frames = []
    for d in DOMAIN:
        a, b = (pd.read_csv(r / "tim_rr/wp2" / f"{kind}_seed_{d}.csv") for r in (STORED, RERUN))
        same(a, b, f"{kind}_{d}", KEYS + ["seed"])
        frames.append(a)
    return pd.concat(frames)


def cells(rows):
    """One row per setting. Failed qualification counts as zero acceptance."""
    out = []
    for key, g in rows.groupby(KEYS):
        assert sorted(g.seed) == list(SEEDS)
        r = dict(zip(KEYS, key))
        fam = {p: (int(g[f"fam_pass__{p}"].sum()), g[f"fam_cov_fi__{p}"].mean()) for p in POLICIES}
        mar = {p: (int(g[f"marg_pass__{p}"].sum()), g[f"marg_cov_fi__{p}"].mean()) for p in POLICIES}
        r["single_familywise_qualified"] = sum(q for q, _ in fam.values())
        r["single_marginal_qualified"] = sum(q for q, _ in mar.values())
        r["policies_with_fewer_familywise"] = sum(fam[p][0] < mar[p][0] for p in POLICIES)
        r["portfolio_qualified"] = int(g.portfolio_qualified.sum())
        r["portfolio_acceptance"] = g.portfolio_test_coverage_fi.mean()
        r["tuning_selected_qualified"] = int(g.tuning_selected_qualified.sum())
        r["tuning_selected_acceptance"] = g.tuning_selected_test_coverage_fi.mean()
        for tag, d in (("marginal", mar), ("familywise", fam)):
            best = max(POLICIES, key=lambda p: d[p][1])
            r[f"hindsight_{tag}_policy"] = best if d[best][1] > 0 else "none"
            r[f"hindsight_{tag}_qualified"] = d[best][0]
            r[f"hindsight_{tag}_acceptance"] = d[best][1]
        out.append(r)
    c = pd.DataFrame(out)
    diff = c.single_familywise_qualified - c.single_marginal_qualified
    c["qualification_count"] = np.select([diff > 0, diff < 0], ["familywise higher", "familywise lower"], "equal")
    for name in ("hindsight_marginal", "tuning_selected", "hindsight_familywise"):
        d = c.portfolio_acceptance - c[f"{name}_acceptance"]
        c[f"portfolio_minus_{name}"] = d
        c[f"portfolio_vs_{name}"] = np.select([d > 1e-12, d < -1e-12], ["higher", "lower"], "equal")
    return c


grid_rows = load("grid")
grid, sweep = cells(grid_rows), cells(load("sweep"))

# Against the authors' own aggregate, which is rounded to four decimals.
stored = pd.read_csv(STORED / "tim_rr/wp2/grid_cells.csv").merge(grid, on=KEYS, suffixes=("_s", ""))
assert len(stored) == len(grid) == 216
report["grid_cells_against_stored"] = {
    "count_differences": int(sum((stored[a] != stored[b]).sum() for a, b in (
        ("marg_passes_total", "single_marginal_qualified"), ("fam_passes_total", "single_familywise_qualified"),
        ("portfolio_qualified_s", "portfolio_qualified"), ("tuning_selected_qualified_s", "tuning_selected_qualified"),
        ("n_policies_fam_lt_marg", "policies_with_fewer_familywise")))),
    "largest_acceptance_gap": float(max((stored[a] - stored[b]).abs().max() for a, b in (
        ("portfolio_cov_fi", "portfolio_acceptance"), ("tuning_selected_cov_fi", "tuning_selected_acceptance"),
        ("best_marg_cov_fi_posthoc", "hindsight_marginal_acceptance"),
        ("best_fam_cov_fi_posthoc", "hindsight_familywise_acceptance")))),
    "adverse_flag_differences": int((stored.flag_portfolio_below_best_marg_cov
                                     != (stored.portfolio_vs_hindsight_marginal == "lower")).sum())}
curves = pd.read_csv(STORED / "tim_rr/wp2/sweep_curves.csv").merge(sweep, on=KEYS, suffixes=("_s", ""))
assert len(curves) == len(sweep) == 52
report["sweep_against_stored"] = {
    "count_differences": int((curves.portfolio_qualified_s != curves.portfolio_qualified).sum()
                             + (curves.tuning_selected_qualified_s != curves.tuning_selected_qualified).sum()),
    "largest_acceptance_gap": float(max((curves.portfolio_cov_fi - curves.portfolio_acceptance).abs().max(),
                                        (curves.tuning_selected_cov_fi - curves.tuning_selected_acceptance).abs().max()))}

grid["domain"] = grid.domain.map(DOMAIN)
sweep["domain"] = sweep.domain.map(DOMAIN)
grid.to_csv(OUT / "grid_cells.csv", index=False)
sweep["reported_target"] = sweep.alpha.isin([0.10, 0.12, 0.15, 0.20]).astype(int)
sweep.to_csv(HERE / "target_sweep.csv", index=False)

summary = []
for d, g in grid.groupby("domain"):
    r = {"domain": d, "cells": len(g)}
    for v in ("familywise higher", "equal", "familywise lower"):
        r[f"count_{v.replace(' ', '_')}"] = int((g.qualification_count == v).sum())
    r["count_equal_at_zero"] = int(((g.single_familywise_qualified == 0) & (g.single_marginal_qualified == 0)).sum())
    r["cells_with_a_policy_worse_familywise"] = int((g.policies_with_fewer_familywise > 0).sum())
    r["familywise_total"] = int(g.single_familywise_qualified.sum())
    r["marginal_total"] = int(g.single_marginal_qualified.sum())
    for n in ("hindsight_marginal", "tuning_selected", "hindsight_familywise"):
        for v in ("higher", "equal", "lower"):
            r[f"portfolio_{v}_vs_{n}"] = int((g[f"portfolio_vs_{n}"] == v).sum())
        r[f"portfolio_qualifies_nothing_and_lower_vs_{n}"] = int(
            ((g[f"portfolio_vs_{n}"] == "lower") & (g.portfolio_qualified == 0)).sum())
        r[f"largest_shortfall_vs_{n}"] = float(-g[f"portfolio_minus_{n}"].min())
    r["favourable_count_and_lower_vs_hindsight_marginal"] = int(
        ((g.qualification_count == "familywise higher") & (g.portfolio_vs_hindsight_marginal == "lower")).sum())
    r["portfolio_fewer_qualified_than_tuning_selected"] = int((g.portfolio_qualified < g.tuning_selected_qualified).sum())
    r["portfolio_more_qualified_than_tuning_selected"] = int((g.portfolio_qualified > g.tuning_selected_qualified).sum())
    summary.append(r)
pd.DataFrame(summary).to_csv(OUT / "grid_summary.csv", index=False)
adverse = grid[(grid.portfolio_vs_hindsight_marginal == "lower") | (grid.qualification_count == "familywise lower")
               | (grid.policies_with_fewer_familywise > 0) | (grid.portfolio_vs_tuning_selected == "lower")]
adverse.to_csv(OUT / "adverse_cells.csv", index=False)

# Study limits at both recall floors: both procedures, every policy, every repetition.
rows = []


def add(section, domain, setting, procedure, values, hindsight="no", note=""):
    a = [v if v is not None else 0.0 for v in values]
    rows.append({"section": section, "domain": domain, "setting": setting, "procedure": procedure,
                 "qualified_of_5": sum(v is not None for v in values), "acceptance_failure_inclusive": float(np.mean(a)),
                 **{f"acceptance_rep{i + 1}": (v if v is not None else "not qualified") for i, v in enumerate(values)},
                 "hindsight_choice": hindsight, "note": note})


raw = grid_rows[(grid_rows.f0 == 0.002) & (grid_rows.alpha == 0.15) & (grid_rows.delta == 0.10) & grid_rows.r0.isin([0.25, 0.50])]
for (d, r0), g in raw.groupby(["domain", "r0"]):
    g = g.set_index("seed").loc[list(SEEDS)]

    def val(q, c):
        return [float(x) if ok else None for ok, x in zip(g[q], g[c])]

    s = f"recall floor {r0:.2f}"
    for p in POLICIES:
        add("study limits", DOMAIN[d], s, f"{LABEL[p]}, marginal gate", val(f"marg_pass__{p}", f"marg_cov_fi__{p}"))
        add("study limits", DOMAIN[d], s, f"{LABEL[p]}, fixed sequence", val(f"fam_pass__{p}", f"fam_cov_fi__{p}"))
    add("study limits", DOMAIN[d], s, "Portfolio", val("portfolio_qualified", "portfolio_test_coverage_fi"))
    add("study limits", DOMAIN[d], s, "Tuning-selected policy", val("tuning_selected_qualified", "tuning_selected_test_coverage_fi"))
    cell = grid[(grid.domain == DOMAIN[d]) & (grid.r0 == r0) & (grid.f0 == .002) & (grid.alpha == .15) & (grid.delta == .1)].iloc[0]
    for tag, pre, word in (("marginal", "marg", "marginal gate"), ("familywise", "fam", "fixed sequence")):
        p = cell[f"hindsight_{tag}_policy"]
        if p != "none":
            add("study limits", DOMAIN[d], s, f"Best policy, {word}", val(f"{pre}_pass__{p}", f"{pre}_cov_fi__{p}"), "yes",
                f"{LABEL[p]}; chosen after seeing test acceptance")

# Procedures of the comparison table.
NAMES = {"naive": "Uncorrected selection (invalid)", "marginal": "Marginal tuned gate, delta/8",
         "ltt_bonf": "LTT-Bonferroni", "holm": "LTT-Holm", "sgr": "SGR", "fallback": "Fallback, k=5",
         "fs_hb": "Fixed sequence, Hoeffding-Bentkus", "fs": "Fixed sequence (portfolio)",
         "fs_tuning_sel": "Fixed sequence, tuning-selected policy",
         "fs_asc": "Fixed sequence, ascending order", "fs_iut": "Fixed sequence, intersection-union variant",
         "holm_iut": "LTT-Holm, intersection-union variant"}
rec, rec2 = (json.loads((r / "tim_rr/wp3/records_comparison.json").read_text(encoding="utf-8")) for r in (STORED, RERUN))
mc, mc2 = (json.loads((r / "tim_rr/wp3/montecarlo_results.json").read_text(encoding="utf-8")) for r in (STORED, RERUN))


def walk(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            yield from walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, f"{path}/{i}")
    elif a != b:
        yield path, a, b


for name, a, b in (("procedures_on_records", rec, rec2), ("resampling", mc, mc2)):
    d = list(walk(a, b))
    num = [abs(x - y) for _, x, y in d if isinstance(x, (int, float)) and isinstance(y, (int, float))]
    report[name] = {"differing_fields": len(d), "non_numeric": len(d) - len(num),
                    "largest_numeric_gap": max(num, default=0.0), "examples": [p for p, _, _ in d[:4]]}

table = []
for d in DOMAIN:
    for m, label in NAMES.items():
        port = [r["methods"][m]["portfolio"] for r in rec["rows"][d]]
        in_table = m not in ("fs_asc", "fs_iut", "holm_iut")
        add("procedure comparison", DOMAIN[d], "recall floor 0.25", label, [p["test"]["coverage"] if p else None for p in port],
            note="" if in_table else "not in the submitted table")
        res = [mc["records"][d][str(s)]["methods"][m] for s in SEEDS]
        q = [x["port_qual"] for x in res]
        maxf = max(x["methods"][m]["port_fwer"] for pop in (*mc["records"].values(), *mc["synthetic"].values()) for x in pop.values())
        table.append({"domain": DOMAIN[d], "procedure": label, "in_submitted_table": int(in_table),
                      "recorded_qualified_of_5": sum(p is not None for p in port),
                      "recorded_acceptance": float(np.mean([p["test"]["coverage"] if p else 0 for p in port])),
                      "resampled_qualification_probability": float(np.mean(q)),
                      **{f"resampled_qualification_rep{i + 1}": v for i, v in enumerate(q)},
                      "resampled_acceptance": float(np.mean([x["port_cov"] for x in res])),
                      "simulation_standard_error": float(np.sqrt(sum(v * (1 - v) / mc["reps"] for v in q)) / 5),
                      "max_familywise_error_25_populations": maxf})
table = pd.DataFrame(table)
table.to_csv(OUT / "procedure_table.csv", index=False)
retro = pd.DataFrame(rows)
retro["evidence"] = "retrospective development data"
retro.to_csv(HERE / "retrospective_comparisons.csv", index=False)
(OUT / "comparison_checks.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps(report, indent=1))
print(pd.DataFrame(summary).T.to_string())
print(sweep[sweep.reported_target == 1].T.to_string())
print(table[table.domain == "Carinthia-S"].drop(columns="domain").to_string())
print(retro[retro.setting == "recall floor 0.50"].drop(columns=["section", "setting", "evidence"]).to_string())
