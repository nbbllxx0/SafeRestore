"""Short tables for the writer, from the result files of this folder only."""
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "out"
read = lambda n: pd.read_csv(OUT / n, dtype={"threshold": str}, keep_default_na=False)
yes = lambda x: int((x == "yes").sum())
span = lambda x, d=0: f"{min(x):.{d}f}-{max(x):.{d}f}"

s = read("survival.csv")
rows = []
for (t, v, p), g in s.groupby(["threshold", "variant", "procedure"], sort=False):
    acc = pd.to_numeric(g.test_acceptance)
    q = g[g.qualified == "yes"]
    lost = g[g.published_pair_qualifies == "no"].reason_lost
    rows.append({"threshold": t, "variant": v, "procedure": p, "published_qualified": yes(g.published_qualified), "qualified": yes(g.qualified),
                 "published_pair_qualifies": yes(g.published_pair_qualifies),
                 "qualified_repetitions": " ".join(map(str, q.repetition)), "lost_rate_above_target": int((lost == "rate above target").sum()),
                 "lost_bound_above_target": int((lost == "bound above target").sum()),
                 "lost_stopped_earlier": int((lost == "stopped earlier in the sequence").sum()),
                 "test_acceptance_mean_failures_zero": round(acc.mean(), 4), "test_acceptance_min": round(acc.min(), 4),
                 "test_acceptance_max": round(acc.max(), 4),
                 "test_loss_rate_qualified": span(pd.to_numeric(q.test_loss_rate), 3) if len(q) else "",
                 "test_activation_rate_qualified": span(pd.to_numeric(q.test_activation_rate), 3) if len(q) else "",
                 "holdout_images": g.holdout_images.iloc[0], "holdout_clean": g.holdout_clean.iloc[0], "test_images": g.test_images.iloc[0],
                 "test_clean": g.test_clean.iloc[0], "accepted_clean_holdout": span(q.holdout_accepted_clean) if len(q) else "",
                 "accepted_clean_test": span(q.test_accepted_clean) if len(q) else "",
                 "accepted_images_holdout": span(q.holdout_accepted) if len(q) else "", "accepted_groups_holdout": span(q.holdout_accepted_groups) if len(q) else "",
                 "effective_groups_holdout": span(pd.to_numeric(q.holdout_effective_groups), 1) if len(q) else "",
                 "effective_groups_test": span(pd.to_numeric(q.test_effective_groups), 1) if len(q) else ""})
pd.DataFrame(rows).to_csv(OUT / "survival_summary.csv", index=False)

z = read("survival_random_subsets.csv")
kinds = {k: f"random_{k}_share" for k in ("size", "class", "size_and_class")}
z.groupby(["threshold", "variant"], sort=False).agg(
    holdout_images=("holdout_images", "first"), holdout_clean=("holdout_clean", "first"), portfolio_qualifies=("portfolio_qualifies", yes),
    **{f"expected_same_{k}": (c, "sum") for k, c in kinds.items()}, **{f"share_same_{k}_{f}": (c, f) for k, c in kinds.items() for f in ("min", "max")}
).round(4).reset_index().to_csv(OUT / "survival_random_subsets_summary.csv", index=False)

rows = []
for name, excess in (("dependence.csv", "excess_shuffle"), ("neighbours.csv", "excess")):
    d = read(name)
    for (t, role, rule, e, im), g in d.groupby(["threshold", "role", "rule", "endpoint", "images"], sort=False):
        ok = g[g.support.isin(["supported", "few groups", "computed"])]
        x, p = pd.to_numeric(ok[excess]), pd.to_numeric(ok.shuffle_p)
        o, low, high = (pd.to_numeric(ok[c]) for c in ("observed_agreement", "shuffle_range_low", "shuffle_range_high"))
        rows.append({"measure": "groups" if name.startswith("dep") else "direct neighbours", "threshold": t, "role": role, "rule": rule, "endpoint": e,
                     "images": im, "support_by_repetition": "; ".join(g.support),
                     "informative": span(g.informative_groups if "informative_groups" in g else g.images_with_a_neighbour),
                     "incidents": span(g.incidents_in_them if "incidents_in_them" in g else g.incidents),
                     "repetitions_with_variation": len(ok), "excess_over_shuffle_min": round(x.min(), 3) if len(ok) else "",
                     "excess_over_shuffle_max": round(x.max(), 3) if len(ok) else "", "above_shuffle_range": int((o > high + 1e-9).sum()),
                     "below_shuffle_range": int((o < low - 1e-9).sum()),  # the range has 2.5% in each tail; p counts distance from the reference
                     "p_below_0.05_excess_positive": int(((p < 0.05) & (x > 0)).sum()),
                     "p_below_0.05_excess_negative": int(((p < 0.05) & (x < 0)).sum()), "smallest_p": round(p.min(), 4) if len(ok) else ""})
pd.DataFrame(rows).to_csv(OUT / "dependence_summary.csv", index=False)
