"""Shift results against nominal, and the two MVTec AD development previews, recomputed from the stored records."""
import hashlib
import json
import sys
import warnings

import numpy as np
import pandas as pd

from common import HERE, LABEL, OUT, REP, RERUN, SEEDS, STORED

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, str(RERUN / "tim_rr" / "wp5"))
import wp5_analysis as A  # noqa: E402

checks = {}
W5 = STORED / "tim_rr" / "wp5"
FAMILY = {"nominal": "Nominal", "motion": "Motion blur", "defocus": "Defocus", "poisson_gaussian": "Poisson-Gaussian noise",
          "jpeg30": "JPEG 30", "jpeg50": "JPEG 50", "jpeg70": "JPEG 70"}
port = pd.read_csv(W5 / "exp_c_portfolio.csv").set_index(["seed", "family"])
oper = pd.read_csv(W5 / "exp_c_operator.csv").set_index(["seed", "family", "method"])
A.set_domain("carinthia_s")
rows, gap = [], {"count_differences": 0, "largest_operator_gap": 0.0}
for seed in SEEDS:
    fit = STORED / "experiments" / f"v4_carinthia_primary_trainseed{seed}" / "detector_val_records.csv"
    models = A.reported.fit_risk_models(A._orig_read_rows(fit), seed, 0.25)
    for fam in FAMILY:
        path = W5 / "family_shift" / f"carinthia_seed{seed}_{fam}_test_records.csv"
        t = pd.read_csv(path)
        raw = t[t.method == "raw_nearest"]
        pos = raw.has_defect == 1
        loss, act = int((raw.pixel_recall[pos] < 0.25).sum()), int((raw.clean_fpr > 0.002).sum())
        s = port.loc[(seed, fam)]
        a = A.reported.build_policy_arrays(A._orig_read_rows(path), models, A.targets(), 0.25)[s.selected_policy]
        ok = np.asarray(a["score"]) <= s.gate
        p = ok & a["positive"]
        n, le, ln, ae = int(ok.sum()), int(a["deletion"][p].sum()), int(p.sum()), int(a["invention"][ok].sum())
        gap["count_differences"] += int((n, le, ln, ae) != (s.accepted, s.loss_e, s.loss_n, s.act_e))
        o = oper.loc[(seed, fam, "raw_nearest")]
        gap["largest_operator_gap"] = float(max(gap["largest_operator_gap"], abs(o.mean_psnr_db - raw.psnr.mean()),
                                                abs(o.loss_rate_pos - loss / pos.sum()), abs(o.act_rate_all - act / len(raw))))
        rows.append(dict(condition=FAMILY[fam], repetition=REP[seed], selected_policy=LABEL[s.selected_policy],
                         raw_psnr_db=raw.psnr.mean(), raw_loss_e=loss, raw_loss_n=int(pos.sum()), raw_loss=loss / pos.sum(),
                         raw_activation_e=act, raw_activation_n=len(raw), raw_activation=act / len(raw),
                         accepted=n, test_n=len(ok), acceptance=n / len(ok), accepted_loss_e=le, accepted_loss_n=ln,
                         accepted_loss=le / ln if ln else np.nan, accepted_activation_e=ae,
                         accepted_activation=ae / n if n else np.nan))
s = pd.DataFrame(rows)
nominal = s[s.condition == "Nominal"].set_index("repetition")
COMPARED = ["raw_psnr_db", "raw_loss", "raw_activation", "acceptance"]
for c in COMPARED:
    s[f"{c}_minus_nominal"] = s[c] - s.repetition.map(nominal[c])
FLAGS = {"acceptance_below_5_percent": s.acceptance < 0.05, "accepted_loss_above_0.15": s.accepted_loss > 0.15,
         "accepted_activation_above_0.15": s.accepted_activation > 0.15}
for k, v in FLAGS.items():
    s[k] = v.astype(int)
s.to_csv(HERE / "shift_summary.csv", index=False)
means = []
for c, g in s.groupby("condition", sort=False):
    means.append({"condition": c, **{k: g[k].mean() for x in COMPARED for k in (x, f"{x}_minus_nominal")},
                  "acceptance_min": g.acceptance.min(), "acceptance_max": g.acceptance.max(),
                  "repetitions_accepting_any": int((g.accepted > 0).sum()),
                  "repetitions_accepting_a_defective_image": int((g.accepted_loss_n > 0).sum()), **{k: int(g[k].sum()) for k in FLAGS}})
means = pd.DataFrame(means)
means.to_csv(OUT / "shift_condition_means.csv", index=False)
j = s[s.condition.str.startswith("JPEG")]
checks["shift"] = {**gap, "jpeg_cases": len(j), "jpeg_below_5_percent": int(j.acceptance_below_5_percent.sum()),
                   "jpeg_accepting_any": int((j.accepted > 0).sum()), "jpeg_accepting_none": int((j.accepted == 0).sum()),
                   "jpeg_activation_above_0.15": int(j["accepted_activation_above_0.15"].sum()),
                   "jpeg_with_at_least_30_accepted": int((j.accepted >= 30).sum()),
                   "jpeg_activation_above_0.15_with_at_least_30_accepted": int(j[j.accepted >= 30]["accepted_activation_above_0.15"].sum()),
                   "jpeg_loss_above_0.15": int(j["accepted_loss_above_0.15"].sum())}


def half_a(sample):
    return int.from_bytes(hashlib.sha256(f"mvtec-rr-v1-dry:{sample}".encode()).digest()[:8], "big") % 2 == 0


# MVTec AD: stored preview, its rerun, and ungated rates counted directly from the development records.
out = []
for name, tag in (("Three-level detector, as in the article", ""), ("Four-level detector", "_u4")):
    folder = "tim_rr/wp6/mvtec"
    a, b = (json.loads((r / folder / f"power_preview_seed403{tag}.json").read_text(encoding="utf-8")) for r in (STORED, RERUN))
    t = pd.read_csv(STORED / folder / "runs" / f"seed403{tag}" / "detector_val_records.csv")
    assert set(t.split) == {"detector_val"}
    t = t[~t.sample_id.map({i: half_a(i) for i in t.sample_id.unique()})]
    loss = (t[t.has_defect == 1].set_index("method").pixel_recall < 0.25).groupby(level=0).mean()
    act = (t.set_index("method").clean_fpr > 0.002).groupby(level=0).mean()
    assert len(loss) == len(act) == 6
    checks[f"mvtec{tag or '_article'}"] = {
        "preview_rerun_identical": a == b, "rerun_portfolio": b["p_portfolio"], "rerun_tuning_selected": b["p_tuning_selected"],
        "largest_ungated_gap": float(max(max(abs(loss[m] - v["evidence_loss_rate"]), abs(act[m] - v["excess_activation_rate"]))
                                         for m, v in a["ungated_half_b"].items()))}
    top = [v["top10"]["loss"] for v in a["frontier_half_b"].values()]
    d = a["draws"]
    out.append(dict(detector=name, evidence="development resampling; not an independent evaluation",
                    development_defective=a["half_b"]["positives"], development_defect_free=a["half_b"]["defect_free"], draws=d,
                    ungated_loss_min=loss.min(), ungated_loss_max=loss.max(), ungated_activation_min=act.min(), ungated_activation_max=act.max(),
                    safest_tenth_loss_min=min(top), safest_tenth_loss_max=max(top),
                    portfolio_qualified_draws=round(a["p_portfolio"] * d), portfolio_frequency=a["p_portfolio"],
                    tuning_selected_qualified_draws=round(a["p_tuning_selected"] * d), tuning_selected_frequency=a["p_tuning_selected"],
                    tuning_selected_holdout_acceptance_when_qualified=a["mean_ts_cov_when_qualified"],
                    qualification_or_test_outcomes_examined="none"))
out = pd.DataFrame(out)
out.to_csv(HERE / "mvtec_preview_comparison.csv", index=False)
(OUT / "shift_mvtec_checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
print(json.dumps(checks, indent=1))
print(means.T.to_string())
print(out.T.to_string())
