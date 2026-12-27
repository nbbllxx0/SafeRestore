"""Compact LaTeX tabulars from the result files, without colour marks."""
import pandas as pd

from common import HERE, OUT

TEX = OUT / "tex"
TEX.mkdir(exist_ok=True)
END = r" \\"


def pc(x, n=1):
    return f"{100 * x:.{n}f}"


def table(name, spec, head, rows, sep=4):
    lines = [rf"\setlength{{\tabcolsep}}{{{sep}pt}}", rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule",
             *[h + END for h in head], r"\midrule", *[r + END for r in rows], r"\bottomrule", r"\end{tabular}"]
    (TEX / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


t = pd.read_csv(OUT / "procedure_table.csv")
t = t[(t.domain == "Carinthia-S") & (t.in_submitted_table == 1)]
NAMES = {"Uncorrected selection (invalid)": "Naive select-best (invalid)",
         "Marginal tuned gate, delta/8": r"Marginal tuned gate, $\delta/8$",
         "LTT-Bonferroni": r"LTT-Bonferroni \cite{angelopoulos2021ltt}", "LTT-Holm": r"LTT-Holm \cite{holm1979}",
         "SGR": r"SGR \cite{geifman2017selective}", "Fallback, k=5": r"Fallback, $k=5$ \cite{wiens2003fallback}",
         "Fixed sequence, Hoeffding-Bentkus": "Fixed seq., HB bound",
         "Fixed sequence (portfolio)": "Fixed seq. (this work)",
         "Fixed sequence, tuning-selected policy": r"\quad tuning-selected"}
rows = []
for r in t.itertuples():
    f = f"{r.max_familywise_error_25_populations:.3f}"
    f = rf"\textbf{{{f}}}" if r.max_familywise_error_25_populations > 0.1 else f
    rows.append(f"{NAMES[r.procedure]} & {r.recorded_qualified_of_5}/5 & {r.recorded_acceptance:.3f} & "
                f"{r.resampled_qualification_probability:.3f} & {r.resampled_acceptance:.3f} & {f}")
assert len(rows) == 9
table("comparison", "lccccc", [r"Procedure & Qual. & FI acc. & Res.\ qual. & Res.\ acc. & Max FWER"], rows, 1.8)

s = pd.read_csv(HERE / "target_sweep.csv")
s = s[s.reported_target == 1]
rows = [f"{r.domain} & {r.alpha:.2f} & {r.portfolio_qualified}/5 & {pc(r.portfolio_acceptance, 2)} & {r.tuning_selected_qualified}/5 & "
        f"{pc(r.tuning_selected_acceptance, 2)} & {pc(r.hindsight_familywise_acceptance, 2)}" for r in s.itertuples()]
table("target_sweep", "lcccccc", [r"& & \multicolumn{2}{c}{Portfolio, $\delta/8$} & \multicolumn{2}{c}{Tuning-selected, $\delta$} & Best single policy",
                                  r"Domain & $\alpha$ & Qual. & Acc.\ (\%) & Qual. & Acc.\ (\%) & in hindsight, acc.\ (\%)"], rows)

g = pd.read_csv(OUT / "grid_summary.csv").set_index("domain")
rows = []
for label, stem in ((r"Qualified count: sequence vs.\ marginal gate", None),
                    (r"Acceptance: portfolio vs.\ best marginal policy (hindsight)", "hindsight_marginal"),
                    (r"Acceptance: portfolio vs.\ best sequence policy (hindsight)", "hindsight_familywise"),
                    (r"Acceptance: portfolio vs.\ tuning-selected policy", "tuning_selected")):
    keys = (["count_familywise_higher", "count_equal", "count_familywise_lower"] if stem is None
            else [f"portfolio_{v}_vs_{stem}" for v in ("higher", "equal", "lower")])
    cells = [int(g.loc[d, k]) for d in ("Carinthia-S", "KolektorSDD2") for k in keys]
    assert sum(cells[:3]) == sum(cells[3:]) == 108
    rows.append(" & ".join([label, *map(str, cells)]))
table("grid_counts", "lcccccc", [r"& \multicolumn{3}{c}{Carinthia-S} & \multicolumn{3}{c}{KolektorSDD2}",
                                 "Settings (of 108) in which the first is & higher & equal & lower & higher & equal & lower"], rows)

e = pd.read_csv(HERE / "endpoint_comparisons.csv")
rows = []
for c, x in e.groupby("comparison", sort=False):
    act = (x.raw_activation_defective_e / x.raw_activation_defective_n).mean()
    rows.append(f"{c} & {pc(act)} & " + " & ".join(f"{v:.3f}" for v in x.minimum_level_full_delta)
                + f" & {x.minimum_level_delta_over_8.min():.3f}--{x.minimum_level_delta_over_8.max():.3f} & {x.portfolio_qualified.sum()}/5")
table("endpoints", "lcccccccc", [r"& Raw act.\ on & \multicolumn{5}{c}{Minimum level at $\delta$, repetition} & Minimum level & Portfolio",
                                 r"Features and labels & defective (\%) & 1 & 2 & 3 & 4 & 5 & at $\delta/8$, range & qualified"], rows)

o = pd.read_csv(HERE / "ordering_failures.csv")


def bound(r, k):
    return f"{r[k + '_e']}/{r[k + '_n']} ({r[k + '_bound']:.3f})"


rows = []
for (rep, p), x in o[o.allocation.str.startswith("single")].groupby(["repetition", "policy"], sort=False):
    first, later = x.iloc[0], x.iloc[1:]
    assert first.gate == "first failure" and (later.feasible == 1).all()
    if later.empty:
        continue
    rows.append(f"{rep} & {p} & first & {bound(first, 'loss')} & {bound(first, 'activation')} & {pc(first.holdout_acceptance)} & "
                f"{first.test_loss_e}/{first.test_loss_n} & {first.test_activation_e}/{first.test_activation_n}")
    rows += [f" & & {r.position} & {bound(r, 'loss')} & {bound(r, 'activation')} & {pc(r.holdout_acceptance)} & "
             f"{r.test_loss_e}/{r.test_loss_n} & {r.test_activation_e}/{r.test_activation_n}" for _, r in later.iterrows()]
table("ordering", "llcccccc", [r"& & Gate & Loss $e/n$ ($U$) & Act.\ $e/n$ ($U$) & Hold-out & Test loss & Test act.",
                               r"Rep. & Policy & position & \multicolumn{2}{c}{hold-out, $\delta/2$ per endpoint} & acc.\ (\%) & $e/n$ & $e/n$"], rows, 3)

m = pd.read_csv(OUT / "shift_condition_means.csv")
rows = [f"{r.condition.replace('Poisson-Gaussian', 'Poisson--Gaussian')} & {r.raw_psnr_db:.2f} & {pc(r.raw_loss)} & {pc(r.raw_activation)} & "
        f"{pc(r.acceptance)} ({pc(r.acceptance_min)}--{pc(r.acceptance_max)}) & {r.acceptance_below_5_percent}/5 & "
        f"{r['accepted_loss_above_0.15']}/{r.repetitions_accepting_a_defective_image} & "
        f"{r['accepted_activation_above_0.15']}/{r.repetitions_accepting_any}" for _, r in m.iterrows()]
table("shift", "lccccccc", [r"& \multicolumn{3}{c}{Acquired image, no gate} & \multicolumn{4}{c}{Portfolio gate, unchanged}",
                            r"Condition & PSNR (dB) & Loss (\%) & Act.\ (\%) & Acc.\ (\%), range & Acc.\ $<5\%$ & Loss $>0.15$ & Act.\ $>0.15$"], rows)

v = pd.read_csv(HERE / "mvtec_preview_comparison.csv")
rows = [f"{r.detector.split(',')[0]} & {r.ungated_loss_min:.2f}--{r.ungated_loss_max:.2f} & {r.ungated_activation_min:.2f}--{r.ungated_activation_max:.2f} & "
        f"{r.safest_tenth_loss_min:.2f}--{r.safest_tenth_loss_max:.2f} & {r.portfolio_qualified_draws}/200 ({r.portfolio_frequency:.3f}) & "
        f"{r.tuning_selected_qualified_draws}/200 ({r.tuning_selected_frequency:.3f})" for r in v.itertuples()]
table("mvtec", "lccccc", [r"Detector & Loss & Act. & Top-10\% loss & Portfolio & Tuning-selected"], rows)

wide = ["target_sweep", "grid_counts", "endpoints", "ordering", "shift", "mvtec"]
page = [r"\documentclass[journal]{IEEEtran}\usepackage{booktabs,array}", r"\begin{document}",
        r"\begin{table}[!t]\centering\caption{comparison, one column}\footnotesize\input{comparison}\end{table}",
        *[rf"\begin{{table*}}[!t]\centering\caption{{{w.replace('_', ' ')}}}\footnotesize\input{{{w}}}\end{{table*}}" for w in wide],
        r"x\clearpage", r"\end{document}"]
(TEX / "trial.tex").write_text("\n".join(page) + "\n", encoding="utf-8")
