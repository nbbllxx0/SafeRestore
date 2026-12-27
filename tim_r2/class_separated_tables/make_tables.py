"""Table files for the writer, from out/*.csv and the submitted Table III (no image record is read)."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT, TEX, SUBMITTED = HERE / "out", HERE / "out" / "tex", HERE.parents[2] / "input" / "manuscript"
C, K = "Carinthia-S", "KolektorSDD2"
RULES = {"acquired, ungated": "Always acquired image", "learned, ungated": "Always learned restore",
         "acquired, gated": "Acquired image, qualified gate", "learned, gated": "Learned restore, qualified gate",
         "restoration-only pool, gated": "Restoration-only pool, qualified gate",
         "tuning-selected": "Tuning-selected policy, qualified gate", "portfolio": "Qualified selective rule (portfolio)"}


def read(name):
    return list(csv.DictReader((OUT / name).open(encoding="utf-8")))


def bound(x):
    return "undef." if x == "undefined" else f"{float(x):.2f}"


def pc(x):
    return "undef." if x == "undefined" else f"{100 * float(x):.1f}"


def span(values):
    values = list(dict.fromkeys(values))
    return values[0] if len(values) == 1 else "--".join(values)


def table(name, spec, head, body, sep):
    (TEX / name).write_text("\n".join([
        rf"\setlength{{\tabcolsep}}{{{sep}}}", rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule", *head, r"\midrule",
        *body, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")


def line(cells):
    return " & ".join(cells) + r" \\"


counts, summary, curves, cells = (read(n) for n in (
    "class_counts.csv", "class_summary.csv", "prevalence_curves.csv", "ksdd2_qualified_cells.csv"))
at = {(r["dataset"], r["rule"], int(r["repetition"]), r["role"], r["class"]): r for r in counts}
over = {(r["dataset"], r["rule"], r["role"], r["class"]): r for r in summary}


def en(r, with_bound=False):
    text = f"{r['activation_incidents']}/{r['accepted']}"
    return text + (f" ({bound(r['activation_upper95'])})" if with_bound else "")


# --- main text, Table III: submitted columns unchanged, three class-separated columns added ---
rows = [x.rstrip().removesuffix(r"\\").split("&") for x in
        (SUBMITTED / "tables/tab_portfolio.tex").read_text(encoding="utf-8").splitlines() if x[:3].isdigit()]
body = [line([str(k)] + [x.strip() for x in old[1:]] + [
    en(at[C, "portfolio", k, "hold-out", "clean"], True), en(at[C, "portfolio", k, "test", "defective"]),
    en(at[C, "portfolio", k, "test", "clean"], True)]) for k, old in enumerate(rows, 1)]
table("table3_portfolio_by_class.tex", "llccccccccc", [
    r"& & \multicolumn{3}{c}{Hold-out, all images} & \multicolumn{3}{c}{Test, all images} & Hold-out & \multicolumn{2}{c}{Test activation by class} \\",
    r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}\cmidrule(l){10-11}",
    r"Rep. & Selected policy & Loss $e/n$ ($U$) & Act.\ $e/n$ ($U$) & Acc.\ (\%) & Acc.\ (\%) & Loss (\%) & Act.\ (\%) & "
    r"Clean $e/n$ ($U_{95}$) & Defective $e/n$ & Clean $e/n$ ($U_{95}$) \\"], body, "2.2pt")

# --- main text, Table IV: test role; an unqualified repetition counts as zero acceptance ---
body = []
for rule, title in RULES.items():
    d, c = over[C, rule, "test", "defective"], over[C, rule, "test", "clean"]
    pairs = [(at[C, rule, k, "test", "defective"], at[C, rule, k, "test", "clean"]) for k in range(1, 6)]
    total = lambda pair, key: sum(int(r[key]) for r in pair)
    used = [p for p in pairs if p[0]["qualified"] != "no"]
    body.append(line([
        title, "n/a" if "ungated" in rule else f"{len(used)}/5",
        pc(np.mean([total(p, "accepted") / total(p, "images") for p in pairs])),
        pc(np.mean([float(p[0]["loss_rate"]) for p in used])),
        pc(np.mean([total(p, "activation_incidents") / total(p, "accepted") for p in used])),
        pc(d["accepted_fraction_mean_failures_as_zero"]), pc(d["activation_rate_mean_qualified"]),
        pc(c["accepted_fraction_mean_failures_as_zero"]), span([c["accepted_min_qualified"], c["accepted_max_qualified"]]),
        pc(c["activation_rate_mean_qualified"]), span([bound(c["activation_upper95_min"]), bound(c["activation_upper95_max"])])]))
table("table4_performance_by_class.tex", "lcccccccccc", [
    r"& & \multicolumn{3}{c}{All test images (446)} & \multicolumn{2}{c}{Defective (430)} & \multicolumn{4}{c}{Clean (16)} \\",
    r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-11}",
    r"Operating rule & Qual. & Acc.\ (\%) & Loss (\%) & Act.\ (\%) & Acc.\ (\%) & Act.\ (\%) & Acc.\ (\%) & Accepted & Act.\ (\%) & $U_{95}$ \\"],
    body, "4pt")

# --- supplement: every rule and repetition, both roles ---
for label, name in ((C, "supp_carinthia_by_class.tex"), (K, "supp_ksdd2_ungated_by_class.tex")):
    body = []
    for rule, title in RULES.items():
        if label == K and "ungated" not in rule:
            continue
        body += [r"\addlinespace"] * bool(body) + [rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for k in range(1, 6):
            sub = [at[label, rule, k, role, cls] for role in ("hold-out", "test") for cls in ("defective", "clean")]
            failed = sub[0]["qualified"] == "no"
            row = [str(k), "not qualified" if failed else sub[0]["policy"]]
            for r in sub:
                row += ["0", "undef."] if failed else [f"{r['accepted']} ({int(100 * float(r['accepted_fraction']) + 0.5)}\\%)", en(r, True)]
            body.append(line(row))
    n = [at[label, "portfolio", 1, role, cls]["images"] for role in ("hold-out", "test") for cls in ("defective", "clean")]
    table(name, "llcccccccc", [
        r"& & \multicolumn{4}{c}{Hold-out} & \multicolumn{4}{c}{Test} \\", r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
        "& & " + line([rf"\multicolumn{{2}}{{c}}{{{t} ({m})}}" for t, m in zip(("Defective", "Clean") * 2, n)]),
        line(["Rep.", "Policy"] + ["Accepted", r"Act.\ $e/n$ ($U_{95}$)"] * 4)], body, "2.5pt")

# --- supplement: pooled test activation against defect prevalence, Carinthia-S ---
SHOW = {"acquired, ungated": "Always acquired", "learned, ungated": "Always learned",
        "tuning-selected": "Tuning-selected", "portfolio": "Portfolio"}
body = []
for p in (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 430 / 446):
    row = [f"{100 * p:.0f}" if p < 0.95 else f"{100 * p:.1f} (test role)"]
    for rule in SHOW:
        sub = [r for r in curves if (r["dataset"], r["rule"], r["role"]) == (C, rule, "test")
               and abs(float(r["defect_prevalence"]) - p) < 1e-9]
        for column in ("pooled_activation", "pooled_activation_clean_at_upper95"):
            v = [float(r[column]) for r in sub]
            row.append(span([pc(min(v)), pc(max(v))]))
    body.append(line(row))
table("supp_prevalence_carinthia.tex", "lcccccccc", [
    "& " + line([rf"\multicolumn{{2}}{{c}}{{{t}}}" for t in SHOW.values()]),
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
    line([r"Defective (\%)"] + ["Observed", r"Clean at $U_{95}$"] * 4)], body, "4pt")


# --- supplement: KolektorSDD2, selections above their own target at a given prevalence ---
def pooled(r, p):
    acc = act = 0.0
    for cls, w in (("defective", p), ("clean", 1 - p)):
        n = float(r[f"test_{cls}_images"])
        acc += w * float(r[f"test_{cls}_accepted"]) / n
        act += w * float(r[f"test_{cls}_activation_incidents"]) / n
    return act / acc if acc else None


TEST, QUAL = 110 / 1004, 109 / 604
rows = []
for p in (0.0, 0.01, 0.05, TEST, QUAL, 0.25, 0.50, 0.75, 1.0):
    v = [(pooled(r, p), float(r["target"])) for r in cells]
    v = [(x, t) for x, t in v if x is not None]
    rows.append({"defect_prevalence": p, "selections_defined": len(v), "exceeding_own_target": sum(x > t for x, t in v),
                 "median_activation": float(np.median([x for x, _ in v])), "min_activation": min(x for x, _ in v),
                 "max_activation": max(x for x, _ in v)})
with (OUT / "ksdd2_prevalence.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
note = {TEST: " (test role)", QUAL: " (qualification split)"}
table("supp_prevalence_ksdd2.tex", "lccc", [r"Defective (\%) & Above own target & Median act.\ (\%) & Range (\%) \\"], [
    line([f"{100 * r['defect_prevalence']:.0f}{note.get(r['defect_prevalence'], '')}",
          f"{r['exceeding_own_target']}/{r['selections_defined']}", pc(r["median_activation"]),
          span([pc(r["min_activation"]), pc(r["max_activation"])])]) for r in rows], "5pt")

# --- supplement: all 67 qualified KolektorSDD2 selections ---
body, last = [], cells[0]["repetition"]
for r in cells:
    body += [r"\addlinespace[1pt]"] * (r["repetition"] != last)
    last = r["repetition"]
    parts = []
    for tag in ("hold-out_defective", "hold-out_clean", "test_defective", "test_clean"):
        text = f"{r[tag + '_activation_incidents']}/{r[tag + '_accepted']}"
        parts.append(pc(r[tag + "_accepted_fraction"]))
        parts.append("undef." if r[tag + "_accepted"] == "0" else
                     f"{text} ({bound(r[tag + '_activation_upper95'])})" if tag.endswith("clean") else text)
    body.append(line([r["repetition"], *(f"{float(r[x]):.{n}f}" for x, n in (
        ("recall_floor", 2), ("activation_limit", 3), ("target", 2), ("error_level", 2))), r["policy"], *parts,
        pc(r["test_pooled_activation_rate"]), pc(r["test_clean_activation_rate_without_gate"])]))
totals = [span([r[f"{role}_{cls}_images"] for r in cells]) for role in ("hold-out", "test") for cls in ("defective", "clean")]
table("supp_ksdd2_selections.tex", "cccccl" + "c" * 10, [
    r"& & & & & & \multicolumn{4}{c}{Hold-out} & \multicolumn{4}{c}{Test} & \multicolumn{2}{c}{Test act.\ rate (\%)} \\",
    r"\cmidrule(lr){7-10}\cmidrule(lr){11-14}\cmidrule(l){15-16}",
    "& & & & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{t} ({m})}}" for t, m in zip(("Defective", "Clean") * 2, totals))
    + r" & All & Clean, \\",
    r"Rep. & $r_0$ & $f_0$ & $\alpha$ & $\delta$ & Policy" + r" & Acc. & Act. & Acc. & Act." * 2 + r" & accepted & no gate \\",
    r"& & & & &" + r" & (\%) & $e/n$ & (\%) & $e/n$ ($U_{95}$)" * 2 + r" & images & \\"],
    body, r"2.5pt}\renewcommand{\arraystretch}{0.9")

# --- trial pages in the manuscript's own document classes, to see that the tables compile and fit ---
PACKAGES = r"\usepackage{booktabs,array}"


def trial(name, preamble, environment, items):
    text = "\n".join(rf"\begin{{{environment}}}[p]\centering\caption{{{t.replace('_', ' ')}}}{size}\input{{{t}}}\end{{{environment}}}\clearpage"
                     for t, size in items)
    (TEX / name).write_text(f"{preamble}{PACKAGES}\n\\begin{{document}}\n{text}\n\\end{{document}}\n", encoding="utf-8")


head = (SUBMITTED / "supplement.tex").read_text(encoding="utf-8").splitlines()
supp = "\n".join(x for x in head if x.startswith(r"\documentclass") or "{geometry}" in x) + "\n"
trial("trial_main.tex", r"\documentclass[journal]{IEEEtran}", "table*", [
    ("table3_portfolio_by_class", r"\footnotesize"), ("table4_performance_by_class", r"\footnotesize")])
trial("trial_supp.tex", supp, "table", [
    ("supp_carinthia_by_class", r"\scriptsize"), ("supp_ksdd2_ungated_by_class", r"\scriptsize"),
    ("supp_prevalence_carinthia", r"\footnotesize"), ("supp_prevalence_ksdd2", r"\footnotesize"),
    ("supp_ksdd2_selections", r"\scriptsize")])
