"""Minimum level at 0 px under different ways of building the records (tolerant = strict labels there).

Explains the difference from the earlier trial run, which kept the stored columns and
replaced only the secondary peak.
"""
import csv, json, os, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd
sys.path[:0] = ["code", "code/src", "code/tim_upgrade/scripts", "code/tim_rr/wp5"]
import wp5_analysis as W, consistency as K
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))
V = Path("out/_variants"); rows = []


def level(folder, seed):
    W.clear_cache(); res = W.analyze(folder, "kolektor_sdd2", seed); s = W.summarize(res)
    return s["alpha_star"], s["portfolio_qualified"], s["tuning_selected_qualified"], s["n_single_qualified"], sum(v for k, v in s.items() if k.startswith("marg_pass"))


for s in K.SEEDS:
    stored, mixed, regen = (Path(x) / f"ksdd2_tol0_seed{s}" for x in (K.A, "superseded/mixed_records", "out/corrected_records"))
    t = K.threshold(s); made = {}
    for name, roles in (("inconsistent rows replaced", K.ROLES), ("inconsistent rows replaced, tuning split only", ("detector_val",))):
        d = V / name.replace(" ", "_").replace(",", "") / f"ksdd2_tol0_seed{s}"; shutil.copytree(mixed, d); n = 0
        for f in roles:
            m, g = rd(mixed / f"{f}_records.csv"), rd(regen / f"{f}_records.csv")
            bad = K.inconsistent(pd.read_csv(mixed / f"{f}_records.csv"), 0, t).to_numpy(); n += int(bad.sum())
            out = [g[i] if bad[i] else m[i] for i in range(len(m))]
            with open(d / f"{f}_records.csv", "w", encoding="utf-8", newline="") as h:
                w = csv.DictWriter(h, list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
        made[name] = (d, n)
    for name, (d, n) in {"submitted": (stored, ""), "stored columns, corrected secondary peak only": (mixed, 0), **made,
                         "fully regenerated (primary)": (regen, "all")}.items():
        a, p, ts, one, marg = level(d, s)
        rows.append(dict(records=name, repetition=s, rows_replaced=n, minimum_level=a, portfolio=int(p), tuning_selected=int(ts), single=one, marginal=marg))
shutil.rmtree(V)
r = pd.DataFrame(rows); r.to_csv("out/zero_radius_variants.csv", index=False)
print(r.pivot_table(index="records", columns="repetition", values="minimum_level", sort=False).round(6).to_string()); print(r[["portfolio", "tuning_selected", "single", "marginal"]].sum())
