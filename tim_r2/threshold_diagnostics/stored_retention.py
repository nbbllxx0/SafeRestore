"""Added after the first results: what the submitted records alone settle about component retention.
The records hold pixel counts and, for KolektorSDD2 only, the number of eight-connected predicted components.

Any-component localised retention, from stored counts (tp = calls inside the mask, c = all calls, k = predicted components):
  tp > 0 and 2 tp >= c      -> retained: if every touching component were less than half inside, 2 tp < c would follow
  tp = 0                    -> not retained
  tp > 0, 2 tp < c, k = 1   -> not retained (k is stored for KolektorSDD2 only)
  otherwise                 -> open: the stored counts allow both
Guarded, historical. Writes out/stored_retention.csv, out/numerics.csv and out/stored_checks.json.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, P = HERE / "out", HERE / "private" / "project"
RUN = {"carinthia_s": P / "experiments" / "v4_carinthia_primary_trainseed{}",
       "kolektor_sdd2": P / "tim_upgrade" / "experiments" / "ksdd2_rich_trainseed{}"}
KEY = ["domain", "repetition", "role", "sample_id", "action"]


def settle(tp, c, k):
    """1 retained, 0 not retained, -1 open. k = -1 where the number of components is not stored."""
    tp, c, k = (np.asarray(x) for x in (tp, c, k))
    return np.where(tp == 0, 0, np.where(2 * tp >= c, 1, np.where(k == 1, 0, -1)))


def read(path, domain):
    if domain == "carinthia_s":
        import carinthia_guard
        rows = carinthia_guard.active().load_records(path)
    else:
        with path.open(encoding="utf-8", newline="") as h:
            rows = list(csv.DictReader(h))
    return {(s["sample_id"], s["method"]): s for s in rows}


def with_stored_counts(t, out):
    stored, disagree = [], 0
    for (d, rep, role), g in t.groupby(["domain", "repetition", "role"], sort=False):
        submitted = read(Path(str(RUN[d]).format(rep)) / f"{role}_records.csv", d)
        wide = None
        if d == "kolektor_sdd2":
            wide = read(P / "tim_rr" / "wp5" / f"ksdd2_tol8_seed{rep}" / f"{role}_records.csv", d)
        for r in g.itertuples():
            s = submitted[r.sample_id, r.action]
            tp = round(float(s["pixel_recall"]) * r.mask_pixels)
            if wide is None:
                fp, k = round(float(s["clean_fpr"]) * r.clean_strict), -1
            else:
                w = wide[r.sample_id, r.action]
                k, fp = int(float(s["active_components"])), int(w["total_calls"]) - tp
                # the second stored file must describe the same calls as the submitted one
                disagree += any(float(s[x]) != float(w[x]) for x in ("pixel_recall", "clean_fpr", "active_components"))
                assert fp == int(w["clean_calls"]) + int(w["ring_calls"])
            stored.append((r.Index, tp, fp, k))
    out["kolektor_rows_where_the_two_stored_files_differ"] = int(disagree)
    return t.join(pd.DataFrame(stored, columns=["i", "tp0", "fp0", "k0"]).set_index("i"))


def bounds_table(t):
    rows = []
    for d, g0 in t.groupby("domain"):
        for action in ["all six", *g0.action.unique()]:
            g = g0 if action == "all six" else g0[g0.action == action]
            for f in range(5, 55, 5):
                p, q = 100 * g.tp0 >= f * g.mask_pixels, 100 * g.true_positive >= f * g.mask_pixels
                n, b = int(p.sum()), int((~p).sum())
                yes, no, either = (int((p & (g.was == v)).sum()) for v in (1, 0, -1))
                below, below_either = int((~p & (g.was == 1)).sum()), int((~p & (g.was == -1)).sum())
                rows.append({"domain": d, "action": action, "recall_floor": f / 100, "passing": n, "retained": yes,
                             "not_retained": no, "open": either, "share_lowest": yes / n, "share_highest": (yes + either) / n,
                             "share_highest_from_pixel_counts_only": int((p & (g.was_pixels != 0)).sum()) / n,
                             "share_rebuilt": g.now[q].mean(), "below_floor": b, "below_retained": below,
                             "below_open": below_either, "below_share_lowest": below / b,
                             "below_share_highest": (below + below_either) / b, "below_share_rebuilt": g.now[~q].mean()})
    return pd.DataFrame(rows)


def numerics_table(t):
    z = pd.read_csv(OUT / "raw_numerics.csv", dtype={"sample_id": str})
    z = z.merge(t[KEY + ["true_positive", "calls_strict", "now", "retained", "annotated", "pass_now", "tp0", "fp0"]],
                on=KEY, suffixes=("", "_main"), validate="many_to_one")
    z["loss"], z["kept"] = 4 * z.true_positive < z.mask_pixels, (z.retained > 0).astype(int)
    rows = []
    for (d, setting), g in z.groupby(["domain", "setting"], sort=False):
        assert len(g) == int((t.domain == d).sum())
        shares = [(h.kept[~h.loss].mean(), h.now[h.pass_now].mean()) for _, h in g.groupby("action")]
        tp_gap, fp_gap = (g.true_positive - g.true_positive_main).abs(), (g.calls_strict - g.calls_strict_main).abs()
        rows.append({"domain": d, "setting": setting, "rows": len(g),
                     "rows_with_other_counts_than_main_run": int(((tp_gap > 0) | (fp_gap > 0)).sum()),
                     "largest_gap_true_positive": int(tp_gap.max()), "largest_gap_strict_calls": int(fp_gap.max()),
                     "loss_labels_changed": int((g.loss == g.pass_now).sum()),
                     "any_retention_changed": int((g.kept != g.now).sum()),
                     "all_retention_changed": int(((g.retained == g.annotated) != (g.retained_main == g.annotated_main)).sum()),
                     "largest_change_of_a_group_share": max(abs(a - b) for a, b in shares),
                     "groups_at_or_above_0.95": sum(int(a >= 0.95) for a, _ in shares),
                     "rows_with_other_counts_than_stored": int(((g.true_positive != g.tp0) | (g.calls_strict != g.fp0)).sum()),
                     "loss_labels_different_from_stored": int((g.loss == (4 * g.tp0 >= g.mask_pixels)).sum())})
    return pd.DataFrame(rows)


def main():
    out = {}
    t = pd.read_csv(OUT / "raw_images.csv", dtype={"sample_id": str})
    t = t[(t.mask_pixels > 0) & (t.action != "reference") & t.role.isin(["calibration", "test"])].reset_index(drop=True)
    t = with_stored_counts(t, out)
    t["now"], t["was"] = (t.retained > 0).astype(int), settle(t.tp0, t.tp0 + t.fp0, t.k0)
    t["was_pixels"] = settle(t.tp0, t.tp0 + t.fp0, np.full(len(t), -1))  # without the stored component numbers
    # the rule itself, checked where the maps are known
    known = settle(t.true_positive, t.calls, np.where(t.domain == "kolektor_sdd2", t.predicted, -1))
    out["rule_checked_on_rebuilt_rows"] = int((known >= 0).sum())
    out["rule_wrong_on_rebuilt_rows"] = int(((known >= 0) & (known != t.now)).sum())
    t["same"] = (t.tp0 == t.true_positive) & (t.fp0 == t.calls_strict) & ((t.k0 < 0) | (t.k0 == t.predicted))
    t["pass_now"] = 4 * t.true_positive >= t.mask_pixels
    for d, g in t.groupby("domain"):
        out[d] = {"rows": len(g), "rows_with_all_stored_counts_reproduced": int(g.same.sum()),
                  "rows_with_retention_settled_by_stored_counts": int((g.was >= 0).sum()),
                  "settled_rows_where_rebuilt_retention_differs": int(((g.was >= 0) & (g.was != g.now)).sum()),
                  "largest_gap_true_positive": int((g.tp0 - g.true_positive).abs().max()),
                  "largest_gap_strict_calls": int((g.fp0 - g.calls_strict).abs().max())}
    b = bounds_table(t)
    b.to_csv(OUT / "stored_retention.csv", index=False, float_format="%.6g")
    a = b[(b.recall_floor == 0.25) & (b.action != "all six")]
    out["groups_certainly_at_or_above_0.95"] = {d: int((g.share_lowest >= 0.95).sum()) for d, g in a.groupby("domain")}
    out["groups_certainly_below_0.95"] = {d: int((g.share_highest < 0.95).sum()) for d, g in a.groupby("domain")}
    out["groups_certainly_below_0.95_from_pixel_counts_only"] = {
        d: int((g.share_highest_from_pixel_counts_only < 0.95).sum()) for d, g in a.groupby("domain")}
    n = numerics_table(t)
    n.to_csv(OUT / "numerics.csv", index=False, float_format="%.6g")
    (OUT / "stored_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print(b[b.recall_floor == 0.25].T.to_string(), "\n", n.T.to_string())


if __name__ == "__main__":
    main()
