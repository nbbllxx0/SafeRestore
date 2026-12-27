"""Step 1: repeat the original nominal and JPEG conditions and compare with the authors' records and tables.

With the argument channels_last or no_cudnn, compare the saved records of sensitivity.py instead (diagnostic).
With the argument submitted, put the authors' records through the same code: this tests the gates and the tables without the networks.
"""
import csv
import json
import sys

import numpy as np
import torch

from cells import HERE, HISTORICAL, PROJECT, SEEDS, run
from gates import A, FLOOR, Gates

WP5 = PROJECT / "tim_rr" / "wp5"
OUT = HERE / "records"
LABELS = ("has_defect", "deletion_error", "invention_error")
SAME_INPUT = {"nominal": "present_float", "jpeg30": "absent_q30", "jpeg50": "absent_q50", "jpeg70": "absent_q70"}
VALUES = ("pixel_recall", "clean_fpr", "psnr", "entropy", "detector_disagreement")


def table(name):
    with (WP5 / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(rows):
    return [(r["sample_id"], r["method"], r["severity"]) for r in rows]


def main():
    alternative = next((a for a in ("channels_last", "no_cudnn", "submitted") if a in sys.argv), None)
    if alternative is None and "--tables-only" not in sys.argv:
        for seed in SEEDS:
            run(seed, HISTORICAL, torch.device("cuda"), OUT)
    portfolio, single, operator = (table(f"exp_c_{n}.csv") for n in ("portfolio", "single", "operator"))
    result = []

    def add(item, stored, new, tolerance=None):
        """Counts must be equal; continuous values may differ by the tolerance."""
        same = stored == new if tolerance is None else abs(stored - new) <= tolerance
        result.append({"repetition": rep, "condition": cell, "quantity": item, "stored": stored, "reproduced": new,
                       "difference": new - stored, "criterion": "equal" if tolerance is None else f"within {tolerance}",
                       "agrees": int(same)})

    for rep, seed in enumerate(SEEDS, 1):
        g = Gates(seed)
        for cell in HISTORICAL:
            submitted = WP5 / "family_shift" / f"carinthia_seed{seed}_{cell}_test_records.csv"
            ref = A._orig_read_rows(submitted)
            rows = A._orig_read_rows(submitted if alternative == "submitted" else OUT / f"rep{rep}_{cell}.csv" if alternative is None
                                     else HERE / f"records_{alternative}" / f"rep{rep}_{SAME_INPUT[cell]}.csv")
            if key(rows) != key(ref):
                sys.exit("the rows differ in image, action or severity")
            add("image-action rows", len(ref), len(rows))
            add("class or incident labels that differ", 0, sum(int(a[c]) != int(b[c]) for a, b in zip(rows, ref) for c in LABELS))
            for c in VALUES:
                add(f"largest absolute difference of one row: {c}", 0.0, max(abs(a[c] - b[c]) for a, b in zip(rows, ref)), 1e-3)
            new, old = g.arrays(rows)[g.policy], g.arrays(ref)[g.policy]
            add("portfolio acceptance decisions that differ", 0, int(((new["score"] <= g.gate) != (old["score"] <= g.gate)).sum()))
            res = A.reported.evaluate_policy(new, g.gate)
            t = next(r for r in portfolio if r["seed"] == str(seed) and r["family"] == cell)
            for c, k in (("accepted", "accepted"), ("loss_e", "deletion_errors"), ("loss_n", "deletion_denominator"),
                         ("act_e", "invention_errors"), ("act_n", "invention_denominator")):
                add(f"portfolio {c}", int(t[c]), int(res[k]))
            for r in (r for r in operator if r["seed"] == str(seed) and r["family"] == cell):
                local = [x for x in rows if x["method"] == r["method"]]
                pos = [x for x in local if x["has_defect"]]
                add(f"{r['method']} mean PSNR (dB)", float(r["mean_psnr_db"]), float(np.mean([x["psnr"] for x in local])), 1e-3)
                add(f"{r['method']} loss count", round(float(r["loss_rate_pos"]) * len(pos)), sum(x["pixel_recall"] < FLOOR for x in pos))
                add(f"{r['method']} activation count", round(float(r["act_rate_all"]) * len(local)), sum(int(x["invention_error"]) for x in local))
            arrays = g.arrays(rows)
            for r in (r for r in single if r["seed"] == str(seed) and r["family"] == cell):
                s = A.reported.evaluate_policy(arrays[r["policy"]], g.single[r["policy"]])
                for c, k in (("accepted", "accepted"), ("loss_e", "deletion_errors"), ("act_e", "invention_errors")):
                    add(f"single policy {r['policy']} {c}", int(r[c]), int(s[k]))
    suffix = f"_{alternative}" if alternative else ""
    with (HERE / "out" / f"reconciliation{suffix}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    bad = [r for r in result if not r["agrees"]]
    summary = {"reconciled": not bad, "comparisons": len(result), "disagree": len(bad), "disagreements": bad}
    print(json.dumps(summary, indent=1))
    (HERE / "out" / f"reconciliation_summary{suffix}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
