"""Guarded run of the authors' evaluation code on published test images, compared with their records.

  python run_guarded.py --mode development --study historical -- tools/smoke_reproduction.py
"""
import csv
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "private" / "suite_project" / "tim_rr" / "wp5"))
import carinthia_guard  # noqa: E402
import wp5_eval as E  # noqa: E402

BATCHES, SEED = 4, 201
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
detector, restorer, threshold, meta, folder = E.load_models("carinthia_s", SEED, device)
full = E.make_loader


def first_batches(*args):
    for k, batch in enumerate(full(*args)):
        if k == BATCHES:
            return
        yield batch


E.make_loader = first_batches
rows = E.evaluate("carinthia_s", "test", SEED, detector, restorer, threshold, device)[None]
published = {(r["sample_id"], r["method"]): r
             for r in carinthia_guard.active().load_records(folder / "test_records.csv")}
labels = ("has_defect", "deletion_error", "invention_error")
floats = ("pixel_recall", "clean_fpr", "entropy", "detector_disagreement", "psnr")
out = {"images": len({r["sample_id"] for r in rows}), "rows": len(rows),
       "incident_label_differences": sum(int(published[r["sample_id"], r["method"]][c]) != r[c] for r in rows for c in labels),
       "largest_absolute_difference": {c: max(abs(float(published[r["sample_id"], r["method"]][c]) - r[c]) for r in rows)
                                       for c in floats}}
(HERE / "out" / "smoke_reproduction.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
