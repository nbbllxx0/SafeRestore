"""Added after the first results: stored against recomputed number of predicted components, KolektorSDD2 (reads tables only).

The stored false-positive rate is taken outside the 8-pixel ring, so it is compared with the tolerant counts.
Writes out/component_records.json.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = HERE / "private" / "project" / "tim_upgrade" / "experiments"
WIDE = HERE / "private" / "project" / "tim_rr" / "wp5"
KEY = ["repetition", "role", "sample_id", "action"]
t = pd.read_csv(HERE / "out" / "raw_images.csv", dtype={"sample_id": str})
t = t[(t.domain == "kolektor_sdd2") & (t.mask_pixels > 0) & (t.action != "reference") & t.role.isin(["calibration", "test"])]
stored = []
for (s, r), _ in t.groupby(["repetition", "role"]):
    q, w = (pd.read_csv(p / f"{r}_records.csv", dtype={"sample_id": str}) for p in
            (RUN / f"ksdd2_rich_trainseed{s}", WIDE / f"ksdd2_tol8_seed{s}"))
    q = q[["sample_id", "method", "active_components", "pixel_recall", "clean_fpr"]].merge(
        w[["sample_id", "method", "total_calls"]], on=["sample_id", "method"], validate="one_to_one")
    stored.append(q.rename(columns={"method": "action"}).assign(repetition=s, role=r))
m = t.merge(pd.concat(stored), on=KEY, validate="one_to_one")
assert len(m) == len(t)
counts = ((m.pixel_recall * m.mask_pixels).round() == m.true_positive) & (m.total_calls == m.calls)
ring = (m.clean_fpr * m.clean_tolerant).round() == m.calls_tolerant
differs = m.active_components != m.predicted
out = {"evaluations": len(m), "pixel_counts_equal": int((counts & ring).sum()),
       "of_these_component_number_differs": int((counts & ring & differs).sum()),
       "component_number_differs_in_all": int(differs.sum()),
       "largest_difference": int((m.active_components - m.predicted).abs().max())}
(HERE / "out" / "component_records.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
