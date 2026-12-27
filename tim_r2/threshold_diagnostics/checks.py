"""Independent consistency checks of the tables (guarded, historical). Writes out/checks.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
KEY = ["domain", "repetition", "role", "sample_id", "action"]
images = pd.read_csv(OUT / "raw_images.csv", dtype={"sample_id": str})
pred = pd.read_csv(OUT / "raw_predicted_components.csv", dtype={"sample_id": str})
ann = pd.read_csv(OUT / "raw_annotated_components.csv", dtype={"sample_id": str})
table = pd.read_csv(OUT / "component_concordance.csv", dtype={"area_quartile": str, "repetition": str})
area = pd.read_csv(OUT / "area_comparison.csv")
pos = images[(images.mask_pixels > 0) & (images.action != "reference")].set_index(KEY).sort_index()
out = {}

# 1. component tables add up to the image counts
g = pred.groupby(KEY)
sums = g[["area", "inside"]].sum().reindex(pos.index, fill_value=0)
out["images_where_predicted_areas_do_not_sum_to_calls"] = int((sums.area != pos.calls).sum())
out["images_where_inside_pixels_do_not_sum_to_true_positives"] = int((sums.inside != pos.true_positive).sum())
a = ann.groupby(KEY)
out["images_where_annotated_areas_do_not_sum_to_mask"] = int((a.area.sum().reindex(pos.index) != pos.mask_pixels).sum())

# 2. with one annotated component, retention follows from the predicted-component table alone
pred["good"] = (pred.inside > 0) & (2 * pred.inside >= pred.area)
good = pred.groupby(KEY).good.any().reindex(pos.index, fill_value=False)
one = pos.annotated == 1
out["single_component_rows_checked"] = int(one.sum())
out["single_component_rows_where_retention_differs"] = int((good[one] != (pos.retained[one] > 0)).sum())
out["rows_where_any_retention_differs"] = int((good != (pos.retained > 0)).sum())

# 3. the 0.25 decision with the stored evidence-loss labels in place of the rebuilt ones; component outcomes stay
#    the rebuilt ones, so this tests the labels only (stored_retention.py treats the outcomes)
diff = pd.read_csv(OUT / "reconciliation_label_differences.csv", dtype={"sample_id": str})
passing = 4 * pos.true_positive >= pos.mask_pixels
stored = passing.copy()
for r in diff[diff.kind == "evidence_loss"].itertuples():
    stored.loc[(r.domain, r.repetition, r.role, r.sample_id, r.action)] = r.label_stored == 0
out["pass_decisions_changed_by_stored_labels"] = int((stored != passing).sum())
prim = pos.index.get_level_values("role").isin(["calibration", "test"])
kept = pos.retained > 0
largest, sides = 0.0, 0
for (d, action), rows in pos[prim].groupby(["domain", "action"]):
    k = rows.index
    now, was = kept[k][passing[k]].mean(), kept[k][stored[k]].mean()
    listed = table[(table.domain == d) & (table.action == action) & (table.population == "qualification+test") & (table.area_quartile == "all")
                   & (table.repetition == "all") & (table.recall_floor == 0.25) & (table.criterion == "localised") & (table.scope == "any")]
    assert abs(listed.share_retained_among_passing.item() - now) < 1e-5
    largest, sides = max(largest, abs(now - was)), sides + ((now >= 0.95) != (was >= 0.95))
out["largest_change_of_a_stratum_share"], out["strata_changing_side_of_0.95"] = float(largest), int(sides)

# 4. tables balance
t = table
out["concordance_rows"] = len(t)
out["rows_not_balancing"] = int(((t.passing_and_retained + t.passing_not_retained != t.passing)
                                | (t.below_floor_but_retained + t.below_floor_not_retained != t.below_floor)
                                | (t.passing + t.below_floor != t.image_rows)).sum())
full = area[area.population == "all evaluated"]
out["count_on_clean_images"] = {f"{r.domain}/{r.clean_region}": [int(r.count_on_clean_images_min), int(r.count_on_clean_images_max)]
                                for r in full.itertuples()}
# 5. strata where every passing image row is retained: exact lower limit on distinct images
n = t[(t.domain == "carinthia_s") & (t.population == "qualification+test") & (t.area_quartile == "all") & (t.repetition == "all")
      & (t.recall_floor == 0.25) & (t.criterion == "localised") & (t.scope == "any") & (t.action != "all six")
      & (t.passing_not_retained == 0)]
out["all_retained_strata_exact_lower_limit"] = {r.action: round(0.025 ** (1 / r.distinct_passing_images), 4) for r in n.itertuples()}
(OUT / "checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
