"""Compare the rebuilt counts with the stored records, label by label (guarded, historical)."""
import csv
import json
from pathlib import Path

import carinthia_guard

HERE = Path(__file__).resolve().parent
P = HERE / "private" / "project"
RUN = {"carinthia_s": P / "experiments" / "v4_carinthia_primary_trainseed{}",
       "kolektor_sdd2": P / "tim_upgrade" / "experiments" / "ksdd2_rich_trainseed{}"}


def read(path, domain):
    if domain == "carinthia_s":
        rows = carinthia_guard.active().load_records(path)
    else:
        with path.open(encoding="utf-8", newline="") as h:
            rows = list(csv.DictReader(h))
    return {(s["sample_id"], s["method"]): s for s in rows}


records, areas, out, floors = {}, {}, [], {}
check = {"rows": 0, "loss_label_not_implied_by_stored_recall": 0, "activation_label_not_implied_by_stored_rate": 0,
         "stored_recall_not_a_count_over_this_mask_area": 0, "stored_rate_not_a_count_over_this_clean_area": 0,
         "kolektor_rows_with_stored_areas": 0, "kolektor_area_differences": 0}
with (HERE / "out" / "raw_images.csv").open(encoding="utf-8", newline="") as h:
    for r in csv.DictReader(h):
        if r["action"] == "reference":
            continue
        k = (r["domain"], r["repetition"], r["role"])
        if k not in records:
            records[k] = read(Path(str(RUN[k[0]]).format(k[1])) / f"{k[2]}_records.csv", k[0])
        s = records[k][r["sample_id"], r["action"]]
        n, tp, N, fp = (int(r[c]) for c in ("mask_pixels", "true_positive", "clean_tolerant", "calls_tolerant"))
        recall, rate = float(s["pixel_recall"]), float(s["clean_fpr"])
        old_loss, old_act = int(s["deletion_error"]), int(s["invention_error"])
        old_tp, old_fp = (round(recall * n) if n else 0), round(rate * N)
        check["rows"] += 1
        check["loss_label_not_implied_by_stored_recall"] += old_loss != int(n > 0 and 4 * old_tp < n)
        check["activation_label_not_implied_by_stored_rate"] += old_act != int(1000 * old_fp > 2 * N)
        check["stored_rate_not_a_count_over_this_clean_area"] += abs(rate * N - old_fp) > 0.01
        if n:
            check["stored_recall_not_a_count_over_this_mask_area"] += abs(recall * n - old_tp) > 0.01
            for f in range(5, 55, 5):
                t = floors.setdefault((r["domain"], f), [0, 0])
                t[0] += 1
                t[1] += (100 * tp >= f * n) != (100 * old_tp >= f * n)
        if r["domain"] == "kolektor_sdd2":
            if k not in areas:
                areas[k] = read(P / "tim_rr" / "wp5" / f"ksdd2_tol8_seed{k[1]}" / f"{k[2]}_records.csv", k[0])
            a = areas[k][r["sample_id"], r["action"]]
            check["kolektor_rows_with_stored_areas"] += 1
            check["kolektor_area_differences"] += (int(a["clean_pixels"]) != N or
                                                   int(a["clean_pixels"]) + int(a["ring_pixels"]) != int(r["clean_strict"]))
        for kind, new, old, now, was, base in (("evidence_loss", int(n > 0 and 4 * tp < n), old_loss, tp, old_tp, n),
                                               ("activation", int(1000 * fp > 2 * N), old_act, fp, old_fp, N)):
            if new != old:
                out.append({"kind": kind, "domain": r["domain"], "repetition": r["repetition"], "role": r["role"],
                            "sample_id": r["sample_id"], "action": r["action"], "label_now": new, "label_stored": old,
                            "pixels_now": now, "pixels_stored": was, "denominator": base})
with (HERE / "out" / "reconciliation_label_differences.csv").open("w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, list(out[0]))
    w.writeheader()
    w.writerows(out)
with (HERE / "out" / "reconciliation_floors.csv").open("w", newline="", encoding="utf-8") as h:
    w = csv.writer(h)
    w.writerow(["domain", "floor_percent", "positive_rows", "pass_decisions_different"])
    w.writerows([*k, *v] for k, v in floors.items())
check["incident_labels_different_now"] = {k: sum(o["kind"] == k for o in out) for k in ("evidence_loss", "activation")}
check["largest_pixel_gap_at_a_changed_label"] = max(abs(o["pixels_now"] - o["pixels_stored"]) for o in out)
(HERE / "out" / "reconciliation_definitions.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
print(json.dumps(check, indent=1))
