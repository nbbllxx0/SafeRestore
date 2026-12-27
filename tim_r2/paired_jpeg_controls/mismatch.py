"""Where do recomputed and stored records differ? Writes out/mismatch.csv (per condition) and out/changed_labels.csv."""
import csv

from cells import HERE, HISTORICAL, PROJECT, SEEDS
from gates import A

rows, changed = [], []
for cell in HISTORICAL:
    images, total, psnr = set(), 0, {"learned": 0.0, "other": 0.0}
    for rep, seed in enumerate(SEEDS, 1):
        new = A._orig_read_rows(HERE / "records" / f"rep{rep}_{cell}.csv")
        old = A._orig_read_rows(PROJECT / "tim_rr/wp5/family_shift" / f"carinthia_seed{seed}_{cell}_test_records.csv")
        for a, b in zip(new, old):
            total += 1
            k = "learned" if a["method"] == "learned" else "other"
            psnr[k] = max(psnr[k], abs(a["psnr"] - b["psnr"]))
            if a["method"] == "raw_nearest" and rep == 1 and abs(a["psnr"] - b["psnr"]) > 1e-4:
                images.add(a["sample_id"])  # suggests a different input; the stored inputs do not exist, so it cannot be checked
            for c, v, limit in (("deletion_error", "pixel_recall", 0.25), ("invention_error", "clean_fpr", 0.002)):
                if int(a[c]) != int(b[c]):
                    changed.append({"repetition": rep, "condition": cell, "action": a["method"], "label": c, "stored": int(b[c]),
                                    "recomputed": int(a[c]), "stored_value": b[v], "recomputed_value": a[v], "limit": limit})
    rows.append({"condition": cell, "rows": total, "labels_changed": sum(c["condition"] == cell for c in changed),
                 "images_with_acquired_psnr_gap_above_1e-4": len(images), "largest_psnr_gap_learned": psnr["learned"],
                 "largest_psnr_gap_other_actions": psnr["other"]})
for name, data in (("mismatch.csv", rows), ("changed_labels.csv", changed)):
    with (HERE / "out" / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(*data, sep="\n")
