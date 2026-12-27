"""Rebuild every call map with the stored models and write raw component counts (no summaries).

  KOLEKTOR_SDD2_ROOT=... python ../T13/run_guarded.py --mode development --study historical -- collect.py
"""
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "private" / "project" / "tim_rr" / "wp5")]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import carinthia_guard  # noqa: E402
import wp5_eval as E  # noqa: E402
from components import diagnose, label  # noqa: E402

LOCK = json.loads((HERE / "specification.lock.json").read_text())
for name, digest in LOCK["sha256"].items():
    if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
        sys.exit(f"{name} changed after it was frozen")
STARTED = datetime.datetime.now(datetime.timezone.utc).isoformat()
SEEDS = (201, 203, 207, 211, 223)
ROLES = {"carinthia_s": ("detector_val", "calibration", "test", "shift_test"),
         "kolektor_sdd2": ("detector_val", "calibration", "test")}
RING = 8
OUT = HERE / "out"
DEVICE = torch.device("cuda")
KEY = ["domain", "repetition", "role", "sample_id", "action"]
IMAGE = KEY + ["mask_pixels", "true_positive", "calls", "clean_strict", "calls_strict", "clean_tolerant",
               "calls_tolerant", "annotated", "predicted", "overlapped", "retained", "iou50", "iou25",
               "largest_iou", "largest_area"]


def writer(name, columns):
    handle = (OUT / name).open("w", newline="", encoding="utf-8")
    w = csv.writer(handle)
    w.writerow(columns)
    return handle, w


f_image, w_image = writer("raw_images.csv", IMAGE)
f_ann, w_ann = writer("raw_annotated_components.csv", KEY + ["component", "area", "overlap", "retained", "matched_iou"])
f_pred, w_pred = writer("raw_predicted_components.csv", KEY + ["area", "inside"])


def stored_records(domain, seed, role):
    path = Path(str(E.DATA[domain]["run"]).format(seed=seed)) / f"{role}_records.csv"
    if domain == "carinthia_s":
        rows = carinthia_guard.active().load_records(path)
    else:
        with path.open(encoding="utf-8", newline="") as h:
            rows = list(csv.DictReader(h))
    return {(r["sample_id"], r["method"]): r for r in rows}


def component_columns(key, mask, call, labels):
    d = diagnose(mask, call, labels)
    iou = d["matched_iou"]
    for k in range(d["annotated"]):
        w_ann.writerow(key + [k + 1, int(d["area"][k]), int(d["overlap"][k]), int(d["retained"][k]), float(iou[k])])
    for area, inside in zip(d["predicted_area"], d["predicted_inside"]):
        w_pred.writerow(key + [int(area), int(inside)])
    return [d["annotated"], d["predicted"], int(d["overlap"].sum()), int(d["retained"].sum()),
            int((iou >= 0.5).sum()), int((iou >= 0.25).sum()), float(iou.max()), int(d["area"].max())]


def compare(stat, old, tp, n_mask, tolerant, n_tol):
    recall = float(np.float32(tp) / np.float32(n_mask)) if n_mask else 1.0
    rate = float(np.float32(tolerant) / np.float32(max(n_tol, 1)))
    stat["rows"] += 1
    stat["defect_flag_differences"] += int(old["has_defect"]) != int(n_mask > 0)
    stat["loss_label_differences"] += int(old["deletion_error"]) != int(n_mask > 0 and 4 * tp < n_mask)
    stat["activation_label_differences"] += int(old["invention_error"]) != int(1000 * tolerant > 2 * n_tol)
    for name, new, was in (("recall", recall, float(old["pixel_recall"])), ("rate", rate, float(old["clean_fpr"]))):
        gap = abs(new - was)
        stat[f"{name}_values_different"] += int(gap > 1e-7)
        stat[f"largest_{name}_difference"] = max(stat[f"largest_{name}_difference"], gap)


@torch.no_grad()
def run(domain, seed, role, detector, restorer, threshold, seen):
    stored = stored_records(domain, seed, role)
    stat = {"domain": domain, "repetition": seed, "role": role, "rows": 0, "stored_rows": len(stored),
            "defect_flag_differences": 0, "loss_label_differences": 0, "activation_label_differences": 0,
            "recall_values_different": 0, "largest_recall_difference": 0.0,
            "rate_values_different": 0, "largest_rate_difference": 0.0}
    for batch in E.make_loader(domain, role, seed):
        high, mask_float, ids = batch["image"].to(DEVICE), batch["mask"].to(DEVICE), batch["sample_id"]
        if domain == "carinthia_s":
            seen.update(ids)
        low, bicubic, _ = E.degrade_family_batch(high, ids, split=role, corruption_key="v4corr:eval", family="nominal")
        candidates = E.restore_methods(low, tuple(high.shape[-2:]))
        candidates["learned"] = restorer(bicubic)
        candidates["reference"] = high  # undegraded input: false-positive rate only
        wide = F.max_pool2d(mask_float, 2 * RING + 1, 1, RING) if domain == "kolektor_sdd2" else mask_float
        wide, mask = wide.bool().cpu().numpy()[:, 0], mask_float.bool().cpu().numpy()[:, 0]
        labels = [label(m) if m.any() else None for m in mask]
        for action, image in candidates.items():
            call = (torch.sigmoid(detector(image)) >= threshold).cpu().numpy()[:, 0]
            for i, sample in enumerate(ids):
                m, c, key = mask[i], call[i], [domain, seed, role, sample, action]
                n_mask, n_clean, n_tol = int(m.sum()), int((~m).sum()), int((~wide[i]).sum())
                tp, strict, tolerant = int((c & m).sum()), int((c & ~m).sum()), int((c & ~wide[i]).sum())
                tail = [""] * 8
                if n_mask and action != "reference":
                    tail = component_columns(key, m, c, labels[i])
                w_image.writerow(key + [n_mask, tp, int(c.sum()), n_clean, strict, n_tol, tolerant] + tail)
                if action != "reference":
                    compare(stat, stored[sample, action], tp, n_mask, tolerant, n_tol)
    return stat


def main():
    seen, stats = set(), []
    for domain, roles in ROLES.items():
        for seed in SEEDS:
            detector, restorer, threshold, _, _ = E.load_models(domain, seed, DEVICE)
            for role in roles:
                stats.append(run(domain, seed, role, detector, restorer, threshold, seen))
                print(stats[-1], flush=True)
    for h in (f_image, f_ann, f_pred):
        h.close()
    carinthia_guard.active().check_output("development", seen)
    with (OUT / "reconciliation.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    (HERE / "logs" / "collect_run.json").write_text(json.dumps(
        {"specification_frozen_utc": LOCK["frozen_utc"], "computation_started_utc": STARTED,
         "carinthia_images": len(seen), "torch": torch.__version__}, indent=1), encoding="utf-8")


main()
