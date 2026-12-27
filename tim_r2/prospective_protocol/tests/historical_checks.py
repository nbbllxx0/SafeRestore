"""The copied procedures and the study's own code against the stored historical results. Guarded, historical mode.

Development images and published records only. Writes out/historical_checks.json; any difference is a failure.
"""
import csv
import hashlib
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "code"), str(HERE / "tools")]
import carinthia_guard  # noqa: E402
import common  # noqa: E402
import torch  # noqa: E402
from build_configuration import SETTINGS  # noqa: E402
import familywise_certification as fc  # noqa: E402
import models  # noqa: E402
import procedures as pr  # noqa: E402
import scoring  # noqa: E402

AUTHORS = Path(r".")
SEEDS, FEATURES = (201, 203, 207, 211, 223), list(models.FEATURES)
guard, result = carinthia_guard.active(), {}


def rows_of(path):
    out = []
    for r in guard.load_records(path):
        defect = int(r["has_defect"])
        out.append({"sample_id": r["sample_id"], "action": r["method"], "has_defect": defect,
                    "evidence_loss": int(defect and float(r["pixel_recall"]) < SETTINGS["recall_floor"]),
                    "activation": int(r["invention_error"]), **{f: float(r[f]) for f in FEATURES}})
    return out


def is_tuning(i):
    return int.from_bytes(hashlib.sha256(f"v4tunecert:{i}".encode()).digest()[:8], "big") % 10 < 3


def arrays_of(folder, arm, seed, target):
    spec, targets = SETTINGS["arms"][arm], scoring.targets_for(SETTINGS, target)
    models_ = scoring.fit_scores(rows_of(folder / "detector_val_records.csv"), spec["actions"], FEATURES, seed)
    names, a = scoring.policy_arrays(rows_of(folder / "calibration_records.csv"), models_, spec, FEATURES, targets)
    _, test = scoring.policy_arrays(rows_of(folder / "test_records.csv"), models_, spec, FEATURES, targets)
    mask = np.array([is_tuning(i) for i in names])
    return scoring.take(a, np.flatnonzero(mask)), scoring.take(a, np.flatnonzero(~mask)), test, targets


def decisions(tuning, hold, targets):
    frozen = pr.prepare(tuning, targets, len(hold["learned"]["score"]) / len(tuning["learned"]["score"]))
    return frozen, {rule: pr.decide(rule, tuning, frozen, hold, targets) for rule in pr.RULES}  # stops on disagreement


def share(d, test):
    return float((test[d["policy"]]["score"] <= d["gate"]).mean()) if d["qualified"] else 0.0


# ------------------------------------------------------------ stored decisions, degraded inputs at 0.15
def stored(path):
    return json.loads((AUTHORS / path).read_text(encoding="utf-8"))


compared, fallback = 0, {r["seed"]: r["methods"]["fallback"]["portfolio"] for r in
                         stored("tim_rr/wp3/records_comparison.json")["rows"]["carinthia_s"]}
for seed in SEEDS:
    tuning, hold, test, targets = arrays_of(AUTHORS / f"experiments/v4_carinthia_primary_trainseed{seed}", "degraded", seed, 0.15)
    frozen, d = decisions(tuning, hold, targets)
    old = stored(f"tim_upgrade/experiments/tim_analysis/carinthia_s_seed{seed}_floor0.25.json")
    portfolio, chosen, single = (old[f"familywise_{k}"] for k in ("portfolio", "tuning_selected", "single_policy"))
    pairs = [((d["portfolio_fixed_sequence"]["policy"], d["portfolio_fixed_sequence"]["gate"]),
              (portfolio["selected_policy"], portfolio["selected_threshold"])),
             (frozen["tuning_selected"], chosen["selected_policy"]),
             (d["tuning_selected"]["gate"], chosen["certificate"]["certified_threshold"]),
             ((d["portfolio_fallback"]["policy"], d["portfolio_fallback"]["gate"]),
              (fallback[seed]["policy"], fallback[seed]["threshold"]) if fallback[seed] else (None, None))]
    pairs += [(d[rule]["gate"], single[policy]["certified_threshold"]) for rule, policy in pr.SINGLE.items()]
    if d["portfolio_fixed_sequence"]["qualified"]:
        pairs.append((share(d["portfolio_fixed_sequence"], test), portfolio["selected_test"]["coverage"]))
    for policy, spec in portfolio["policies"].items():  # stopping point of every sequence
        t = d["portfolio_fixed_sequence"]["policies"][policy]
        pairs.append(((t["tested_gates"], t["passed_gates"]), (spec["tested_count"], spec["certified_count"])))
    for new, before in pairs:
        same = new == before or (isinstance(new, float) and isinstance(before, float) and abs(new - before) < 1e-12)
        if not same:
            sys.exit(f"DIFFERENCE seed {seed}: {new} against {before}")
        compared += 1
result["stored_values_compared_degraded_015"] = compared

# ------------------------------------------------------------ four targets against the reconciled sweep
with open(HERE.parent / "T10" / "target_sweep.csv", encoding="utf-8", newline="") as stream:
    sweep = {float(r["alpha"]): r for r in csv.DictReader(stream) if r["domain"] == "Carinthia-S" and r["reported_target"] == "1"}
for target in (0.10, 0.12, 0.15, 0.20):
    shares = {"portfolio": [], "tuning_selected": []}
    for seed in SEEDS:
        tuning, hold, test, targets = arrays_of(AUTHORS / f"experiments/v4_carinthia_primary_trainseed{seed}", "degraded", seed, target)
        _, d = decisions(tuning, hold, targets)
        for name, rule in (("portfolio", "portfolio_fixed_sequence"), ("tuning_selected", "tuning_selected")):
            shares[name].append((d[rule]["qualified"], share(d[rule], test)))
    for name, s in shares.items():
        found = sum(q for q, _ in s), float(np.mean([x for _, x in s]))
        before = int(float(sweep[target][f"{name}_qualified"])), float(sweep[target][f"{name}_acceptance"])
        if found[0] != before[0] or abs(found[1] - before[1]) > 6e-5:
            sys.exit(f"DIFFERENCE target {target} {name}: {found} against {before}")
        result[f"target_{target:.2f}_{name}"] = {"qualified_of_5": found[0], "mean_acceptance": round(found[1], 4)}

# ------------------------------------------------------------ native inputs, six policies
compared = 0
for seed in SEEDS:
    tuning, hold, test, targets = arrays_of(AUTHORS / f"tim_rr/wp5/native_carinthia_s_seed{seed}", "native", seed, 0.15)
    frozen, d = decisions(tuning, hold, targets)
    old = stored(f"tim_rr/wp5/exp_b_results/carinthia_s_seed{seed}.json")
    key = next(k for k in old if "portfolio" in k)
    portfolio = old[key]
    for new, before in ((d["portfolio_fixed_sequence"]["policy"], portfolio["selected_policy"]),
                        (d["portfolio_fixed_sequence"]["gate"], portfolio["selected_threshold"])):
        if new != before and not (isinstance(new, float) and abs(new - before) < 1e-12):
            sys.exit(f"DIFFERENCE native seed {seed}: {new} against {before}")
        compared += 1
result["stored_values_compared_native_015"] = compared

# ------------------------------------------------------------ frozen order against the authors' code on resampled records
rng, checked = np.random.default_rng(7), 0
tuning, hold, _, targets = arrays_of(AUTHORS / "experiments/v4_carinthia_primary_trainseed203", "degraded", 203, 0.15)
for _ in range(60):
    t = scoring.take(tuning, rng.integers(0, len(tuning["learned"]["score"]), 352))
    h = scoring.take(hold, rng.integers(0, len(hold["learned"]["score"]), 836))
    frozen = pr.prepare(t, targets, 836 / 352)
    for policy, a in t.items():
        order = fc.candidate_sequence(a["score"], a["positive"], targets, tuning_deletion=a["deletion"],
                                      tuning_invention=a["invention"], certification_scale=836 / 352)
        if order.tolist() != frozen["orders"][policy]:
            sys.exit("DIFFERENCE in a gate order")
    for rule in pr.RULES:
        pr.decide(rule, t, frozen, h, targets)
        checked += 1
result["resampled_decisions_equal_in_both_implementations"] = checked

# ------------------------------------------------------------ records of the study code
root, device = common.os.environ["CARINTHIA_S_ROOT"], torch.device("cuda")
settings = json.loads(json.dumps(SETTINGS))
settings["degradation"].update(key="v4corr:eval", evaluation_split="test")
folder = AUTHORS / "experiments/v4_carinthia_primary_trainseed201"
threshold = stored("experiments/v4_carinthia_primary_trainseed201/results.json")["detector_threshold"]
detector, restorer = models.load_pair(settings, folder, device)
for arm, source in (("degraded", folder), ("native", AUTHORS / "tim_rr/wp5/native_carinthia_s_seed201")):
    old = guard.load_records(source / "test_records.csv")
    ids = list(dict.fromkeys(r["sample_id"] for r in old))[:64]
    new = {(r["sample_id"], r["action"]): r for r in models.records(settings, arm, root, ids, detector, restorer, threshold, device)}
    old = [r for r in old if r["sample_id"] in set(ids)]
    labels = sum(new[r["sample_id"], r["method"]][a] != int(r[b]) for r in old for a, b in
                 (("has_defect", "has_defect"), ("activation", "invention_error")))
    labels += sum(new[r["sample_id"], r["method"]]["evidence_loss"] != int(int(r["has_defect"]) and float(r["pixel_recall"]) < 0.25) for r in old)
    gap = max(abs(new[r["sample_id"], r["method"]][f] - float(r[f])) for r in old for f in ("pixel_recall", "clean_fpr", *FEATURES))
    if labels:
        sys.exit(f"DIFFERENCE: {labels} labels in arm {arm}")
    result[f"records_{arm}"] = {"rows": len(old), "label_differences": labels, "largest_difference_of_a_number": gap}
    if arm == "degraded":  # the authors' own evaluation in the same environment must agree exactly
        models.pipeline.make_loader = lambda args, split: torch.utils.data.DataLoader(models.Images(root, ids), batch_size=8)
        args = Namespace(corruption_key="v4corr:eval", deletion_recall_floor=0.25, invention_fpr_limit=0.002)
        for r in models.pipeline.evaluate_split(args, split="test", detector=detector, restorer=restorer, threshold=threshold, device=device):
            n = new[r["sample_id"], r["method"]]
            if any(n[a] != r[b] for a, b in (("evidence_loss", "deletion_error"), ("activation", "invention_error"),
                                             ("pixel_recall", "pixel_recall"), ("clean_fpr", "clean_fpr"), *((f, f) for f in FEATURES))):
                sys.exit("DIFFERENCE from the authors' evaluation function")
        result["records_equal_authors_function"] = len(new)

# ------------------------------------------------------------ image preparation against the authors' dataset class
from saferestore.torch_data import PublicSegmentationDataset  # noqa: E402
reference = PublicSegmentationDataset.__new__(PublicSegmentationDataset)
reference.dataset, reference.root, reference.size, reference.augment = "carinthia_s", Path(root), (256, 256), True
reference.records = [{"sample_id": i, "split": "train"} for i in ids]
own = models.Images(root, ids, 256, True)
for k in range(len(ids)):
    models.random.seed(k)
    a = reference[k]
    models.random.seed(k)
    b = own[k]
    if not (torch.equal(a["image"], b["image"]) and torch.equal(a["mask"], b["mask"])):
        sys.exit("DIFFERENCE in the preparation of an image")
result["prepared_images_equal"] = len(ids)
result["all_equal"] = True
(HERE / "out" / "historical_checks.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print(json.dumps(result, indent=1))
