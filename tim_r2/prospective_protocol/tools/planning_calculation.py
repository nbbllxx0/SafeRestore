"""The planning calculation of Section 13 of the plan, repeated from the method written there. Guarded, historical mode.

The plan kept its numbers but not its program, so this is an independent repetition with draws of its own: the ranges can
agree with the plan only up to the error of 200 draws. Development images and published records only. No reserved image,
no model of the study and no decision of the study. The records of the added fit are kept in private/planning; its weights
are not kept. With --from-records the added fit is not trained again.

What the plan does not state: the score models are fitted here on the historical detector-validation images, as published,
and the added fit uses the degradation key of the study. The plan takes the tuning units from "the historical qualification
split". Read literally that is all 461 images (``all``, the main reading). Because it may also mean one of the two published
parts of that split, both are run and reported too: its 132 tuning images and its 329 hold-out images.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "code"), str(HERE / "tools")]
import carinthia_guard  # noqa: E402
import claims  # noqa: E402
import common  # noqa: E402
import torch  # noqa: E402
from build_configuration import SETTINGS  # noqa: E402
import models  # noqa: E402
import procedures as pr  # noqa: E402
import scoring  # noqa: E402

AUTHORS = Path(r".")
SEEDS, ADDED, DRAWS = (201, 203, 207, 211, 223), 499, 200
FEATURES, KEEP = list(models.FEATURES), HERE / "private" / "planning"
ROLES = {"fit": "detector_val", "tuning": "calibration", "evaluation": "test"}
POOLS = {"all": (True, False), "tuning part": (True,), "hold-out part": (False,)}
RULES = ("portfolio_fixed_sequence", "tuning_selected")
PLAN = {  # table of Section 13: lowest and highest value over the six fits
    ("portfolio_qualified", "degraded", 0.15): (1.00, 1.00), ("portfolio_qualified", "degraded", 0.10): (0.925, 1.00),
    ("portfolio_qualified", "native", 0.15): (1.00, 1.00), ("portfolio_qualified", "native", 0.10): (1.00, 1.00),
    ("portfolio_acceptance", "degraded", 0.15): (0.34, 0.75), ("portfolio_acceptance", "degraded", 0.10): (0.23, 0.59),
    ("portfolio_acceptance", "native", 0.15): (0.85, 1.00), ("portfolio_acceptance", "native", 0.10): (0.62, 1.00),
    ("tuning_selected_qualified", "degraded", 0.15): (0.835, 1.00), ("tuning_selected_qualified", "degraded", 0.10): (0.365, 1.00),
    ("tuning_selected_qualified", "native", 0.15): (1.00, 1.00), ("tuning_selected_qualified", "native", 0.10): (0.995, 1.00),
    ("tuning_selected_acceptance", "degraded", 0.15): (0.30, 0.77), ("tuning_selected_acceptance", "degraded", 0.10): (0.10, 0.59),
    ("tuning_selected_acceptance", "native", 0.15): (0.88, 1.00), ("tuning_selected_acceptance", "native", 0.10): (0.60, 1.00),
    ("gain", "degraded", 0.15): (0.005, 0.19), ("gain", "degraded", 0.10): (0.01, 0.52),
    ("loss", "degraded", 0.15): (0.265, 0.51), ("loss", "degraded", 0.10): (0.125, 0.515)}
guard = carinthia_guard.active()
labels = guard.inventory


def published(folder):
    def rows(name):
        return [{"sample_id": r["sample_id"], "action": r["method"], "has_defect": int(r["has_defect"]),
                 "evidence_loss": int(int(r["has_defect"]) and float(r["pixel_recall"]) < SETTINGS["recall_floor"]),
                 "activation": int(r["invention_error"]), **{f: float(r[f]) for f in FEATURES}}
                for r in guard.load_records(folder / f"{name}_records.csv")]
    return {part: rows(name) for part, name in ROLES.items()}


def role_of(name):
    """Non-reserved images of a published role, from the guard's lists."""
    return sorted(json.loads((Path(guard.config["allowlists"]) / f"v4_{name}.json").read_text(encoding="utf-8")))


def train_added():
    """One fit on the non-reserved images of the published training role."""
    settings, device, root = json.loads(json.dumps(SETTINGS)), torch.device("cuda"), common.os.environ["CARINTHIA_S_ROOT"]
    ids = {part: role_of(name) for part, name in ROLES.items()}
    training = role_of("train")
    if len(training) != 1866 or set(training) & ({i for v in ids.values() for i in v} | set(guard.reserved)):
        sys.exit(f"STOP: {len(training)} training images")
    detector, restorer, threshold, _ = models.train_pair(settings, ADDED, root, training, ids["fit"], device)
    KEEP.mkdir(parents=True, exist_ok=True)
    everything = sorted(i for v in ids.values() for i in v)
    for arm in settings["arms"]:
        rows = models.records(settings, arm, root, everything, detector, restorer, threshold, device)
        (KEEP / f"records_{arm}.csv").write_text(models.to_table(rows), encoding="utf-8")


def added(arm):
    rows, out = models.from_rows(guard.load_records(KEEP / f"records_{arm}.csv")), {}
    for part, name in ROLES.items():
        members = set(role_of(name))
        out[part] = [r for r in rows if r["sample_id"] in members]
    return out


def is_tuning(i):
    return int.from_bytes(hashlib.sha256(f"v4tunecert:{i}".encode()).digest()[:8], "big") % 10 < 3


def units(names, rng, wanted, parts=(True, False)):
    pools = {c: [k for k, i in enumerate(names) if labels[i] == c and is_tuning(i) in parts] for c in wanted}
    return np.concatenate([rng.choice(pools[c], n) for c, n in wanted.items()])


def main():
    if "--from-records" not in sys.argv:
        train_added()
    lines = []
    for fit in (*SEEDS, ADDED):
        for arm, spec in SETTINGS["arms"].items():
            rows = added(arm) if fit == ADDED else published(
                AUTHORS / (f"experiments/v4_carinthia_primary_trainseed{fit}" if arm == "degraded"
                           else f"tim_rr/wp5/native_carinthia_s_seed{fit}"))
            fitted = scoring.fit_scores(rows["fit"], spec["actions"], FEATURES, fit)
            for pool, target in ((p, t) for p in POOLS for t in SETTINGS["targets"]):
                targets, rng = scoring.targets_for(SETTINGS, target), np.random.default_rng(ADDED)  # the same draws in every cell
                tuning_names, tuning = scoring.policy_arrays(rows["tuning"], fitted, spec, FEATURES, targets)
                names, evaluation = scoring.policy_arrays(rows["evaluation"], fitted, spec, FEATURES, targets)
                seen = {"gain": 0, "loss": 0, **{f"{r}_{k}": 0 for r in RULES for k in ("qualified", "acceptance")}}
                for _ in range(DRAWS):
                    t = scoring.take(tuning, units(tuning_names, rng, {3: 351, 6: 1}, POOLS[pool]))
                    q = scoring.take(evaluation, units(names, rng, {3: 833, 6: 3}))
                    e = scoring.take(evaluation, units(names, rng, {3: 390}))
                    frozen, accepts, qualified = pr.prepare(t, targets, 836 / 352), [], []
                    for rule in RULES:
                        d = pr.decide_frozen(rule, frozen, q, targets)
                        a = e[d["policy"]]["score"] <= d["gate"] if d["qualified"] else np.zeros(390, bool)
                        accepts.append(a.tolist())
                        qualified.append(d["qualified"])
                        seen[f"{rule}_qualified"] += d["qualified"]
                        seen[f"{rule}_acceptance"] += float(a.mean())
                    verdict = claims.primary_contrast(*accepts, *qualified)["verdict"]
                    if verdict in seen:
                        seen[verdict] += 1
                lines.append({"tuning_pool": pool, "fit": "added" if fit == ADDED else f"published {SEEDS.index(fit) + 1}", "arm": arm, "target": target,
                              "draws": DRAWS, **{k.replace("_fixed_sequence", ""): round(v / DRAWS, 4) for k, v in seen.items()}})
    compared = []
    for pool, ((what, arm, target), (low, high)) in ((p, x) for p in POOLS for x in PLAN.items()):
        found = [r[what] for r in lines if (r["tuning_pool"], r["arm"], r["target"]) == (pool, arm, target)]
        compared.append({"tuning_pool": pool, "quantity": what, "arm": arm, "target": target, "plan_lowest": low, "plan_highest": high,
                         "repeated_lowest": min(found), "repeated_highest": max(found),
                         "largest_difference": round(max(abs(min(found) - low), abs(max(found) - high)), 4)})
    for name, rows in (("planning_draws", lines), ("planning_comparison", compared)):
        with (HERE / "out" / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(*r.values())


if __name__ == "__main__":
    main()
