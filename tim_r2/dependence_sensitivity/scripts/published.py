"""Rebuild the published scores, gates and selections from the stored records, with the authors' code in ../code."""
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
CODE = HERE / "code"
sys.path.insert(0, str(CODE / "tim_rr" / "wp2"))
warnings.filterwarnings("ignore", category=FutureWarning)
import wp2_common as W  # noqa: E402

SEEDS, ALPHA, DELTA = W.SEEDS, 0.15, 0.10
TARGETS = W.make_targets(ALPHA, DELTA)
POLICIES = tuple(sorted(W.POLICIES))
NAMES = {"raw_nearest": "Acquired image", "bilinear": "Bilinear", "bicubic": "Bicubic",
         "smooth_bicubic": "Smoothed bicubic", "unsharp_bicubic": "Sharpened bicubic", "learned": "Learned",
         "restoration_pool": "Restoration-only pool", "action_pool": "All-action policy", None: "none"}
ROLES = ("tuning", "hold-out", "test")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


LINKS = {r["sample_id"]: r for r in table(HERE / "structure" / "role_links.csv")}


def write(name, rows):
    with (HERE / "out" / name).open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else round(v, 6) if isinstance(v, float) else v for k, v in r.items()})


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-12
    return a == b


def load(seed):
    """(stored-equal result, arrays[role][policy]) of one repetition."""
    result = W.analyze("carinthia_s", seed, 0.25, 0.002, ALPHA, DELTA)
    stored = json.loads((W.DEFINITIVE_DIR / f"carinthia_s_seed{seed}_floor0.25.json").read_text(encoding="utf-8"))
    assert same(json.loads(json.dumps(W.reported.json_safe(result), allow_nan=False)), stored), seed
    folder = Path(str(W.DOMAINS["carinthia_s"]).format(seed=seed))
    read = W.rta.read_rows
    models = W.reported.fit_risk_models(read(folder / "detector_val_records.csv"), seed, 0.25)
    cal = W.reported.build_policy_arrays(read(folder / "calibration_records.csv"), models, TARGETS, 0.25)
    test = W.reported.build_policy_arrays(read(folder / "test_records.csv"), models, TARGETS, 0.25)
    tune = W.reported.stable_tuning_mask(cal["action_pool"]["sample_id"].tolist(), tune_key="v4tunecert")
    arrays = {"tuning": {k: W.reported.subset(v, tune) for k, v in cal.items()},
              "hold-out": {k: W.reported.subset(v, ~tune) for k, v in cal.items()}, "test": test}
    for role, pols in arrays.items():
        for a in pols.values():
            a["positive"], a["deletion"], a["invention"] = (np.asarray(a[k]).astype(bool) for k in ("positive", "deletion", "invention"))
        assert {i for i, r in LINKS.items() if r["role"] == role} == set(pols["learned"]["sample_id"])
    return result, arrays
