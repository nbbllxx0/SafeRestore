"""Added after the first results: how far do call maps and retention move when only the arithmetic changes?

Same models, images, thresholds and degradation as collect.py; five ways of computing the convolutions.
The tables of the task keep the calls of collect.py. Guarded, historical. Writes out/raw_numerics.csv.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "private" / "project" / "tim_rr" / "wp5")]
import torch  # noqa: E402

import carinthia_guard  # noqa: E402
import wp5_eval as E  # noqa: E402
from components import diagnose, label  # noqa: E402

SEEDS = (201, 203, 207, 211, 223)
ROLES = ("calibration", "test")
DEVICE = torch.device("cuda")
# name: (cudnn on, reduced precision allowed, deterministic flag, batch size)
SETTINGS = {"repeat": (True, True, False, 8), "deterministic": (True, True, True, 8), "full_precision": (True, False, False, 8),
            "other_kernels": (False, True, False, 8), "batch_of_one": (True, True, False, 1)}


@torch.no_grad()
def run(w, setting, domain, seed, role, models, seen):
    on, reduced, fixed, size = SETTINGS[setting]
    torch.backends.cudnn.enabled, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic = on, reduced, fixed
    detector, restorer, threshold = models
    for batch in E.make_loader(domain, role, seed, size):
        high, mask, ids = batch["image"].to(DEVICE), batch["mask"].bool().numpy()[:, 0], batch["sample_id"]
        if domain == "carinthia_s":
            seen.update(ids)
        low, bicubic, _ = E.degrade_family_batch(high, ids, split=role, corruption_key="v4corr:eval", family="nominal")
        candidates = E.restore_methods(low, tuple(high.shape[-2:]))
        candidates["learned"] = restorer(bicubic)
        labels = [label(m) if m.any() else None for m in mask]
        for action, image in candidates.items():
            call = (torch.sigmoid(detector(image)) >= threshold).cpu().numpy()[:, 0]
            for i, sample in enumerate(ids):
                m, c = mask[i], call[i]
                if m.any():
                    d = diagnose(m, c, labels[i])
                    w.writerow([setting, domain, seed, role, sample, action, int(m.sum()), int((c & m).sum()),
                                int((c & ~m).sum()), d["annotated"], int(d["retained"].sum())])


seen = set()
with (HERE / "out" / "raw_numerics.csv").open("w", newline="", encoding="utf-8") as h:
    w = csv.writer(h)
    w.writerow(["setting", "domain", "repetition", "role", "sample_id", "action", "mask_pixels", "true_positive",
                "calls_strict", "annotated", "retained"])
    for domain in ("carinthia_s", "kolektor_sdd2"):
        for seed in SEEDS:
            models = E.load_models(domain, seed, DEVICE)[:3]
            for setting in SETTINGS:
                for role in ROLES:
                    run(w, setting, domain, seed, role, models, seen)
            print(domain, seed, flush=True)
carinthia_guard.active().check_output("development", seen)
