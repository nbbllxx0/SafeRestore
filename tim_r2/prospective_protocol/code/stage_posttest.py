"""After the test is complete: the locked rules on the quarantined images. Counts by class, no limits, no feedback."""
import argparse
from pathlib import Path

from common import Study, cell_name, cells_of
import torch
import models
import scoring

ROLE = "quarantined"
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
study = Study(parser.parse_args().config)
settings, device = study.settings, torch.device(study.settings["device"])
ids, folder = study.ids(ROLE), Path(study.guard.config["descriptive_dir"])
locked = study.read_json(study.results / "locked_decisions.json")
lines = ["arm,repetition,target,rule,qualified,label,images,accepted,accepted_defective,evidence_loss,activation\n"]
arrays = {}
for r in range(1, len(settings["repetitions"]) + 1):
    fitted = study.development / f"repetition_{r}"
    detector, restorer = models.load_pair(settings, fitted, device)
    threshold, scores = study.read_json(fitted / "fit.json")["pixel_threshold"], study.read_json(fitted / "scores.json")
    for arm, spec in settings["arms"].items():
        rows = models.records(settings, arm, study.root, ids, detector, restorer, threshold, device)
        for target in settings["targets"]:
            _, arrays[arm, r, target] = scoring.policy_arrays(rows, scores[arm], spec, list(models.FEATURES),
                                                              scoring.targets_for(settings, target))
for arm, r, target in cells_of(settings):
    for rule in settings["rules"]:
        d = locked["main"][cell_name(arm, r, target, rule)]
        for label in sorted({study.labels[i] for i in ids}):
            members = [k for k, i in enumerate(ids) if study.labels[i] == label]
            a = arrays[arm, r, target][d["policy"]] if d["qualified"] else None
            accepted = [k for k in members if a is not None and a["score"][k] <= d["gate"]]
            counts = [sum(int(a[c][k]) for k in accepted) if accepted else 0 for c in ("positive", "deletion", "invention")]
            lines.append(",".join(map(str, (arm, r, target, rule, d["qualified"], label, len(members), len(accepted), *counts))) + "\n")
study.guard.check_output("descriptive_linked", ids)
study.write_once(folder / "locked_rules_on_quarantined_images.csv", "".join(lines), ids)
print("quarantined images described:", len(ids))
