"""After a go: gate orders and tuning-selected policies from the tuning images, and the list of fitted files."""
import argparse

from common import HERE, Study, StudyStop, cell_name
import models
import procedures as pr
import scoring

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
study = Study(parser.parse_args().config)
settings, features, tuning_ids = study.settings, list(models.FEATURES), study.ids("tuning")
if study.read_json(study.development / "go_decision.json")["go"] is not True:
    raise StudyStop("the preview did not reach the required frequency: keep the seal and report to the authors")
scale, frozen, files = settings["role_representatives"]["eligible_qualification"] / len(tuning_ids), {}, []
for r in range(1, len(settings["repetitions"]) + 1):
    folder = study.development / f"repetition_{r}"
    scores = study.read_json(folder / "scores.json")
    files += [folder / n for n in ("detector.pt", "restorer.pt", "fit.json", "scores.json")]
    for arm, spec in settings["arms"].items():
        rows = models.from_rows(study.guard.load_records(folder / f"tuning_{arm}.csv"))
        for target in settings["targets"]:
            targets = scoring.targets_for(settings, target)
            names, arrays = scoring.policy_arrays(rows, scores[arm], spec, features, targets)
            assert names == tuning_ids
            frozen[cell_name(arm, r, target)] = {
                **pr.prepare(arrays, targets, scale),
                "tuning": {p: {"score": a["score"].tolist(), **{k: a[k].astype(int).tolist() for k in pr.KEYS[1:]}}
                           for p, a in arrays.items()}}
study.write_json(study.development / "frozen_decisions.json", frozen, tuning_ids)
files.append(study.development / "frozen_decisions.json")
study.write_listing(study.development / "fitted_artifacts.json", files + sorted(HERE.rglob("*.py")), tuning_ids)
print("frozen", len(frozen), "cells")
