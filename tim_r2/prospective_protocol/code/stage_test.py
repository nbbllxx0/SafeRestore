"""Test, opened once: every qualified locked rule and the ungated references on all test images."""
import argparse

from common import Study, StudyStop, cell_name
import torch
import models
import procedures as pr
import scoring

ROLE = "eligible_test"
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
study = Study(parser.parse_args().config)
settings, device = study.settings, torch.device(study.settings["device"])
ids = study.ids(ROLE)
study.representatives_095(study.representatives(ids, ROLE), ROLE)  # stops unless the support is the approved one
locked, files, lines = study.read_json(study.results / "locked_decisions.json"), [], []
if pr.digest(locked["main"]) != locked["main_sha256"]:
    raise StudyStop("the locked main decisions were altered")
rules = {**locked["main"], **locked["sensitivity"]}


def observe(cell, accepted, a):
    lines.extend(f"{i},{cell},{int(accepted[k])},{int(a['deletion'][k])},{int(a['invention'][k])},{int(a['positive'][k])},"
                 f"{int(a['action'][k])}\n" for k, i in enumerate(ids))


for r in range(1, len(settings["repetitions"]) + 1):
    folder = study.development / f"repetition_{r}"
    detector, restorer = models.load_pair(settings, folder, device)
    threshold, scores = study.read_json(folder / "fit.json")["pixel_threshold"], study.read_json(folder / "scores.json")
    for arm, spec in settings["arms"].items():
        rows = models.records(settings, arm, study.root, ids, detector, restorer, threshold, device)
        files.append(study.results / "test" / f"records_{arm}_{r}.csv")
        study.write_once(files[-1], models.to_table(rows), ids)
        for target in settings["targets"]:
            names, arrays = scoring.policy_arrays(rows, scores[arm], spec, list(models.FEATURES),
                                                  scoring.targets_for(settings, target))
            assert names == ids
            for cell, d in rules.items():
                if d["qualified"] and cell.removeprefix("s95|").startswith(cell_name(arm, r, target, "")):
                    observe(cell, arrays[d["policy"]]["score"] <= d["gate"], arrays[d["policy"]])
        for name, action in settings["references"].items():
            observe(cell_name(arm, r, name), [True] * len(ids), arrays[action])
table = study.results / "test" / "observations.csv"
study.guard.check_output("inferential", ids)
study.write_once(table, "sample_id,cell,accepted,evidence_loss,activation,positive,action\n" + "".join(lines), ids)
study.write_listing(study.results / "test_outputs.json", [table, *files], ids, records="test/observations.csv")
print("evaluated", len(lines) // len(ids), "cells")
