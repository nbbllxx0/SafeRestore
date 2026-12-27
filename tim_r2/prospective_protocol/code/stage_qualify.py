"""Qualification, opened once: records, observation table and all locked decisions."""
import argparse

from common import Study, cell_name
import torch
import locking
import models
import scoring

ROLE = "eligible_qualification"
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
study = Study(parser.parse_args().config)
settings, device = study.settings, torch.device(study.settings["device"])
ids = study.ids(ROLE)
representatives = study.representatives(ids, ROLE)
representatives_095 = study.representatives_095(representatives, ROLE)
frozen, observed, files = study.read_json(study.development / "frozen_decisions.json"), {}, []
for r in range(1, len(settings["repetitions"]) + 1):
    folder = study.development / f"repetition_{r}"
    detector, restorer = models.load_pair(settings, folder, device)
    threshold, scores = study.read_json(folder / "fit.json")["pixel_threshold"], study.read_json(folder / "scores.json")
    for arm, spec in settings["arms"].items():
        rows = models.records(settings, arm, study.root, ids, detector, restorer, threshold, device)
        files.append(study.results / "qualification" / f"records_{arm}_{r}.csv")
        study.write_once(files[-1], models.to_table(rows), ids)
        for target in settings["targets"]:
            names, observed[cell_name(arm, r, target)] = scoring.policy_arrays(
                rows, scores[arm], spec, list(models.FEATURES), scoring.targets_for(settings, target))
            assert names == ids
locked = locking.all_decisions(settings, study.evaluation, observed, ids, frozen, representatives, representatives_095)
table = study.results / "qualification" / "observations.csv"
study.guard.check_output("inferential", ids)
study.write_once(table, "sample_id,cell,evidence_loss,activation,positive,score,action\n" + "".join(
    line for cell, arrays in observed.items() for line in locking.observation_lines(cell, ids, arrays)), ids)
study.write_json(study.results / "locked_decisions.json", locked, ids)
study.write_listing(study.results / "qualification_outputs.json", [table, *files], ids, records="qualification/observations.csv")
print("locked", len(locked["cells"]), "cells")
