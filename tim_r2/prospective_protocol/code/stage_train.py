"""One repetition: networks, pixel threshold and records of the three later development roles."""
import argparse
import io

from common import Study
import torch
import models

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--repetition", type=int, required=True)
args = parser.parse_args()
study = Study(args.config)
settings, device = study.settings, torch.device(study.settings["device"])
seed = settings["repetitions"][args.repetition - 1]
training, checkpoint = study.ids("training"), study.ids("checkpoint_selection")
detector, restorer, threshold, history = models.train_pair(settings, seed, study.root, training, checkpoint, device)
folder, used = study.development / f"repetition_{args.repetition}", training + checkpoint
for name, network in (("detector", detector), ("restorer", restorer)):
    data = io.BytesIO()
    torch.save(network.state_dict(), data)
    study.write_once(folder / f"{name}.pt", data.getvalue(), used)
study.write_json(folder / "fit.json", {"repetition": args.repetition, "pixel_threshold": threshold, "history": history}, used)
detector, restorer = models.load_pair(settings, folder, device)  # score with the files that later stages load
for role in ("score_fitting", "tuning", "preview_source"):
    ids = study.ids(role)
    for arm in settings["arms"]:
        rows = models.records(settings, arm, study.root, ids, detector, restorer, threshold, device)
        study.guard.check_output("development", ids)
        study.write_once(folder / f"{role}_{arm}.csv", models.to_table(rows), ids)
print("repetition", args.repetition, "done")
