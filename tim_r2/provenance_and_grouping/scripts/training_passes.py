"""Passes over the training role in the five published Carinthia-S runs. Development mode, historical study.

Keeps the number of recorded epochs only; no result is copied.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUNS = Path(r".\experiments")
with (HERE / "out" / "training_passes.csv").open("w", newline="", encoding="utf-8") as stream:
    w = csv.writer(stream)
    w.writerow(["run", "detector_passes", "restorer_passes"])
    for folder in sorted(RUNS.glob("v4_carinthia_primary_trainseed*")):
        r = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        w.writerow([folder.name, len(r["detector_history"]), len(r["restorer_history"])])
