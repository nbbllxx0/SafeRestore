"""Detector settings of the evaluated runs, read from the stored run records (guarded, historical)."""
import json
from pathlib import Path

P = Path(__file__).resolve().parent / "private" / "project"
RUNS = {"carinthia_s": "experiments/v4_carinthia_primary_trainseed{}",
        "kolektor_sdd2": "tim_upgrade/experiments/ksdd2_rich_trainseed{}"}
GRID = {"carinthia_s": [256, 256], "kolektor_sdd2": [640, 256]}  # height, width: torch_data.SIZES, ksdd2_data.KSDD2_SIZE
out = {}
for d, folder in RUNS.items():
    metas = [json.loads((P / folder.format(s) / "results.json").read_text(encoding="utf-8")) for s in (201, 203, 207, 211, 223)]
    out[d] = {"grid_height_width": GRID[d]}
    for key in ("detector_base", "detector_family", "target_pixel_fpr", "deletion_recall_floor", "invention_fpr_limit"):
        out[d][key] = sorted({m.get(key) for m in metas}, key=str)
    out[d]["detector_epochs"] = sorted({len(m["detector_history"]) for m in metas if m.get("detector_history")})
    out[d]["restorer_epochs"] = sorted({len(m["restorer_history"]) for m in metas if m.get("restorer_history")})
(Path(__file__).resolve().parent / "out" / "settings.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out))
