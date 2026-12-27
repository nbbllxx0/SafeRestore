"""Step 2: evaluate every cell of the paired design and the two unrounded inputs with the five stored models."""
import json

import torch

from cells import FLOAT, HERE, HISTORICAL, PAIRED, SEEDS, checks, run

for seed in SEEDS:
    run(seed, FLOAT + PAIRED, torch.device("cuda"), HERE / "records")

# The unrounded noisy input is the original nominal condition; noise-free JPEG cells are the original JPEG conditions.
same = {}
for new, old in zip(("present_float", "absent_q30", "absent_q50", "absent_q70"), HISTORICAL):
    same[f"{new} = {old}"] = sum((HERE / "records" / f"rep{r}_{new}.csv").read_bytes()
                                 == (HERE / "records" / f"rep{r}_{old}.csv").read_bytes() for r in range(1, 6))
out = {"images": len(checks["images"]), "nominal input rebuilt bit for bit": "every image and evaluation, or the run stops",
       "largest_change_by_rounding": checks["largest_rounding_change"], "half_a_grey_level": 0.5 / 255,
       "repetitions_with_identical_records": same}
(HERE / "out" / "design_checks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
