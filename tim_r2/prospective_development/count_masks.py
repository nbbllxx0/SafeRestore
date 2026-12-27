"""Development images with a non-empty working mask, by role and class. Guarded; reads development masks only."""
import io
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import carinthia_guard

HERE = Path(__file__).resolve().parent
ROLES = ("training", "checkpoint_selection", "score_fitting", "tuning", "preview_source")
root, counts = Path(os.environ["CARINTHIA_S_ROOT"]), Counter()
guard = carinthia_guard.active()  # roles and class labels come from the guard, which opens the five development roles only
for role, i, label in ((role, i, int(guard.inventory[i])) for role in ROLES for i in guard.role_ids(role)):
    path = root / "masks" / f"{i}.png"
    with open(path, "rb") as stream:
        data = stream.read()
    assert len(data) == os.path.getsize(path)
    with Image.open(io.BytesIO(data)) as source:
        mask = np.asarray(source.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
    counts[role, label, bool(mask.any())] += 1
lines = ["role,class,images,working_mask_not_empty,working_mask_empty\n"]
for role in ROLES:
    for c in (3, 4, 6):
        full, empty = counts[role, c, True], counts[role, c, False]
        lines.append(f"{role},{c},{full + empty},{full},{empty}\n")
(HERE / "out" / "images_by_role.csv").write_text("".join(lines), encoding="utf-8")
