"""Independent check of the link table on the 3,271 non-reserved images. Development mode, historical study.

Thumbnails are computed here again and all pairs are compared one by one with the table. The same is done
with other resampling filters, to see how far the links depend on that choice. Reserved images stay closed.
"""
import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image

import carinthia_guard

HERE = Path(__file__).resolve().parents[1]
guard = carinthia_guard.active()
names = sorted(guard.development)
at = {n: k for k, n in enumerate(names)}
root = Path(os.environ["CARINTHIA_S_ROOT"]) / "images"
table = guard.links_for(Path(guard.config["grouping_dir"]) / "links.csv", names)
known = {(at[a], at[b]): c for a, b, c in table}
images = []
for n in names:
    with Image.open(root / f"{n}.jpg") as im:
        images.append(im.convert("L"))
rows, base = [], {}
for name in ("BILINEAR", "BOX", "BICUBIC", "LANCZOS"):
    x = np.stack([np.asarray(im.resize((64, 64), getattr(Image.Resampling, name)), dtype=np.float32).ravel() for im in images])
    constant = int((x.min(1) == x.max(1)).sum())
    x = x.astype(np.float64)
    x -= x.mean(1, keepdims=True)
    x /= np.sqrt((x * x).sum(1, keepdims=True))
    c = np.triu(x @ x.T, 1)
    if name == "BILINEAR":
        pairs = np.argwhere(c >= 0.95)
        found = {(int(a), int(b)): float(c[a, b]) for a, b in pairs}
        largest = max(abs(found[k] - known[k]) for k in found.keys() & known.keys())
        print(f"links in the table {len(known)}, recomputed {len(found)}, only in one {len(found.keys() ^ known.keys())}, "
              f"largest difference in correlation {largest:.2e}")
        rows_check = [len(known), len(found), len(found.keys() ^ known.keys()), f"{largest:.2e}"]
    for t in (0.95, 0.98, 0.99):
        linked = c >= t
        base.setdefault(t, linked)
        rows.append([name.lower(), t, int(linked.sum()), int((linked & base[t]).sum()), int((linked & ~base[t]).sum()),
                     int((base[t] & ~linked).sum()), constant])
with (HERE / "out" / "link_check.csv").open("w", newline="", encoding="utf-8") as stream:
    w = csv.writer(stream)
    w.writerow(["links_in_table", "links_recomputed", "in_one_only", "largest_difference"])
    w.writerow(rows_check)
with (HERE / "out" / "filter_check.csv").open("w", newline="", encoding="utf-8") as stream:
    w = csv.writer(stream)
    w.writerow(["filter", "threshold", "links", "also_with_bilinear", "new", "lost", "constant_thumbnails"])
    w.writerows(rows)
for r in rows:
    print(*r)
