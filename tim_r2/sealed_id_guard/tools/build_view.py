"""Prepare the restricted inputs: a dataset copy without the reserved images, and the list of
historical result files. Historical analyses may read the listed binaries; the prospective study may
read none of the listed files.

Only the 3,271 non-reserved images and masks are opened. Reserved masks are never touched.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "guard"))
import carinthia_guard as cg  # noqa: E402

guard = cg.Guard()
source, view = Path(cg.DEFAULT_CONFIG["full_root"]), Path(cg.DEFAULT_CONFIG["view_root"])
for folder, suffix in (("images", ".jpg"), ("masks", ".png")):
    (view / folder).mkdir(parents=True, exist_ok=True)
    for i in sorted(guard.development):
        target = view / folder / (i + suffix)
        if not target.exists():
            shutil.copyfile(source / folder / (i + suffix), target)
with (source / "carinthia-s.csv").open(encoding="utf-8-sig", newline="") as stream:
    reader = csv.DictReader(stream, delimiter=";")
    fields, rows = reader.fieldnames, [r for r in reader if r["filename"].strip() in guard.development]
with (view / "carinthia-s.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fields, delimiter=";")
    writer.writeheader()
    writer.writerows(rows)

present = {k: {p.stem for p in (view / k).iterdir()} for k in ("images", "masks")}
assert len(rows) == 3271 and all(s == guard.development for s in present.values())
assert not (present["images"] | present["masks"]) & set(guard.reserved)

listed, holding = {}, []
repo = cg.REMOTE / "SafeRestore"
scanned = caches = 0
for path in sorted(repo.rglob("*")):
    relative = path.relative_to(repo).as_posix()
    if not path.is_file() or relative.startswith((".git/", "tim_r2/")) or "__pycache__" in relative:
        continue
    if path.suffix.lower() in (".pt", ".npz", ".npy", ".csv", ".json", ".txt", ".log") and path.stat().st_size:
        listed[cg.sha256_file(path)] = {"file": relative, "study": "historical"}
    # Only identifier strings are matched; no outcome value is parsed.
    if relative.startswith(".pytest_cache/"):
        caches += 1
    else:
        scanned += 1
    if cg.identifiers_in(path.read_bytes()) & set(guard.reserved):
        holding.append(relative)
binaries = sum(v["file"].endswith((".pt", ".npz", ".npy")) for v in listed.values())
(HERE / "private" / "historical_files.json").write_text(json.dumps(listed, indent=1), encoding="utf-8")
summary = {"view_images": len(present["images"]), "view_masks": len(present["masks"]),
           "view_inventory_rows": len(rows), "reserved_in_view": 0,
           "project_files_scanned": scanned, "test_cache_files_scanned": caches,
           "project_files_naming_reserved_images": holding,
           "historical_binaries_listed": binaries, "historical_text_files_listed": len(listed) - binaries}
(HERE / "out" / "restricted_inputs.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
