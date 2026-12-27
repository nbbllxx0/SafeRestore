"""Before the first training run: role counts and disjointness by 0.98 component.

Reads identifiers, class labels and component names, and lists file names. Opens no image and no mask."""
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = HERE.parent
STUDY = TASKS / "T3_gpt"
# components, images, class 3 / 4 / 6 images: Section 4 of the plan of this task and out/role_counts.csv of T3
PLANNED = {"training": (1633, 1788, 1362, 289, 137), "checkpoint_selection": (254, 254, 250, 0, 4),
           "score_fitting": (406, 406, 400, 0, 6), "tuning": (352, 352, 350, 0, 2), "preview_source": (404, 404, 400, 0, 4),
           "eligible_qualification": (836, 837, 833, 0, 4), "eligible_test": (390, 391, 391, 0, 0)}
DEVELOPMENT = list(PLANNED)[:5]

records = json.loads((STUDY / "role_manifest.json").read_text(encoding="utf-8"))["records"]
with open(TASKS / "T2" / "grouping" / "components.csv", encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
column = next(c for c in rows[0] if "98" in c)
group = {r["sample_id"]: r[column] for r in rows}
members = defaultdict(dict)
for r in records:
    assert r["component"] == group[r["sample_id"]], "component names differ between the two tables"
    assert r["sample_id"] not in members[r["role"]]
    members[r["role"]][r["sample_id"]] = r["label"]

problems, counts, components = [], {}, {}
for role, planned in PLANNED.items():
    components[role] = {group[i] for i in members[role]}
    c = Counter(members[role].values())
    counts[role] = (len(components[role]), len(members[role]), c[3], c[4], c[6])
    if counts[role] != planned:
        problems.append(f"{role}: {counts[role]} instead of {planned}")
shared = {f"{a} and {b}": len(components[a] & components[b]) for a, b in combinations(PLANNED, 2)}
problems += [f"{k} share {n} components" for k, n in shared.items() if n]

development = {i for role in DEVELOPMENT for i in members[role]}
pool = json.loads(Path(".").read_text(encoding="utf-8"))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


reserved = {s for s in strings(pool) if s in group}
if len(reserved) != 1320:
    problems.append(f"{len(reserved)} reserved identifiers found instead of 1320")
if development & reserved:
    problems.append(f"{len(development & reserved)} reserved images in a development role")
view = {p.stem for p in (TASKS / "T13" / "private" / "development_view").rglob("*") if p.is_file() and p.suffix in (".jpg", ".png")}
if view & reserved or not development <= view:
    problems.append("the folder of development images does not fit the roles")

result = {"passed": not problems, "problems": problems,
          "roles": {k: dict(zip(("components", "images", "class_3", "class_4", "class_6"), v)) for k, v in counts.items()},
          "pairs_of_roles_compared": len(shared), "components_shared_by_any_pair": sum(shared.values()),
          "reserved_identifiers": len(reserved), "reserved_images_in_development_roles": len(development & reserved),
          "reserved_images_in_development_folder": len(view & reserved)}
(HERE / "out").mkdir(exist_ok=True)
(HERE / "out" / "preflight.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
if not problems:  # development images only, for count_masks.py: the guard refuses a table that names reserved images
    listed = {role: {i: members[role][i] for i in sorted(members[role])} for role in DEVELOPMENT}
    (HERE / "out" / "development_roles.json").write_text(json.dumps(listed, indent=1), encoding="utf-8")
print(json.dumps(result, indent=1))
raise SystemExit(0 if not problems else 1)
