"""The five development roles and the surviving 0.95 components, by Sections 4 and 10 of the analysis plan.

Identifier mode: identifiers, class labels and the component table only. Deterministic; nothing is drawn here.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import carinthia_guard
import guard_protocol as gp

HERE = Path(__file__).resolve().parents[1]
guard = carinthia_guard.active()
label, reserved = guard.inventory, set(guard.reserved)
grouping = Path(guard.config["grouping_dir"])
with (grouping / "components.csv").open(encoding="utf-8", newline="") as stream:
    table = {r["sample_id"]: r for r in csv.DictReader(stream)}
with (HERE.parent / "T2_gpt" / "role_manifest.json").open(encoding="utf-8") as stream:
    allocated = json.load(stream)

# Section 4 of the plan: single-image components filled in this order. Everything else of classes 3, 4, 6 is training.
FILL = (("checkpoint_selection", {3: 250, 6: 4}), ("score_fitting", {3: 400, 6: 6}),
        ("tuning", {3: 350, 6: 2}), ("preview_source", {3: 400, 6: 4}))
PLAN = {  # role: components of class 3, 4, 6; components; images; images of class 3, 4, 6
    "training": ((1338, 288, 7), 1633, 1788, (1362, 289, 137)),
    "checkpoint_selection": ((250, 0, 4), 254, 254, (250, 0, 4)), "score_fitting": ((400, 0, 6), 406, 406, (400, 0, 6)),
    "tuning": ((350, 0, 2), 352, 352, (350, 0, 2)), "preview_source": ((400, 0, 4), 404, 404, (400, 0, 4))}

component = {i: table[i]["component_098"] for i in label}
size = Counter(component.values())
members = defaultdict(list)
for i in label:
    if i not in reserved and label[i] in (3, 4, 6):
        members[component[i]].append(i)
role = {}
for c in (3, 6):
    single = sorted((g[0] for k, g in members.items() if size[k] == 1 and label[g[0]] == c),
                    key=lambda i: (hashlib.sha256(f"r2-development-roles|{i}".encode()).hexdigest(), i))
    for name, count in FILL:
        for i in single[:count[c]]:
            role[i] = name
        single = single[count[c]:]
for group in members.values():
    for i in group:
        role.setdefault(i, "training")

rows = []
for name, expected in PLAN.items():
    chosen = [i for i in role if role[i] == name]
    by_class = tuple(len({component[i] for i in chosen if label[i] == c}) for c in (3, 4, 6))
    found = (by_class, len({component[i] for i in chosen}), len(chosen), tuple(sum(label[i] == c for i in chosen) for c in (3, 4, 6)))
    if found != expected:
        raise SystemExit(f"STOP: {name} is {found}, the plan says {expected}")
    rows.append([name, *by_class, found[1], found[2], *found[3]])

records = [{"sample_id": i, "label": label[i], "component": component[i], "role": role[i], "representative": False}
           for i in sorted(role)] + allocated["records"]
checked = gp.verify_roles(records, gp.load_components(grouping / "components.csv", label), label, reserved,
                          minimum=guard.config["minimum"], need_development=True)
for name in gp.ELIGIBLE_ROLES + (gp.QUARANTINED,):
    ids = [r for r in allocated["records"] if r["role"] == name]
    groups = {c: len({r["component"] for r in ids if r["label"] == c}) for c in (3, 4, 6)}
    rows.append([name, *groups.values(), len({r["component"] for r in ids}), len(ids), *(sum(r["label"] == c for r in ids) for c in (3, 4, 6))])

# 0.95: a merged component survives if it holds no non-reserved image and representatives of one role only.
owner, touched = defaultdict(set), {table[i]["component_095"] for i in label if i not in reserved}
for r in allocated["records"]:
    if r["representative"]:
        owner[table[r["sample_id"]]["component_095"]].add(r["role"])
surviving = {name: sorted((c for c, roles in owner.items() if roles == {name} and c not in touched), key=int)
             for name in gp.ELIGIBLE_ROLES}


def write(path, text):
    path.write_text(text, encoding="utf-8", newline="\n")
    guard.note_table(path)


write(HERE / "role_manifest.json", json.dumps(
    {"components_sha256": gp.sha256_file(grouping / "components.csv"), "records": records}, indent=1))
write(HERE / "out" / "role_counts.csv", "role,components_class_3,components_class_4,components_class_6,components,images,"
      "images_class_3,images_class_4,images_class_6\n" + "".join(",".join(map(str, r)) + "\n" for r in rows))
write(HERE / "private" / "components_095.json", json.dumps(surviving))
print({k: len(v) for k, v in checked.items()}, {k: len(v) for k, v in surviving.items()})
