"""Outcome-free part: links and components of the published roles. Identifier mode, no image, mask or outcome.

Components are those of T2 (all 4,591 images, so a chain may pass through any image). Writes, for the published
tuning, hold-out and test images only, the component and what else that component holds; no reserved identifier.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import carinthia_guard
import guard_protocol as gp

HERE = Path(__file__).resolve().parents[1]
T2 = HERE.parent / "T2_gpt"
guard = carinthia_guard.active()
label = guard.inventory
LEVELS = {"0.95": "component_095", "0.98": "component_098"}
ROLES = ("training", "detector validation", "tuning", "hold-out", "test")
EVALUATED = ("tuning", "hold-out", "test")
DEVELOPMENT = ("training", "detector validation", "tuning")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, header, rows):
    with (HERE / "structure" / name).open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)


role = {}
for r in read(T2 / "role_history.csv"):
    v = r["partition_4_reported"]
    role[r["sample_id"]] = {"train": "training", "detector_val": "detector validation", "calibration": r["qualification_part"],
                            "test": "test", "shift_test": "rare classes"}[v]
table = {r["sample_id"]: r for r in read(T2 / "components.csv")}
member = {k: {i for i in label if role[i] == k} for k in ROLES}
near = {t: defaultdict(set) for t in LEVELS}
for a, b, c in gp.read_links(Path(guard.config["grouping_dir"]) / "links.csv", label):
    for t in LEVELS:
        if float(c) >= float(t):
            near[t][a].add(b)
            near[t][b].add(a)
comp = {t: {i: table[i][col] for i in label} for t, col in LEVELS.items()}
group = {t: defaultdict(set) for t in LEVELS}
for t in LEVELS:
    for i in label:
        group[t][comp[t][i]].add(i)

# links between roles: image counts and component counts
rows = []
SETS = {**{k: (k,) for k in ROLES}, "training, detector validation or tuning": DEVELOPMENT}
for t in LEVELS:
    for a in ("tuning", "hold-out", "test", "hold-out + test", "tuning + hold-out + test"):
        inside = set().union(*(member[x] for x in a.split(" + ")))
        for b, parts in SETS.items():
            if set(parts) & set(a.split(" + ")):
                continue
            other = set().union(*(member[x] for x in parts))
            direct = {i for i in inside if near[t][i] & other}
            shared = {i for i in inside if group[t][comp[t][i]] & other}
            rows.append([t, a, b, len(inside), len(direct), len(shared), len(shared - direct),
                         len({comp[t][i] for i in inside}), len({comp[t][i] for i in shared})])
write("role_crossings.csv", ["threshold", "images_of", "linked_to", "images", "with_direct_neighbour",
                             "in_shared_component", "linked_only_through_others", "components", "shared_components"], rows)
# the published figure
f = [r for r in rows if r[:3] == ["0.95", "tuning + hold-out + test", "training"]][0]
assert (f[4], f[3]) == (401, 907)

out = []
for i in sorted(set().union(*(member[r] for r in EVALUATED))):
    line = [i, role[i], label[i]]
    for t in LEVELS:
        g, n = group[t][comp[t][i]], near[t][i]
        dev = set().union(*(member[r] for r in DEVELOPMENT))
        line += [comp[t][i], int(bool(n & (dev - {i}))), int(bool(g & (dev - {i}))),
                 int(bool(g & member["hold-out"] and g & member["test"]))]
    out.append(line)
write("role_links.csv", ["sample_id", "role", "label"] + [f"{c}_{t[2:]}" for t in LEVELS for c in
      ("component", "direct_to_development", "component_with_development", "component_with_holdout_and_test")], out)

sizes = []
for t in LEVELS:
    for r in EVALUATED:
        n = Counter(comp[t][i] for i in member[r])
        many = sorted((v for v in n.values() if v > 1), reverse=True)
        sizes.append([t, r, len(member[r]), len(n), len(many), sum(many), " ".join(map(str, many))])
write("role_component_sizes.csv", ["threshold", "role", "images", "components", "components_with_two_or_more",
                                   "images_in_them", "sizes"], sizes)
for r in rows + sizes:
    print(*r, sep=" | ")
