"""Part 2: groups, quarantine, allocation and counts. Identifier mode: identifiers, labels and the link table only.

The rule is in ALLOCATION_RULE.md. Running this again gives the same result, because the key was drawn once.
"""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import carinthia_guard
import guard_protocol as gp

HERE = Path(__file__).resolve().parents[1]
guard = carinthia_guard.active()
label, R = guard.inventory, set(guard.reserved)
D = set(label) - R
T = gp.THRESHOLDS
QUALIFICATION, TEST = gp.ELIGIBLE_ROLES
COLUMN = {"0.95": "component_095", "0.98": "component_098", "0.99": "component_099"}
grouping = Path(guard.config["grouping_dir"])
links = [(a, b, float(c)) for a, b, c in gp.read_links(grouping / "links.csv", label)]
with (HERE / "role_history.csv").open(encoding="utf-8", newline="") as stream:
    history = {r["sample_id"]: r for r in csv.DictReader(stream)}
with (grouping / "components.csv").open(encoding="utf-8", newline="") as stream:
    table = {r["sample_id"]: r for r in csv.DictReader(stream)}
comp = {t: {i: table[i][COLUMN[t]] for i in label} for t in T}
near = {t: defaultdict(set) for t in T}
for a, b, c in links:
    for t in T:
        if c >= float(t):
            near[t][a].add(b)
            near[t][b].add(a)
groups = {t: defaultdict(set) for t in T}
for t in T:
    for i, c in comp[t].items():
        groups[t][c].add(i)
# The components are found here a second time, by another method (breadth-first search).
for t in T:
    seen = set()
    for start in label:
        if start in seen:
            continue
        group, queue = {start}, deque([start])
        while queue:
            for j in near[t][queue.popleft()] - group:
                group.add(j)
                queue.append(j)
        seen |= group
        if group != groups[t][comp[t][start]]:
            sys.exit("STOP: components differ")


def write(path, header, rows):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)
    guard.note_table(path)


def dump(path, value):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(value, indent=1), encoding="utf-8")
    guard.note_table(path)


def group(i, t="0.98"):
    return groups[t][comp[t][i]]


def excluded(t):
    return {i for i in R if group(i, t) & D}


# ------------------------------------------------------------------ quarantine and allocation
quarantined = excluded("0.98")
eligible = R - quarantined
name = {c: min(g) for c, g in groups["0.98"].items()}
pool = sorted({comp["0.98"][i] for i in eligible}, key=name.get)
G = len(pool)
H = min(G - 200, max(500, round(900 * G / 1320)))
go = G >= 700 and H >= 500 and G - H >= 200
role, representative = {}, set()
if go:
    key = json.loads((HERE / "private" / "allocation_key.json").read_text(encoding="utf-8"))["key"]

    def rank(purpose, i):
        return hashlib.sha256(f"{key}|{purpose}|{i}".encode()).hexdigest(), i
    for k, c in enumerate(sorted(pool, key=lambda c: rank("allocation", name[c]))):
        for i in groups["0.98"][c]:
            role[i] = QUALIFICATION if k < H else TEST
        representative.add(min(groups["0.98"][c], key=lambda i: rank("representative", i)))
status = {i: "development" if i in D else "quarantined" if i in quarantined else "eligible" for i in label}
of_role = {r: {i for i in role if role[i] == r} for r in gp.ELIGIBLE_ROLES}

# ------------------------------------------------------------------ counts
rows = []


def count(rule, threshold, state, members):
    for c in ("all", 1, 2, 3, 4, 5, 6):
        chosen = [i for i in members if c in ("all", label[i])]
        if chosen or c in ("all", 3, 6):
            rows.append([rule, threshold, state, c, len(chosen), len({comp[threshold][i] for i in chosen})])


for t in T:
    for state in ("development", "eligible", "quarantined"):
        count("0.98 (study)", t, state, [i for i in label if status[i] == state])
    if go:
        for r in gp.ELIGIBLE_ROLES:
            count("0.98 (study)", t, r, of_role[r])
            count("0.98 (study)", t, r + ", representatives", of_role[r] & representative)
for t in ("0.95", "0.99"):  # what the same quarantine rule would leave at another threshold
    count(f"{t} (comparison)", t, "eligible", R - excluded(t))
    count(f"{t} (comparison)", t, "quarantined", excluded(t))
write(HERE / "group_counts.csv", ["quarantine_rule", "counted_at", "status", "class", "images", "components"], rows)

# direct links, transitive exclusions and retained components
recon = []
for t in T:
    direct, out = {i for i in R if near[t][i] & D}, excluded(t)
    kept, held = R - out, {comp[t][i] for i in R - out}
    recon.append([t, sum(c >= float(t) for *_, c in links),
                  sum(c >= float(t) and (a in R) != (b in R) for a, b, c in links),
                  len(R), len(direct), len(R - direct), len(out - direct), len(out), len(kept), len(held),
                  len(kept) - len(held), len({comp[t][i] for i in out})])
write(HERE / "out" / "reconciliation.csv",
      ["threshold", "links", "links_between_reserved_and_other_images", "reserved", "directly_linked",
       "without_direct_link", "linked_only_through_others", "all_excluded", "eligible_images", "eligible_components",
       "eligible_images_minus_components", "components_of_excluded"], recon)

sizes, large, degree = [], [], []
for t in T:
    for state in ("all", "development", "eligible", "quarantined"):
        chosen = [g for g in groups[t].values() if state == "all" or any(status[i] == state for i in g)]
        sizes += [[t, state, s, n] for s, n in sorted(Counter(map(len, chosen)).items())]
        if state != "all":
            d = sorted(len(near[t][i]) for i in label if status[i] == state)
            degree.append([t, state, len(d), sum(x > 0 for x in d), d[len(d) // 2], d[-1]])
    for c, g in sorted(groups[t].items(), key=lambda x: -len(x[1]))[:6]:
        labels, states = Counter(label[i] for i in g), Counter(status[i] for i in g)
        large.append([t, c, len(g), *(labels[k] for k in range(1, 7)),
                      *(states[s] for s in ("development", "quarantined", "eligible"))])
write(HERE / "out" / "component_sizes.csv", ["threshold", "components_that_hold", "size", "components"], sizes)
write(HERE / "out" / "largest_components.csv", ["threshold", "component", "images", *(f"class_{k}" for k in range(1, 7)),
                                                "development", "quarantined", "eligible"], large)
write(HERE / "out" / "direct_neighbours.csv", ["threshold", "status", "images", "images_with_a_neighbour",
                                               "median_neighbours", "largest_number"], degree)
pairs = Counter((t, *sorted((label[a], label[b]))) for a, b, c in links for t in T if c >= float(t))
write(HERE / "out" / "linked_classes.csv", ["threshold", "class_a", "class_b", "links"],
      [[*k, n] for k, n in sorted(pairs.items())])


# ------------------------------------------------------------------ quarantine, link by link
def steps(i):
    """Number of links from a quarantined image to the nearest non-reserved one."""
    seen, queue = {i}, deque([(i, 0)])
    while queue:
        j, n = queue.popleft()
        if j in D:
            return n
        for k in near["0.98"][j] - seen:
            seen.add(k)
            queue.append((k, n + 1))


listed = []
for i in sorted(quarantined):
    direct, others = near["0.98"][i] & D, group(i) & D
    listed.append([i, label[i], comp["0.98"][i], len(group(i)), "direct" if direct else "through other images", steps(i),
                   len(direct), len(others), "; ".join(f"{k} {n}" for k, n in sorted(
                       Counter(history[j]["partition_4_reported"] for j in others).items()))])
write(HERE / "quarantine.csv", ["sample_id", "label", "component_098", "component_size", "link_to_non_reserved", "steps",
                                "directly_linked_non_reserved", "non_reserved_in_component", "their_reported_roles"], listed)
write(HERE / "out" / "quarantine_links_098.csv", ["quarantined", "other", "other_status", "correlation"],
      sorted([x, y, status[y], f"{c:.6f}"] for a, b, c in links if c >= 0.98
             for x, y in ((a, b), (b, a)) if x in quarantined))

# ------------------------------------------------------------------ links between the published roles
past = {k: {i for i in label if history[i]["partition_4_reported"] == k} for k in ("train", "detector_val", "test")}
part = {k: {i for i in label if history[i]["qualification_part"] == k} for k in ("tuning", "hold-out")}
targets = {"hold-out": part["hold-out"], "test": past["test"], "hold-out + test": part["hold-out"] | past["test"],
           "tuning": part["tuning"], "tuning + hold-out + test": part["tuning"] | part["hold-out"] | past["test"]}
sources = {"training": past["train"], "detector validation": past["detector_val"], "tuning": part["tuning"],
           "hold-out": part["hold-out"], "test": past["test"]}
sources["training, detector validation or tuning"] = past["train"] | past["detector_val"] | part["tuning"]
over = [[t, n, s, len(m), sum(bool(near[t][i] & o) for i in m), sum(bool(group(i, t) & o) for i in m)]
        for t in T for n, m in targets.items() for s, o in sources.items() if not m & o]
write(HERE / "out" / "published_role_links.csv",
      ["threshold", "images_of", "linked_to", "images", "with_direct_neighbour", "in_a_shared_component"], over)

# ------------------------------------------------------------------ development pool
dev = []
for c in range(1, 7):
    m = {i for i in D if label[i] == c}
    held = [g & D for g in groups["0.98"].values() if g & m]
    dev.append([c, len(m), len(held), max(len(g & m) for g in held), sum(len({label[i] for i in g}) > 1 for g in held)])
write(HERE / "out" / "development_pool.csv",
      ["class", "images", "components_098", "largest_in_one_component", "components_with_another_class"], dev)
dump(HERE / "allowlists" / "development_all.json", {i: label[i] for i in sorted(D)})
dump(HERE / "allowlists" / "development_classes_3_4_6.json", {i: label[i] for i in sorted(D) if label[i] in (3, 4, 6)})
dump(HERE / "allowlists" / "development_linked_to_quarantined.json",
     {i: label[i] for i in sorted(D) if group(i) & quarantined})

if go:
    # The study at 0.95 with the frozen roles: merged components that touch development or cross the roles are dropped.
    tally, clean = Counter(), Counter()
    for c in {comp["0.95"][i] for i in representative}:
        g = groups["0.95"][c]
        reps = g & representative
        roles = {role[i] for i in reps}
        kind = "touches development" if g & D else "crosses qualification and test" if len(roles) > 1 else "kept"
        for r in roles:
            tally[r, kind, "components"] += 1
            tally[r, kind, "representatives"] += len(reps & of_role[r])
            clean[r, kind] += any(label[i] == 6 for i in reps & of_role[r])
    write(HERE / "out" / "support_at_095.csv",
          ["role", "merged_component", "components", "representatives_098", "components_with_class_6"],
          [[r, k, tally[r, k, "components"], tally[r, k, "representatives"], clean[r, k]] for r in gp.ELIGIBLE_ROLES
           for k in ("kept", "touches development", "crosses qualification and test")])
    expected = []
    for c in (3, 6):
        chosen = {i for i in representative if label[i] == c}
        expected.append([c, len(chosen), f"{len(chosen) * H / G:.2f}", f"{len(chosen) * (G - H) / G:.2f}",
                         *(len(chosen & of_role[r]) for r in gp.ELIGIBLE_ROLES)])
    write(HERE / "out" / "expected_classes.csv", ["class", "representatives", "expected_qualification", "expected_test",
                                                  "allocated_qualification", "allocated_test"], expected)

write(HERE / "components.csv", ["sample_id", "label", "status", *COLUMN.values(), "size_095", "size_098", "size_099",
                                "allocated_role", "representative"],
      [[i, label[i], status[i], *(comp[t][i] for t in T), *(len(group(i, t)) for t in T), role.get(i, ""),
        int(i in representative) if i in role else ""] for i in sorted(label)])

# The 40 pairs on the inspection sheet of the grouping program, in its order.
shown = sorted(links, key=lambda pair: pair[2])
write(HERE / "out" / "inspected_pairs.csv", ["row", "class_a", "class_b", "correlation"],
      [[k + 1, label[a], label[b], f"{c:.6f}"] for k, (a, b, c) in
       enumerate(shown[int(k * ((len(shown) - 1) / 39))] for k in range(40))])

if go:
    records = [{"sample_id": i, "label": label[i], "component": comp["0.98"][i], "role": role.get(i, gp.QUARANTINED),
                "representative": i in representative} for i in sorted(R)]
    checked = gp.verify_roles(records, gp.load_components(grouping / "components.csv", label), label, R,
                              minimum=guard.config["minimum"], need_development=False)  # the guard's own check
    dump(HERE / "role_manifest.json", {"components_sha256": gp.sha256_file(grouping / "components.csv"), "records": records})
    print("guard check passed", {r: len(m) for r, m in checked.items()})


sixes = sum(label[i] == 6 for i in representative)


def by_class(members):
    return {str(k): n for k, n in sorted(Counter(label[i] for i in members).items())}


dump(HERE / "out" / "decision.json", {
    "decision": "go" if go else "stop", "eligible_components": G, "eligible_images": len(eligible),
    "eligible_by_class": by_class(eligible), "quarantined_images": len(quarantined),
    "quarantined_by_class": by_class(quarantined), "qualification_components": H, "test_components": G - H,
    "chance_that_a_random_allocation_leaves_test_without_class_6":
        round(math.comb(H, sixes) / math.comb(G, sixes), 3) if go else None,
    "upper_95_limit_if_all_class_6_representatives_were_clean_accepted_and_free_of_incidents":
        round(1 - 0.05 ** (1 / sixes), 3) if sixes else None,
    "links_with_correlation_1": sum(c >= 1 for *_, c in links),
    "development_images_sharing_a_component_with_quarantined": sum(bool(group(i) & quarantined) for i in D)})
print((HERE / "out" / "decision.json").read_text(encoding="utf-8"))
