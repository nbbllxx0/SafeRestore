"""Rebuild the reserved Carinthia-S list from the split and pilot files, independently.

Reads identifiers, class labels and historical role names only. The script that wrote the
sealed pool is neither imported nor executed. Rule applied: an identifier is reserved when
all three partitions assign it to training and the pilot did not use it. Every check stops
the run on a discrepancy.
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REMOTE = Path(r".")
SPLITS = REMOTE / "SafeRestore" / "splits"
PILOT = REMOTE / "inputs" / "pilot_splits.json"
SEALED = REMOTE / "inputs" / "fresh_pool.json"
INVENTORY = REMOTE / "data" / "carinthia_s" / "data" / "carinthia-s.csv"
ID = re.compile(r"[0-9a-f]{32}\Z")
ROLES = {"train", "detector_val", "calibration", "test", "shift_test"}


def check(condition, message):
    if not condition:
        sys.exit(f"STOP: {message}")


def bare_identifier(name):
    """Folder (either slash), extension and letter case do not matter."""
    bare = str(name).strip().replace("\\", "/").rsplit("/", 1)[-1].split(".", 1)[0].lower()
    if not ID.match(bare):
        raise ValueError(f"not an image identifier: {name!r}")
    return bare


def label_digest(labels):
    text = "".join(f"{i}|{labels[i]}\n" for i in sorted(labels))
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=1, sort_keys=True), encoding="utf-8")


def partition(version):
    records = json.loads((SPLITS / f"carinthia_s_v{version}.json").read_text(encoding="utf-8"))["records"]
    ids = [bare_identifier(r["sample_id"]) for r in records]
    check(len(ids) == len(set(ids)), f"duplicate identifier in partition v{version}")
    check(all(r["split"] in ROLES for r in records), f"unknown role in partition v{version}")
    return {i: (int(r["label"]), r["split"]) for i, r in zip(ids, records)}


def main():
    parts = {v: partition(v) for v in (1, 3, 4)}
    with INVENTORY.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))
    inventory = {bare_identifier(r["filename"]): int(r["label"]) for r in rows}
    check(len(rows) == len(inventory), "duplicate identifier in the inventory")
    for v, part in parts.items():
        check({i: c for i, (c, _) in part.items()} == inventory, f"partition v{v} differs from the inventory")

    pilot_file = json.loads(PILOT.read_text(encoding="utf-8"))
    pilot_role = {}
    for section in ("pool_files", "test_files"):
        for label, names in pilot_file[section].items():
            for name in names:
                i = bare_identifier(name)
                check(i in inventory, "pilot identifier missing from the inventory")
                check(inventory[i] == int(label), "pilot class differs from the inventory")
                pilot_role.setdefault(i, set()).add(section)

    train_only = {i for i in inventory if all(part[i][1] == "train" for part in parts.values())}
    reserved = {i: inventory[i] for i in train_only if i not in pilot_role}

    sealed_records = json.loads(SEALED.read_text(encoding="utf-8"))["records"]
    check(all(set(r) == {"sample_id", "label"} for r in sealed_records), "sealed file holds unexpected fields")
    sealed = {bare_identifier(r["sample_id"]): int(r["label"]) for r in sealed_records}
    check(len(sealed) == len(sealed_records), "duplicate identifier in the sealed list")

    counts = Counter(reserved.values())
    check(set(reserved) == set(sealed), "rebuilt and sealed identifier sets differ")
    check(reserved == sealed, "rebuilt and sealed labels differ")
    check(len(reserved) == 1320 and counts == {3: 1246, 6: 74}, f"unexpected counts {counts}")
    complement = {i: c for i, c in inventory.items() if i not in reserved}
    check(len(inventory) == 4591 and len(complement) == 3271, "complement does not reconcile")

    private = HERE / "private"
    dump(private / "reserved.json", reserved)
    dump(private / "inventory.json", inventory)

    allow, before = {}, {}
    for v, part in parts.items():
        for role in sorted(ROLES):
            ids = {i for i, (_, r) in part.items() if r == role}
            allow[f"v{v}_{role}"] = ids - set(reserved)
            before[f"v{v}_{role}"] = len(ids)
    for section, name in (("pool_files", "pilot_pool"), ("test_files", "pilot_test")):
        allow[name] = {i for i, s in pilot_role.items() if section in s}
        before[name] = len(allow[name])
    allow["exclusion_reference"] = set(complement)
    before["exclusion_reference"] = len(complement)
    table = []
    for name, ids in allow.items():
        check(not ids & set(reserved), f"allowlist {name} holds a reserved identifier")
        if not name.endswith("_train"):
            check(before[name] == len(ids), f"evaluated role {name} lost members")
        dump(HERE / "allowlists" / f"{name}.json", {i: inventory[i] for i in sorted(ids)})
        c = Counter(inventory[i] for i in ids)
        table.append([name, before[name], len(ids), before[name] - len(ids)] + [c.get(k, 0) for k in range(1, 7)])
    with (HERE / "out" / "allowlist_counts.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["allowlist", "historical_members", "allowed", "reserved_removed"]
                   + [f"class_{k}" for k in range(1, 7)])
        w.writerows(table)

    # Partition files with the reserved rows removed: the only versions development code may read.
    guarded = HERE / "allowlists" / "splits"
    guarded.mkdir(exist_ok=True)
    for v, part in parts.items():
        dump(guarded / f"carinthia_s_v{v}.json", {
            "dataset": "carinthia_s", "version": v, "reserved_rows_removed": len(reserved),
            "records": [{"sample_id": i, "label": c, "split": r}
                        for i, (c, r) in part.items() if i not in reserved]})

    test_v4 = {i for i, (_, r) in parts[4].items() if r == "test"}
    dump(HERE / "out" / "reconstruction.json", {
        "inventory_images": len(inventory),
        "assigned_to_training_in_all_three_partitions": len(train_only),
        "of_which_used_by_the_pilot": len(train_only & set(pilot_role)),
        "pilot_images": len(pilot_role),
        "reserved": len(reserved),
        "reserved_by_class": {str(k): n for k, n in sorted(counts.items())},
        "sealed_records": len(sealed),
        "identifier_sets_equal": set(reserved) == set(sealed),
        "labels_equal": reserved == sealed,
        "symmetric_difference": len(set(reserved) ^ set(sealed)),
        "exclusion_reference_set": len(complement),
        "exclusion_reference_by_class": {str(k): n for k, n in sorted(Counter(complement.values()).items())},
        "v4_test_images": len(test_v4),
        "v4_test_images_assigned_to_training_in_v1_or_v3": sum(
            any(parts[v][i][1] == "train" for v in (1, 3)) for i in test_v4),
        "reserved_rows_in_v4_training_default": sum(parts[4][i][1] == "train" for i in reserved)})
    dump(private / "policy_digests.json", {
        "reserved": label_digest(reserved), "inventory": label_digest(inventory),
        "sources": {p.name: file_sha(p) for p in (
            *(SPLITS / f"carinthia_s_v{v}.json" for v in (1, 3, 4)), PILOT, SEALED, INVENTORY)}})
    print((HERE / "out" / "reconstruction.json").read_text(encoding="utf-8"))
    print((private / "policy_digests.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
