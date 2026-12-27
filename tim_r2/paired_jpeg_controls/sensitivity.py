"""Step 4: how far do the unexplained numerical differences move the contrasts?

Every level and contrast is formed again from three other sets of records:
  stored         the four original conditions come from the authors' submitted records, the other six cells are recomputed
  channels_last  all ten cells with another memory layout, whose restorer output is closest to the submitted records
  no_cudnn       all ten cells with the other convolution library
The first mixes submitted and recomputed cells on purpose. Nothing here replaces the reported tables.
Writes out/sensitivity_<set>/ and out/sensitivity.csv.
"""
import csv

import torch

import contrasts
from cells import E, FLOAT, HERE, HISTORICAL, PAIRED, PROJECT, SEEDS, run

SUBMITTED = dict(zip(("present_float", "absent_q30", "absent_q50", "absent_q70"), HISTORICAL))
load = E.load_models


def channels_last(*args):
    detector, restorer, *rest = load(*args)
    return (detector.to(memory_format=torch.channels_last), restorer.to(memory_format=torch.channels_last), *rest)


def stored(rep, cell):
    if cell in SUBMITTED:
        return PROJECT / "tim_rr/wp5/family_shift" / f"carinthia_seed{SEEDS[rep - 1]}_{SUBMITTED[cell]}_test_records.csv"
    return contrasts.recomputed(rep, cell)


def evaluate_all(name):
    folder = HERE / f"records_{name}"
    folder.mkdir(exist_ok=True)
    E.load_models = channels_last if name == "channels_last" else load
    torch.backends.cudnn.enabled = name != "no_cudnn"
    for seed in SEEDS:
        run(seed, FLOAT + PAIRED, torch.device("cuda"), folder)
    return lambda rep, cell: folder / f"rep{rep}_{cell}.csv"


def read(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def gap(a, b):
    """Absolute difference, None if both are undefined, infinite if only one is."""
    if a == "" or b == "":
        return None if a == b else float("inf")
    return abs(float(a) - float(b))


KEYS = {"paired_shift.csv": ("repetition", "noise", "eight_bit", "compression", "scope", "metric"),
        "shift_contrasts.csv": ("repetition", "scope", "metric", "kind", "contrast", "at"),
        "contrast_summary.csv": ("scope", "metric", "kind", "contrast", "at")}
VALUE = {"paired_shift.csv": "value", "shift_contrasts.csv": "difference", "contrast_summary.csv": "mean"}


def main():
    base = HERE / "out"
    rows = []
    for name in ("stored", "channels_last", "no_cudnn"):
        source = stored if name == "stored" else evaluate_all(name)
        folder = base / f"sensitivity_{name}"
        folder.mkdir(exist_ok=True)
        contrasts.main(source, folder)
        for table, keys in KEYS.items():
            pairs = list(zip(read(base, table), read(folder, table)))
            assert all(a[k] == b[k] for a, b in pairs for k in keys)
            groups = {}
            for a, b in pairs:
                scope = a["scope"] if a["scope"] in ("acquired image", "learned", "portfolio") else "other fixed actions"
                groups.setdefault((scope, a["metric"], a.get("kind", "level")), []).append((a, b))
            for (scope, metric, kind), g in groups.items():
                v = VALUE[table]
                d = [(gap(a[v], b[v]), a, b) for a, b in g]
                d = [x for x in d if x[0] is not None]
                worst = max(d, key=lambda x: x[0], default=(None, {}, {}))
                sign = lambda x: 0 if x == "" else (float(x) > 1e-12) - (float(x) < -1e-12)  # noqa: E731
                rows.append({"records": name, "table": table, "scope": scope, "metric": metric, "kind": kind, "compared": len(d),
                             "changed": sum(x[0] > 1e-9 for x in d), "largest_change": worst[0],
                             "reported_there": worst[1].get(v), "alternative_there": worst[2].get(v),
                             "where": " | ".join(worst[1].get(k, "") for k in keys),
                             "direction_changed": "" if kind == "level" else sum(sign(a[v]) != sign(b[v]) for _, a, b in d)})
    contrasts.write(base, "sensitivity.csv", rows)


if __name__ == "__main__":
    main()
