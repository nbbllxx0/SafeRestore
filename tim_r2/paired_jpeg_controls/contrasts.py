"""Step 3: levels, paired contrasts and interactions per repetition, with the locked scores and gates.

out/paired_shift.csv        one row per repetition, cell and scope (six ungated actions, fixed portfolio)
out/shift_contrasts.csv     every contrast per repetition; positive = first condition higher
out/contrast_summary.csv    the same over the five repetitions
out/original_shift.csv      the original JPEG change split into rounding, noise removal and compression, along both paths

Rates are fractions. "joint" rates divide by all (or all defective) submitted images, so they exist when nothing is accepted.
"""
import csv

import numpy as np

from cells import FLOAT, HERE, PAIRED, QUALITIES, SEEDS
from gates import A, FLOOR, METHODS, Gates

NAMES = {"raw_nearest": "acquired image", "bilinear": "bilinear", "bicubic": "bicubic", "smooth_bicubic": "smoothed bicubic",
         "unsharp_bicubic": "sharpened bicubic", "learned": "learned", "action_pool": "all-action policy",
         "restoration_pool": "restoration-only pool"}
CELLS = FLOAT + PAIRED
P, N = "present", "absent"
ROUND = {"noise present": (f"{P}_none", f"{P}_float"), "noise absent": (f"{N}_none", f"{N}_float")}
LEVELS = ("none",) + tuple(f"q{q}" for q in QUALITIES)


def recomputed(rep, cell):
    return HERE / "records" / f"rep{rep}_{cell}.csv"


def write(folder, name, rows):
    with (folder / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def measures(rep, gates, source):
    """{cell: {scope: {metric: (value per image, denominator mask)}}}; source(rep, cell) is the record file."""
    out, reference = {}, None
    for cell in CELLS:
        rows = A._orig_read_rows(source(rep, cell))
        arrays, scopes = gates.arrays(rows), {}
        for m in METHODS:
            local = [r for r in rows if r["method"] == m]
            ids = [(r["sample_id"], r["severity"], r["has_defect"]) for r in local]
            reference = reference or ids
            assert ids == reference  # same images in the same order everywhere
            pos = np.array([bool(r["has_defect"]) for r in local])
            everyone = np.ones(len(pos), bool)
            loss = np.array([r["pixel_recall"] < FLOOR for r in local]) & pos
            act = np.array([bool(r["invention_error"]) for r in local])
            scopes[m] = {"PSNR (dB)": (np.array([r["psnr"] for r in local]), everyone), "evidence loss": (loss, pos),
                         "activation": (act, everyone), "activation, defective": (act, pos), "activation, clean": (act, ~pos)}
        a = arrays[gates.policy]
        ok, pos = a["score"] <= gates.gate, a["positive"]
        loss, act, everyone = a["deletion"].astype(bool), a["invention"].astype(bool), np.ones(len(ok), bool)
        scopes["portfolio"] = {
            "acceptance": (ok, everyone), "acceptance, defective": (ok, pos), "acceptance, clean": (ok, ~pos),
            "evidence loss, accepted": (loss, ok & pos), "activation, accepted": (act, ok),
            "activation, accepted defective": (act, ok & pos), "activation, accepted clean": (act, ok & ~pos),
            "evidence loss, joint": (loss & ok, pos), "activation, joint": (act & ok, everyone)}
        out[cell] = scopes
    return out


def rate(pair):
    value, mask = pair
    return float(value[mask].mean()) if mask.any() else None


def main(source=recomputed, folder=HERE / "out"):
    levels, contrasts, splits = [], [], []
    for rep, seed in enumerate(SEEDS, 1):
        g = Gates(seed)
        data = measures(rep, g, source)
        for cell in CELLS:
            noise, compression = cell.split("_")
            for scope, metrics in data[cell].items():
                for metric, (value, mask) in metrics.items():
                    psnr = metric.startswith("PSNR")
                    levels.append({
                        "repetition": rep, "noise": noise, "eight_bit": int(compression != "float"),
                        "compression": "none" if compression == "float" else compression, "scope": NAMES.get(scope, scope),
                        "portfolio_policy": NAMES[g.policy] if scope == "portfolio" else "", "metric": metric,
                        "events": "" if psnr else int((value & mask).sum()), "denominator": int(mask.sum()),
                        "value": rate((value, mask))})

        def add(kind, name, at, plus, minus, scope, metric):
            """plus and minus are lists of cells: one each for a contrast, two each for an interaction."""
            pairs = [data[c][scope][metric] for c in plus + minus]
            rates = [rate(p) for p in pairs]
            n = len(plus)
            value = None if None in rates else sum(rates[:n]) - sum(rates[n:])
            row = {"repetition": rep, "scope": NAMES.get(scope, scope), "metric": metric, "kind": kind, "contrast": name, "at": at,
                   "difference": value, "first": rates[0] if n == 1 else "", "second": rates[1] if n == 1 else "",
                   "smallest_denominator": min(int(p[1].sum()) for p in pairs), "images_higher": "", "images_lower": ""}
            if n == 1 and np.array_equal(pairs[0][1], pairs[1][1]):  # paired on the same images
                x, y = (p[0][p[1]].astype(float) for p in pairs)
                row.update(images_higher=int((x > y).sum()), images_lower=int((x < y).sum()))
            contrasts.append(row)
            return value

        for scope, metrics in data[CELLS[0]].items():
            for metric in metrics:
                def c(kind, name, at, plus, minus):
                    return add(kind, name, at, plus, minus, scope, metric)
                r = {n: c("rounding", "rounded - unrounded", n, [a], [b]) for n, (a, b) in ROUND.items()}
                noise = {q: c("noise", "present - absent", q, [f"{P}_{q}"], [f"{N}_{q}"]) for q in LEVELS}
                comp = {(n, q): c("compression", f"{q} - none", f"noise {n}", [f"{n}_{q}"], [f"{n}_none"])
                        for n in (N, P) for q in LEVELS[1:]}
                for q in LEVELS[1:]:
                    c("interaction", f"({q} - none) x (present - absent)", "", [f"{P}_{q}", f"{N}_none"], [f"{P}_none", f"{N}_{q}"])
                    total = c("original shift", f"original {q} - original nominal", "", [f"{N}_{q}"], [f"{P}_float"])
                    for path, parts in (("noise removed first", (r["noise present"], noise["none"], comp[N, q])),
                                        ("compressed first", (r["noise present"], noise[q], comp[P, q]))):
                        rounding, present, compression = parts
                        removal = None if present is None else -present
                        known = None not in (total, rounding, removal, compression)
                        if known:
                            assert abs(total - rounding - removal - compression) < 1e-9
                        splits.append({"repetition": rep, "scope": NAMES.get(scope, scope), "metric": metric, "quality": q,
                                       "path": path, "total": total, "rounding": rounding, "noise_removal": removal,
                                       "compression": compression, "all_defined": int(known)})
    write(folder, "paired_shift.csv", levels)
    write(folder, "shift_contrasts.csv", contrasts)
    write(folder, "original_shift.csv", splits)
    groups = {}
    for row in contrasts:
        groups.setdefault(tuple(row[k] for k in ("scope", "metric", "kind", "contrast", "at")), []).append(row["difference"])
    summary = []
    for k, v in groups.items():
        d = [x for x in v if x is not None]
        up, down = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
        summary.append({**dict(zip(("scope", "metric", "kind", "contrast", "at"), k)), "defined": len(d),
                        "mean": float(np.mean(d)) if d else None, "min": min(d, default=None), "max": max(d, default=None),
                        "higher": up, "lower": down, "unchanged": len(d) - up - down,
                        "same_direction_in_all_five": int(max(up, down) == 5)})
    write(folder, "contrast_summary.csv", summary)
    print(len(levels), len(contrasts), len(summary), len(splits))


if __name__ == "__main__":
    main()
