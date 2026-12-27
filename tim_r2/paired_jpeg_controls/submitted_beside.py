"""Step 5: put the submitted records beside the recomputed ones wherever both exist.

Adds to out/paired_shift.csv, in the four original conditions, the events, denominator and value from the submitted records.
Adds to out/shift_contrasts.csv the contrast formed with the submitted records in those conditions (the other cells stay recomputed).
out/accepted_rates.csv      every accepted-image count under each of the four record sets of sensitivity.py
out/changed_decisions.csv   score and gate of each portfolio decision that differs from the submitted records
"""
from cells import HERE, PROJECT, SEEDS
from contrasts import write
from gates import A, Gates
from sensitivity import KEYS, SUBMITTED, read

OUT = HERE / "out"
SETS = ("submitted", "channels_last", "no_cudnn")


def folder(name):
    return OUT / ("sensitivity_stored" if name == "submitted" else f"sensitivity_{name}")


def original(row):
    cell = f"{row['noise']}_" + ("float" if row["eight_bit"] == "0" else row["compression"])
    return cell in SUBMITTED


levels, contrasts = read(OUT, "paired_shift.csv"), read(OUT, "shift_contrasts.csv")
other = {n: read(folder(n), "paired_shift.csv") for n in SETS}
for i, row in enumerate(levels):
    same = other["submitted"][i]
    assert all(row[k] == same[k] for k in KEYS["paired_shift.csv"])
    for c in ("events", "denominator", "value"):
        row[f"submitted_{c}"] = same[c] if original(row) else ""
for row, same in zip(contrasts, read(folder("submitted"), "shift_contrasts.csv"), strict=True):
    assert all(row[k] == same[k] for k in KEYS["shift_contrasts.csv"])
    row["difference_with_submitted_records"] = same["difference"]
write(OUT, "paired_shift.csv", levels)
write(OUT, "shift_contrasts.csv", contrasts)

accepted = []
for i, row in enumerate(levels):
    if row["metric"] not in ("evidence loss, accepted", "activation, accepted"):
        continue
    new = {k: row[k] for k in ("repetition", "noise", "eight_bit", "compression", "metric")}
    new["recomputed"] = f"{row['events']}/{row['denominator']}"
    new.update({n: f"{other[n][i]['events']}/{other[n][i]['denominator']}" if n != "submitted" or original(row) else "" for n in SETS})
    rates = [row["value"]] + [other[n][i]["value"] for n in SETS if new[n]]
    rates = [float(v) for v in rates if v != ""]
    new.update(lowest=min(rates, default=""), highest=max(rates, default=""))
    accepted.append(new)
write(OUT, "accepted_rates.csv", accepted)

decisions = []
for rep, seed in enumerate(SEEDS, 1):
    g = Gates(seed)
    for cell in SUBMITTED.values():
        old = A._orig_read_rows(PROJECT / "tim_rr/wp5/family_shift" / f"carinthia_seed{seed}_{cell}_test_records.csv")
        new = A._orig_read_rows(HERE / "records" / f"rep{rep}_{cell}.csv")
        a, b = (g.arrays(x)[g.policy] for x in (old, new))
        for k in ((a["score"] <= g.gate) != (b["score"] <= g.gate)).nonzero()[0]:
            decisions.append({"repetition": rep, "condition": cell, "gate": float(g.gate), "submitted_score": float(a["score"][k]),
                              "recomputed_score": float(b["score"][k]), "submitted_accepts": int(a["score"][k] <= g.gate),
                              "recomputed_accepts": int(b["score"][k] <= g.gate)})
write(OUT, "changed_decisions.csv", decisions)

for r in decisions:
    print(r)
changed = [r for r in accepted if len({r["recomputed"], *(r[n] for n in SETS if r[n])}) > 1]
print("accepted-image rates:", len(accepted), "; that differ under any set:", len(changed))
for r in changed:
    print(r)
print("\nrounding contrasts, percentage points: mean and range over the repetitions, reported and with the submitted records")
for scope in dict.fromkeys(r["scope"] for r in contrasts):
    for metric in ("evidence loss", "evidence loss, accepted", "activation", "activation, accepted", "acceptance"):
        for at in ("noise present", "noise absent"):
            rows = [r for r in contrasts if (r["kind"], r["scope"], r["metric"], r["at"]) == ("rounding", scope, metric, at)]
            for c in ("difference", "difference_with_submitted_records") if rows else ():
                v = [100 * float(r[c]) for r in rows if r[c] != ""]
                print(f"{scope:22s} {metric:24s} {at:14s} {c:34s} mean {sum(v) / len(v):+.3f} range {min(v):+.3f} to {max(v):+.3f}")
