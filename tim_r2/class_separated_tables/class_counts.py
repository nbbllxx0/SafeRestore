"""Class-separated acceptance and activation from the authors' stored per-image records.

Run through the guard (see run_all.sh). No model is run: the scores, gates and selections are rebuilt
with the authors' analysis code, compared with their stored results, and split by the working mask.
"""
import csv
import hashlib
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
OUT = HERE / "out"
sys.path.insert(0, str(CODE / "tim_rr" / "wp2"))
warnings.filterwarnings("ignore", category=FutureWarning)
import wp2_common as W  # noqa: E402

rep = W.reported
SEEDS = W.SEEDS
INF = float("inf")
C, K = "Carinthia-S", "KolektorSDD2"
CLASSES = ("defective", "clean")
ROLES = ("hold-out", "test")
NAMES = {"raw_nearest": "Acquired image", "bilinear": "Bilinear", "bicubic": "Bicubic",
         "smooth_bicubic": "Smoothed bicubic", "unsharp_bicubic": "Sharpened bicubic", "learned": "Learned",
         "restoration_pool": "Restoration-only pool", "action_pool": "All-action policy"}
GATED = {"acquired, gated": "raw_nearest", "learned, gated": "learned",
         "restoration-only pool, gated": "restoration_pool"}
RULES = ("acquired, ungated", "learned, ungated", *GATED, "portfolio", "tuning-selected")
PREVALENCES = (0.0, 0.01, 0.05, 0.10, 0.18, 0.25, 0.50, 0.75, 0.90)

# Table III as submitted: policy, loss e/n, activation e/n, hold-out %, test %, test loss %, test activation %
TABLE_III = {
    201: ("Sharpened bicubic", 4, 98, 2, 107, 32.5, 39.7, 7.8, 0.6),
    203: ("Bilinear", 6, 98, 1, 106, 32.2, 43.5, 8.7, 1.0),
    207: ("All-action policy", 6, 102, 4, 110, 33.4, 40.8, 5.8, 5.5),
    211: ("All-action policy", 9, 136, 8, 147, 44.7, 52.9, 8.5, 1.7),
    223: ("Sharpened bicubic", 7, 116, 3, 124, 37.7, 48.4, 5.8, 1.4)}
# Table IV as submitted: qualified repetitions, acceptance mean, min, max %, loss %, activation %
TABLE_IV = {
    "acquired, ungated": (None, 100.0, 100.0, 100.0, 48.7, 3.5),
    "learned, ungated": (None, 100.0, 100.0, 100.0, 6.7, 51.3),
    "acquired, gated": (4, 27.7, 0.0, 46.4, 5.2, 0.8),
    "learned, gated": (1, 9.0, 0.0, 44.8, 8.9, 10.0),
    "restoration-only pool, gated": (3, 27.8, 0.0, 52.7, 5.5, 2.9),
    "portfolio": (5, 45.1, 39.7, 52.9, 7.3, 2.0)}
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


def upper(e, n):
    """Exact one-sided 95% upper bound; undefined without accepted images."""
    return W.clopper_pearson_upper(int(e), int(n), 0.05) if n else None


def ratio(e, n):
    return e / n if n else None


def percent(x):
    return round(100 * x, 1)


def same_result(a, b):
    """Equal structure, counts, gates and selections; floats equal up to rounding (SciPy version)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_result(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same_result, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-12
    return a == b


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: "undefined" if v is None else v for k, v in r.items()})


def analyse(domain, seed, r0, f0, alpha, delta):
    """Stored-record analysis plus the policy arrays, built as in the authors' prevalence script."""
    res = W.analyze(domain, seed, r0, f0, alpha, delta)
    folder = Path(str(W.DOMAINS[domain]).format(seed=seed))
    read = W.rta.read_rows
    models = rep.fit_risk_models(read(folder / "detector_val_records.csv"), seed, r0)
    targets = W.make_targets(alpha, delta)
    cal = rep.build_policy_arrays(read(folder / "calibration_records.csv"), models, targets, r0)
    test = rep.build_policy_arrays(read(folder / "test_records.csv"), models, targets, r0)
    tune = rep.stable_tuning_mask(cal["action_pool"]["sample_id"].tolist(), tune_key="v4tunecert")
    return res, {"tuning": {k: rep.subset(v, tune) for k, v in cal.items()},
                 "hold-out": {k: rep.subset(v, ~tune) for k, v in cal.items()}, "test": test}


def split(policy, gate):
    """Counts by class at a gate. Without a qualified gate (None) nothing is accepted automatically."""
    pos = policy["positive"].astype(bool)
    act, loss = policy["invention"].astype(bool), policy["deletion"].astype(bool)
    acc = np.zeros(len(pos), bool) if gate is None else policy["score"] <= gate
    return {cls: {"total": int(m.sum()), "accepted": int((acc & m).sum()), "act": int((acc & m & act).sum()),
                  "loss": int((acc & m & loss).sum())} for cls, m in (("defective", pos), ("clean", ~pos))}, acc


def rules(res):
    """(policy, gate) of every rule in one repetition."""
    out = {"acquired, ungated": ("raw_nearest", INF), "learned, ungated": ("learned", INF)}
    for rule, name in GATED.items():
        out[rule] = (name, res["familywise_single_policy"][name]["certified_threshold"])
    pf, ts = res["familywise_portfolio"], res["familywise_tuning_selected"]
    out["portfolio"] = (pf["selected_policy"], pf["selected_threshold"])
    out["tuning-selected"] = (ts["selected_policy"], ts["certificate"]["certified_threshold"])
    return out


def mixture(s, p, clean_rate=None):
    """(activation among accepted, acceptance) if a fraction p of the images were defective.

    Class-specific acceptance and activation stay as observed; clean_rate replaces the clean activation.
    A class without accepted images adds nothing, as in the submitted reweighting; undefined if nothing is accepted.
    """
    accept, act = 0.0, 0.0
    for cls, weight in (("defective", p), ("clean", 1 - p)):
        c = s[cls]
        share = weight * c["accepted"] / c["total"]
        if share:
            accept += share
            act += share * (clean_rate if cls == "clean" and clean_rate is not None else c["act"] / c["accepted"])
    return ratio(act, accept), accept


def crossing(s, limit, clean_rate=None):
    """Defect prevalence below which the mixture exceeds the limit; None if it stays on one side or is undefined."""
    d, c = s["defective"], s["clean"]
    if not d["accepted"] or not c["accepted"]:
        return None
    rate_d = d["act"] / d["accepted"]
    rate_c = c["act"] / c["accepted"] if clean_rate is None else clean_rate
    if not rate_c > limit > rate_d:
        return None
    x = c["accepted"] / c["total"] * (rate_c - limit)
    return x / (x + d["accepted"] / d["total"] * (limit - rate_d))


# --- the study's settings, both datasets --------------------------------------------------------------
labels = json.loads((HERE.parent / "T13/allowlists/exclusion_reference.json").read_text(encoding="utf-8"))
rows, curves, composition, store, clean_sets = [], [], [], {}, {}
for domain, label in (("carinthia_s", C), ("kolektor_sdd2", K)):
    same = 0
    for k, seed in enumerate(SEEDS, 1):
        res, roles = analyse(domain, seed, 0.25, 0.002, 0.15, 0.10)
        ref = json.loads((W.DEFINITIVE_DIR / f"{domain}_seed{seed}_floor0.25.json").read_text(encoding="utf-8"))
        same += same_result(json.loads(json.dumps(rep.json_safe(res), allow_nan=False)), ref)
        comp = {"dataset": label, "repetition": k}
        for role, pols in roles.items():
            pos = pols["raw_nearest"]["positive"].astype(bool)
            comp.update({f"{role}_defective": int(pos.sum()), f"{role}_clean": int((~pos).sum())})
        composition.append(comp)
        if domain == "carinthia_s":
            ids = [i for pols in roles.values() for i in pols["raw_nearest"]["sample_id"]]
            check(f"repetition {k}: every image is outside the reserved pool", set(ids) <= set(labels), f"{len(ids)} images")
            t = roles["test"]["raw_nearest"]
            kinds = Counter((labels[i], bool(p)) for i, p in zip(t["sample_id"], t["positive"]))
            check(f"repetition {k}: one class-6 test image has a non-empty mask, 16 are clean",
                  kinds[6, True] == 1 and kinds[6, False] == 16 and sum(p for (_, p), n in kinds.items() for _ in range(n)) == 430,
                  str(dict(kinds)))
        for rule, (policy, gate) in rules(res).items():
            for role in ROLES:
                arr = roles[role][policy or "raw_nearest"]
                s, acc = split(arr, gate)
                store[label, rule, k, role] = (policy, gate, s)
                clean_sets[label, rule, k, role] = set(arr["sample_id"][acc & ~arr["positive"].astype(bool)])
                for cls in CLASSES:
                    c = s[cls]
                    rows.append({
                        "dataset": label, "rule": rule, "repetition": k, "policy": NAMES.get(policy, "none"),
                        "qualified": "not applicable" if gate == INF else "no" if gate is None else "yes",
                        "role": role, "class": cls, "images": c["total"], "accepted": c["accepted"],
                        "accepted_fraction": c["accepted"] / c["total"], "activation_incidents": c["act"],
                        "activation_rate": ratio(c["act"], c["accepted"]),
                        "activation_upper95": upper(c["act"], c["accepted"]),
                        "loss_incidents": c["loss"] if cls == "defective" else None,
                        "loss_rate": ratio(c["loss"], c["accepted"]) if cls == "defective" else None})
                if gate is None:
                    continue
                c = s["clean"]
                own = s["defective"]["total"] / (s["defective"]["total"] + c["total"])
                for p in sorted({*PREVALENCES, own}):
                    rate, accept = mixture(s, p)
                    curves.append({"dataset": label, "rule": rule, "repetition": k, "role": role,
                                   "defect_prevalence": p, "observed_mixture": "yes" if p == own else "no",
                                   "accepted_fraction": accept, "pooled_activation": rate,
                                   "pooled_activation_clean_at_upper95":
                                       mixture(s, p, upper(c["act"], c["accepted"]))[0] if c["accepted"] else None})
    check(f"{label}: rebuilt analysis equals the stored results in every field (floats within 1e-12)", same == 5, f"{same}/5 repetitions")
write("class_counts.csv", rows)
write("class_composition.csv", composition)
write("prevalence_curves.csv", curves)


# --- published values from the class counts ------------------------------------------------------------
def both(s, field):
    return s["defective"][field] + s["clean"][field]


for k, seed in enumerate(SEEDS, 1):
    policy, gate, h = store[C, "portfolio", k, "hold-out"]
    t = store[C, "portfolio", k, "test"][2]
    got = (NAMES[policy], h["defective"]["loss"], h["defective"]["accepted"], both(h, "act"), both(h, "accepted"),
           percent(both(h, "accepted") / both(h, "total")), percent(both(t, "accepted") / both(t, "total")),
           percent(t["defective"]["loss"] / t["defective"]["accepted"]), percent(both(t, "act") / both(t, "accepted")))
    check(f"Table III, repetition {k}: submitted row reproduced", got == TABLE_III[seed], str(got))


def pooled(rule):
    acc, loss, act = [], [], []
    for k in range(1, 6):
        _, gate, s = store[C, rule, k, "test"]
        acc.append(both(s, "accepted") / both(s, "total"))
        if gate is not None:
            loss.append(s["defective"]["loss"] / s["defective"]["accepted"])
            act.append(both(s, "act") / both(s, "accepted"))
    return acc, float(np.mean(loss)), float(np.mean(act)), len(act)


for rule, published in TABLE_IV.items():
    acc, loss, act, q = pooled(rule)
    got = (None if "ungated" in rule else q, percent(float(np.mean(acc))), percent(min(acc)), percent(max(acc)),
           percent(loss), percent(act))
    check(f"Table IV, {rule}: submitted row reproduced", got == published, str(got))
acc, loss, act, q = pooled("tuning-selected")
tuning_selected = {"qualified_repetitions": q, "acceptance_by_repetition": acc, "acceptance_mean": float(np.mean(acc)),
                   "loss_mean_qualified": loss, "activation_mean_qualified": act}
check("tuning-selected rule: 4/5 qualified, mean acceptance 36.7%", (q, percent(np.mean(acc))) == (4, 36.7), str(tuning_selected))

# --- summary over repetitions -------------------------------------------------------------------------
summary = []
for label in (C, K):
    for rule in RULES:
        for role in ROLES:
            for cls in CLASSES:
                loc = [r for r in rows if (r["dataset"], r["rule"], r["role"], r["class"]) == (label, rule, role, cls)]
                q = [r for r in loc if r["qualified"] != "no"]
                some = [r for r in q if r["accepted"]]
                f = lambda op, key, sub: op([r[key] for r in sub]) if sub else None
                sets = [clean_sets[label, rule, r["repetition"], role] for r in q] if cls == "clean" else []
                summary.append({
                    "dataset": label, "rule": rule, "role": role, "class": cls,
                    "qualified_repetitions": "not applicable" if "ungated" in rule else len(q),
                    "images": loc[0]["images"], "accepted_min_qualified": f(min, "accepted", q),
                    "accepted_max_qualified": f(max, "accepted", q),
                    "accepted_fraction_mean_failures_as_zero": f(np.mean, "accepted_fraction", loc),
                    "accepted_fraction_min": f(min, "accepted_fraction", loc),
                    "accepted_fraction_max": f(max, "accepted_fraction", loc),
                    "activation_by_repetition": "; ".join(
                        "not qualified" if r["qualified"] == "no" else f"{r['activation_incidents']}/{r['accepted']}" for r in loc),
                    "activation_rate_mean_qualified": f(np.mean, "activation_rate", some),
                    "activation_rate_min": f(min, "activation_rate", some),
                    "activation_rate_max": f(max, "activation_rate", some),
                    "activation_upper95_min": f(min, "activation_upper95", some),
                    "activation_upper95_max": f(max, "activation_upper95", some),
                    "distinct_clean_images_accepted_in_any": len(set.union(*sets)) if sets else None,
                    "distinct_clean_images_accepted_in_all_qualified": len(set.intersection(*sets)) if sets else None})
write("class_summary.csv", summary)

cross = []
for (label, rule, k, role), (policy, gate, s) in store.items():
    if gate is None or role != "test":
        continue
    d, c = s["defective"], s["clean"]
    cross.append({"dataset": label, "rule": rule, "repetition": k,
                  "test_prevalence": d["total"] / (d["total"] + c["total"]),
                  "clean_share_of_accepted": ratio(c["accepted"], c["accepted"] + d["accepted"]),
                  "exceeds_0.15_below_prevalence_observed_rates": crossing(s, 0.15),
                  "exceeds_0.15_below_prevalence_clean_at_upper95": crossing(s, 0.15, upper(c["act"], c["accepted"])),
                  "note": "undefined: no prevalence below which 0.15 is exceeded and above which it is met"})
write("prevalence_crossing.csv", cross)

# --- qualified KolektorSDD2 selections of the sensitivity grid ------------------------------------------
SETTING = ("seed", "r0", "f0", "alpha", "delta")
grid = [r for r in csv.DictReader((CODE / "tim_rr/wp2/grid_seed_kolektor_sdd2.csv").open(encoding="utf-8"))
        if r["portfolio_qualified"] == "True"]
stored = {tuple(float(r[x]) for x in SETTING): r
          for r in csv.DictReader((CODE / "tim_rr/wp5/exp_d_prevalence.csv").open(encoding="utf-8"))}
STORED_NAMES = {("test", "defective"): "test_{}_pos", ("test", "clean"): "test_{}_clean",
                ("hold-out", "defective"): "holdout_{}_pos", ("hold-out", "clean"): "holdout_{}_clean"}
cells, distinct, agree = [], {}, 0
image_sets = {}
for key in sorted(tuple(float(g[x]) for x in SETTING) for g in grid):
    seed, (r0, f0, alpha, delta) = int(key[0]), key[1:]
    res, roles = analyse("kolektor_sdd2", seed, r0, f0, alpha, delta)
    policy, gate = rules(res)["portfolio"]
    row = {"repetition": SEEDS.index(seed) + 1, "recall_floor": r0, "activation_limit": f0, "target": alpha,
           "error_level": delta, "policy": NAMES[policy]}
    signature, ok = [seed, policy], stored[key]["selected"] == policy
    for role in ROLES:
        arr = roles[role][policy]
        s, acc = split(arr, gate)
        signature += [acc.tobytes(), (acc & arr["invention"].astype(bool)).tobytes()]
        everything = split(arr, INF)[0]["clean"]
        row[f"{role}_clean_activation_rate_without_gate"] = everything["act"] / everything["total"]
        for cls in CLASSES:
            c, tag = s[cls], f"{role}_{cls}"
            row.update({f"{tag}_images": c["total"], f"{tag}_accepted": c["accepted"],
                        f"{tag}_accepted_fraction": c["accepted"] / c["total"], f"{tag}_activation_incidents": c["act"],
                        f"{tag}_activation_rate": ratio(c["act"], c["accepted"]),
                        f"{tag}_activation_upper95": upper(c["act"], c["accepted"])})
            name = STORED_NAMES[role, cls]
            ok &= (int(stored[key][name.format("acc")]), int(stored[key][name.format("act")])) == (c["accepted"], c["act"])
            m = arr["positive"].astype(bool) == (cls == "defective")
            image_sets.setdefault((role, cls), set()).update(arr["sample_id"][acc & m])
        row[f"{role}_pooled_activation_rate"] = ratio(both(s, "act"), both(s, "accepted"))
    row["test_activation_at_qualification_prevalence"] = mixture(s, 109 / 604)[0]
    row["test_exceeds_target_below_prevalence"] = crossing(s, alpha)
    ok &= abs(row["test_activation_at_qualification_prevalence"] - float(stored[key]["test_act_rate_reweighted_to_qual"])) < 1e-12
    row["distinct_selection"] = distinct.setdefault(hashlib.sha256(repr(signature).encode()).hexdigest(), len(distinct) + 1)
    agree += ok
    cells.append(row)
write("ksdd2_qualified_cells.csv", cells)
check("KolektorSDD2: class counts and reweighted rates of the 67 qualified selections equal the stored ones", agree == len(cells) == 67,
      f"{agree}/{len(cells)}")

first = {}
for r in cells:
    first.setdefault(r["distinct_selection"], r)
first = list(first.values())
SCOPES = (("all qualified selections", cells), ("distinct selections", first),
          ("distinct selections, recall floor 0.25, activation limit 0.002",
           [r for r in first if (r["recall_floor"], r["activation_limit"]) == (0.25, 0.002)]))
pool = []
for scope, sub in SCOPES:
    for role in ROLES:
        for cls in CLASSES:
            t = f"{role}_{cls}"
            e, n = (sum(r[f"{t}_{x}"] for r in sub) for x in ("activation_incidents", "accepted"))
            some = [r for r in sub if r[f"{t}_accepted"]]
            rates = [r[f"{t}_activation_rate"] for r in some]
            pool.append({"scope": scope, "selections": len(sub), "repetitions": len({r["repetition"] for r in sub}),
                         "role": role, "class": cls, "images": cells[0][f"{t}_images"], "activation_incidents": e,
                         "accepted_image_uses": n, "pooled_rate": ratio(e, n),
                         "selections_without_accepted_images": len(sub) - len(some),
                         "mean_of_selection_rates": float(np.mean(rates)), "min_rate": min(rates), "max_rate": max(rates),
                         "upper95_min": min(r[f"{t}_activation_upper95"] for r in some),
                         "upper95_max": max(r[f"{t}_activation_upper95"] for r in some),
                         "selections_with_rate_above_own_target": sum(r[f"{t}_activation_rate"] > r["target"] for r in some),
                         "distinct_images_accepted": len(image_sets[role, cls]) if sub is cells else "not computed"})
write("ksdd2_pooled.csv", pool)
one = {(r["role"], r["class"]): r for r in pool[:4]}
got = tuple(round(one["test", cls]["pooled_rate"], 3) for cls in ("clean", "defective"))
check("KolektorSDD2: pooled test activation 0.207 clean, 0.025 defective", got == (0.207, 0.025), "; ".join(
    f"{cls} {one['test', cls]['activation_incidents']}/{one['test', cls]['accepted_image_uses']}" for cls in ("clean", "defective")))
over = sum(r["test_pooled_activation_rate"] > r["target"] for r in cells)
after = sum(r["test_activation_at_qualification_prevalence"] > r["target"] for r in cells)
check("KolektorSDD2: 9 of 67 exceed their target on test, none after reweighting", (over, after) == (9, 0),
      f"{over}, {after}")
more = [r for r in cells if r["test_clean_accepted"]]
factor = [r["test_clean_activation_rate"] / r["test_clean_activation_rate_without_gate"] for r in more]
enrichment = {"selections_with_accepted_clean_test_images": len(more),
              "clean_rate_higher_with_gate": sum(r["test_clean_activation_rate"] > r["test_clean_activation_rate_without_gate"] for r in more),
              "rate_factor_min": min(factor), "rate_factor_median": float(np.median(factor)), "rate_factor_max": max(factor),
              "without_gate_min": min(r["test_clean_activation_rate_without_gate"] for r in cells),
              "without_gate_max": max(r["test_clean_activation_rate_without_gate"] for r in cells),
              "without_gate_mean": float(np.mean([r["test_clean_activation_rate_without_gate"] for r in cells])),
              "clean_test_acceptance_mean": float(np.mean([r["test_clean_accepted_fraction"] for r in cells])),
              "clean_test_acceptance_max": max(r["test_clean_accepted_fraction"] for r in cells),
              "defective_test_acceptance_mean": float(np.mean([r["test_defective_accepted_fraction"] for r in cells])),
              "at_study_thresholds": [{k: r[k] for k in ("repetition", "target", "error_level", "policy", "test_defective_accepted",
                  "test_defective_activation_incidents", "test_clean_accepted", "test_clean_activation_incidents",
                  "test_clean_activation_rate_without_gate", "distinct_selection")}
                  for r in cells if (r["recall_floor"], r["activation_limit"]) == (0.25, 0.002)]}

# --- the acceptance statement --------------------------------------------------------------------------
for role, want in (("test", [10, 10, 10, 12, 10]), ("hold-out", [9, 8, 8, 11, 8])):
    x = [store[C, "portfolio", k, role][2]["clean"] for k in range(1, 6)]
    check(f"portfolio, clean {role} images: counts as expected, no incident",
          [c["accepted"] for c in x] == want and not any(c["act"] for c in x),
          "; ".join(f"0/{c['accepted']} U={upper(0, c['accepted']):.4f}" for c in x))
bad = [r for r in rows if (r["accepted"] == 0) != (r["activation_rate"] is None) or (r["accepted"] == 0) != (r["activation_upper95"] is None)]
check("rates and bounds are undefined exactly where no image is accepted", not bad,
      f"{sum(r['accepted'] == 0 for r in rows)} undefined of {len(rows)} rows")
(OUT / "checks.json").write_text(json.dumps({"checks": checks, "tuning_selected": tuning_selected, "ksdd2_clean_with_and_without_gate": enrichment}, indent=1), encoding="utf-8")
for c in checks:
    print("OK  " if c["ok"] else "FAIL", c["check"], "|", c["detail"])
