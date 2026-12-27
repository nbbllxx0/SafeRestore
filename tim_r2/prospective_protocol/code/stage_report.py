"""After the test is locked: every planned table, the verdicts and the completion record. No image is opened."""
import argparse
import csv
import io
from collections import defaultdict

import numpy as np

from common import Study, StudyStop, cell_name, cells_of
import claims
import models
import scoring

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
study = Study(parser.parse_args().config)
settings, out = study.settings, study.results / "report"
locked = study.read_json(study.results / "locked_decisions.json")
PORTFOLIO, TEST, QUALIFICATION = settings["primary"]["rule"], "eligible_test", "eligible_qualification"


def table_of(role, folder):
    """{cell: {image: row}} and the images of the role."""
    cells = defaultdict(dict)
    for row in study.guard.load_records(study.results / folder / "observations.csv"):
        cells[row["cell"]][row["sample_id"]] = {k: int(row[k]) for k in ("accepted", "evidence_loss", "activation", "positive")
                                                if k in row}
    ids = sorted(next(iter(cells.values())))
    if len(ids) != settings["role_images"][role] or any(sorted(c) != ids for c in cells.values()):
        raise StudyStop(f"the table of {role} is not complete")
    return cells, ids


test, test_ids = table_of(TEST, "test")
representatives = study.representatives(test_ids, TEST)
representatives_095 = study.representatives_095(representatives, TEST)
positive = {i: next(iter(test.values()))[i]["positive"] for i in test_ids}

# Independent check: acceptance recomputed from the per-image records, the fitted scores and the locked gates.
rules = {**locked["main"], **locked["sensitivity"]}
for arm, r, target in cells_of(settings):
    rows = models.from_rows(study.guard.load_records(study.results / "test" / f"records_{arm}_{r}.csv"))
    names, arrays = scoring.policy_arrays(
        rows, study.read_json(study.development / f"repetition_{r}" / "scores.json")[arm], settings["arms"][arm],
        list(models.FEATURES), scoring.targets_for(settings, target))
    for rule in settings["rules"]:
        for cell in (cell_name(arm, r, target, rule), cell_name("s95", arm, r, target, rule)):
            if rules[cell]["qualified"]:
                a = arrays[rules[cell]["policy"]]
                for k, i in enumerate(names):
                    seen = (int(a["score"][k] <= rules[cell]["gate"]), int(a["deletion"][k]), int(a["invention"][k]))
                    if seen != tuple(test[cell][i][c] for c in ("accepted", "evidence_loss", "activation")):
                        raise StudyStop(f"the test table of {cell} does not follow from the records")


def outcome(cell, ids):
    """Acceptance and incidents of a rule on ``ids``. A rule that did not qualify accepts nothing."""
    rows = test.get(cell)
    accepted = [i for i in ids if rows and rows[i]["accepted"]]
    defective = [i for i in accepted if positive[i]]
    clean = [i for i in accepted if not positive[i]]
    return {"images": len(ids), "accepted": len(accepted),
            "loss": claims.risk(sum(rows[i]["evidence_loss"] for i in defective), len(defective)),
            "activation": claims.risk(sum(rows[i]["activation"] for i in accepted), len(accepted)),
            "defective": len([i for i in ids if positive[i]]), "clean": len([i for i in ids if not positive[i]]),
            "accepted_defective": len(defective), "accepted_clean": len(clean),
            "activation_defective": claims.risk(sum(rows[i]["activation"] for i in defective), len(defective)),
            "activation_clean": claims.risk(sum(rows[i]["activation"] for i in clean), len(clean))}


def flat(o):
    row = {}
    for k, v in o.items():
        if isinstance(v, dict):
            row.update({f"{k}_{a}": "undefined" if b is None else b for a, b in v.items()})
        else:
            row[k] = v
    return row


def write(name, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    study.write_once(out / name, text.getvalue(), test_ids)


main_rows, gate_rows, share, result = [], [], defaultdict(list), {}
for arm, r, target in cells_of(settings):
    for rule in settings["rules"]:
        cell = cell_name(arm, r, target, rule)
        d, o = locked["main"][cell], outcome(cell, representatives)
        result[cell], (verdict, reason) = o, claims.verdict(d["qualified"], o["accepted"], o["loss"], o["activation"], target)
        primary = [arm, r, target, rule] == [settings["primary"][k] for k in ("arm", "repetition", "target", "rule")]
        kept = d["policies"][d["policy"]]["kept"] if d["qualified"] else None
        main_rows.append({"arm": arm, "repetition": r, "target": target, "rule": rule,
                          "status": "primary" if primary else "secondary" if rule.startswith("portfolio") else "descriptive",
                          "qualified": d["qualified"], "policy": d["policy"] or "", "gate": "" if kept is None else d["gate"],
                          "accepted_in_qualification": kept["accepted"] if kept else 0,
                          "verdict": verdict, "reason": reason, **flat(o)})
        share[arm, target, rule].append(o["accepted"] / o["images"])
        for policy, t in d["policies"].items():
            gate_rows.append({"arm": arm, "repetition": r, "target": target, "rule": rule, "policy": policy,
                              **{k: t[k] for k in ("level", "candidate_gates", "tested_gates", "passed_gates")},
                              **{f"kept_{k}": v for k, v in (t["kept"] or {}).items()},
                              **{f"first_failure_{k}": v for k, v in (t["first_failure"] or {}).items()}})
for arm in settings["arms"]:
    for r in range(1, len(settings["repetitions"]) + 1):
        for name in settings["references"]:
            cell = cell_name(arm, r, name)
            result[cell] = outcome(cell, representatives)
            main_rows.append({"arm": arm, "repetition": r, "rule": name, "status": "reference without a gate",
                              **flat(result[cell])})
write("all_cells.csv", main_rows)
write("gates.csv", gate_rows)
write("repetitions.csv", [
    {"arm": arm, "target": target, "rule": rule, "repetitions": len(s), "accepted_share_min": min(s), "accepted_share_max": max(s),
     "qualified": sum(locked["main"][cell_name(arm, r, target, rule)]["qualified"] for r in range(1, len(s) + 1)),
     "accepted_share_mean_failures_as_zero": float(np.mean(s))} for (arm, target, rule), s in share.items()])


def accepts(cell):
    return [test[cell][i]["accepted"] for i in representatives] if cell in test else [0] * len(representatives)


contrasts = []
for arm, r, target in cells_of(settings):
    for rule in settings["rules"]:
        if rule != PORTFOLIO:
            first, second = cell_name(arm, r, target, PORTFOLIO), cell_name(arm, r, target, rule)
            contrasts.append({"arm": arm, "repetition": r, "target": target, "first": PORTFOLIO, "second": rule,
                              "first_qualified": locked["main"][first]["qualified"],
                              "second_qualified": locked["main"][second]["qualified"],
                              **claims.descriptive_contrast(accepts(first), accepts(second))})
write("contrasts_descriptive.csv", contrasts)
arm, r, target = (settings["primary"][k] for k in ("arm", "repetition", "target"))
first, second, third = (cell_name(arm, r, target, rule) for rule in (PORTFOLIO, "tuning_selected", "acquired"))
q = {c: locked["main"][c]["qualified"] for c in (first, second, third)}
v = claims.verdict(q[first], result[first]["accepted"], result[first]["loss"], result[first]["activation"], target)
study.write_json(out / "primary.json", {
    "designated": first, "qualified": q[first], "verdict": v[0], "reason": v[1], "test": result[first],
    "contrast_with_tuning_selected": claims.primary_contrast(accepts(first), accepts(second), q[first], q[second]),
    "contrast_with_acquired_image": {"first_qualified": q[first], "second_qualified": q[third],
                                     **claims.descriptive_contrast(accepts(first), accepts(third))}}, test_ids)

rows = []
for arm, r, target in cells_of(settings):
    for rule in settings["rules"]:
        cell = cell_name(arm, r, target, rule)
        d, o = locked["sensitivity"][cell_name("s95", cell)], outcome(cell_name("s95", cell), representatives_095)
        rows.append({"arm": arm, "repetition": r, "target": target, "rule": rule, "qualification_components": d["images"],
                     "feasible": d["feasible"], "requalified": d["qualified"], "policy": d["policy"] or "",
                     "outcome": claims.verdict_095(d["feasible"], d["qualified"], o["loss"], o["activation"], target),
                     **{f"requalified_rule_{k}": x for k, x in flat(o).items()},
                     "main_rule_qualified": locked["main"][cell]["qualified"],
                     **{f"main_rule_{k}": x for k, x in flat(outcome(cell, representatives_095)).items()}})
write("sensitivity_095.csv", rows)

# Counts over all images, the two that are not representatives included. No limits, and no part in a decision.
qualification, q_ids = table_of(QUALIFICATION, "qualification")
scores = defaultdict(dict)
for row in study.guard.load_records(study.results / "qualification" / "observations.csv"):
    scores[row["cell"]][row["sample_id"]] = float(row["score"])
rows = []
for cell, d in locked["main"].items():
    arm, r, target, rule = cell.split("|")
    for role, ids, seen in ((QUALIFICATION, q_ids, qualification.get(cell_name(arm, r, target, d["policy"]))),
                            (TEST, test_ids, test.get(cell))):
        if role == TEST:
            accepted = [i for i in ids if seen and seen[i]["accepted"]]
        else:
            accepted = [i for i in ids if d["qualified"] and scores[cell_name(arm, r, target, d["policy"])][i] <= d["gate"]]
        rows.append({"arm": arm, "repetition": r, "target": target, "rule": rule, "role": role, "images": len(ids),
                     "accepted": len(accepted), "accepted_defective": sum(seen[i]["positive"] for i in accepted),
                     "evidence_loss": sum(seen[i]["evidence_loss"] for i in accepted),
                     "activation": sum(seen[i]["activation"] for i in accepted)})
write("all_images.csv", rows)
study.write_json(study.results / "completion_record.json", study.guard.completion_record(), test_ids)
print("primary:", v[0], "-", v[1])
