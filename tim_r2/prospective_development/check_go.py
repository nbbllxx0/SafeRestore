"""Second computation of the designated preview count, and the designated cell draw by draw.

Reads the development records and score models that the stages wrote. Each draw is decided with the authors' functions
and, separately, from the frozen gate orders. Reads no image and no mask."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "T3_gpt"
sys.path.insert(0, str(STUDY / "code"))
import models  # noqa: E402
import procedures as pr  # noqa: E402
import scoring  # noqa: E402

settings = json.loads((STUDY / "configuration.json").read_text(encoding="utf-8"))["settings"]
plan, primary = settings["preview"], settings["primary"]
arm, r, target, rule = (primary[k] for k in ("arm", "repetition", "target", "rule"))
label, role = {}, {}
for x in json.loads((STUDY / "role_manifest.json").read_text(encoding="utf-8"))["records"]:
    label[x["sample_id"]], role[x["sample_id"]] = x["label"], x["role"]
folder, spec = HERE / "study" / f"repetition_{r}", settings["arms"][arm]
targets = scoring.targets_for(settings, target)


def table(name):
    with open(folder / f"{name}_{arm}.csv", encoding="utf-8", newline="") as stream:
        return models.from_rows(csv.DictReader(stream))


# the score models are fitted again from the records and must be the stored ones
stored = json.loads((folder / "scores.json").read_text(encoding="utf-8"))[arm]
again = scoring.fit_scores(table("score_fitting"), spec["actions"], list(models.FEATURES), settings["repetitions"][r - 1])
same_scores = stored == again
names, arrays = {}, {}
for name in ("tuning", "preview_source"):
    names[name], arrays[name] = scoring.policy_arrays(table(name), stored, spec, list(models.FEATURES), targets)
    assert names[name] == sorted(i for i in role if role[i] == name)

rng, rows, count = np.random.default_rng(plan["seed"]), [], {"authors": 0, "frozen": 0}
different = 0
for draw in range(1, plan["draws"] + 1):
    picked = {}
    for name, units in plan["units"].items():
        parts = []
        for c, n in units.items():
            pool = [k for k, i in enumerate(names[name]) if label[i] == int(c)]
            parts.append(np.array(pool)[rng.integers(0, len(pool), n)])
        picked[name] = np.concatenate(parts)
    tuning, sample = (scoring.take(arrays[n], picked[n]) for n in ("tuning", "preview_source"))
    policy, gate, accepted = pr.decide_authors(rule, tuning, sample, targets, settings["fallback_gates"])
    frozen = pr.prepare(tuning, targets, len(picked["preview_source"]) / len(picked["tuning"]))
    d = pr.decide_frozen(rule, frozen, sample, targets, settings["fallback_gates"])
    count["authors"] += policy is not None
    count["frozen"] += d["qualified"]
    kept = d["policies"][d["policy"]]["kept"] if d["qualified"] else None
    different += (policy, gate, accepted) != (d["policy"], d["gate"], kept["accepted"] if kept else None)
    reason = {}
    for p, t in d["policies"].items():
        f = t["first_failure"]
        if not t["candidate_gates"]:
            reason[p] = "no candidate gate"
        elif not t["passed_gates"]:
            reason[p] = " and ".join(e for e, u in (("evidence loss", f["upper_loss"]), ("activation", f["upper_activation"]))
                                     if u > target)
    rows.append({"draw": draw, "qualified": int(d["qualified"]), "policy": d["policy"] or "", "accepted": kept["accepted"] if kept else 0,
                 "images": d["images"], "accepted_share": round(kept["accepted"] / d["images"], 4) if kept else 0,
                 "evidence_loss": kept["evidence_loss"] if kept else "", "activation": kept["activation"] if kept else "",
                 "policies_with_a_passed_gate": sum(t["passed_gates"] > 0 for t in d["policies"].values()),
                 "first_failure_if_draw_failed": "" if d["qualified"] else "; ".join(f"{p}: {v}" for p, v in reason.items())})
with open(HERE / "out" / "designated_draws.csv", "w", encoding="utf-8", newline="") as stream:
    w = csv.DictWriter(stream, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
decision = json.loads((HERE / "study" / "go_decision.json").read_text(encoding="utf-8"))
result = {"designated": f"{arm}|{r}|{target}|{rule}", "stage_count": decision["qualified_draws"], "count_authors_functions": count["authors"],
          "count_frozen_orders": count["frozen"], "draws_with_a_different_policy_gate_or_count": different, "draws": plan["draws"],
          "required": plan["required"], "refitted_score_models_equal": same_scores}
first = json.loads((HERE.parent / "T4_gpt_v1_5epoch_stop" / "study" / "go_decision.json").read_text(encoding="utf-8"))
support = ("largest_repetition_of_one_component", "different_components_per_draw", "components_available")
result["draw_support_equals_first_version"] = all(first[k] == decision[k] for k in support)
result["confirmed"] = bool(result["draw_support_equals_first_version"] and decision["qualified_draws"] == count["authors"] == count["frozen"] and not different and same_scores
                           and decision["go"] == (count["authors"] >= plan["required"]))
(HERE / "out" / "check_go.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print(json.dumps(result, indent=1))
raise SystemExit(0 if result["confirmed"] else 1)
