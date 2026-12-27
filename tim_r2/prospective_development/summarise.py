"""Descriptive tables, made after the decision from files already written. Opens no image and no mask."""
import csv
import hashlib
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS, OUT = HERE.parent, HERE / "out"
DEVELOPMENT = ("training", "checkpoint_selection", "score_fitting", "tuning", "preview_source")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def share(a, b):
    return round(a / b, 4) if b else "undefined"


settings = load(TASKS / "T3_gpt" / "configuration.json")["settings"]
incidents, training, constant = [], [], []
go = load(HERE / "study" / "go_decision.json")
for r in range(1, 6):
    folder = HERE / "study" / f"repetition_{r}"
    fit = load(folder / "fit.json")
    detector = fit["history"]["detector"]
    best = max(detector, key=lambda e: e["validation_dice"])["epoch"]
    for d, s in zip(detector, fit["history"]["restorer"]):
        training.append({"repetition": r, "epoch": d["epoch"], "detector_loss": round(d["loss"], 4),
                         "checkpoint_dice": round(d["validation_dice"], 4), "highest_dice": int(d["epoch"] == best),
                         "epoch_kept": best, "kept_after_fifth": int(best > 5),
                         "restorer_loss": round(s["loss"], 5), "pixel_threshold": round(fit["pixel_threshold"], 4)})
    scores = load(folder / "scores.json")
    for arm, spec in settings["arms"].items():
        constant += [f"{arm}|{r}|{a}|{e}" for a, m in scores[arm].items() for e, v in m.items() if "constant" in v]
        for role in DEVELOPMENT[2:]:
            rows = read(folder / f"{role}_{arm}.csv")
            for a in spec["actions"]:
                local = [x for x in rows if x["action"] == a]
                positive = [x for x in local if x["has_defect"] == "1"]
                clean = [x for x in local if x["has_defect"] == "0"]
                loss, act = sum(int(x["evidence_loss"]) for x in positive), sum(int(x["activation"]) for x in local)
                incidents.append({"arm": arm, "repetition": r, "role": role, "action": a, "images": len(local),
                                  "defective": len(positive), "clean": len(clean), "evidence_loss": loss,
                                  "evidence_loss_rate": share(loss, len(positive)), "activation": act,
                                  "activation_rate": share(act, len(local)),
                                  "activation_on_clean": sum(int(x["activation"]) for x in clean)})
write("training.csv", training)
write("incidents.csv", incidents)

preview, wide = read(HERE / "study" / "preview.csv"), []
assert len(preview) == 120
for arm in settings["arms"]:
    for r in range(1, 6):
        for t in settings["targets"]:
            cells = {x["rule"]: x for x in preview if (x["arm"], int(x["repetition"]), float(x["target"])) == (arm, r, t)}
            row = {"arm": arm, "repetition": r, "target": t}
            for rule in settings["rules"]:
                row[f"{rule}_qualified_of_200"] = int(cells[rule]["qualified_draws"])
                row[f"{rule}_mean_accepted"] = float(cells[rule]["mean_accepted_share_failures_as_zero"])
            wide.append(row)
write("preview_by_cell.csv", wide)

# both versions side by side; no test, no average over versions
first = {tuple(x[k] for k in ("arm", "repetition", "target", "rule")): x
         for x in read(HERE.parent / "T4_gpt_v1_5epoch_stop" / "study" / "preview.csv")}
assert len(first) == 120
write("both_versions.csv", [{**{k: x[k] for k in ("arm", "repetition", "target", "rule")},
                             **{f"{n}_{k}": y[c] for k, c in (("qualified_of_200", "qualified_draws"),
                                                              ("mean_accepted", "mean_accepted_share_failures_as_zero"))
                                for n, y in (("first", first[tuple(x[k] for k in ("arm", "repetition", "target", "rule"))]), ("second", x))}}
                            for x in preview])
draws = read(OUT / "designated_draws.csv")
good, bad = [d for d in draws if d["qualified"] == "1"], [d for d in draws if d["qualified"] == "0"]
reasons = Counter(tuple(part.split(": ")) for d in bad for part in d["first_failure_if_draw_failed"].split("; "))
if bad:
    write("designated_failures.csv", [{"policy": p, "first_failed_on": e, "draws": n, "failed_draws": len(bad)}
                                      for (p, e), n in sorted(reasons.items())])

if go["go"]:  # the final fits on the real tuning images
    frozen, rows = load(HERE / "study" / "frozen_decisions.json"), []
    assert len(frozen) == 20
    for cell, f in frozen.items():
        arm, r, t = cell.split("|")
        rows.append({"arm": arm, "repetition": r, "target": t, "tuning_selected_policy": f["tuning_selected"],
                     **{f"candidate_gates_{p}": len(f["orders"][p]) if p in f["orders"] else "" for p in next(iter(frozen.values()))["orders"]}})
    write("final_fits.csv", rows)
    listed = load(HERE / "study" / "fitted_artifacts.json")["files"]
    wrong = [n for n, d in listed.items() if hashlib.sha256((HERE / "study" / n).read_bytes()).hexdigest() != d]
    fits = {"listed_files": len(listed), "programs_among_them": sum(n.endswith(".py") for n in listed), "do_not_verify": wrong}
else:
    fits = None

# every image identifier that the guard noted while the stages ran, against the reserved ones
role = {r["sample_id"]: r["role"] for r in load(TASKS / "T3_gpt" / "role_manifest.json")["records"]}
development = {i for i, x in role.items() if x in DEVELOPMENT}
every = {r["sample_id"] for r in read(TASKS / "T2_gpt" / "components.csv")}
reserved = {r["sample_id"] for r in read(TASKS / "T2_gpt" / "role_history.csv") if r["reserved"] == "1"}
name32, traces = re.compile(r"[0-9a-f]{32}"), {}
for name, path in (("train", TASKS / "T3_gpt" / "logs" / "train.trace"), ("preview", TASKS / "T3_gpt" / "logs" / "preview.trace"),
                   ("freeze", TASKS / "T3_gpt" / "logs" / "freeze.trace"),
                   ("count_masks", HERE / "logs" / "count_masks.trace")):
    text = path.read_text(encoding="utf-8")
    seen, events = set(name32.findall(text)) & every, [json.loads(x) for x in text.splitlines()]
    denied = Counter(e["what"].split(":")[0] + ": " + e["what"].replace("\\", "/").split("/")[-1] for e in events if e["event"] == "denied")
    traces[name] = {"events": dict(Counter(e["event"] for e in events)), "image_identifiers_named": len(seen),
                    "reserved_among_them": len(seen & reserved), "outside_development_roles": len(seen - development),
                    "authorised": sorted({e["what"] for e in events if e["event"] == "authorised"}), "denied": dict(denied)}
noted = set()
for note in (HERE / "study").rglob("*.guard.json"):
    noted |= set(name32.findall(note.read_text(encoding="utf-8"))) & every
state = [e["state"] for e in load(TASKS / "T13" / "state" / "state_log.json")]
accepted = [float(d["accepted_share"]) for d in good]
only_after_go = (HERE / "study" / "frozen_decisions.json", HERE / "study" / "fitted_artifacts.json",
                 TASKS / "T3_gpt" / "approvals" / "qualification_open.request.json", TASKS / "T5_gpt" / "study")
summary = {"verdict": "go" if go["go"] else "no go", "designated_qualified": go["qualified_draws"], "required": go["required"],
           "first_version_designated_qualified": load(HERE.parent / "T4_gpt_v1_5epoch_stop" / "study" / "go_decision.json")["qualified_draws"],
           "designated_policies_kept": dict(Counter(d["policy"] for d in good)),
           "accepted_share_in_qualified_draws": accepted and {"lowest": min(accepted), "median": st.median(accepted), "highest": max(accepted)},
           "constant_score_models": constant, "fitted_files": fits, "reserved_identifiers": len(reserved), "access": traces,
           "identifiers_in_notes_of_fitted_files": len(noted), "reserved_in_notes": len(noted & reserved),
           "study_state": state[-1], "steps_taken": state,
           "files_that_only_a_go_may_produce": [str(p) for p in only_after_go if p.exists()]}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
