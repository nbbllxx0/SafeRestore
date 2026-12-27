"""All decisions of the study from observations of the qualification images, and the lock around them."""
from __future__ import annotations

import numpy as np

import procedures as pr
from common import StudyStop, cell_name, cells_of
from scoring import targets_for

SENSITIVITY = "s95"
COLUMNS = (("positive", "positive"), ("deletion", "evidence_loss"), ("invention", "activation"))


def frozen_tuning(entry):
    """Tuning arrays back from the frozen file."""
    return {p: {"score": np.asarray(a["score"], dtype=np.float64),
                **{k: np.asarray(a[k], dtype=bool) for k in pr.KEYS[1:]}} for p, a in entry["tuning"].items()}


def pick(arrays, names, chosen):
    place = {i: k for k, i in enumerate(names)}
    index = np.array([place[i] for i in chosen])
    return {p: {k: v[index] for k, v in a.items()} for p, a in arrays.items()}


def main_decisions(settings, observed, names, frozen, representatives):
    """``observed``: {cell: policy arrays over ``names``}. Six rules per cell on the 0.98 representatives."""
    out = {}
    for arm, r, target in cells_of(settings):
        cell, targets = cell_name(arm, r, target), targets_for(settings, target)
        entry, sample = frozen[cell], pick(observed[cell], names, representatives)
        tuning = frozen_tuning(entry)
        for rule in pr.RULES:
            out[cell_name(cell, rule)] = pr.decide(rule, tuning, entry, sample, targets, settings["fallback_gates"])
    return out


def sensitivity_decisions(settings, observed, names, frozen, representatives_095):
    """The same rules on one image per surviving 0.95 component, with the gate orders of the main study."""
    out, minimum = {}, settings["sensitivity"]["minimum"]
    supported = len(representatives_095) >= minimum["eligible_qualification"] \
        and len(settings["sensitivity"]["components"]["eligible_test"]) >= minimum["eligible_test"]
    for arm, r, target in cells_of(settings):
        cell, targets = cell_name(arm, r, target), targets_for(settings, target)
        sample = pick(observed[cell], names, representatives_095)
        for rule in pr.RULES:
            d = pr.decide_frozen(rule, frozen[cell], sample, targets, settings["fallback_gates"])
            d["feasible"] = bool(supported and pr.gate_can_pass(d, target))
            if not d["feasible"]:  # missing support, not a failed rule
                d.update(qualified=False, policy=None, gate=None)
            out[cell_name(SENSITIVITY, cell, rule)] = d
    return out


def lock(evaluation, main, main_digest, sensitivity, orders_digest):
    """The locked file. Refused if the 0.95 analysis touched a main decision or a planned cell is missing."""
    if pr.digest(main) != main_digest:
        raise StudyStop("a main decision changed after it was made")
    if any(not k.startswith(SENSITIVITY + "|") for k in sensitivity) or set(main) & set(sensitivity):
        raise StudyStop("the 0.95 analysis may write its own cells only")
    references, rules = evaluation["test"]["references"], {**main, **sensitivity}
    if set(rules) | set(references) != set(evaluation["test"]["cells"]) or set(rules) & set(references):
        raise StudyStop("the decisions do not cover the planned cells exactly")
    cells = {k: "evaluate" if d["qualified"] else "not_qualified" for k, d in rules.items()}
    return {"cells": {**cells, **{k: "evaluate" for k in references}}, "main_sha256": main_digest,
            "gate_orders_sha256": orders_digest, "main": main, "sensitivity": sensitivity}


def all_decisions(settings, evaluation, observed, names, frozen, representatives, representatives_095):
    main = main_decisions(settings, observed, names, frozen, representatives)
    fixed = pr.digest(main)
    sensitivity = sensitivity_decisions(settings, observed, names, frozen, representatives_095)
    return lock(evaluation, main, fixed, sensitivity, pr.digest({c: e["orders"] for c, e in frozen.items()}))


def observation_lines(cell, names, arrays):
    """Lines of the qualification table: every image and policy of one cell."""
    for policy in sorted(arrays):
        a = arrays[policy]
        for k, i in enumerate(names):
            yield (f"{i},{cell_name(cell, policy)},{int(a['deletion'][k])},{int(a['invention'][k])},"
                   f"{int(a['positive'][k])},{float(a['score'][k])!r},{int(a['action'][k])}\n")


def arrays_from_table(rows):
    """{cell: policy arrays} and the image names, back from the qualification table."""
    grouped, names, out = {}, None, {}
    for row in rows:
        grouped.setdefault(tuple(row["cell"].rsplit("|", 1)), []).append(row)
    for (cell, policy), local in grouped.items():
        here = [r["sample_id"] for r in local]
        names = names or here
        if here != names:
            raise StudyStop("the cells of the table list different images")
        out.setdefault(cell, {})[policy] = {
            "score": np.array([float(r["score"]) for r in local]), "action": np.array([int(r["action"]) for r in local]),
            **{k: np.array([r[c] == "1" for r in local]) for k, c in COLUMNS}}
    return out, names
