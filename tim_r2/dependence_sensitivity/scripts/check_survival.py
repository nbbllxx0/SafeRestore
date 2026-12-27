"""Second computation of the repeated qualification, gate by gate with the authors' counting and bound functions.

Shares only the rebuilt records with survival.py; the images that stay are derived again from the group table.
"""
import csv
import hashlib

import numpy as np

from published import ALPHA, DELTA, HERE, LINKS, NAMES, POLICIES, SEEDS, W, load

fc, upper = W.fc, W.clopper_pearson_upper
with (HERE / "out" / "survival.csv").open(encoding="utf-8", newline="") as stream:
    saved = {(r["threshold"], int(r["repetition"]), r["variant"], r["procedure"]): r for r in csv.DictReader(stream)}


def stay(ids, t, variant):
    chosen = set(ids)
    if variant in ("without development links", "without either", "without either, representatives"):
        chosen = {i for i in chosen if LINKS[i][f"component_with_development_{t}"] == "0"}
    if variant in ("without groups in both roles", "without either", "without either, representatives"):
        chosen = {i for i in chosen if LINKS[i][f"component_with_holdout_and_test_{t}"] == "0"}
    if variant in ("representatives", "without either, representatives"):
        groups = {}
        for i in chosen:
            groups.setdefault(LINKS[i][f"component_{t}"], []).append(i)
        chosen = {min(g, key=lambda i: hashlib.sha256(f"T7-representative|{i}".encode()).hexdigest()) for g in groups.values()}
    return np.array([i in chosen for i in ids])


def walk(gates, a, m, level):
    """Fixed-sequence test: the qualified gates in the order tested."""
    out = []
    for g in gates:
        e1, n1, e2, n2 = fc._counts_at_threshold(float(g), a["score"][m], a["positive"][m], a["deletion"][m], a["invention"][m])
        if upper(e1, n1, level / 2) > ALPHA or upper(e2, n2, level / 2) > ALPHA:
            break
        out.append((n2, float(g)))
    return out


compared = different = 0
for rep, seed in enumerate(SEEDS, 1):
    result, arrays = load(seed)
    hold, test = arrays["hold-out"], arrays["test"]
    ids, test_ids = hold["learned"]["sample_id"], test["learned"]["sample_id"]
    gates = {p: fc.candidate_sequence(arrays["tuning"][p]["score"], arrays["tuning"][p]["positive"], W.make_targets(ALPHA, DELTA),
                                      tuning_deletion=arrays["tuning"][p]["deletion"], tuning_invention=arrays["tuning"][p]["invention"],
                                      certification_scale=len(ids) / len(arrays["tuning"][p]["score"])) for p in POLICIES}
    pf, chosen = result["familywise_portfolio"], result["familywise_tuning_selected"]["selected_policy"]
    for t in ("98", "95"):
        for variant in sorted({k[2] for k in saved}):
            m, mt = stay(ids, t, variant), stay(test_ids, t, variant)
            per = {p: walk(gates[p], hold[p], m, DELTA / 8) for p in POLICIES}
            best = None
            for p in POLICIES:
                for n, g in per[p]:
                    if best is None or n > best[0]:
                        best = (n, p, g)
            answers = {"portfolio": best}
            for p in POLICIES:
                full = walk(gates[p], hold[p], m, DELTA)
                top = max(full, key=lambda x: x[0]) if full else None
                answers[f"single: {NAMES[p]}"] = (top[0], p, top[1]) if top else None
            answers["tuning-selected"] = answers[f"single: {NAMES[chosen]}"]
            for name, got in answers.items():
                r = saved[f"0.{t}", rep, variant, name]
                want = [r["qualified"], r["selected_policy"], int(r["holdout_accepted"]), int(r["test_accepted"]), int(r["test_loss_incidents"]),
                        int(r["test_activation_incidents"]), int(r["holdout_images"]), int(r["test_images"])]
                if got:
                    n, p, g = got
                    acc = mt & (test[p]["score"] <= g)
                    have = ["yes", NAMES[p], n, int(acc.sum()), int((acc & test[p]["deletion"]).sum()), int((acc & test[p]["invention"]).sum())]
                else:
                    have = ["no", "none", 0, 0, 0, 0]
                have += [int(m.sum()), int(mt.sum())]
                if name == "portfolio":
                    want.append(r["published_pair_qualifies"])
                    have.append("yes" if any(g == pf["selected_threshold"] for _, g in per[pf["selected_policy"]]) else "no")
                compared += 1
                different += want != have
                if want != have:
                    print("DIFFERENT", t, rep, variant, name, want, have)
print("compared", compared, "different", different)
