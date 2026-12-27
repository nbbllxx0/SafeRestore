"""Added after the first results: does the frozen matching reach the exact optimum of the specification?

components.match adds 1e-9 per limit to each IoU before it maximises. In theory this can overturn a real difference in
total IoU smaller than the bonus. Here the optimum (largest total IoU, then most pairs at the two limits) is found in
rational arithmetic, and the assignment the frozen routine chose is compared with it on every positive image.
Guarded, historical. Writes out/raw_exact_matching.csv and out/exact_matching.json.
"""
import csv
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from components import IOU_LIMITS, label, match

HERE = Path(__file__).resolve().parent
KEY = ["domain", "repetition", "role", "sample_id", "action"]
NAMES = ["competing", "total_not_optimal", "ties_not_optimal", "iou50", "iou25"]
ROLES = {"carinthia_s": ("detector_val", "calibration", "test", "shift_test"),
         "kolektor_sdd2": ("detector_val", "calibration", "test")}
ZERO = (Fraction(0), 0)


def pair_values(inter, m_area, p_area):
    """Exact (IoU, limits reached) of every pair that shares a pixel."""
    out = {}
    for i, j in zip(*(x.tolist() for x in np.nonzero(inter))):
        n = int(inter[i, j])
        iou = Fraction(n, int(m_area[i]) + int(p_area[j]) - n)
        out[i, j] = iou, sum(iou >= Fraction(x) for x in IOU_LIMITS)
    return out


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def blocks(pairs):
    """Pairs split into groups that share no component."""
    groups = []
    for i, j in pairs:
        rows, columns, members, rest = {i}, {j}, [(i, j)], []
        for g in groups:
            if i in g[0] or j in g[1]:
                rows, columns, members = rows | g[0], columns | g[1], members + g[2]
            else:
                rest.append(g)
        groups = rest + [(rows, columns, members)]
    return groups


def optimum(pairs):
    """Lexicographic maximum of (total IoU, limits reached) over all one-to-one matchings, by exact enumeration."""
    total = ZERO
    for rows, columns, members in blocks(pairs):
        if len(rows) == 1 or len(columns) == 1:
            total = add(total, max(pairs[x] for x in members))
            continue
        side = 0 if len(rows) <= len(columns) else 1  # the state records which components of the smaller side are taken
        bit = {c: 1 << n for n, c in enumerate(sorted((rows, columns)[side]))}
        best = {0: ZERO}
        for other in sorted((rows, columns)[1 - side]):
            new = dict(best)
            for x in members:
                if x[1 - side] == other:
                    for used, value in best.items():
                        if not used & bit[x[side]]:
                            state, candidate = used | bit[x[side]], add(value, pairs[x])
                            if candidate > new.get(state, (-1, 0)):
                                new[state] = candidate
            best = new
        total = add(total, max(best.values()))
    return total


def certify(inter, m_area, p_area):
    """Compare the assignment of components.match with the exact optimum."""
    iou = inter / (m_area[:, None] + p_area[None, :] - inter)
    bonus = sum((iou >= limit).astype(float) for limit in IOU_LIMITS) * 1e-9
    rows, columns = linear_sum_assignment(iou + bonus, maximize=True)
    frozen = match(iou)
    assert np.array_equal(frozen[rows], iou[rows, columns])
    pairs, chosen = pair_values(inter, m_area, p_area), ZERO
    for x in zip(rows.tolist(), columns.tolist()):
        chosen = add(chosen, pairs.get(x, ZERO))
    best = optimum(pairs)
    several = any(len(r) > 1 and len(c) > 1 for r, c, _ in blocks(pairs))
    return [int(several), int(chosen[0] != best[0]), int(chosen != best), int((frozen >= 0.5).sum()), int((frozen >= 0.25).sum())]


def compute():
    sys.path[:0] = [str(HERE / "private" / "project" / "tim_rr" / "wp5")]
    import torch

    import carinthia_guard
    import wp5_eval as E

    device, seen = torch.device("cuda"), set()
    with (HERE / "out" / "raw_exact_matching.csv").open("w", newline="", encoding="utf-8") as h, torch.no_grad():
        w = csv.writer(h)
        w.writerow(KEY + ["true_positive", "calls", "predicted"] + NAMES)
        for domain, seed in ((d, s) for d in ROLES for s in (201, 203, 207, 211, 223)):
            detector, restorer, threshold = E.load_models(domain, seed, device)[:3]
            for role in ROLES[domain]:
                for batch in E.make_loader(domain, role, seed):
                    high, mask, ids = batch["image"].to(device), batch["mask"].bool().numpy()[:, 0], batch["sample_id"]
                    if domain == "carinthia_s":
                        seen.update(ids)
                    low, bicubic, _ = E.degrade_family_batch(high, ids, split=role, corruption_key="v4corr:eval", family="nominal")
                    images = E.restore_methods(low, tuple(high.shape[-2:]))
                    images["learned"] = restorer(bicubic)
                    for action, image in images.items():
                        call = (torch.sigmoid(detector(image)) >= threshold).cpu().numpy()[:, 0]
                        for i, sample in enumerate(ids):
                            if not mask[i].any():
                                continue
                            (ml, mn), (pl, pn) = label(mask[i]), label(call[i])
                            joint = np.bincount(ml.ravel().astype(np.int64) * (pn + 1) + pl.ravel(),
                                                minlength=(mn + 1) * (pn + 1)).reshape(mn + 1, pn + 1)
                            inter = joint[1:, 1:]
                            result = certify(inter, joint.sum(1)[1:], joint.sum(0)[1:]) if pn else [0] * len(NAMES)
                            w.writerow([domain, seed, role, sample, action, int(inter.sum()), int(call[i].sum()), pn] + result)
            print(domain, seed, flush=True)
    carinthia_guard.active().check_output("development", seen)


def compare():
    import pandas as pd

    new = pd.read_csv(HERE / "out" / "raw_exact_matching.csv", dtype={"sample_id": str})
    old = pd.read_csv(HERE / "out" / "raw_images.csv", dtype={"sample_id": str})
    old = old[(old.mask_pixels > 0) & (old.action != "reference")]
    both = new.merge(old, on=KEY, suffixes=("", "_main"), validate="one_to_one")
    assert len(both) == len(new) == len(old)
    out = {}
    for d, g in both.groupby("domain"):
        differs = (g.true_positive != g.true_positive_main) | (g.calls != g.calls_main) | (g.predicted != g.predicted_main)
        out[d] = {"evaluations": len(g), "with_competing_pairs": int(g.competing.sum()),
                  "frozen_total_iou_not_the_exact_maximum": int(g.total_not_optimal.sum()),
                  "frozen_tie_rule_not_the_exact_maximum": int(g.ties_not_optimal.sum()),
                  "calls_or_components_different_from_main_run": int(differs.sum()),
                  "pairs_at_limits_different_from_main_run": int(((g.iou50 != g.iou50_main) | (g.iou25 != g.iou25_main)).sum())}
    (HERE / "out" / "exact_matching.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    compute()
    compare()
