"""How far smaller hold-outs and their changed class mixture alone lower qualification. Development mode.

Added after the outcomes of survival.py were known, because its random subsets match the class counts of the reduced
hold-out as well as its size. The hold-out images that stay in a variant are compared with three random references:
  size            as many images, drawn from the whole hold-out without regard to class
  class           all positive images, and as many clean images as the variant keeps
  size and class  as many positive and as many clean images (the reference of survival.py, with new draws)
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
# the definitions of the recorded script, without its run
exec((HERE / "scripts" / "survival.py").read_text(encoding="utf-8").split("\nrows, size_only")[0])

rng = np.random.default_rng(7004)
with (HERE / "out" / "survival_size_only.csv").open(encoding="utf-8", newline="") as stream:
    recorded = {(r["threshold"], int(r["repetition"]), r["variant"]): float(r["random_subsets_portfolio_share"]) for r in csv.DictReader(stream)}


def draw(parts):
    """DRAWS random subsets; parts: (candidate images, number to keep)."""
    masks = np.zeros((DRAWS, len(parts[0][0])))
    for members, count in parts:
        where = np.flatnonzero(members)
        order = rng.random((DRAWS, len(where))).argsort(1)[:, :count]
        np.put_along_axis(masks, where[order], 1.0, axis=1)
    return masks


rows = []
for rep, seed in enumerate(SEEDS, 1):
    _, arrays = load(seed)
    hold = arrays["hold-out"]
    ids, positive = hold["learned"]["sample_id"], hold["learned"]["positive"]
    seqs = {p: Sequence(arrays["tuning"][p], hold[p]) for p in POLICIES}
    share = lambda masks: float((portfolio(seqs, masks)[0] >= 0).mean())
    for t in ("98", "95"):
        for variant, steps in VARIANTS.items():
            if not steps:
                continue
            k = kept(ids, t, steps)
            pos, clean = int((k & positive).sum()), int((k & ~positive).sum())
            both = share(draw([(positive, pos), (~positive, clean)]))
            # two independent samples of DRAWS subsets: within 5 standard errors of each other
            p = (both + recorded[f"0.{t}", rep, variant]) / 2
            assert abs(both - recorded[f"0.{t}", rep, variant]) <= 5 * (2 * p * (1 - p) / DRAWS) ** 0.5 + 1e-12
            rows.append({"threshold": f"0.{t}", "repetition": rep, "variant": variant, "holdout_images": pos + clean, "holdout_clean": clean,
                         "portfolio_qualifies": "yes" if share(k[None, :].astype(float)) else "no",
                         "random_size_share": share(draw([(np.ones(len(k), bool), pos + clean)])),
                         "random_class_share": share(draw([(positive, int(positive.sum())), (~positive, clean)])),
                         "random_size_and_class_share": both})
    print("repetition", rep, "done", flush=True)
write("survival_random_subsets.csv", rows)
