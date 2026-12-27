"""Numbers that follow from the frozen rules alone: exact interval coverage and the counts that decide a verdict."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "code"))
import claims  # noqa: E402
import procedures as pr  # noqa: E402

N = 390
GRID = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.45)


def coverage(p10, p01, images=N):
    """Exact probabilities over all counts: interval covers; verdict gain; verdict loss."""
    k = np.arange(images + 1)
    tail = claims.LEVEL / 4
    low, high = (np.array([f(e, images, tail) for e in k]) for f in (claims.lower, claims.upper))
    joint = binom.pmf(k, images, p10)[:, None] * binom.pmf(k[None], (images - k)[:, None], p01 / (1 - p10))
    left, right = low[:, None] - high[None], high[:, None] - low[None]
    n = k[:, None] + k[None]
    p = np.where(n > 0, np.minimum(1, 2 * binom.cdf(np.minimum(k[:, None], k[None]), n, 0.5)), 1.0)
    difference = p10 - p01
    return (float(joint[(left <= difference) & (difference <= right)].sum()),
            float(joint[(left > 0) & (p < claims.LEVEL)].sum()), float(joint[(right < 0) & (p < claims.LEVEL)].sum()))


def smallest_gain(adverse, images=N):
    """Fewest favourable pairs that give a gain with this number of adverse ones."""
    for favourable in range(1, images - adverse + 1):
        first = [1] * favourable + [0] * (images - favourable)
        second = [0] * favourable + [1] * adverse + [0] * (images - favourable - adverse)
        if claims.primary_contrast(first, second, True, True)["verdict"] == "gain":
            return favourable
    return None


def main():
    with (HERE / "out" / "interval_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["p10", "p01", "difference", "interval_covers", "verdict_gain", "verdict_loss"])
        rows = [[a, b, round(a - b, 4), *coverage(a, b)] for a in GRID for b in GRID if a + b <= 1]
        w.writerows([*r[:3], *(f"{x:.6f}" for x in r[3:])] for r in rows)
    numbers = {
        "test_images": N, "grid_points": len(rows), "smallest_coverage": round(min(r[3] for r in rows), 6),
        "largest_false_gain_probability": round(max(r[4] for r in rows if r[0] <= r[1]), 6),
        "largest_false_loss_probability": round(max(r[5] for r in rows if r[0] >= r[1]), 6),
        "favourable_pairs_needed_for_a_gain": {f"with {a} adverse": smallest_gain(a) for a in (0, 5, 10)},
        "p_value_for_4_favourable_0_adverse": claims.primary_contrast([1] * 4 + [0] * 386, [0] * 390, True, True)["p_value"],
        "smallest_incident_free_sample": {f"target {t:.2f}, {name}": pr.smallest_clean_sample(t, 0.10 / m) for t in (0.15, 0.10)
                                          for m, name in ((8, "eight policies"), (6, "six policies"), (1, "one policy"))},
        "with_150_accepted_at_0.15": {
            "most_incidents_for_support": max(e for e in range(150) if claims.upper(e, 150) <= 0.15),
            "fewest_incidents_for_contradiction": min(e for e in range(150) if claims.lower(e, 150) > 0.15)},
        "upper_95_limit_with_4_clean_images_without_incident": round(claims.upper(0, 4), 3)}
    (HERE / "out" / "design_numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    print(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
