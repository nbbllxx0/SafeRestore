"""Part D: synthetic populations with known expectations. No image data; only the group sizes in structure/ are read."""
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from agreement import Groups, pair_types

HERE = Path(__file__).resolve().parents[1]
RUNS, B = 2000, 500
rng = np.random.default_rng(7001)


def read(name):
    with (HERE / "structure" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


hist = {r["role"]: [int(x) for x in r["sizes"].split()] for r in read("role_component_sizes.csv") if r["threshold"] == "0.95"}
three = sorted((v for v in Counter(r["component_95"] for r in read("role_links.csv")).values() if v > 1), reverse=True)
SIZES = {"hold-out at 0.95": hist["hold-out"], "test at 0.95": hist["test"], "three roles at 0.95": three,
         "200 groups of 2 to 10": np.random.default_rng(7000).integers(2, 11, 200)}


def shared(p, rho, m):
    """Each member takes the group's draw with probability sqrt(rho), else its own: rate p, pair correlation rho."""
    follow = rng.binomial(m, np.sqrt(rho))
    return follow * (rng.random(len(m)) < p) + rng.binomial(m - follow, p)


def beta(mean, var, m):
    s = mean * (1 - mean) / var - 1
    return rng.binomial(m, rng.beta(mean * s, (1 - mean) * s, len(m)))


DIFFER = "probabilities differ between groups, independent within"
CASES = [("one probability, independent", 0.1, 0.0, lambda m: rng.binomial(m, 0.1)),
         ("one probability, independent", 0.3, 0.0, lambda m: rng.binomial(m, 0.3)),
         ("one probability, independent", 0.5, 0.0, lambda m: rng.binomial(m, 0.5)),
         (DIFFER, 0.3, 0.03, lambda m: beta(0.3, 0.03, m)),
         (DIFFER, 0.1, 0.01, lambda m: beta(0.1, 0.01, m)),
         ("one probability, shared draw (correlation 1/7)", 0.3, 0.03, lambda m: shared(0.3, 1 / 7, m)),
         ("one probability, shared draw (correlation 0.4)", 0.3, 0.084, lambda m: shared(0.3, 0.4, m))]
NAMES = {"common": "common probability", "shuffle": "class-preserving shuffle"}
out = []


def run(name, size_name, m, mu, cov, refs, make):
    """refs: reference -> (population excess, exact expectation of the estimate)."""
    got, cover, reject = {r: [] for r in refs}, Counter(), Counter()
    for _ in range(RUNS):
        g = make()
        o, _, common, shuffled = g.evaluate()
        now = {"common": (o - common)[0], "shuffle": (o - shuffled)[0]}
        boot = dict(zip(NAMES, g.bootstrap(rng, B)))
        for r, (target, _) in refs.items():
            got[r].append(now[r])
            lo, hi = np.percentile(boot[r], [2.5, 97.5])
            cover[r] += lo - 1e-12 <= target <= hi + 1e-12
            reject[r] += lo > 1e-12 or hi < -1e-12
    for r, (target, expected) in refs.items():
        x = np.array(got[r])
        se = x.std(ddof=1) / np.sqrt(RUNS)
        out.append([name, size_name, len(m), int(m.sum()), mu, cov, round(target, 5), NAMES[r], round(x.mean(), 5),
                    round(expected, 5), round(se, 6), "yes" if abs(x.mean() - expected) <= 4 * se else "NO",
                    round(cover[r] / RUNS, 3), round(reject[r] / RUNS, 3)])
        print(*out[-1], sep=" | ", flush=True)


for size_name, m in SIZES.items():
    m = np.array(m)
    G, N = len(m), m.sum()
    f = (m * (m - 1)).sum() / (N * (N - 1))  # share of pairs that lie within one group
    for name, mu, V, draw in CASES:
        var_mean = (G * V + ((mu * (1 - mu) - V) / m).sum()) / G ** 2  # variance of the mean group rate
        run(name, size_name, m, mu, V, {"common": (2 * V, 2 * V - 2 * var_mean), "shuffle": (2 * V, 2 * V * (1 - f))},
            lambda: Groups.from_counts(m[:, None], draw(m)[:, None]))
    # Two mask classes: of four groups in turn, two are positive, one is clean, one is half and half.
    kind = np.arange(G) % 4
    clean = np.where(kind == 1, m, np.where(kind == 3, m // 2, 0))
    n = np.stack([m - clean, clean], 1)
    q = np.array([0.4, 0.05])
    w = pair_types(n.astype(float), m.astype(float))
    s = q ** 2 + (1 - q) ** 2
    observed = (w[:, 0, 0] * s[0] + w[:, 1, 1] * s[1] + w[:, 0, 1] * (q.prod() + (1 - q).prod())).mean()
    mean = ((n @ q) / m).mean()
    var_mean = ((n @ (q * (1 - q))) / m ** 2).sum() / G ** 2
    limit = observed - (mean ** 2 + (1 - mean) ** 2)
    run("two mask classes, independent", size_name, m, "0.4 / 0.05", 0,
        {"common": (limit, limit - 2 * var_mean), "shuffle": (0, 0.0)}, lambda: Groups.from_counts(n, rng.binomial(n, q)))
    rho = 0.4
    extra = (w[:, 0, 0] * 2 * rho * q[0] * (1 - q[0])).mean()
    n0 = n[:, 0]
    within = (n0 * (n0 - 1)).sum() / (n0.sum() * (n0.sum() - 1))
    expected = extra - w[:, 0, 0].mean() * within * 2 * rho * q[0] * (1 - q[0])
    run("two mask classes, shared draw among positives (correlation 0.4)", size_name, m, "0.4 / 0.05", rho * q[0] * (1 - q[0]),
        {"shuffle": (extra, expected)},
        lambda: Groups.from_counts(n, np.stack([shared(q[0], rho, n0), rng.binomial(n[:, 1], q[1])], 1)))

with (HERE / "out" / "synthetic_checks.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["population", "group_sizes", "groups", "observations", "incident_probability", "variance_or_pair_covariance",
                     "population_excess", "reference", "mean_excess", "exact_expectation", "monte_carlo_se", "within_4_se",
                     "interval_covers_population_excess", "interval_excludes_zero"])
    writer.writerows(out)
print("rows", len(out), "outside 4 standard errors", sum(r[11] == "NO" for r in out))
