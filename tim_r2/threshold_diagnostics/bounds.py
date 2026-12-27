"""Exact one-sided binomial (Clopper-Pearson) limits."""
from scipy.stats import beta


def upper(e, n, gamma):
    return 1.0 if n == 0 or e >= n else float(beta.ppf(1 - gamma, e + 1, n - e))


def smallest_n(e, gamma, alpha):
    n = e + 1
    while upper(e, n, gamma) > alpha:
        n += 1
    return n
