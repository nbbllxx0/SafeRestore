"""Pair agreement within groups, its two references, bootstrap and shuffles. See SPECIFICATION.md, part A."""
import numpy as np


class Groups:
    """Informative groups of one stratum: n observations and k incidents, one row per group, one column per shuffle class."""

    def __init__(self, group, cls, y):
        group, cls, y = np.asarray(group), np.asarray(cls), np.asarray(y).astype(int)
        names, g = np.unique(group, return_inverse=True)
        self.keep = keep = np.bincount(g, minlength=len(names))[g] >= 2
        self.names, g = np.unique(group[keep], return_inverse=True)
        self.classes, c = np.unique(cls[keep], return_inverse=True)
        G, S = len(self.names), len(self.classes)
        self.n = np.bincount(g * S + c, minlength=G * S).reshape(G, S).astype(float)
        self.k = np.bincount(g * S + c, weights=y[keep], minlength=G * S).reshape(G, S)
        self._prepare()

    @classmethod
    def from_counts(cls, n, k):
        self = cls.__new__(cls)
        self.n, self.k = np.asarray(n, float), np.asarray(k, float)
        self._prepare()
        return self

    def _prepare(self):
        n, S = self.n, self.n.shape[1]
        self.G, self.m = len(n), n.sum(1)
        self.a = agreement(self.k.sum(1), self.m)
        self.p = self.k.sum(1) / self.m
        self.w = pair_types(n, self.m)

    def evaluate(self, W=None):
        """Observed agreement, p, common reference, shuffle reference, for group multiplicities W (B x G)."""
        W = np.ones((1, self.G)) if W is None else np.asarray(W, float)
        T = W.sum(1)
        w = np.einsum("bg,gxy->bxy", W, self.w) / T[:, None, None]
        p = W @ self.p / T
        return W @ self.a / T, p, p ** 2 + (1 - p) ** 2, shuffle_reference(W @ self.n, W @ self.k, w)

    def common_shift(self):
        """Expected (observed - common reference) under independence with one probability, at the estimated p."""
        p = self.p.mean()
        return -2 * p * (1 - p) * (1 / self.m).sum() / self.G ** 2

    def same_group_share(self):
        N = self.m.sum()
        return (self.m * (self.m - 1)).sum() / (N * (N - 1))

    def bootstrap(self, rng, B):
        """Excess over both references in B samples of whole groups; every quantity is recomputed."""
        o, _, common, shuffled = self.evaluate(rng.multinomial(self.G, np.full(self.G, 1 / self.G), size=B))
        return o - common, o - shuffled

    def shuffles(self, rng, B):
        """Mean agreement after shuffling incidents within each class; membership and class composition stay."""
        k = np.zeros((B, self.G))
        for c in range(self.n.shape[1]):
            k += rng.multivariate_hypergeometric(self.n[:, c].astype(int), int(round(self.k[:, c].sum())), size=B)
        return agreement(k, self.m).mean(1)


def agreement(k, m):
    return (k * (k - 1) + (m - k) * (m - k - 1)) / (m * (m - 1))


def pair_types(n, m):
    """Share of each group's pairs by class of the two members, upper triangle."""
    S = n.shape[1]
    w = np.zeros((len(n), S, S))
    for a in range(S):
        w[:, a, a] = n[:, a] * (n[:, a] - 1) / (m * (m - 1))
        for b in range(a + 1, S):
            w[:, a, b] = 2 * n[:, a] * n[:, b] / (m * (m - 1))
    return w


def shuffle_reference(N, K, w):
    """Exact mean agreement under shuffling within classes. N, K: B x S; w: B x S x S mean share of pair types."""
    S = N.shape[1]
    out = np.zeros(len(N))
    for a in range(S):
        with np.errstate(divide="ignore", invalid="ignore"):
            same = agreement(K[:, a], N[:, a])
        out += np.where(w[:, a, a] > 0, w[:, a, a] * np.nan_to_num(same), 0)
        for b in range(a + 1, S):
            qa, qb = K[:, a] / np.maximum(N[:, a], 1), K[:, b] / np.maximum(N[:, b], 1)
            out += w[:, a, b] * (qa * qb + (1 - qa) * (1 - qb))
    return out


def p_value(sample, observed, centre):
    d = abs(observed - centre) - 1e-12
    return (1 + int((np.abs(sample - centre) >= d).sum())) / (1 + len(sample))
