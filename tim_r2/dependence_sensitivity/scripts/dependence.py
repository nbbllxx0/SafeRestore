"""Parts A and B: agreement of incidents within groups and between direct neighbours. Development mode, historical study."""
from pathlib import Path

import numpy as np

import carinthia_guard
from agreement import Groups, p_value, pair_types, shuffle_reference
from published import HERE, LINKS, NAMES, ROLES, SEEDS, load, write

B = 5000
MANY = 10
THRESHOLDS = {"0.98": "component_98", "0.95": "component_95"}
STRATA = {**{r: (r,) for r in ROLES}, "three roles together": ROLES}
guard = carinthia_guard.active()
pairs = guard.links_for(Path(guard.config["grouping_dir"]) / "links.csv", LINKS)
rng = np.random.default_rng(7002)
groups_out, neighbours_out = [], []


def limits(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def by_groups(head, comp, cls, positive, y):
    g = Groups(comp, cls, y)
    row = {**head, "eligible_images": len(y), "eligible_groups": len(set(comp)), "informative_groups": g.G,
           "images_in_them": int(g.keep.sum()), "group_sizes": " ".join(str(int(v)) for v in sorted(g.m, reverse=True)),
           "positive_images": int(positive[g.keep].sum()), "clean_images": int((~positive[g.keep]).sum()),
           "groups_with_both_classes": sum(len(set(positive[g.keep][comp[g.keep] == n])) > 1 for n in g.names),
           "incidents_all_eligible": int(y.sum()), "incidents_in_them": int(y[g.keep].sum())}
    fields = ("mean_group_rate", "observed_agreement", "common_reference", "excess_common", "excess_common_low",
              "excess_common_high", "known_shift_common", "shuffle_reference", "excess_shuffle", "excess_shuffle_low",
              "excess_shuffle_high", "same_group_share_of_pairs", "shuffle_range_low", "shuffle_range_high", "shuffle_p",
              "shuffle_reference_all_eligible")
    row.update(dict.fromkeys(fields))
    if not g.G:
        row["support"] = "none"
    else:
        o, p, common, shuffled = (float(v[0]) for v in g.evaluate())
        k = int(y[g.keep].sum())
        row["support"] = "no variation" if k in (0, int(g.keep.sum())) else "few groups" if g.G < MANY else "supported"
        single = len(set(positive[g.keep])) == 1
        N = np.array([[float((cls == c).sum()) for c in g.classes]])
        K = np.array([[float(y[cls == c].sum()) for c in g.classes]])
        row.update(mean_group_rate=p, observed_agreement=o, shuffle_reference=shuffled, excess_shuffle=o - shuffled,
                   same_group_share_of_pairs=float(g.same_group_share()),
                   shuffle_reference_all_eligible=float(shuffle_reference(N, K, pair_types(g.n, g.m).mean(0)[None])[0]))
        if single:
            row.update(common_reference=common, excess_common=o - common, known_shift_common=float(g.common_shift()))
        if row["support"] != "no variation":
            e_common, e_shuffle = g.bootstrap(rng, B)
            s = g.shuffles(rng, B)
            row["excess_shuffle_low"], row["excess_shuffle_high"] = limits(e_shuffle)
            row["shuffle_range_low"], row["shuffle_range_high"] = limits(s)
            row["shuffle_p"] = p_value(s, o, shuffled)
            if single:
                row["excess_common_low"], row["excess_common_high"] = limits(e_common)
    groups_out.append(row)


def by_neighbours(head, ids, role, cls, positive, y):
    at = {i: n for n, i in enumerate(ids)}
    A = np.zeros((len(ids), len(ids)))
    for a, b, c in pairs:
        if a in at and b in at and c >= float(head["threshold"]) and role[at[a]] == role[at[b]]:
            A[at[a], at[b]] = A[at[b], at[a]] = 1
    has = A.sum(1) > 0
    row = {**head, "images_with_a_neighbour": int(has.sum()), "positive_images": int(positive[has].sum()),
           "clean_images": int((~positive[has]).sum()), "incidents": int(y[has].sum())}
    row.update(dict.fromkeys(("observed_agreement", "shuffle_reference", "excess", "shuffle_range_low", "shuffle_range_high", "shuffle_p")))
    n, k = int(has.sum()), int(y[has].sum())
    row["support"] = "none" if not n else "no variation" if k in (0, n) else "computed"
    if n:
        M, z, c = A[np.ix_(has, has)], y[has].astype(float), cls[has]
        M /= M.sum(1, keepdims=True)

        def mean_agreement(Z):  # Z: outcomes in columns
            return (Z * (M @ Z) + (1 - Z) * (M @ (1 - Z))).mean(0)
        names = np.unique(c)
        w = np.zeros((1, len(names), len(names)))
        for a in range(len(names)):
            for b in range(len(names)):
                w[0, min(a, b), max(a, b)] += M[np.ix_(c == names[a], c == names[b])].sum() / n
        N = np.array([[float((c == v).sum()) for v in names]])
        K = np.array([[z[c == v].sum() for v in names]])
        o, ref = float(mean_agreement(z[:, None])[0]), float(shuffle_reference(N, K, w)[0])
        row.update(observed_agreement=o, shuffle_reference=ref, excess=o - ref)
        if row["support"] == "computed":
            Z = np.empty((n, B))
            for v in names:
                m = np.flatnonzero(c == v)
                Z[m] = rng.permuted(np.repeat(z[m][:, None], B, 1), axis=0)
            s = mean_agreement(Z)
            assert abs(s.mean() - ref) < 6 * s.std() / np.sqrt(B) + 1e-9
            row["shuffle_range_low"], row["shuffle_range_high"] = limits(s)
            row["shuffle_p"] = p_value(s, o, ref)
    neighbours_out.append(row)


for rep, seed in enumerate(SEEDS, 1):
    result, arrays = load(seed)
    chosen = result["familywise_portfolio"]
    rules = {"acquired image": ("raw_nearest", np.inf), "learned restorer": ("learned", np.inf),
             "selected portfolio rule, accepted cases": (chosen["selected_policy"], chosen["selected_threshold"])}
    for stratum, parts in STRATA.items():
        for rule, (policy, gate) in rules.items():
            a = {k: np.concatenate([arrays[r][policy][k] for r in parts]) for k in ("sample_id", "score", "positive", "deletion", "invention")}
            role = np.concatenate([np.full(len(arrays[r][policy]["score"]), r) for r in parts])
            accepted, pos = a["score"] <= gate, a["positive"]
            everyone = np.ones(len(pos), bool)
            for endpoint, images, who, y in (("evidence loss", "positive", pos, a["deletion"]), ("activation", "all", everyone, a["invention"]),
                                             ("activation", "positive", pos, a["invention"]), ("activation", "clean", ~pos, a["invention"])):
                m = accepted & who
                ids = a["sample_id"][m]
                cls = np.array([f"{r}|{int(p)}" for r, p in zip(role[m], pos[m])])
                for t, column in THRESHOLDS.items():
                    head = {"threshold": t, "repetition": rep, "role": stratum, "rule": rule, "policy": NAMES[policy],
                            "endpoint": endpoint, "images": images}
                    by_groups(head, np.array([LINKS[i][column] for i in ids], dtype=object).astype(str), cls, pos[m], y[m])
                    by_neighbours(head, ids, role[m], cls, pos[m], y[m])
    print("repetition", rep, "stored results reproduced;", NAMES[policy], flush=True)
write("dependence.csv", groups_out)
write("neighbours.csv", neighbours_out)
print(len(groups_out), len(neighbours_out))
