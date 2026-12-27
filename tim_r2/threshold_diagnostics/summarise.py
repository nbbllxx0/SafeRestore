"""Tables of the specification, from the raw counts alone (guarded, historical)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from bounds import smallest_n, upper
from components import first_incident_count, passes

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ACTIONS = ["raw_nearest", "bilinear", "bicubic", "smooth_bicubic", "unsharp_bicubic", "learned"]
FLOORS = range(5, 55, 5)
PRIMARY = "qualification+test"
RESAMPLES = 2000
LIMIT, MIN_IMAGES = 0.95, 20
CRITERIA = {"localised": "retained", "any_overlap": "overlapped", "iou_0.50": "iou50", "iou_0.25": "iou25"}
COUNTS = ["annotated", "predicted", "overlapped", "retained", "iou50", "iou25", "largest_area"]

images = pd.read_csv(OUT / "raw_images.csv", dtype={"sample_id": str})
ann = pd.read_csv(OUT / "raw_annotated_components.csv", dtype={"sample_id": str})
pred = pd.read_csv(OUT / "raw_predicted_components.csv", dtype={"sample_id": str})
for t in (images, ann, pred):
    t["population"] = t["role"].map({"calibration": PRIMARY, "test": PRIMARY,
                                     "detector_val": "detector validation", "shift_test": "rare-class shift"})
positive = images[(images.mask_pixels > 0) & (images.action != "reference")].copy()
positive[COUNTS] = positive[COUNTS].astype(int)
summary = {}


def save(rows, name, digits="%.6g"):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / name, index=False, float_format=digits)
    return frame


def exact(k, n):
    """Two-sided 95% Clopper-Pearson interval."""
    if n == 0:
        return np.nan, np.nan
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def interval(num, den, sample):
    """Percentile interval of sum(num)/sum(den); images are resampled with all their rows."""
    codes = pd.factorize(sample)[0]
    n = codes.max() + 1
    a, b = np.bincount(codes, num, n), np.bincount(codes, den, n)
    weights = np.random.default_rng(8).multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
    top, bottom = weights @ a, weights @ b
    ok = bottom > 0
    return np.quantile(top[ok] / bottom[ok], [0.025, 0.975]) if ok.any() else (np.nan, np.nan)


def by_action(frame):
    for action in ACTIONS + ["all six"]:
        yield action, frame if action == "all six" else frame[frame.action == action]


# ---------------------------------------------------------------- quartiles, from masks alone
once = (ann.action == "raw_nearest") & (ann.repetition == 201)
cuts = {d: np.quantile(g.area, [0.25, 0.5, 0.75]) for d, g in ann[once & (ann.population == PRIMARY)].groupby("domain")}
summary["quartile_cut_points_pixels"] = {d: c.tolist() for d, c in cuts.items()}
for t, column in ((positive, "largest_area"), (ann, "area")):
    t["quartile"] = 0
    for d, c in cuts.items():
        here = t.domain == d
        t.loc[here, "quartile"] = 1 + np.searchsorted(c, t.loc[here, column], side="left")


# ---------------------------------------------------------------- recall floor against retention
def concordance(g, stratum, resample):
    out = []
    for floor in FLOORS if len(g) else ():
        p = passes(g.true_positive, g.mask_pixels, floor)
        n_pass, distinct = int(p.sum()), g.sample_id[p].nunique()
        for criterion, column in CRITERIA.items():
            for scope in ("any", "all"):
                kept = ((g[column] > 0) if scope == "any" else (g[column] == g.annotated)).to_numpy()
                both, below = int((p & kept).sum()), int((~p & kept).sum())
                low, high = (interval((p & kept).astype(float), p.astype(float), g.sample_id) if resample
                             else exact(both, n_pass))
                out.append({**stratum, "recall_floor": floor / 100, "criterion": criterion, "scope": scope,
                            "image_rows": len(g), "distinct_images": g.sample_id.nunique(),
                            "passing": n_pass, "distinct_passing_images": distinct, "estimable": distinct >= MIN_IMAGES,
                            "passing_and_retained": both, "passing_not_retained": n_pass - both,
                            "below_floor": len(g) - n_pass, "below_floor_but_retained": below,
                            "below_floor_not_retained": len(g) - n_pass - below,
                            "share_retained_among_passing": both / n_pass if n_pass else np.nan,
                            "low95": low, "high95": high,
                            "interval_type": "image resampling" if resample else "exact binomial",
                            "share_retained_below_floor": below / (len(g) - n_pass) if len(g) > n_pass else np.nan})
    return out


rows = []
for (domain, population), g in positive.groupby(["domain", "population"]):
    for action, a in by_action(g):
        base = {"domain": domain, "population": population, "action": action}
        rows += concordance(a, {**base, "area_quartile": "all", "repetition": "all"}, True)
        if population == PRIMARY:
            for q in (1, 2, 3, 4):
                rows += concordance(a[a.quartile == q], {**base, "area_quartile": q, "repetition": "all"}, True)
        if action != "all six":
            for rep, r in a.groupby("repetition"):
                rows += concordance(r, {**base, "area_quartile": "all", "repetition": rep}, False)
table = save(rows, "component_concordance.csv")

local_any = table[(table.criterion == "localised") & (table.scope == "any")]
at_floor = local_any[(local_any.population == PRIMARY) & (local_any.recall_floor == 0.25) & (local_any.action != "all six")]
decision = at_floor[(at_floor.area_quartile == "all") & (at_floor.repetition == "all")]
estimable = decision[decision.estimable]
summary["decision"] = {
    "strata": len(decision), "estimable": len(estimable),
    "at_or_above_0.95": int((estimable.share_retained_among_passing >= LIMIT).sum()),
    "strong_concordance": bool((estimable.share_retained_among_passing >= LIMIT).all()),
    "by_stratum": {f"{r.domain}/{r.action}": f"{r.passing_and_retained}/{r.passing} = {r.share_retained_among_passing:.4f} "
                   f"[{r.low95:.4f}, {r.high95:.4f}], {r.distinct_passing_images} images; "
                   f"below floor but retained {r.below_floor_but_retained}/{r.below_floor}" for r in decision.itertuples()}}
summary["by_repetition_at_0.25"] = {d: {
    "strata": len(g), "estimable": int(g.estimable.sum()), "at_or_above_0.95": int((g.share_retained_among_passing >= LIMIT).sum()),
    "lowest": float(g.share_retained_among_passing.min()), "highest": float(g.share_retained_among_passing.max()),
    "lowest_exact_lower_limit": float(g.low95.min())} for d, g in at_floor[at_floor.repetition != "all"].groupby("domain")}
unsupported = local_any[~local_any.estimable]
unsupported.drop(columns=["criterion", "scope"]).to_csv(OUT / "unsupported_strata.csv", index=False, float_format="%.6g")
primary_un = unsupported[(unsupported.population == PRIMARY) & (unsupported.recall_floor == 0.25)]
summary["unsupported_strata"] = {
    "all": len(unsupported), "of": len(local_any),
    "primary_at_0.25_domain_action": int((~decision.estimable).sum()),
    "primary_at_0.25_by_quartile": int((primary_un.area_quartile != "all").sum()),
    "primary_at_0.25_by_repetition": int((primary_un.repetition != "all").sum()),
    "outside_primary_at_0.25": int(((unsupported.population != PRIMARY) & (unsupported.recall_floor == 0.25)).sum())}

# ---------------------------------------------------------------- one component, IoU bound
summary["single_component"] = {
    f"{d}/{pop}": {"images": len(g), "with_one_component": int((g.annotated == 1).sum()),
                   "share": float((g.annotated == 1).mean()), "most_components": int(g.annotated.max())}
    for (d, pop), g in positive[(positive.action == "raw_nearest") & (positive.repetition == 201)].groupby(["domain", "population"])}
s = positive[positive.annotated == 1]
summary["iou_bound"] = {
    "single_component_rows": len(s),
    "rows_with_iou_above_recall": int((s.largest_iou > s.true_positive / s.mask_pixels + 1e-12).sum()),
    "rows_passing_0.25_without_overlap": int((passes(s.true_positive, s.mask_pixels, 25) & (s.overlapped == 0)).sum())}
rows = []
primary = positive[positive.population == PRIMARY]
for d, g in primary.groupby("domain"):
    for kind, s in (("one component", g[g.annotated == 1]), ("two or more", g[g.annotated > 1]), ("all", g)):
        p = passes(s.true_positive, s.mask_pixels, 25)
        rows.append({"domain": d, "images": kind, "image_rows": len(s), "distinct_images": s.sample_id.nunique(),
                     "passing_0.25": int(p.sum()),
                     **{f"passing_and_{c}_{scope}": int((p & ((s[k] > 0) if scope == "any" else (s[k] == s.annotated))).sum())
                        for c, k in CRITERIA.items() for scope in ("any", "all")}})
save(rows, "single_component_split.csv")

# ---------------------------------------------------------------- annotated components
rows = []
for d, g in ann[ann.population == PRIMARY].groupby("domain"):
    for action, a in by_action(g):
        for q in ("all", 1, 2, 3, 4):
            s = a if q == "all" else a[a.quartile == q]
            rows.append({"domain": d, "action": action, "area_quartile": q, "smallest_area": s.area.min(),
                         "largest_area": s.area.max(), "component_rows": len(s),
                         "distinct_components": len(s[["sample_id", "component"]].drop_duplicates()),
                         "any_overlap": int(s.overlap.sum()), "retained": int(s.retained.sum()),
                         "iou_0.50": int((s.matched_iou >= 0.5).sum()), "iou_0.25": int((s.matched_iou >= 0.25).sum()),
                         "share_any_overlap": s.overlap.mean(), "share_retained": s.retained.mean()})
save(rows, "component_level_retention.csv")

# ---------------------------------------------------------------- predicted components
pred["share"] = pred.inside / pred.area
POINTS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
rows, bins = [], []
for (d, pop), g in pred.groupby(["domain", "population"]):
    for action, a in by_action(g):
        for which, s in (("all on positive images", a), ("touching the mask", a[a.inside > 0])):
            rows.append({"domain": d, "population": pop, "action": action, "predicted_components": which, "count": len(s),
                         **{f"q{round(100 * x):02d}": np.quantile(s.share, x) for x in POINTS}, "mean": s.share.mean(),
                         "count_zero_inside": int((s.inside == 0).sum()),
                         "count_at_least_half_inside": int((2 * s.inside >= s.area).sum()),
                         "share_at_least_half_inside": (2 * s.inside >= s.area).mean(),
                         "pixel_weighted_share_inside": s.inside.sum() / s.area.sum()})
            if pop == PRIMARY:
                counts = np.histogram(s.share, np.linspace(0, 1, 11))[0]
                bins += [{"domain": d, "action": action, "predicted_components": which, "bin_low": i / 10,
                          "bin_high": (i + 1) / 10, "count": int(c)} for i, c in enumerate(counts)]
save(rows, "predicted_component_precision.csv")
save(bins, "predicted_component_precision_histogram.csv")

# ---------------------------------------------------------------- activation count against component areas
distinct = images[(images.action == "raw_nearest") & (images.repetition == 201)]
rows = []
for d in ("carinthia_s", "kolektor_sdd2"):
    for pop in (PRIMARY, "detector validation", "rare-class shift", "all evaluated"):
        im = distinct[(distinct.domain == d) & ((distinct.population == pop) | (pop == "all evaluated"))].set_index("sample_id")
        co = ann[once & (ann.domain == d) & ((ann.population == pop) | (pop == "all evaluated"))]
        for region, column in (("strict", "clean_strict"), ("tolerant (8 px)", "clean_tolerant")):
            if im.empty or (d == "carinthia_s" and region != "strict"):
                continue
            k, pos = pd.Series(first_incident_count(im[column]), index=im.index), im.mask_pixels > 0
            smaller = co.area.to_numpy() < co.sample_id.map(k).to_numpy()
            rows.append({"domain": d, "population": pop, "clean_region": region, "clean_images": int((~pos).sum()),
                         "count_on_clean_images_min": k[~pos].min(), "count_on_clean_images_max": k[~pos].max(),
                         "positive_images": int(pos.sum()), "count_on_positive_images_min": k[pos].min(),
                         "count_on_positive_images_median": k[pos].median(), "count_on_positive_images_max": k[pos].max(),
                         "annotated_components": len(co), "component_area_min": co.area.min(),
                         **{f"component_area_q{round(100 * q):02d}": np.quantile(co.area, q) for q in (0.05, 0.10, 0.25, 0.50)},
                         "components_smaller_than_count": int(smaller.sum()), "share_smaller": smaller.mean(),
                         "images_whose_whole_mask_is_smaller": int((im.mask_pixels[pos] < k[pos]).sum())})
save(rows, "area_comparison.csv")

# ---------------------------------------------------------------- achieved false-positive rate
ROLE = {"calibration": "qualification", "detector_val": "detector validation", "shift_test": "rare-class shift", "test": "test"}
rows = []
for (d, role, rep, action), g in images.groupby(["domain", "role", "repetition", "action"]):
    clean = g.mask_pixels == 0
    for region in ("strict", "tolerant") if d == "kolektor_sdd2" else ("strict",):
        n, k = g[f"clean_{region}"], g[f"calls_{region}"]
        over = 1000 * k > 2 * n
        rows.append({"domain": d, "role": ROLE[role], "repetition": rep,
                     "input": "undegraded image" if action == "reference" else action, "clean_region": region,
                     "images": len(g), "calls_outside": int(k.sum()), "clean_pixels": int(n.sum()),
                     "false_positive_rate": k.sum() / n.sum(), "ratio_to_target_0.001": k.sum() / n.sum() / 0.001,
                     "clean_images": int(clean.sum()), "rate_on_clean_images": k[clean].sum() / n[clean].sum() if clean.any() else np.nan,
                     "positive_images": int((~clean).sum()), "rate_on_positive_images": k[~clean].sum() / n[~clean].sum(),
                     "images_above_0.002": int(over.sum()), "clean_images_above_0.002": int((over & clean).sum()),
                     "positive_images_above_0.002": int((over & ~clean).sum())})
thresholds = save(rows, "threshold_diagnostics.csv", "%.8g")
summary["false_positive_rate_lowest_highest_repetition"] = {
    f"{d}/{role}/{inp}/{region}": [float(f"{g.false_positive_rate.min():.3g}"), float(f"{g.false_positive_rate.max():.3g}")]
    for (d, role, inp, region), g in thresholds.groupby(["domain", "role", "input", "clean_region"]) if role != "rare-class shift"}

pooled = thresholds[thresholds.role.isin(["qualification", "test"])].groupby(["domain", "clean_region", "input"])[
    ["calls_outside", "clean_pixels", "clean_images", "clean_images_above_0.002", "positive_images", "positive_images_above_0.002"]].sum()
pooled["false_positive_rate"] = pooled.calls_outside / pooled.clean_pixels
pooled["share_of_positive_above_0.002"] = pooled["positive_images_above_0.002"] / pooled.positive_images
save(pooled.reset_index(), "threshold_diagnostics_pooled.csv", "%.8g")

# ---------------------------------------------------------------- exact bounds
rows = []
for m in (1, 6, 8):
    for a in (0.15, 0.10):
        for e in range(4):
            level = 0.1 / (2 * m)
            n = smallest_n(e, level, a)
            rows.append({"policies": m, "level_per_bound": level, "alpha": a, "incidents": e, "smallest_accepted": n,
                         "upper_bound_there": upper(e, n, level), "upper_bound_one_fewer": upper(e, n - 1, level)})
save(rows, "bound_requirements.csv")

(OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
