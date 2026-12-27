"""Internal consistency of component count and secondary peak in the record sets.

Both come from one labelling of the called pixels, so for each row:
  no component   => secondary_peak == 0                (every radius)
  secondary_peak >= threshold => two or more components (every radius)
and, at radius 0, where only the largest component itself is left out:
  two or more components => secondary_peak >= threshold
  one or more components => secondary_peak > 0
"""
import json, os, sys
import pandas as pd
A = os.environ["SAFERESTORE_ARCHIVE"] + "/tim_rr/wp5"
SEEDS = (201, 203, 207, 211, 223); RADII = (0, 2, 4, 6, 8, 12, 16); ROLES = ("detector_val", "calibration", "test")


def threshold(seed):
    return json.load(open(f"{A}/ksdd2_tol0_seed{seed}/results.json"))["detector_threshold"]


def inconsistent(d, radius, t):
    n, s = d.active_components, d.secondary_peak
    bad = ((n == 0) & (s != 0)) | ((s >= t) & (n < 2))
    if radius == 0:
        bad |= ((n >= 2) & (s < t)) | ((n > 0) & (s == 0))
    return bad


def main():
    out = {}
    for name, root, radii in (("primary", "out/corrected_records", RADII), ("regenerated", "out/regenerated_full", RADII),
                              ("superseded_mixed", "superseded/mixed_records", (0,))):
        out[name] = {}
        for r in radii:
            n = {f"{s}_{f}": int(inconsistent(pd.read_csv(f"{root}/ksdd2_tol{r}_seed{s}/{f}_records.csv"), r, threshold(s)).sum())
                 for s in SEEDS for f in ROLES}
            out[name][str(r)] = dict(total=sum(n.values()), files={k: v for k, v in n.items() if v})
    json.dump(out, open("out/consistency.json", "w"), indent=1); print(json.dumps(out))


if __name__ == "__main__":
    main()
