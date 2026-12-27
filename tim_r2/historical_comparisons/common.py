"""Paths and small helpers. Repetition 1-5 follows the submitted order of the training repetitions."""
from pathlib import Path

from scipy.stats import beta

HERE = Path(__file__).resolve().parent
STORED = Path(r".")   # read only
RERUN = HERE / "private" / "project"                            # guarded copy, results recomputed by rerun.sh
T1 = HERE.parent / "T1" / "out"
OUT = HERE / "out"
SEEDS = (201, 203, 207, 211, 223)
REP = {s: i + 1 for i, s in enumerate(SEEDS)}
POLICIES = ("raw_nearest", "bilinear", "bicubic", "smooth_bicubic", "unsharp_bicubic", "learned",
            "restoration_pool", "action_pool")
LABEL = {"raw_nearest": "Acquired image", "bilinear": "Bilinear", "bicubic": "Bicubic",
         "smooth_bicubic": "Smoothed bicubic", "unsharp_bicubic": "Sharpened bicubic", "learned": "Learned",
         "restoration_pool": "Restoration-only pool", "action_pool": "All-action policy"}
DOMAIN = {"carinthia_s": "Carinthia-S", "kolektor_sdd2": "KolektorSDD2"}


def upper(e, n, level):
    """One-sided exact upper bound, written here instead of using the authors' function."""
    return 1.0 if n == 0 or e >= n else float(beta.ppf(1 - level, e + 1, n - e))
