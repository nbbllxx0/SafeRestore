"""Collect the numbers behind the three redrawn figures into data/*.csv.

Reads the authors' folder and the corrected tolerance results in place; writes only to data/.
Repetitions are numbered 1 to 5 in the manuscript's order.
Usage: python extract_data.py <authors' code folder> <corrected-results folder>
"""
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO, T1 = Path(sys.argv[1]), Path(sys.argv[2])
OUT = Path(__file__).resolve().parent / "data"
SEEDS = (201, 203, 207, 211, 223)
REP = {seed: i + 1 for i, seed in enumerate(SEEDS)}
POLICIES = {
    "raw_nearest": "Acquired", "bilinear": "Bilinear", "bicubic": "Bicubic",
    "smooth_bicubic": "Smooth bic.", "unsharp_bicubic": "Sharp bic.",
    "learned": "Learned", "restoration_pool": "Resto. pool", "action_pool": "All-action",
}


def write(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(name, len(rows))


def tolerance():
    corrected = T1 / "analysis_corrected"
    inc = [r for r in csv.DictReader((corrected / "exp_a_incidence.csv").open(encoding="utf-8"))
           if r["role"] == "calibration" and r["action"] == "raw"]
    rows = []
    for r in inc:
        for series, key, den in (("positive, tolerant", "act_pos_e", "n_pos"),
                                 ("positive, strict", "strict_act_pos_e", "n_pos"),
                                 ("clean, tolerant", "act_clean_e", "n_clean"),
                                 ("clean, strict", "strict_act_clean_e", "n_clean")):
            rows.append((int(r["radius"]), REP[int(r["seed"])], series, int(r[key]), int(r[den]),
                         int(r[key]) / int(r[den])))
    write("tolerance_activation.csv",
          ("radius_px", "repetition", "series", "incidents", "images", "incidence"), sorted(rows))
    per = csv.DictReader((corrected / "exp_a_per_seed.csv").open(encoding="utf-8"))
    name = {"standard": "tolerant", "strict": "strict"}
    write("tolerance_minimum_level.csv", ("radius_px", "repetition", "labels", "minimum_level"),
          sorted((int(r["radius"]), REP[int(r["seed"])], name[r["label"]], r["alpha_star"]) for r in per))


def policy_comparison():
    folder = REPO / "tim_upgrade" / "experiments" / "tim_analysis"
    runs = {s: json.loads((folder / f"carinthia_s_seed{s}_floor0.25.json").read_text()) for s in SEEDS}
    write("policy_qualifications.csv", ("policy", "marginal", "familywise"),
          [(label,
            sum(bool(d["legacy_marginal"]["policies"][p]["certificate"]["passes"]) for d in runs.values()),
            sum(d["familywise_single_policy"][p]["certified_threshold"] is not None for d in runs.values()))
           for p, label in POLICIES.items()])
    rows = []
    for s, d in runs.items():
        pf = d["familywise_portfolio"]
        p = pf["selected_policy"]
        rows.append((REP[s], POLICIES[p], pf["policies"][p]["coverage"] * 100,
                     pf["selected_test"]["coverage"] * 100))
    write("portfolio_selection.csv", ("repetition", "policy", "holdout_pct", "test_pct"), rows)


def sequence_walk():
    sys.path.insert(0, str(REPO / "tim_upgrade" / "scripts"))
    import make_tim_figures as tf

    carinthia = tf.walk("carinthia_s", REPO / "experiments" / "v4_carinthia_primary_trainseed211",
                        211, "action_pool")
    kolektor = tf.walk("kolektor_sdd2", REPO / "tim_upgrade" / "experiments" / "ksdd2_rich_trainseed201",
                       201, "action_pool")
    corrected = tf.walk("kolektor_sdd2", T1 / "corrected_records" / "ksdd2_tol8_seed201", 201, "action_pool")
    assert kolektor == corrected, "8-px tolerant bounds differ from the corrected records"
    print("KolektorSDD2 sequence: identical from the stored and the corrected 8-px records")
    write("sequence_walk.csv",
          ("domain", "repetition", "gate_order", "acceptance", "loss_bound", "activation_bound"),
          [(dom, rep, i + 1, r["coverage"], r["del_ucb"], r["inv_ucb"])
           for dom, rep, seq in (("Carinthia-S", REP[211], carinthia), ("KolektorSDD2", REP[201], corrected))
           for i, r in enumerate(seq)])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tolerance()
    policy_comparison()
    sequence_walk()
