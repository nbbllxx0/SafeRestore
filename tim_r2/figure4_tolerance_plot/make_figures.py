"""Draw the tolerance, policy-comparison and gate-sequence figures from data/*.csv.

Usage: python make_figures.py [output folder]
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures"
NO_STAMP = {"Creator": None, "Producer": None, "CreationDate": None}

BASE = {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42}
COLUMN = {**BASE, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
          "ytick.labelsize": 8, "legend.fontsize": 8}
WIDE = {**BASE, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#d9d9d9", "grid.linewidth": 0.5,
        "axes.axisbelow": True}


def read(name):
    with (HERE / "data" / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", metadata=NO_STAMP)
    plt.close(fig)
    print("wrote", stem)


def tolerance():
    blue, amber, red, grey = "#1f5a99", "#d08a1d", "#b2342b", "#6e6e6e"
    act, level = read("tolerance_activation.csv"), read("tolerance_minimum_level.csv")
    radii = sorted({int(r["radius_px"]) for r in act})
    x = np.array(radii, float)
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.35), sharex=True, constrained_layout=True)

    ax = axes[0]
    # Clean images have no mask and hence no ring, so one series serves both definitions.
    clean = {d: [(r["radius_px"], r["repetition"], r["incidents"]) for r in act if r["series"] == f"clean, {d}"]
             for d in ("tolerant", "strict")}
    assert clean["tolerant"] == clean["strict"]
    series = (("positive, strict", "positive images, strict", red, "s", "--", 0.2, "white"),
              ("positive, tolerant", "positive images, tolerant", amber, "o", "-", -0.2, amber),
              ("clean, tolerant", "clean images, strict = tolerant", blue, "^", "-", 0.0, blue))
    for key, label, color, marker, ls, dx, face in series:
        vals = np.array([[float(r["incidence"]) for r in act
                          if r["series"] == key and int(r["radius_px"]) == q] for q in radii])
        assert vals.shape == (7, 5)
        mean = vals.mean(axis=1)
        ax.errorbar(x + dx, mean, yerr=[mean - vals.min(axis=1), vals.max(axis=1) - mean], color=color,
                    marker=marker, ms=4, mfc=face, lw=1.0, ls=ls, capsize=2, label=label)
    ax.set_ylabel("activation incidence\n(raw action)")
    ax.set_ylim(0, 0.85)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    ax.legend(frameon=False, loc="upper right", handlelength=1.8, handletextpad=0.5, labelspacing=0.3,
              borderaxespad=0.2)
    ax.text(0.015, 0.97, "(a)", transform=ax.transAxes, va="top")

    ax = axes[1]
    for key, color, marker, dx, face in (("strict", red, "s", 0.25, "none"),
                                         ("tolerant", amber, "o", -0.25, amber)):
        pts = [(int(r["radius_px"]) + dx, float(r["minimum_level"])) for r in level if r["labels"] == key]
        assert len(pts) == 35
        ax.plot(*zip(*pts), ls="none", marker=marker, ms=3.6, mew=0.9, color=color, mfc=face,
                label=f"{key} labels")
    ax.axhline(0.15, color="k", lw=0.8, ls="--")
    ax.text(3.0, 0.143, "target 0.15", va="top", ha="center")
    ax.set_ylabel("minimum level $\\alpha^*$\n(one point per repetition)")
    ax.set_ylim(0, 0.52)
    ax.set_yticks(np.arange(0, 0.51, 0.1))
    ax.legend(frameon=False, loc="upper right", ncols=2, handletextpad=0.2, columnspacing=1.2,
              borderaxespad=0.2)
    ax.text(0.015, 0.97, "(b)", transform=ax.transAxes, va="top")
    ax.set_xticks(radii)
    ax.set_xlabel("tolerance radius (px)")
    for ax in axes:
        ax.axvline(8, ymax=0.72 if ax is axes[0] else 0.86, color=grey, lw=0.8, ls=":")
        ax.grid(True, lw=0.4, color="0.85")
        ax.set_axisbelow(True)
    save(fig, "fig_a_tolerance")


def policy_comparison():
    charcoal, blue, green = "#3a3a3a", "#1F6E9C", "#2e7d32"
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.05, 1.0]})
    ax, rows = axes[0], read("policy_qualifications.csv")
    x = np.arange(len(rows))
    ax.bar(x - 0.19, [int(r["marginal"]) for r in rows], 0.38, color=charcoal, label="marginal tuned gate")
    ax.bar(x + 0.19, [int(r["familywise"]) for r in rows], 0.38, color=blue, label="familywise sequence")
    ax.set_xticks(x, [r["policy"] for r in rows], rotation=28, ha="right")
    ax.set_ylabel("qualified repetitions (of 5)")
    ax.set_ylim(0, 5.6)
    ax.set_yticks(range(6))
    ax.set_title("(a) per-policy qualifications, Carinthia-S", loc="left")
    ax.legend(frameon=False, loc="upper right", borderaxespad=0.1)
    ax.spines[["top", "right"]].set_visible(False)

    ax, rows = axes[1], read("portfolio_selection.csv")
    x = np.arange(len(rows))
    ax.bar(x - 0.19, [float(r["holdout_pct"]) for r in rows], 0.38, color=blue, label="hold-out role")
    ax.bar(x + 0.19, [float(r["test_pct"]) for r in rows], 0.38, color=green, label="held-out test")
    ax.set_xticks(x, [f"{r['repetition']}\n{r['policy']}" for r in rows], fontsize=7.2)
    ax.set_xlabel("repetition and selected policy")
    ax.set_ylabel("auto-acc. fraction (%)")
    ax.set_ylim(0, 66)
    ax.set_title("(b) portfolio selection per repetition", loc="left")
    ax.legend(frameon=False, loc="upper left", ncols=2, columnspacing=0.9, borderaxespad=0.1)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_policy_comparison")


def sequence_walk():
    charcoal, blue, amber = "#3a3a3a", "#1F6E9C", "#c8811a"
    data = read("sequence_walk.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    for ax, panel, domain in zip(axes, "ab", ("Carinthia-S", "KolektorSDD2")):
        rows = [r for r in data if r["domain"] == domain]
        repetition = rows[0]["repetition"]
        rows = [tuple(float(r[k]) for k in ("acceptance", "loss_bound", "activation_bound")) for r in rows]
        stop = next((r for r in rows if max(r[1:]) > 0.15), None)
        rows.sort(key=lambda r: r[0])
        cov, loss, activation = np.array(rows).T
        worst = np.maximum(loss, activation)
        ax.plot(cov, loss, color=amber, lw=1.2, label="evidence-loss bound")
        ax.plot(cov, activation, color=blue, lw=1.2, label="excess-activation bound")
        ax.axhline(0.15, color=charcoal, lw=0.8, ls="--", label="target 0.15")
        ok = worst <= 0.15
        ax.plot(cov[ok], worst[ok], "o", color="#2e7d32", ms=3.5, label="both bounds pass")
        j = int(np.argmin(worst))
        ax.plot(cov[j], worst[j], "D", color=charcoal, ms=4, label=f"min level {worst[j]:.3f}")
        if stop is not None:
            ax.plot(stop[0], max(stop[1:]), "x", color="#b3261e", ms=7, mew=1.8, label="first failure")
        ax.set_title(f"({panel}) {domain}, repetition {repetition}, all-action", loc="left")
        ax.set_xlabel("automatic-acceptance fraction")
        ax.set_ylabel("one-sided exact upper bound")
        ax.set_ylim(0, 0.75)
        ax.set_xlim(0, 1.02)
        ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.4, columnspacing=1.0,
                  borderaxespad=0.2)
    save(fig, "fig_sequence_walk")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for style, draw in ((COLUMN, tolerance), (WIDE, policy_comparison), (WIDE, sequence_walk)):
        with matplotlib.rc_context(style):
            draw()
