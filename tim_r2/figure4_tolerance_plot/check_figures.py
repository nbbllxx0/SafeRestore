"""Read the drawn values back from the PDF vectors and compare them with their sources.

Usage: python check_figures.py <corrected-results folder> <submitted figures folder>
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
import pymupdf

HERE = Path(__file__).resolve().parent
T1, OLD = Path(sys.argv[1]), Path(sys.argv[2])
NEW = HERE / "figures"
RADII = [0, 2, 4, 6, 8, 12, 16]
RED, AMBER, BLUE = (0.70, 0.20, 0.17), (0.82, 0.54, 0.11), (0.12, 0.35, 0.60)


def near(a, b):
    return a is not None and len(a) == 3 and max(abs(x - y) for x, y in zip(a, b)) < 0.012


def page(path):
    return pymupdf.open(path)[0]


def axis(drawings, length_is, lo, hi, values):
    """Linear map from page coordinate to data, from the black tick marks within lo..hi."""
    horizontal = length_is == "x"  # ticks of an x axis are vertical strokes
    ticks = set()
    for g in drawings:
        r = g["rect"]
        long, short = (r.height, r.width) if horizontal else (r.width, r.height)
        c = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        if g["type"] == "fs" and g["color"] == (0.0, 0.0, 0.0) and abs(long - 3.5) < 0.1 and short < 0.05 \
                and lo[0] < c[0] < hi[0] and lo[1] < c[1] < hi[1]:
            ticks.add(round(c[0] if horizontal else c[1], 3))
    ticks = sorted(ticks, reverse=not horizontal)
    assert len(ticks) == len(values), (length_is, ticks, values)
    slope, offset = np.polyfit(ticks, values, 1)
    assert np.abs(slope * np.array(ticks) + offset - values).max() < 1e-3
    return lambda v: slope * v + offset


def centres(drawings, colour, size, lo, hi):
    out = []
    for g in drawings:
        r = g["rect"]
        c = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        if near(g["color"], colour) and abs(r.width - size) < 0.1 and abs(r.height - size) < 0.1 \
                and lo[0] < c[0] < hi[0] and lo[1] < c[1] < hi[1]:
            out.append(c)
    return out


def tolerance():
    p = page(NEW / "fig_a_tolerance.pdf")
    d, w, h = p.get_drawings(), p.rect.width, p.rect.height
    frames = sorted((g["rect"] for g in d if g["type"] == "f" and g["rect"].width < w - 5), key=lambda r: r.y0)
    assert len(frames) == 2
    src = list(csv.DictReader((T1 / "fig4_data.csv").open(encoding="utf-8")))
    reps = sorted({r["repetition"] for r in src})
    assert len(reps) == 5
    fx = axis(d, "x", (0, frames[1].y1 - 1), (w, h), RADII)

    a, b = frames
    fy = axis(d, "y", (0, a.y0 - 3), (a.x0 + 1, a.y1 + 3), [0, 0.2, 0.4, 0.6, 0.8])
    worst = 0.0
    for colour, name, dx in ((RED, "positive, every call outside the mask", 0.2),
                             (AMBER, "positive, ring excluded", -0.2), (BLUE, "clean", 0.0)):
        want = np.array([[float(r["value"]) for r in src if r["panel"] == "a" and r["series"] == name
                          and int(r["radius"]) == q] for q in RADII])
        assert want.shape == (7, 5)
        pts = sorted((fx(x), fy(y)) for x, y in centres(d, colour, 4.0, (a.x0, a.y0), (a.x1, a.y1 + 3)))
        pts = [q for q in pts if q[1] < 0.6]  # above 0.6 only the legend key
        assert len(pts) == 7, (name, pts)
        worst = max(worst, max(abs(x - q - dx) for (x, _), q in zip(pts, RADII)) / 10,
                    np.abs(np.array([y for _, y in pts]) - want.mean(axis=1)).max())
        # whiskers: horizontal cap strokes of the series colour
        caps = {}
        for g in d:
            r = g["rect"]
            if near(g["color"], colour) and g["type"] == "fs" and abs(r.width - 4) < 0.1 and r.height < 0.05:
                y = fy((r.y0 + r.y1) / 2)
                if a.y0 < r.y0 < a.y1 + 3 and y < 0.6:
                    caps.setdefault(min(RADII, key=lambda q: abs(q + dx - fx((r.x0 + r.x1) / 2))), []).append(y)
        for q, row in zip(RADII, want):
            worst = max(worst, abs(min(caps[q]) - row.min()), abs(max(caps[q]) - row.max()))
        if name.startswith("positive, every"):
            assert (want == want[0]).all()
            assert np.ptp([y for _, y in pts]) < 1e-3
            print(f"strict incidence, mean at every radius: {want.mean():.4f}; same per repetition at all radii")
    assert worst < 1e-3, worst
    print(f"tolerance (a): 21 means and 42 whisker ends match, largest reading error {worst:.1e}")

    fy = axis(d, "y", (0, b.y0 - 3), (b.x0 + 1, b.y1 + 3), [0, 0.1, 0.2, 0.3, 0.4, 0.5])
    worst = 0.0
    for colour, name, dx in ((RED, "strict", 0.25), (AMBER, "tolerant", -0.25)):
        pts = [(fx(x) - dx, fy(y)) for x, y in centres(d, colour, 3.6, (b.x0, b.y0), (b.x1, b.y1))]
        pts = [q for q in pts if q[1] < 0.45]
        assert len(pts) == 35, len(pts)
        for q in RADII:
            got = sorted(y for x, y in pts if abs(x - q) < 0.1)
            want = sorted(float(r["value"]) for r in src
                          if r["panel"] == "b" and r["series"] == name and int(r["radius"]) == q)
            assert len(got) == len(want) == 5
            worst = max(worst, max(abs(g - v) for g, v in zip(got, want)))
    assert worst < 1e-3, worst
    print(f"tolerance (b): 70 minimum levels match, largest reading error {worst:.1e}")


def sequence():
    def shapes(path):
        # curves and markers of both panels in data units, legend keys left out
        p = page(path)
        d, w = p.get_drawings(), p.rect.width
        frames = sorted((g["rect"] for g in d if g["type"] == "f" and g["rect"].width < w - 5), key=lambda r: r.x0)
        out = []
        for i, f in enumerate(frames):
            fx = axis(d, "x", (f.x0 - 1, f.y1 - 1), (f.x1 + 1, f.y1 + 5), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
            fy = axis(d, "y", (f.x0 - 5, f.y0 - 3), (f.x0 + 1, f.y1 + 3), np.arange(0, 0.71, 0.1))
            for g in d:
                r = g["rect"]
                if not (f.x0 < r.x0 < f.x1 and g["color"] and g["color"] != (0.0, 0.0, 0.0)) or fy(r.y1) > 0.55                         or g["type"] == "s" and r.height == 0:
                    continue
                out.append([i] + [round(c, 2) for c in g["color"]] + [len(g["items"])]
                           + [round(v, 4) for v in (fx(r.x0), fx(r.x1), fy(r.y0), fy(r.y1))])
        return np.array(sorted(out))

    new, old = shapes(NEW / "fig_sequence_walk.pdf"), shapes(OLD / "fig_sequence_walk.pdf")
    assert new.shape == old.shape, (new.shape, old.shape)
    # Marker sizes are fixed in points, so compare marker centres and curve extents.
    centre = lambda m: np.column_stack([m[:, :5], (m[:, 5] + m[:, 6]) / 2, (m[:, 7] + m[:, 8]) / 2])
    diff = np.abs(centre(new) - centre(old)).max()
    assert diff < 1e-3, diff
    print(f"gate sequence: {len(new)} curves and markers as submitted, largest difference {diff:.1e} in data units")


def policy():
    def bars(path):
        p = page(path)
        d, w = p.get_drawings(), p.rect.width
        frames = sorted((g["rect"] for g in d if g["type"] == "f" and g["fill"] == (1.0, 1.0, 1.0)
                         and g["rect"].width < w - 5), key=lambda r: r.x0)
        out = []
        for f, ticks in zip(frames, (range(6), range(0, 61, 10))):
            fy = axis(d, "y", (f.x0 - 5, f.y0 - 3), (f.x0 + 1, f.y1 + 3), list(ticks))
            rects = [g["rect"] for g in d if g["type"] == "f" and g["fill"] != (1.0, 1.0, 1.0)
                     and f.x0 < g["rect"].x0 < f.x1 and abs(g["rect"].y1 - f.y1) < 0.1]
            out.append([fy(r.y0) for r in sorted(rects, key=lambda r: r.x0) if r.height > 0.01])
        return out

    new, old = bars(NEW / "fig_policy_comparison.pdf"), bars(OLD / "fig_policy_comparison.pdf")
    assert [len(v) for v in new] == [len(v) for v in old]
    diff = max(np.abs(np.array(a) - b).max() for a, b in zip(new, old))
    assert diff < 0.05, diff
    print(f"policy comparison: bars {[len(v) for v in new]} as submitted, largest difference {diff:.1e}")


def text():
    names = re.compile(r"seed|\b(201|203|207|211|223)\b|_|\.py|\.csv|ksdd2|raw_|action_pool", re.I)
    for path in sorted(NEW.glob("*.pdf")):
        doc = pymupdf.open(path)
        assert not names.search(doc[0].get_text()), path.name
        meta = {k: v for k, v in doc.metadata.items() if v and k not in ("format", "encryption")}
        assert not meta and not doc[0].get_images(), (path.name, meta)
        fonts = {f[2] for f in doc[0].get_fonts()}
        assert "Type3" not in fonts
        sizes = {round(s["size"], 1) for b in doc[0].get_text("dict")["blocks"] for l in b["lines"]
                 for s in l["spans"] if s["text"].strip() not in ("*", "∗")}
        print(f"{path.name}: {doc[0].rect.width / 72:.2f} x {doc[0].rect.height / 72:.2f} in, "
              f"smallest text {min(sizes)} pt, no seed, file or tool names, no metadata")


if __name__ == "__main__":
    tolerance()
    sequence()
    policy()
    text()
    print("all checks passed")
