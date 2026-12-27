"""Group near-duplicate images: the only program that runs in mode grouping.

  python run_guarded.py --mode grouping

Every image becomes a 64 x 64 greyscale thumbnail (bilinear), centred and scaled to unit length. Two images
are linked if the correlation of their thumbnails is at least 0.95; constant thumbnails have no correlation
and are linked only if identical. Components are the connected groups of links at 0.95, 0.98 and 0.99.
The program reads images only and computes nothing else on them. It writes into the grouping folder
  links.csv, components.csv   the two checked and noted tables
  linked_pairs.png            pairs spread evenly over the range of correlations, to be looked at
guard_protocol.py holds the digest of this file: a change to the program needs a new review.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import carinthia_guard
import guard_protocol as gp

SIDE, SHEET_ROWS = 64, 40


def thumbnail(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.uint8)


def similar_pairs(names, thumbnails, lowest=float(gp.THRESHOLDS[0]), block=512):
    """[(name, name, correlation)] of all pairs that are linked at the lowest threshold."""
    x = np.asarray(thumbnails, dtype=np.float64).reshape(len(names), -1)
    constant = np.ptp(x, axis=1) == 0
    x -= x.mean(axis=1, keepdims=True)
    x[~constant] /= np.linalg.norm(x[~constant], axis=1, keepdims=True)
    pairs = []
    for start in range(0, len(names), block):
        correlation = x[start:start + block] @ x.T
        for a, b in np.argwhere(correlation >= lowest):
            if start + a < b:
                pairs.append((names[start + a], names[b], float(correlation[a, b])))
    level = {k: int(np.asarray(thumbnails[k]).flat[0]) for k in np.flatnonzero(constant)}
    pairs += [(names[a], names[b], 1.0) for a in level for b in level if a < b and level[a] == level[b]]
    return pairs


def main():
    guard = carinthia_guard.active()
    names = sorted(guard.inventory)
    images = Path(guard.config["full_root"]) / "images"
    thumbnails = np.stack([thumbnail(images / f"{i}.jpg") for i in names])
    folder = Path(guard.config["grouping_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    links, components = folder / "links.csv", folder / "components.csv"
    links.write_text(gp.render_links(similar_pairs(names, thumbnails)), encoding="ascii", newline="\n")
    guard.note_table(links, "links")
    pairs = gp.read_links(links, guard.inventory)
    components.write_text(gp.render_components(pairs, guard.inventory), encoding="ascii", newline="\n")
    guard.note_table(components, "components")
    if pairs:
        ordered = sorted(pairs, key=lambda pair: pair[2])
        shown = [ordered[k] for k in np.unique(np.linspace(0, len(ordered) - 1, SHEET_ROWS).astype(int))]
        place = {i: k for k, i in enumerate(names)}
        rows = [np.hstack([thumbnails[place[a]], thumbnails[place[b]]]) for a, b, _ in shown]
        Image.fromarray(np.vstack(rows)).save(folder / carinthia_guard.GROUPING_SHEET)
    print(f"{len(names)} images, {len(pairs)} links")


if __name__ == "__main__":
    sys.exit(main())
