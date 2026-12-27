"""Synthetic images only: do the two Pillow versions write and read the same JPEG? Run once per version; prints digests.

  python jpeg_versions.py            python jpeg_versions.py out/a.npz out/b.npz compares two saved runs
"""
import io
import sys

import numpy as np

if len(sys.argv) == 3:
    a, b = (np.load(p) for p in sys.argv[1:])
    for q in ("30", "50", "70"):
        x, y = a[q].astype(int), b[q].astype(int)
        d = np.abs(x - y)
        print(f"quality {q}: files equal {int((a['f' + q] == b['f' + q]).sum())}/{len(x)}, decoded images equal "
              f"{int((d.reshape(len(x), -1).max(1) == 0).sum())}/{len(x)}, largest difference {d.max()} grey levels, "
              f"share of pixels that differ {float((d > 0).mean()):.5f}")
else:
    import hashlib

    import PIL
    from PIL import Image
    out = {}
    y, x = np.mgrid[:128, :128] / 128
    for q in (30, 50, 70):
        images, files = [], []
        for k in range(200):
            r = np.random.default_rng(k)
            s = sum(r.normal() * np.sin(2 * np.pi * (r.integers(1, 12) * x + r.integers(1, 12) * y) + r.uniform(0, 6)) for _ in range(6))
            s = 0.5 + 0.12 * s + (k % 2) * 0.025 * r.normal(size=s.shape)
            buffer = io.BytesIO()
            Image.fromarray((np.clip(s, 0, 1) * 255).round().astype(np.uint8)).save(buffer, format="JPEG", quality=q)
            files.append(hashlib.sha256(buffer.getvalue()).hexdigest())
            images.append(np.asarray(Image.open(buffer).convert("L")))
        out[str(q)], out[f"f{q}"] = np.stack(images), np.array(files)
    np.savez_compressed(sys.argv[1], **out)
    print("Pillow", PIL.__version__)
