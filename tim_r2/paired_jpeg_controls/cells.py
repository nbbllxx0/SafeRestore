"""Paired degradation cells: noise absent or present, crossed with no compression and JPEG quality 30, 50 and 70."""
import io
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "private" / "project"
sys.path.insert(0, str(PROJECT / "tim_rr" / "wp5"))
import wp5_eval as E  # noqa: E402
from saferestore.degradation_schedule import degrade_mixed_batch, level_for_sample  # noqa: E402

SEEDS = (201, 203, 207, 211, 223)
QUALITIES = (30, 50, 70)
HISTORICAL = ("nominal", "jpeg30", "jpeg50", "jpeg70")
PAIRED = tuple(f"{n}_{c}" for n in ("absent", "present") for c in ("none", "q30", "q50", "q70"))
# Not cells of the design: the unrounded inputs, for the effect of rounding. present_float is the published nominal input.
FLOAT = ("present_float", "absent_float")
original = E.degrade_family_batch
checks = {"images": set(), "largest_rounding_change": 0.0}


def bytes_of(low):
    """Eight-bit image, written exactly as in the original JPEG code."""
    return (low[0, 0].detach().cpu().numpy() * 255.0).round().astype(np.uint8)


def compress(array, quality):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("L"))


def to_tensor(array, device):
    return torch.from_numpy(np.asarray(array, dtype=np.float32) / 255.0)[None, None].to(device)


def render(image, sample_id, split, key):
    """All inputs of one image. Every cell of a noise level comes from the same eight-bit array."""
    level = level_for_sample(sample_id, split=split, corruption_key=key)
    # degradation.degrade_batch without the noise
    base = F.interpolate(E._gaussian_blur_like_pipeline(image, level.blur_sigma), scale_factor=0.5,
                         mode="bicubic", align_corners=False)
    generator = torch.Generator(device=image.device).manual_seed(E._hash_int(f"noise:{key}:{split}:{sample_id}"))
    noise = torch.randn(base.shape, device=base.device, dtype=base.dtype, generator=generator) * level.noise_std
    out = {"absent_float": torch.clamp(base, 0.0, 1.0), "present_float": torch.clamp(base + noise, 0.0, 1.0)}
    nominal = degrade_mixed_batch(image, [sample_id], split=split, corruption_key=key)[0]
    if not torch.equal(nominal, out["present_float"]):
        raise RuntimeError(f"noise not reconstructed exactly: {sample_id}")
    checks["images"].add(sample_id)
    for n in ("absent", "present"):
        array = bytes_of(out[f"{n}_float"])
        out[f"{n}_none"] = to_tensor(array, image.device)
        change = float((out[f"{n}_none"] - out[f"{n}_float"]).abs().max())
        checks["largest_rounding_change"] = max(checks["largest_rounding_change"], change)
        for q in QUALITIES:
            out[f"{n}_q{q}"] = to_tensor(compress(array, q), image.device)
    return out, level.name


def degrade(high, sample_ids, *, split, corruption_key, family):
    if family not in PAIRED + FLOAT:
        return original(high, sample_ids, split=split, corruption_key=corruption_key, family=family)
    lows, names = [], []
    for i, sample_id in enumerate(sample_ids):
        cells, name = render(high[i:i + 1], sample_id, split, corruption_key)
        lows.append(cells[family])
        names.append(name)
    # one image at a time, as in the original code
    bicubic = [torch.clamp(F.interpolate(x, size=high.shape[-2:], mode="bicubic", align_corners=False), 0.0, 1.0)
               for x in lows]
    return torch.cat(lows, 0), torch.cat(bicubic, 0), names


E.degrade_family_batch = degrade


def run(seed, cells, device, folder):
    detector, restorer, threshold, _, _ = E.load_models("carinthia_s", seed, device)
    for cell in cells:
        mode = "nominal" if cell == "nominal" else f"family:{cell}"
        rows = E.evaluate("carinthia_s", "test", seed, detector, restorer, threshold, device, mode=mode)[None]
        E.write_csv(folder / f"rep{SEEDS.index(seed) + 1}_{cell}.csv", rows)
        print("repetition", SEEDS.index(seed) + 1, cell, len(rows), flush=True)
