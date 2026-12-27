"""Which arithmetic brings the recomputation closest to the stored records? First repetition, nominal and quality 50. Diagnostic."""
import contextlib
import csv

import numpy as np
import torch

from cells import E, PROJECT, SEEDS

device = torch.device("cuda")
FAMILY = PROJECT / "tim_rr/wp5/family_shift"
cudnn = torch.backends.cudnn


def cast(dtype):
    return (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else contextlib.nullcontext


def plain(models):
    return models


def channels_last(models):
    return [m.to(memory_format=torch.channels_last) for m in models]


SETTINGS = {
    "default": (True, True, None, plain), "single precision without TF32": (False, True, None, plain),
    "no cuDNN": (True, False, None, plain), "channels last": (True, True, None, channels_last),
    "channels last, without TF32": (False, True, None, channels_last),
    "half precision (float16)": (True, True, torch.float16, plain), "half precision (bfloat16)": (True, True, torch.bfloat16, plain)}
print("defaults", {"tf32": cudnn.allow_tf32, "cudnn version": cudnn.version(), "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name()})
for name, (tf32, enabled, dtype, layout) in SETTINGS.items():
    cudnn.allow_tf32, cudnn.enabled = tf32, enabled
    detector, restorer, threshold, _, _ = E.load_models("carinthia_s", SEEDS[0], device)
    detector, restorer = layout([detector, restorer])
    for cell in ("nominal", "jpeg50"):
        with cast(dtype)():
            rows = E.evaluate("carinthia_s", "test", SEEDS[0], detector, restorer, threshold, device,
                              mode="nominal" if cell == "nominal" else f"family:{cell}")[None]
        with (FAMILY / f"carinthia_seed{SEEDS[0]}_{cell}_test_records.csv").open(encoding="utf-8") as f:
            ref = list(csv.DictReader(f))
        for m in ("raw_nearest", "learned"):
            pairs = [(a, b) for a, b in zip(rows, ref) if a["method"] == m]
            d = {c: np.array([a[c] - float(b[c]) for a, b in pairs]) for c in ("psnr", "entropy")}
            print(f"{name:32s} {cell:8s} {m:12s}", " ".join(
                f"{c}: mean {v.mean():+.2e} largest {np.abs(v).max():.2e} equal {int((v == 0).sum())};" for c, v in d.items()),
                "labels", sum(a[c] != int(b[c]) for a, b in pairs for c in ("deletion_error", "invention_error")), flush=True)
