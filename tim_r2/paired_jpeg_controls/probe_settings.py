"""Which numerical settings of PyTorch reproduce the stored nominal records of the first repetition? Diagnostic only."""
import csv
import itertools

import torch

from cells import E, PROJECT, SEEDS

ref = list(csv.DictReader((PROJECT / "tim_rr/wp5/family_shift" / f"carinthia_seed{SEEDS[0]}_nominal_test_records.csv")
                          .open(encoding="utf-8")))
device = torch.device("cuda")
models = E.load_models("carinthia_s", SEEDS[0], device)
for bench, det, enabled in itertools.chain(itertools.product((False, True), (False, True), (True,)), [(False, False, False)]):
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic, torch.backends.cudnn.enabled = bench, det, enabled
    rows = E.evaluate("carinthia_s", "test", SEEDS[0], *models[:3], device)[None]
    out = {}
    for learned in (False, True):
        pairs = [(a, b) for a, b in zip(rows, ref) if (a["method"] == "learned") == learned]
        out["learned" if learned else "other actions"] = {
            "rows with any psnr difference": sum(a["psnr"] != float(b["psnr"]) for a, b in pairs),
            "rows with any entropy difference": sum(a["entropy"] != float(b["entropy"]) for a, b in pairs),
            "largest psnr difference": max(abs(a["psnr"] - float(b["psnr"])) for a, b in pairs),
            "labels": sum(a[c] != int(b[c]) for a, b in pairs for c in ("deletion_error", "invention_error"))}
    print({"benchmark": bench, "deterministic": det, "cudnn": enabled}, out, flush=True)
