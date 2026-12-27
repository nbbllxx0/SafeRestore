"""Does the PyTorch version explain the small differences? Synthetic images and untrained networks only: no dataset, no stored model.

  python library_versions.py save FILE     run once per installation, for the default and the channels-last memory layout
  python library_versions.py compare ORIGINAL CURRENT
"""
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent / "private/project/src/saferestore/torch_models.py"
STAGES = ("low", "eight_bit", "jpeg50", "restored", "probability")


def images(n=200, size=128):
    y, x = np.mgrid[:size, :size] / size
    out = []
    for k in range(n):
        r = np.random.default_rng(k)
        s = sum(r.normal() * np.sin(2 * np.pi * (r.integers(1, 12) * x + r.integers(1, 12) * y) + r.uniform(0, 6)) for _ in range(6))
        out.append(np.clip(0.5 + 0.12 * s, 0, 1).astype(np.float32))
    return np.stack(out)[:, None]


def weights(model, seed):
    """The same untrained weights in every version (PyTorch's own default scale, drawn with NumPy)."""
    import torch
    r = np.random.default_rng(seed)
    for p in model.parameters():
        bound = p[0].numel() ** -0.5 if p.ndim > 1 else 0.05
        p.data = torch.from_numpy(r.uniform(-bound, bound, tuple(p.shape)).astype(np.float32))
    return model.cuda().eval()


def save(path):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision.transforms.functional import gaussian_blur
    spec = importlib.util.spec_from_file_location("models", SOURCE)
    models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(models)
    out = {}
    with torch.no_grad():
        for layout in ("default", "channels_last"):
            restorer = weights(models.build_restorer("compact"), 1)
            detector = weights(models.build_detector("tiny_unet"), 2)
            if layout == "channels_last":
                restorer, detector = (m.to(memory_format=torch.channels_last) for m in (restorer, detector))
            got = {s: [] for s in STAGES}
            high = torch.from_numpy(images()).cuda()
            for i in range(0, len(high), 8):
                blurred = gaussian_blur(high[i:i + 8], [7, 7], [1.2, 1.2])
                low = torch.clamp(F.interpolate(blurred, scale_factor=0.5, mode="bicubic", align_corners=False), 0, 1)
                eight = (low.cpu().numpy() * 255.0).round().astype(np.uint8)
                decoded = []
                for a in eight[:, 0]:
                    b = io.BytesIO()
                    Image.fromarray(a).save(b, format="JPEG", quality=50)
                    decoded.append(np.asarray(Image.open(b).convert("L")))
                # networks get exactly the same eight-bit input in every version, from the synthetic image itself
                fixed = torch.from_numpy((images()[i:i + 8] * 255).round().astype(np.float32) / 255.0).cuda()
                for s, v in (("low", low), ("restored", restorer(fixed)), ("probability", torch.sigmoid(detector(fixed)))):
                    got[s].append(v.cpu().numpy())
                got["eight_bit"].append(eight)
                got["jpeg50"].append(np.stack(decoded))
            out.update({f"{layout}/{s}": np.concatenate(v) for s, v in got.items()})
    out["about"] = np.array([torch.__version__, str(torch.backends.cudnn.version()), torch.cuda.get_device_name(), np.__version__])
    np.savez_compressed(path, **out)
    print(*out["about"], "| TF32 allowed:", torch.backends.cudnn.allow_tf32)


def compare(original, current):
    a, b = np.load(original), np.load(current)
    print("original:", *a["about"], "\ncurrent: ", *b["about"])
    pairs = [(f"original vs current, {n}", a, x, b, y) for n, x, y in (
        ("both default", "default", "default"), ("current channels last", "default", "channels_last"))]
    pairs.append(("current default vs current channels last", b, "default", b, "channels_last"))
    for name, p, x, q, y in pairs:
        print(name)
        for s in STAGES:
            u, v = p[f"{x}/{s}"].astype(np.float64), q[f"{y}/{s}"].astype(np.float64)
            d = np.abs(u - v).reshape(len(u), -1)
            print(f"  {s:12s} identical images {int((d.max(1) == 0).sum())}/{len(d)}; mean gap {d.mean():.2e}; largest gap {d.max():.2e}")


if __name__ == "__main__":
    save(sys.argv[2]) if sys.argv[1] == "save" else compare(*sys.argv[2:4])
