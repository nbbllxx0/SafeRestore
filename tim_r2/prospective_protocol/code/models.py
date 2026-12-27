"""Networks, training and per-image records. Training runs the authors' functions unchanged."""
from __future__ import annotations

import io
import os
import random
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import gaussian_blur

from common import StudyStop
from saferestore.degradation import forward_consistency, restore_methods
from saferestore.degradation_schedule import LEVELS, degrade_mixed_batch
from scripts import run_dataset_pipeline as pipeline

FEATURES = pipeline.FEATURES
FLAGS = ("has_defect", "evidence_loss", "activation")
COUNTS = ("mask_pixels", "called_in_mask", "called_outside")
NUMBERS = ("pixel_recall", "clean_fpr", *FEATURES)
COLUMNS = ("sample_id", "action", "severity", *FLAGS, *COUNTS, *NUMBERS)


def read_whole(path):
    with open(path, "rb") as stream:
        data = stream.read()
    if len(data) != os.path.getsize(path):
        raise StudyStop(f"incomplete read of {Path(path).name}")
    return io.BytesIO(data)


class Images(Dataset):
    """Same preparation as the authors' dataset class; complete reads only."""

    def __init__(self, root, ids, size=256, augment=False):
        self.root, self.ids, self.size, self.augment = Path(root), list(ids), size, augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i, size = self.ids[index], (self.size, self.size)
        with Image.open(read_whole(self.root / "images" / f"{i}.jpg")) as source:
            image = np.asarray(source.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        with Image.open(read_whole(self.root / "masks" / f"{i}.png")) as source:
            mask = np.asarray(source.convert("L").resize(size, Image.Resampling.NEAREST), dtype=np.uint8) > 0
        image = torch.from_numpy(image.copy()).unsqueeze(0)
        mask = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        if self.augment:
            for axis in (-1, -2):
                if random.random() < 0.5:
                    image, mask = torch.flip(image, (axis,)), torch.flip(mask, (axis,))
        return {"image": image, "mask": mask, "sample_id": i}


def check_schedule(settings):
    if [[level.name, level.blur_sigma, level.noise_std] for level in LEVELS] != settings["degradation"]["levels"]:
        raise StudyStop("the degradation levels differ from the approved ones")


def arguments(settings, seed):
    d, r = settings["detector"], settings["restorer"]
    return Namespace(seed=seed, batch_size=settings["batch_size"], detector_family=d["family"], detector_base=d["base"],
                     detector_epochs=d["epochs"], restorer_family=r["family"], restorer_channels=r["channels"],
                     restorer_blocks=r["blocks"], restorer_epochs=r["epochs"],
                     corruption_key=settings["degradation"]["key"])


def train_pair(settings, seed, root, training, checkpoint, device):
    """Detector, then restorer, then the pixel threshold. The random state is set once, before the detector."""
    check_schedule(settings)
    args, size = arguments(settings, seed), settings["working_size"]
    members = {"train": training, "detector_val": checkpoint}

    def make_loader(args, split, *, augment=False, shuffle=False):
        return DataLoader(Images(root, members[split], size, augment), batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=0, pin_memory=torch.cuda.is_available(),
                          generator=torch.Generator().manual_seed(args.seed))
    pipeline.make_loader = make_loader  # the authors' training functions take their images from here
    pipeline.seed_everything(seed)
    detector, detector_history = pipeline.train_detector(args, device)
    restorer, restorer_history = pipeline.train_restorer(args, device)
    threshold = pipeline.detector_threshold(detector, make_loader(args, "detector_val"), device,
                                            settings["target_pixel_rate"])
    return detector.eval(), restorer.eval(), threshold, {"detector": detector_history, "restorer": restorer_history}


def build(settings, device):
    args = arguments(settings, 0)
    return (pipeline.build_detector(args.detector_family, base=args.detector_base).to(device).eval(),
            pipeline.build_restorer(args.restorer_family, channels=args.restorer_channels,
                                    blocks=args.restorer_blocks).to(device).eval())


def load_pair(settings, folder, device):
    """The fitted networks and pixel threshold of one repetition."""
    detector, restorer = build(settings, device)
    detector.load_state_dict(torch.load(folder / "detector.pt", weights_only=True, map_location=device))
    restorer.load_state_dict(torch.load(folder / "restorer.pt", weights_only=True, map_location=device))
    pipeline.seed_everything(0)  # evaluation draws nothing from these generators; this fixes the cuDNN settings
    return detector, restorer


def native_actions(image, restorer):
    blurred = gaussian_blur(image, [5, 5], [1.0, 1.0])
    return {"raw_nearest": image, "smooth_bicubic": gaussian_blur(image, [3, 3], [0.8, 0.8]),
            "unsharp_bicubic": torch.clamp(image + 0.8 * (image - blurred), 0.0, 1.0), "learned": restorer(image)}


@torch.no_grad()
def records(settings, arm, root, ids, detector, restorer, threshold, device):
    """One row per image and action, in the order of ``ids``, by the rules of the submitted evaluation."""
    check_schedule(settings)
    loader = DataLoader(Images(root, ids, settings["working_size"]), batch_size=settings["batch_size"])
    actions, rows = settings["arms"][arm]["actions"], []
    for batch in loader:
        high, mask, names = batch["image"].to(device), batch["mask"].to(device).bool(), batch["sample_id"]
        if arm == "native":
            low, severity, candidates = high, ["none"] * len(names), native_actions(high, restorer)
        else:
            low, bicubic, severity = degrade_mixed_batch(high, names, split=settings["degradation"]["evaluation_split"],
                                                         corruption_key=settings["degradation"]["key"])
            candidates = {**restore_methods(low, tuple(high.shape[-2:])), "learned": restorer(bicubic)}
        if list(candidates) != actions:
            raise StudyStop("the actions differ from the approved ones")
        raw = torch.sigmoid(detector(candidates["raw_nearest"]))
        inside, outside = mask.flatten(1).sum(1), (~mask).flatten(1).sum(1)
        for action, image in candidates.items():
            p = torch.sigmoid(detector(image))
            call = p >= threshold
            hit, false = (call & mask).flatten(1).sum(1), (call & ~mask).flatten(1).sum(1)
            recall = torch.where(inside > 0, hit.float() / inside.clamp_min(1), torch.ones_like(hit, dtype=torch.float32))
            rate = false.float() / outside.clamp_min(1)
            values = {
                "has_defect": inside > 0,
                "evidence_loss": (inside > 0) & (recall < settings["recall_floor"]),
                "activation": rate > settings["activation_limit"],
                "mask_pixels": inside, "called_in_mask": hit, "called_outside": false,
                "pixel_recall": recall, "clean_fpr": rate,
                "entropy": pipeline._binary_entropy(p).flatten(1).mean(1),
                "forward_consistency": forward_consistency(image, low),
                "detector_disagreement": (p - raw).abs().flatten(1).mean(1),
                "evidence_shift": (p.flatten(1).mean(1) - raw.flatten(1).mean(1)).abs(),
                "restoration_residual": (image - candidates["raw_nearest"]).abs().flatten(1).mean(1),
                "high_probability_area": (p >= 0.5).flatten(1).float().mean(1)}
            values = {k: v.cpu().tolist() for k, v in values.items()}
            for k, name in enumerate(names):
                row = {key: int(v[k]) if key in FLAGS + COUNTS else float(v[k]) for key, v in values.items()}
                if not all(np.isfinite(row[key]) for key in NUMBERS):
                    raise StudyStop("a record holds a value that is not finite")
                rows.append({"sample_id": name, "action": action, "severity": severity[k], **row})
    return rows


def to_table(rows, columns=COLUMNS):
    return ",".join(columns) + "\n" + "".join(",".join(str(r[c]) for c in columns) + "\n" for r in rows)


def from_rows(raw):
    """Numbers back from a table. Python writes floats so that they read back unchanged."""
    return [{**r, **{k: int(r[k]) for k in FLAGS + COUNTS}, **{k: float(r[k]) for k in NUMBERS}} for r in raw]
