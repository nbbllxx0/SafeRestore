"""Settings, files and roles of the study. Used by every stage script.

A stage script runs in a process started by study.py. It accepts only the configuration that the
authors approved (the guard knows its digest) and only the code that this configuration lists.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "authors" / "src"), str(HERE / "authors")]


class StudyStop(RuntimeError):
    """The study may not go on. Nothing is repaired automatically."""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_frozen_files(folder, frozen):
    for name, digest in frozen.items():
        path = Path(folder, name)
        if not path.is_file() or sha256_file(path) != digest:
            raise StudyStop(f"frozen file changed or missing: {name}")


def environment_now():
    """Versions that can change a computed value."""
    import platform

    import numpy
    import PIL
    import scipy
    import sklearn
    import torch
    import torchvision
    return {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "pillow": PIL.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def representative_rank(rule, i):
    """Place in the representative order that was fixed with the allocation."""
    return hashlib.sha256(f"{rule['key']}|{rule['purpose']}|{i}".encode()).hexdigest(), i


def first_of_each(groups, rule):
    """{image: group} -> one image per group, the first in the representative order."""
    members = {}
    for i, g in groups.items():
        members.setdefault(g, []).append(i)
    return sorted(min(m, key=lambda i: representative_rank(rule, i)) for m in members.values())


class Study:
    """The approved configuration together with the guard of this process."""

    def __init__(self, path):
        import carinthia_guard
        self.guard = carinthia_guard.active()
        path = Path(path).resolve()
        if sha256_file(path) not in self.guard.approved:
            raise StudyStop("the configuration is not the approved one")
        if os.environ.get("KOLEKTOR_SDD2_ROOT"):
            raise StudyStop("KOLEKTOR_SDD2_ROOT must not be set in this study")
        config = json.loads(path.read_text(encoding="utf-8"))
        self.folder, self.settings, self.evaluation = path.parent, config["settings"], config["evaluation"]
        check_frozen_files(self.folder, config["frozen_files"])
        if environment_now() != config["environment"]:
            raise StudyStop(f"environment differs from the approved one: {environment_now()}")
        self.development, self.results, self.components_file = (
            (self.folder / config["paths"][k]).resolve() for k in ("development", "evaluation", "components"))
        self.root = os.environ["CARINTHIA_S_ROOT"]
        self.labels = self.guard.inventory

    # ---------------------------------------------------------------- roles
    def ids(self, role):
        ids = sorted(self.guard.role_ids(role))
        if len(ids) != self.settings["role_images"][role]:
            raise StudyStop(f"{role} holds {len(ids)} images, not the approved number")
        return ids

    def components(self, ids, threshold="0.98"):
        return self.guard.components_for(self.components_file, ids, threshold)

    def representatives(self, ids, role):
        """One image per 0.98 component of a complete eligible role."""
        chosen = first_of_each(self.components(ids), self.settings["representative"])
        if len(chosen) != self.settings["role_representatives"][role]:
            raise StudyStop(f"{role} has {len(chosen)} representatives, not the approved number")
        return chosen

    def representatives_095(self, representatives, role):
        """One image per surviving 0.95 component: the 0.98 representative that comes first in the order."""
        surviving = set(self.settings["sensitivity"]["components"][role])
        groups = {i: c for i, c in self.components(representatives, "0.95").items() if c in surviving}
        if set(groups.values()) != surviving:
            raise StudyStop("the surviving 0.95 components are not those of the approved list")
        return first_of_each(groups, self.settings["representative"])

    # ---------------------------------------------------------------- files
    def write_once(self, path, data, ids):
        """Write a result and note its origin. A repeated run must give the same contents, or the study stops."""
        path = Path(path)
        data = data if isinstance(data, bytes) else data.encode("utf-8")
        if path.exists():
            with open(path, "rb") as stream:
                if stream.read() != data:
                    raise StudyStop(f"a repeated run changed {path.name}: stop and report")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as stream:
            stream.write(data)
        self.guard.note_binary(path, ids)

    def write_json(self, path, value, ids):
        self.write_once(path, json.dumps(value, indent=1, allow_nan=False), ids)

    @staticmethod
    def read_json(path):
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)

    def write_listing(self, path, files, ids, **more):
        """The list of outputs that a step of the study binds: names relative to its folder, with digests."""
        folder = Path(path).parent
        files = {os.path.relpath(f, folder).replace("\\", "/"): sha256_file(f) for f in files}
        self.write_json(path, {"files": files, **more}, ids)


def cell_name(*parts):
    return "|".join(str(p) for p in parts)


def cells_of(settings):
    """(arm, repetition number, target) of every analysis, in reporting order."""
    return [(arm, r, t) for arm in settings["arms"] for r in range(1, len(settings["repetitions"]) + 1)
            for t in settings["targets"]]
