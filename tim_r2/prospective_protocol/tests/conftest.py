"""A complete synthetic study: images with bright squares as defects, all roles, the guard's own fixture mode."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

TASK = Path(__file__).resolve().parents[1]
GUARD = TASK.parent / "T13"
sys.path[:0] = [str(TASK / "code"), str(TASK / "tools"), str(GUARD), str(GUARD / "guard")]
import build_configuration as bc  # noqa: E402
import carinthia_guard as cg  # noqa: E402
import common  # noqa: E402
import guard_protocol as gp  # noqa: E402
import run_guarded  # noqa: E402
import study as control  # noqa: E402

ROLES = {"training": 160, "checkpoint_selection": 30, "score_fitting": 60, "tuning": 80, "preview_source": 60,
         "eligible_qualification": 160, "eligible_test": 80, "quarantined": 6}
SHORT = {"training": "a", "checkpoint_selection": "b", "score_fitting": "c", "tuning": "d", "preview_source": "e",
         "eligible_qualification": "q", "eligible_test": "t", "quarantined": "l"}
KEY = {"key": "fixture", "purpose": "representative"}


def fake(name):
    return hashlib.md5(f"study fixture {name}".encode()).hexdigest()


def picture(name, clean):
    """Grey texture with, unless clean, one bright square whose contrast varies."""
    rng = np.random.default_rng(int(fake(name)[:8], 16))
    image, mask = rng.normal(90, 6, (128, 128)), np.zeros((128, 128), np.uint8)
    if not clean:
        side, (y, x) = int(rng.integers(14, 34)), rng.integers(4, 90, 2)
        image[y:y + side, x:x + side] += rng.uniform(12, 90)
        mask[y:y + side, x:x + side] = 255
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)), Image.fromarray(mask)


class SyntheticStudy:
    def __init__(self, root, required=1):
        self.root, self.names = root, {}
        for role, n in ROLES.items():
            for k in range(n):
                self.names[fake(f"{SHORT[role]}{k}")] = (role, 6 if k % 40 == 0 else 3, f"{SHORT[role]}{k}")
        self.ids = {role: [i for i, v in self.names.items() if v[0] == role] for role in ROLES}
        inventory = {i: v[1] for i, v in self.names.items()}
        self.reserved = {i: c for i, c in inventory.items() if self.names[i][0] in ("eligible_qualification", "eligible_test", "quarantined")}
        self.original, self.view, self.task = root / "authors" / "data", root / "private" / "view", root / "task"
        for folder in (root / "allowlists", self.task / "logs"):
            folder.mkdir(parents=True)
        for base in (self.original, self.view):
            (base / "images").mkdir(parents=True)
            (base / "masks").mkdir()
            here = [i for i in inventory if base == self.original or i not in self.reserved]
            for i in here:
                image, mask = picture(self.names[i][2], inventory[i] == 6)
                image.save(base / "images" / f"{i}.jpg", quality=95)
                mask.save(base / "masks" / f"{i}.png")
            with (base / "carinthia-s.csv").open("w", newline="") as stream:
                w = csv.writer(stream, delimiter=";")
                w.writerow(["image_path", "mask_path", "filename", "label"])
                w.writerows([f"images/{i}.jpg", f"masks/{i}.png", i, inventory[i]] for i in here)
        self.dump(root / "private" / "reserved.json", self.reserved)
        self.dump(root / "private" / "inventory.json", inventory)
        # 0.98: two qualification images and two test images form pairs; quarantined images sit with training images.
        # 0.95: a qualification image touches tuning, a qualification and a test image are linked, two qualification images merge.
        pair = lambda a, b, c: (fake(a), fake(b), c)  # noqa: E731
        links = [pair("q1", "q2", 0.99), pair("t1", "t2", 0.985), pair("q3", "d5", 0.96), pair("q4", "t4", 0.955),
                 pair("q5", "q6", 0.97)] + [pair(f"l{k}", f"a{k}", 0.99) for k in range(ROLES["quarantined"])]
        grouping = root / "grouping"
        grouping.mkdir()
        self.links, self.components = grouping / "links.csv", grouping / "components.csv"
        self.links.write_text(gp.render_links(links), newline="\n")
        self.components.write_text(gp.render_components(gp.read_links(self.links, inventory), inventory), newline="\n")
        for path in (self.links, self.components):
            self.dump(f"{path}{gp.NOTE}", {"sha256": gp.sha256_file(path), "study": "grouping", "kind": path.stem,
                                          "program_sha256": gp.GROUPING_PROGRAM_DIGEST})
        table = {t: g for t, g in gp.components_from_links(gp.read_links(self.links, inventory), inventory).items()}
        self.table = table
        self.representatives = {role: common.first_of_each({i: table["0.98"][i] for i in self.ids[role]}, KEY)
                                for role in gp.ELIGIBLE_ROLES}
        kept = {i for r in self.representatives.values() for i in r}
        records = [{"sample_id": i, "label": inventory[i], "component": table["0.98"][i], "role": v[0],
                    "representative": i in kept} for i, v in self.names.items()]
        sha = gp.sha256_file(self.components)
        self.dump(self.task / "role_manifest.json", {"components_sha256": sha, "records": records})
        self.dump(self.task / "t2_roles.json", {"components_sha256": sha, "records": [r for r in records if r["sample_id"] in self.reserved]})
        for name in ("PROTOCOL.md", "ANALYSIS_PLAN.md", "feasibility.md"):
            (self.task / name).write_text(f"synthetic {name}")
        touched, owner = {table["0.95"][i] for i in inventory if i not in self.reserved}, {}
        for i in kept:
            owner.setdefault(table["0.95"][i], set()).add(self.names[i][0])
        self.surviving = {role: sorted(c for c, r in owner.items() if r == {role} and c not in touched) for role in gp.ELIGIBLE_ROLES}
        settings = json.loads(json.dumps(bc.SETTINGS))
        settings.update(
            repetitions=[501, 503], working_size=64, representative=KEY, role_images=ROLES,
            role_representatives={r: len(v) for r, v in self.representatives.items()},
            sensitivity={"threshold": "0.95", "components": self.surviving, "minimum": {"eligible_qualification": 50, "eligible_test": 20}},
            preview={"draws": 6, "seed": 20260116, "required": required,
                     "units": {"tuning": {"3": 78, "6": 2}, "preview_source": {"3": 156, "6": 3}}})
        settings["detector"]["epochs"], settings["restorer"]["epochs"] = 5, 1
        paths = {"development": "../development", "evaluation": "../evaluation", "components": "../grouping/components.csv",
                 "protocol": {"t2_role_manifest": "t2_roles.json", "links": "../grouping/links.csv",
                              "components": "../grouping/components.csv", "feasibility": "feasibility.md",
                              "role_manifest": "role_manifest.json", "protocol": "PROTOCOL.md", "analysis_plan": "ANALYSIS_PLAN.md"}}
        frozen = {str(p): gp.sha256_file(p) for p in bc.code_files()}
        frozen["ANALYSIS_PLAN.md"] = gp.sha256_file(self.task / "ANALYSIS_PLAN.md")
        self.configuration = self.task / "configuration.json"
        (self.task / "evidence.txt").write_text("synthetic evidence")
        listed = {*frozen, *paths["protocol"].values(), "configuration.json", "evidence.txt"}
        self.dump(self.configuration, bc.configuration(settings, paths, frozen, listed))
        self.write_manifest()
        self.settings = settings
        self.guard_config = self.dump(root / "guard.json", {
            "full_root": str(self.original), "view_root": str(self.view), "private": str(root / "private"),
            "allowlists": str(root / "allowlists"), "state_dir": str(root / "state"), "descriptive_dir": str(root / "linked"),
            "grouping_dir": str(grouping), "metadata_files": [str(self.original / "carinthia-s.csv")],
            "protected_roots": [str(root / "authors")],
            "minimum": {"eligible_components": 200, "eligible_qualification": 100, "eligible_test": 50},
            "reserved_digest": cg.label_digest(self.reserved), "inventory_digest": cg.label_digest(inventory)})

    @staticmethod
    def dump(path, value):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(value), encoding="utf-8")
        return Path(path)

    def write_manifest(self, leave_out=()):
        listed = json.loads(self.configuration.read_text(encoding="utf-8"))["manifest_files"]
        return self.dump(self.task / "MANIFEST.json", {"files": {n: gp.sha256_file(self.task / n) for n in listed if n not in leave_out}})

    def control(self):
        return control.Control(self.configuration, self.guard_config)

    def approve(self, step, **changes):
        """What the authors would fill in. Only a fixture ever writes this."""
        form = json.loads(self.control().request(step).read_text(encoding="utf-8"))
        form.update(decision="approved", approved_by="Fixture Author", statement="synthetic study",
                    accepts={k: True for k in form["accepts"]}, answers={k: "synthetic answer" for k in form["answers"]})
        form.update(changes)
        return self.dump(self.task / "approvals" / f"{step}.json", form)

    def probe(self, code, mode, study=None):
        """Run code in a guarded process of a mode; tells whether it was refused."""
        script = self.root / "probe.py"
        script.write_text("import hashlib, os\nfrom pathlib import Path\nROOT = Path(os.environ['CARINTHIA_S_ROOT'])\n"
                          f"FULL = Path({str(self.original)!r})\nWORK = Path({str(self.root)!r})\n"
                          "ID = lambda n: hashlib.md5(f'study fixture {n}'.encode()).hexdigest()\n" + code, encoding="utf-8")
        env = run_guarded.environment(mode, study, None, self.guard_config, script)
        done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
        return SimpleNamespace(ok=done.returncode == 0, closed=done.returncode == 97,
                               denied=done.returncode not in (0, 97) and "GuardDenied" in done.stderr, err=done.stderr, out=done.stdout)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return SyntheticStudy(tmp_path_factory.mktemp("study"))


@pytest.fixture
def fresh(tmp_path):
    return SyntheticStudy(tmp_path)


@pytest.fixture
def unattainable(tmp_path):
    """A study whose preview can never reach the required number of draws."""
    return SyntheticStudy(tmp_path, required=7)
