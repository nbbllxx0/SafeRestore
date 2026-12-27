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
sys.path[:0] = [str(TASK), str(TASK / "guard"), str(TASK / "tools")]
import carinthia_guard as cg  # noqa: E402
import guard_protocol as gp  # noqa: E402
import run_guarded  # noqa: E402


def fake(name):
    return hashlib.md5(f"fixture {name}".encode()).hexdigest()


# name: (label, 0.98 component, role)
WORLD = {
    "d0": (3, "c1", "training"), "d1": (6, "c1", "training"), "d2": (3, "c2", "checkpoint_selection"),
    "d3": (3, "c3", "score_fitting"), "d4": (3, "c4", "tuning"), "d5": (3, "c5", "preview_source"),
    "d6": (3, "c5", "preview_source"), "d7": (1, "c6", None),
    "q0": (3, "e1", "eligible_qualification"), "q1": (3, "e1", "eligible_qualification"),
    "q2": (6, "e2", "eligible_qualification"),
    "t0": (3, "e3", "eligible_test"), "t1": (3, "e4", "eligible_test"),
    "l0": (3, "c1", "quarantined"), "l1": (6, "c5", "quarantined"),
}


def picture(name, component):
    """Images of one component are nearly the same, images of different components are not."""
    base = np.random.default_rng(int(component[1:]) + 100 * (component[0] == "e")).integers(40, 200, (8, 8))
    noise = np.random.default_rng(int(fake(name)[:6], 16)).integers(0, 9, (64, 64))
    return Image.fromarray((np.kron(base, np.ones((8, 8), int)) + noise).astype("uint8"))


PICTURES = {fake(n): picture(n, v[1]) for n, v in WORLD.items()}
REPRESENTATIVES = {"q0", "q2", "t0", "t1"}
INVENTORY = {fake(n): v[0] for n, v in WORLD.items()}
# Similar pairs that give the components above, and the numbers that the guard gives those components.
LINKS = [(fake(a), fake(b), 0.99) for a, b in (("d0", "d1"), ("d0", "l0"), ("d5", "d6"), ("d6", "l1"), ("q0", "q1"))]
NUMBERS = gp.components_from_links([(*sorted(p[:2]), "0.990000") for p in LINKS], INVENTORY)["0.98"]
WORLD = {n: (label, NUMBERS[fake(n)], role) for n, (label, _, role) in WORLD.items()}
CONFIGURATION = {"evaluation": {
    "qualification": {"cells": ["gate 1", "gate 2"], "columns": ["score"]},
    "test": {"cells": ["portfolio", "tuning-selected", "acquired, ungated"], "references": ["acquired, ungated"],
             "columns": []}}}
DECISIONS = {"cells": {"portfolio": "evaluate", "tuning-selected": "not_qualified", "acquired, ungated": "evaluate"}}
BY_PROGRAM = {"program_sha256": gp.GROUPING_PROGRAM_DIGEST}
STAGE = {"test_open": "qualification", "test_locked": "test"}


def observations(stage, names=None, cells=None):
    """Observation table of a stage; the first image of every cell carries both incidents."""
    names = names or [n for n, v in WORLD.items() if v[2] == f"eligible_{stage}"]
    cells = cells or (CONFIGURATION["evaluation"][stage]["cells"] if stage == "qualification"
                      else [c for c, v in DECISIONS["cells"].items() if v == "evaluate"])
    out = "sample_id,cell," + ("evidence_loss,activation,score" if stage == "qualification"
                               else "accepted,evidence_loss,activation") + "\n"
    for cell in cells:
        for k, n in enumerate(names):
            hit = int(k == 0)
            values = f"{hit},{hit},0.5" if stage == "qualification" else f"1,{hit},{hit}"
            out += f'{fake(n)},"{cell}",{values}\n'
    return out


def manifest_records(development=True):
    out = []
    for name, (label, component, role) in WORLD.items():
        if role and (development or role in gp.ELIGIBLE_ROLES + ("quarantined",)):
            out.append({"sample_id": fake(name), "label": label, "component": component, "role": role,
                        "representative": name in REPRESENTATIVES})
    return out


def dump(path, value):
    Path(path).write_text(json.dumps(value), encoding="utf-8")
    return Path(path)


def note(path, study, names=(), **more):
    """What the guard writes beside a file that a guarded process of ``study`` has noted."""
    return dump(f"{path}{gp.NOTE}", {"sha256": gp.sha256_file(path), "study": study, **more,
                                     "sample_ids": sorted(fake(n) for n in names)})


class Universe:
    """A complete synthetic dataset, study and guard configuration."""

    def __init__(self, root):
        self.root = root
        self.original, self.view = root / "authors" / "data", root / "private" / "view"
        self.work = root / "work"
        self.study = root / "study"
        for folder in (self.original, self.view, self.work, self.study, root / "allowlists", root / "authors" / "splits"):
            folder.mkdir(parents=True)
        inventory = {fake(n): v[0] for n, v in WORLD.items()}
        reserved = {fake(n): v[0] for n, v in WORLD.items() if n[0] in "qtl"}
        for base in (self.original, self.view):
            (base / "images").mkdir()
            (base / "masks").mkdir()
            ids = [i for i in inventory if base == self.original or i not in reserved]
            for i in ids:
                PICTURES[i].save(base / "images" / f"{i}.jpg")
                Image.new("L", (8, 8), 0).save(base / "masks" / f"{i}.png")
            with (base / "carinthia-s.csv").open("w", newline="") as stream:
                w = csv.writer(stream, delimiter=";")
                w.writerow(["image_path", "mask_path", "filename", "label"])
                w.writerows([f"images/{i}.jpg", f"masks/{i}.png", i, inventory[i]] for i in ids)
        rows = [{"sample_id": i, "label": c, "split": "train"} for i, c in inventory.items()]
        self.split = dump(root / "authors" / "splits" / "carinthia_s_v4.json",
                          {"dataset": "carinthia_s", "version": 4, "records": rows})
        self.guarded_split = dump(self.work / "train_allowed.json", {
            "dataset": "carinthia_s", "version": 4, "records": [r for r in rows if r["sample_id"] not in reserved]})
        dump(root / "private" / "reserved.json", reserved)
        dump(root / "private" / "inventory.json", inventory)
        dump(root / "allowlists" / "v4_train.json", {i: c for i, c in inventory.items() if i not in reserved})
        self.inventory, self.reserved = inventory, reserved
        self.config = {
            "full_root": str(self.original), "view_root": str(self.view), "private": str(root / "private"),
            "allowlists": str(root / "allowlists"), "state_dir": str(root / "state"),
            "descriptive_dir": str(root / "linked"), "grouping_dir": str(root / "grouping"),
            "metadata_files": [str(self.split), str(self.original / "carinthia-s.csv")],
            "protected_roots": [str(root / "authors")],
            "minimum": {"eligible_components": 4, "eligible_qualification": 2, "eligible_test": 2},
            "reserved_digest": cg.label_digest(reserved), "inventory_digest": cg.label_digest(inventory)}
        self.config_file = dump(root / "config.json", self.config)
        self.state = gp.StudyState(root / "state", inventory, reserved, self.config["minimum"], self.original)
        self.components = self.study / "components.csv"
        self.links = self.study / "links.csv"
        self.links.write_text(gp.render_links(LINKS))
        self.components.write_text(gp.render_components(gp.read_links(self.links, inventory), inventory))
        for path in (self.links, self.components):
            note(path, "grouping", **BY_PROGRAM, kind=path.stem)

    def bindings(self, state):
        s = self.study

        def listing(name, study, names, contents):
            for content, data in contents.items():
                (s / content).write_text(data)
                note(s / content, study, names)
            value = {"files": {content: gp.sha256_file(s / content) for content in contents}}
            if study != "prospective":
                value["records"] = next(iter(contents))
            return dump(s / name, value)
        stage = STAGE.get(state)
        names = [n for n, v in WORLD.items() if v[2] == f"eligible_{stage}"]
        if stage:
            self.journal(stage, names)
        if state == "protocol_approved":
            sha = gp.sha256_file(self.components)
            files = {"t2_role_manifest": dump(s / "t2_roles.json", {"components_sha256": sha, "records": manifest_records(False)}),
                     "role_manifest": dump(s / "roles.json", {"components_sha256": sha, "records": manifest_records()}),
                     "components": self.components, "links": self.links}
            files["configuration"] = dump(s / "configuration.json", CONFIGURATION)
            for key in ("feasibility", "protocol", "analysis_plan"):
                files[key] = s / f"{key}.txt"
                files[key].write_text(key)
            return files
        if state == "qualification_open":
            return {"fitted_artifacts": listing("fitted.json", "prospective", ["d0"], {"detector.bin": "weights"}),
                    "go_decision": dump(s / "go.json", {"go": True})}
        if state == "test_open":
            note(dump(s / "locked.json", DECISIONS), stage, names)
            return {"qualification_outputs": listing("qout.json", stage, names, {
                        "qualification.csv": observations(stage), "rates.txt": "rate 0.5"}),
                    "locked_decisions": s / "locked.json"}
        if state == "test_locked":
            return {"test_outputs": listing("tout.json", stage, names, {"test.csv": observations(stage)})}
        return {"completion_record": dump(s / "complete.json", self.state.completion())}

    def journal(self, stage, names, kinds=("image", "mask")):
        """The journal that the guard leaves when a guarded process of the stage reads these files."""
        folder = self.root / "state" / "access"
        folder.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({"kind": k, "sample_id": fake(n), "sha256": self.digest(n, k)}) + "\n" for n in names for k in kinds]
        (folder / f"{stage}_fixture.jsonl").write_text("".join(lines))

    def digest(self, name, kind):
        folder, suffix = gp.DATASET_FILES[kind]
        return gp.sha256_file(self.original / folder / f"{fake(name)}{suffix}")

    def group(self):
        """Run the grouping program on the synthetic images, as run_guarded.py does."""
        env = run_guarded.environment("grouping", config=self.config_file, script=cg.GROUPING_PROGRAM)
        done = subprocess.run([sys.executable, str(cg.GROUPING_PROGRAM)], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def approval(self, state, bindings, **changes):
        value = {"stage": state, "decision": "approved", "approved_by": "Fixture Author", "statement": "synthetic",
                 "binds": {k: gp.sha256_file(p) for k, p in bindings.items()}, **changes}
        return dump(self.study / f"approval_{state}.json", value)

    def step(self, state):
        files = self.bindings(state)
        self.state.advance(state, files, self.approval(state, files) if state in gp.NEEDS_APPROVAL else None)

    def advance_to(self, target):
        for state in gp.STATES[1:gp.STATES.index(target) + 1]:
            self.step(state)

    def run(self, code, mode="development", study=None, extra_env=None):
        """Run code in a guarded child process on this synthetic dataset."""
        script = self.work / "script.py"
        paths = [str(self.original), str(self.view), str(self.work), str(self.root)]
        script.write_text("import sys, json\nfrom pathlib import Path\n"
                          f"FULL, VIEW, WORK, ROOT = map(Path, {paths!r})\n"
                          # A script that spelled out a reserved identifier would itself be refused.
                          "import hashlib\nID = {n: hashlib.md5(f'fixture {n}'.encode()).hexdigest() "
                          f"for n in {list(WORLD)!r}}}\n" + code, encoding="utf-8")
        if mode == "development":
            study = study or "historical"
        trace = self.root / ("linked" if mode == "posttest" else "") / "trace.jsonl"
        env = run_guarded.environment(mode, study, trace, self.config_file, script)
        env.update(extra_env or {})
        done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
        denied = any(t in done.stderr for t in ("[guard:", "GuardDenied", "GuardImportDenied"))
        return SimpleNamespace(ok=done.returncode == 0, denied=denied and done.returncode not in (0, 97),
                               out=done.stdout.strip(), err=done.stderr, code=done.returncode)


@pytest.fixture
def world(tmp_path):
    return Universe(tmp_path)


@pytest.fixture(scope="session")
def real():
    return cg.Guard()
