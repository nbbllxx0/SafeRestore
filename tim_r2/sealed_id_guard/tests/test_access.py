"""Guarded child processes on a synthetic dataset: what each mode and state can open."""
import json
import re
import shutil

import numpy as np
import pytest

import guard_protocol as gp
from conftest import WORLD, fake

TABLE = """
from PIL import Image
out = {}
for n, i in ID.items():
    row = []
    for folder, suffix in (("images", ".jpg"), ("masks", ".png")):
        got = False
        for root in (FULL, VIEW):
            try:
                Image.open(root / folder / (i + suffix)).load()
                got = True
            except (PermissionError, FileNotFoundError):
                pass
        row.append(got)
    out[n] = row
print(json.dumps(out))
"""
OPENS = {  # mode, study -> states in which the process may start
    ("development", "historical"): gp.STATES,
    ("development", "prospective"): gp.STATES[1:],
    ("grouping", None): (),  # a script of its own never starts in this mode: see test_grouping.py
    ("identifier", None): gp.STATES,
    ("qualification", None): ("qualification_open",),
    ("test", None): ("test_open",),
    ("report", None): ("test_locked", "post_test"),
    ("posttest", None): ("post_test",),
}


@pytest.mark.parametrize("state", gp.STATES)
def test_access_matrix(world, state):
    """Every mode in every state, for every image and every mask."""
    world.advance_to(state)
    for (mode, study), states in OPENS.items():
        r = world.run(TABLE, mode, study)
        assert r.code == (0 if state in states else 97), (mode, study, state, r.err)
        if not r.ok:
            continue
        for name, got in json.loads(r.out).items():
            role = WORLD[name][2]
            if mode in ("identifier", "report"):
                expected = [False, False]
            elif mode == "development":
                expected = [name[0] == "d" and (study == "historical" or role is not None)] * 2
            elif mode == "posttest":
                expected = [role == "quarantined"] * 2
            else:
                expected = [role == f"eligible_{mode}"] * 2
            assert got == expected, (mode, study, state, name)


def test_process_without_valid_mode_or_root_stops(world):
    for change in ({"CARINTHIA_GUARD_MODE": "everything"}, {"CARINTHIA_GUARD_MODE": ""}, {"CARINTHIA_S_ROOT": ""},
                   {"CARINTHIA_S_ROOT": str(world.original)}, {"KOLEKTOR_SDD2_ROOT": str(world.original)}):
        r = world.run("print('ran')", extra_env=change)
        assert r.code == 97 and "ran" not in r.out


def test_altered_reserved_list_or_inventory_stops_the_process(world):
    for name in ("reserved.json", "inventory.json"):
        path = world.root / "private" / name
        text = path.read_text()
        value = json.loads(text)
        value.pop(fake("q0"))
        path.write_text(json.dumps(value))
        assert world.run("print('ran')").code == 97
        path.write_text(text)
    assert world.run("print('ran')").ok


def test_altered_manifest_closes_later_modes(world):
    world.advance_to("qualification_open")
    path = world.study / "roles.json"
    path.write_text(path.read_text() + " ")
    for mode, study in (("qualification", None), ("development", "prospective")):
        assert world.run("print('ran')", mode, study).code == 97


@pytest.mark.parametrize("role,ids,ok", [
    ("v4_train", "[ID['d0'], ID['d1']]", True),
    ("v4_train", "[ID['d0'], ID['q0']]", False),
    ("v4_train", "[ID['d0'], ID['l0']]", False),
    ("v4_train", "[ID['d0'], ID['d0']]", False),
    ("v4_train", "['0' * 32]", False),
    ("v4_train", "['wafer.jpg']", False),
    ("v4_train", "[]", False),
    ("v9_train", "[ID['d0']]", False),
    ("../private/reserved", "[ID['d0']]", False),
])
def test_historical_lists(world, role, ids, ok):
    r = world.run(f"import carinthia_guard as g\ng.active().authorise({role!r}, {ids})\nprint('go')")
    assert (r.ok, r.denied) == (ok, not ok), r.err


def test_prospective_roles(world):
    world.advance_to("protocol_approved")
    for role, name, ok in (("training", "d0", True), ("tuning", "d4", True), ("tuning", "d0", False),
                           ("training", "l0", False), ("eligible_test", "t0", False), ("training", "d7", False)):
        r = world.run(f"import carinthia_guard as g\ng.active().authorise({role!r}, [ID[{name!r}]])", study="prospective")
        assert (r.ok, r.denied) == (ok, not ok), (role, name, r.err)


def test_historical_training_default_fails_before_any_image(world):
    code = "p = Path({!r})\nrecords = json.loads(p.read_text())['records']\nprint('listed')\n"
    r = world.run(code.format(str(world.split)))
    assert r.denied and not r.out
    assert world.run(code.format(str(world.guarded_split))).ok


def test_library_calls_need_a_guarded_process():
    import carinthia_guard
    with pytest.raises(gp.GuardDenied):
        carinthia_guard.require_loader([{"sample_id": fake("d0")}], "train")


def plant(world):
    """Files that an earlier, unguarded step could have left behind."""
    w, ids = world.work, [fake("d0"), fake("q0")]
    (w / "records.csv").write_text("sample_id,invention_error\n" + "".join(f"{i},1\n" for i in ids))
    (w / "upper.txt").write_text(fake("q0").upper())
    (w / "dashed.txt").write_text(re.sub(r"(.{8})(.{4})(.{4})(.{4})", r"\1-\2-\3-\4-", fake("q0"), count=1))
    (w / "joined.dat").write_text("ab1" + "".join(ids))
    (w / "wide.dat").write_bytes(fake("q0").encode("utf-32-le"))
    np.save(w / "scores.npy", np.arange(4))
    np.savez_compressed(w / "cache.npz", ids=np.array(ids))
    shutil.copyfile(world.original / "images" / f"{fake('q0')}.jpg", w / "renamed.jpg")
    shutil.copyfile(world.original / "masks" / f"{fake('q0')}.png", w / "renamed.png")
    (w / f"{fake('q0')}.csv").write_text("no identifier inside")
    return ["records.csv", "upper.txt", "dashed.txt", "joined.dat", "wide.dat", "scores.npy", "cache.npz",
            "renamed.jpg", "renamed.png", "Q0.csv"]


@pytest.mark.parametrize("study,state", [("historical", "sealed"), ("prospective", "protocol_approved")])
def test_caches_are_refused(world, study, state):
    world.advance_to(state)
    for name in plant(world):
        r = world.run(f"open(WORK / {name!r}.replace('Q0', ID['q0']), 'rb').read()\nprint('read')", study=study)
        assert r.denied and not r.out, name


SIDE_DOORS = {
    "os.open": "import os\nos.open(MASK, os.O_RDONLY)",
    "read and write": "open(MASK, 'r+b')",
    "numpy": "import numpy as np\nnp.fromfile(MASK, dtype='u1')",
    "copy": "import shutil\nshutil.copyfile(MASK, WORK / 'x.png')",
    "copy2": "import shutil\nshutil.copy2(MASK, WORK / 'x.png')",
    "copytree": "import shutil\nshutil.copytree(FULL, WORK / 'all')",
    "hard link": "import os\nos.link(MASK, WORK / 'x.png')",
    "symbolic link": "import os\nos.symlink(MASK, WORK / 'x.png')",
    "rename": "import os\nos.rename(MASK, WORK / 'x.png')",
    "folder rename": "import os\nos.rename(FULL, WORK / 'all')",
    "long path": "open('\\\\\\\\?\\\\' + str(MASK), 'rb')",
    "dotted path": "open(FULL / 'images' / '..' / 'masks' / MASK.name, 'rb')",
    "upper case": "open(str(MASK).upper(), 'rb')",
    "stream name": "open(str(MASK) + '::$DATA', 'rb')",
    "shell": "import os\nos.system('echo x')",
    "other program": "import subprocess\nsubprocess.run(['cmd', '/c', 'echo', 'x'], check=True)",
    "isolated child": "import subprocess\nsubprocess.run([sys.executable, '-I', '-c', 'print(1)'], check=True)",
    "child without settings": "import subprocess, os\n"
        "subprocess.run([sys.executable, '-c', '1'], env={'SystemRoot': os.environ['SystemRoot']}, check=True)",
    "cleared settings": "import subprocess, os\nos.environ.pop('CARINTHIA_GUARD_MODE')\n"
        "subprocess.run([sys.executable, '-c', '1'], check=True)",
    "other mode child": "import subprocess, os\nos.environ['CARINTHIA_GUARD_MODE'] = 'grouping'\n"
        "subprocess.run([sys.executable, '-c', '1'], check=True)",
    "second install": "import carinthia_guard as g\ng.Guard().install('grouping')",
    "native reader": "import cv2",
    "torchvision reader": "from torchvision.io import read_image\nread_image(str(MASK))",
}


REASONS = {  # the refusal must come from the intended rule
    "copytree": "copying a folder", "folder rename": "copying a folder", "shell": "unguarded child",
    "other program": "other than guarded Python", "isolated child": "skips the guard",
    "child without settings": "without the guard settings", "cleared settings": "without the guard settings",
    "other mode child": "without the guard settings", "second install": "keeps the mode", "native reader": "import of cv2",
}


@pytest.mark.parametrize("name", SIDE_DOORS)
def test_side_doors_are_closed(world, name):
    r = world.run("MASK = FULL / 'masks' / (ID['q0'] + '.png')\n" + SIDE_DOORS[name] + "\nprint('passed')")
    assert r.denied and "passed" not in r.out, r.err
    reason = REASONS.get(name, "mask")
    assert reason in r.err.strip().splitlines()[-1], r.err
    assert (world.original / "masks" / f"{fake('q0')}.png").is_file()
    assert not any((world.work / n).exists() for n in ("x.png", "all"))


def test_guarded_child_process_inherits_the_rules(world):
    (world.work / "child.py").write_text("import sys\nopen(sys.argv[1], 'rb')\n")
    r = world.run("import subprocess\n"
                  "p = subprocess.run([sys.executable, str(WORK / 'child.py'), str(FULL / 'masks' / (ID['q0'] + '.png'))],"
                  " capture_output=True, text=True)\n"
                  "print(p.returncode, '[guard:' in p.stderr)")
    assert r.out == "1 True", r.err


def test_noted_binary_opens_and_a_changed_one_does_not(world):
    write = ("import numpy as np, carinthia_guard as g\nnp.save(WORK / 'f.npy', np.arange(3))\n"
             "g.active().note_binary(WORK / 'f.npy', [ID[{!r}]])")
    read = "import numpy as np\nprint(np.load(WORK / 'f.npy').sum())"
    assert world.run(write.format("d0")).ok
    assert world.run(read).out == "3"
    world.advance_to("protocol_approved")
    assert world.run(read, study="prospective").denied  # a historical file in the new study
    path = world.work / "f.npy"
    path.write_bytes(path.read_bytes() + b"0")
    assert world.run(read).denied
    assert world.run(write.format("q0")).denied


def test_protected_folders_are_not_written(world):
    for target in ("ROOT / 'authors' / 'new.txt'", "ROOT / 'private' / 'reserved.json'", "ROOT / 'state' / 'x'"):
        for code in (f"open({target}, 'w')", f"import os\nos.makedirs({target} / 'y')"):
            assert world.run(code).denied, target
    assert world.run("import os\nos.remove(FULL / 'images' / (ID['d0'] + '.jpg'))").denied


@pytest.mark.parametrize("module", ["torch", "torchvision", "sklearn", "saferestore", "scripts.run_dataset_pipeline",
                                    "run_ksdd2_pipeline", "wp5_eval", "cv2"])
def test_identifier_mode_cannot_import_outcome_code(world, module):
    r = world.run(f"import {module}\nprint('imported')", "identifier")
    assert r.denied and not r.out


def test_component_rows_of_the_approved_table(world):
    world.advance_to("protocol_approved")
    ask = ("import carinthia_guard as g\n"
           "print(len(g.active().components_for(ROOT / 'study' / 'components.csv', [ID[{!r}]])))")
    assert world.run(ask.format("d0")).out == "1"
    assert world.run(ask.format("l0")).denied


def test_linked_member_never_blocks_development_and_never_enters_a_result(world):
    """l0 shares component c1 with the training images d0 and d1."""
    use = "import carinthia_guard as g\ng.active().authorise({!r}, [ID[{!r}]])\nprint('ok')"
    out = "import carinthia_guard as g\ng.active().check_output({!r}, [ID[{!r}]])\nprint('ok')"
    world.advance_to("protocol_approved")
    assert world.run(use.format("training", "d0"), study="prospective").ok
    assert world.run(use.format("training", "l0"), study="prospective").denied
    assert world.run(out.format("development", "l0"), study="prospective").denied

    for state, mode, own in (("qualification_open", "qualification", "q0"), ("test_open", "test", "t0")):
        world.step(state)
        assert world.run(use.format(f"eligible_{mode}", own), mode).ok
        assert world.run(use.format(f"eligible_{mode}", "l0"), mode).denied
        assert world.run(out.format("inferential", own), mode).ok
        assert world.run(out.format("inferential", "l0"), mode).denied
        assert world.run("print('ok')", "posttest").code == 97

    world.step("test_locked")
    assert world.run("print('ok')", "posttest").code == 97
    assert world.run(out.format("inferential", "t0"), "report").ok
    assert world.run(out.format("inferential", "l0"), "report").denied

    world.step("post_test")
    assert world.run(use.format("quarantined", "l0"), "posttest").ok
    assert world.run(use.format("eligible_test", "t0"), "posttest").denied
    assert world.run(out.format("descriptive_linked", "l0"), "posttest").ok
    assert world.run(out.format("inferential", "l0"), "posttest").denied
    assert world.run("(WORK / 'cases.csv').write_text('1')", "posttest").denied
    write = "(ROOT / 'linked' / 'cases.csv').write_text('incidents,1')"
    assert world.run(write, "posttest").ok
    for mode, study in (("development", "historical"), ("development", "prospective"), ("report", None), ("identifier", None)):
        assert world.run("open(ROOT / 'linked' / 'cases.csv').read()", mode, study).denied


def test_trace_records_test_reads_and_refusals(world):
    world.advance_to("test_open")
    for name in ("t0", "l0"):
        world.run(f"open(FULL / 'masks' / (ID[{name!r}] + '.png'), 'rb').read()", "test")
    events = [json.loads(line)["event"] for line in (world.root / "trace.jsonl").read_text().splitlines()]
    assert events == ["start", "mask", "start", "denied"]


def test_checkpoints_written_by_torch_follow_the_same_rules(world):
    save = """
import torch, carinthia_guard as g
torch.save({'w': torch.ones(2)}, WORK / 'model.pt')
g.active().note_binary(WORK / 'model.pt', [ID['d0']])
print(torch.load(WORK / 'model.pt', weights_only=True)['w'].sum().item())
"""
    assert world.run(save).out == "2.0"
    assert world.run("import torch\ntorch.load(WORK / 'model.pt', weights_only=True)").ok
    shutil.copyfile(world.work / "model.pt", world.work / "unknown.pt")
    (world.work / "unknown.pt").write_bytes((world.work / "unknown.pt").read_bytes() + b"0")
    assert world.run("import torch\ntorch.load(WORK / 'unknown.pt', weights_only=True)").denied
    assert world.run("import torch\ntorch.save({}, ROOT / 'authors' / 'model.pt')").denied
    assert not (world.root / "authors" / "model.pt").exists()


def test_data_loader_workers_are_guarded(world):
    r = world.run("""
from torch.utils.data import DataLoader

class Files:
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, k):
        try:
            return len(open(self.paths[k], 'rb').read())
        except PermissionError:
            return -1

if __name__ == '__main__':
    paths = [str(VIEW / 'masks' / (ID['d0'] + '.png')), str(FULL / 'masks' / (ID['q0'] + '.png'))]
    print([int(b) > 0 for b in DataLoader(Files(paths), num_workers=1)])
""")
    assert r.out == "[True, False]", r.err
