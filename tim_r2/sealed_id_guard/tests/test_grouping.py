"""Mode grouping runs one fixed program, and that program can pass on nothing but its two tables."""
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

import carinthia_guard as cg
import grouping_program
import guard_protocol as gp
import run_guarded
from conftest import BY_PROGRAM, INVENTORY, LINKS, WORLD, fake, note

OUTCOME = """
import numpy as np
from PIL import Image
x = np.asarray(Image.open(FULL / 'images' / (ID['q0'] + '.jpg'))).astype(float)
detected = x > x.mean() + 2 * x.std()
print('activation', detected.mean())
"""


# ------------------------------------------------------------------ nothing else runs

def start(world, *command, script=None, **env):
    settings = run_guarded.environment("grouping", config=world.config_file, script=script or cg.GROUPING_PROGRAM)
    return subprocess.run([sys.executable, *map(str, command)], env={**settings, **env}, capture_output=True, text=True)


def test_a_self_contained_script_cannot_run_in_grouping(world):
    """The checker's case: an outcome calculation written with NumPy only, under a harmless name."""
    r = world.run(OUTCOME, "grouping")
    assert r.code == 97 and not r.out and "only the fixed grouping program" in r.err
    assert world.run("print('ran')", "grouping").code == 97


def test_the_program_cannot_be_named_while_other_code_runs(world):
    script = world.work / "grouping_program.py"  # same name, other place
    script.write_text("print('ran')")
    same = world.work / "same.py"
    shutil.copyfile(cg.GROUPING_PROGRAM, same)
    for command in ((script,), (same,), ("-c", "print('ran')"), ("-m", "grouping_program"), ("-i", cg.GROUPING_PROGRAM),
                    (cg.GROUPING_PROGRAM, "argument"), ("-X", "importtime", cg.GROUPING_PROGRAM)):
        done = start(world, *command)
        assert done.returncode == 97 and not done.stdout, command
    assert not (world.root / "grouping").exists()


def test_the_launcher_takes_no_script_for_grouping(world):
    (world.work / "s.py").write_text("print('ran')")
    done = subprocess.run([sys.executable, str(cg.TASK / "run_guarded.py"), "--mode", "grouping", "--config", str(world.config_file),
                           "--", str(world.work / "s.py")], capture_output=True, text=True)
    assert done.returncode == 2 and "takes no script" in done.stderr and "ran" not in done.stdout


def test_an_altered_program_does_not_start(world, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(cg.GUARD_DIR, copy / "guard", ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "private").mkdir()
    for name in ("reserved.json", "inventory.json"):
        shutil.copyfile(cg.TASK / "private" / name, copy / "private" / name)
    program = copy / "guard" / "grouping_program.py"

    def run():
        env = run_guarded.environment("grouping", config=world.config_file, script=program)
        env["PYTHONPATH"] = str(program.parent)
        return subprocess.run([sys.executable, str(program)], env=env, capture_output=True, text=True)
    assert run().returncode == 0
    program.write_text(program.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    done = run()
    assert done.returncode == 97 and "was altered" in done.stderr


def test_a_planted_module_is_not_imported(world):
    """Not from the working folder, and not from a search path added by hand."""
    folder = world.work / "planted"
    (folder / "numpy").mkdir(parents=True)
    (folder / "numpy" / "__init__.py").write_text("print('ran')")
    env = run_guarded.environment("grouping", config=world.config_file, script=cg.GROUPING_PROGRAM)
    done = subprocess.run([sys.executable, str(cg.GROUPING_PROGRAM)], env=env, cwd=folder, capture_output=True, text=True)
    assert done.returncode == 0 and "ran" not in done.stdout
    env["PYTHONPATH"] = f"{folder}{';'}{cg.GUARD_DIR}"
    done = subprocess.run([sys.executable, str(cg.GROUPING_PROGRAM)], env=env, capture_output=True, text=True)
    assert done.returncode and "ran" not in done.stdout


# ------------------------------------------------------------------ what the program does

def test_the_program_finds_the_components(world):
    assert world.group() == f"{len(WORLD)} images, 7 links"  # two components of three images and one of two
    pairs = gp.read_links(world.root / "grouping" / "links.csv", INVENTORY)
    groups = gp.components_from_links(pairs, INVENTORY)
    for threshold in gp.THRESHOLDS[:2]:
        assert groups[threshold] == {fake(n): c for n, (_, c, _) in WORLD.items()}
    assert sorted(p.name for p in (world.root / "grouping").iterdir()) == [
        "components.csv", "components.csv.guard.json", "linked_pairs.png", "links.csv", "links.csv.guard.json"]


def test_the_program_reads_images_only(world):
    trace = world.work / "a.trace"
    shutil.rmtree(world.original / "masks")
    (world.original / "masks").mkdir()
    done = start(world, cg.GROUPING_PROGRAM, CARINTHIA_GUARD_TRACE=str(trace))
    assert done.returncode == 97 and "not found" in done.stderr  # every mask must be there to be withheld
    source = cg.GROUPING_PROGRAM.read_text(encoding="utf-8")
    imported = [line.split()[1] for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert set(imported) == {"sys", "pathlib", "numpy", "PIL", "carinthia_guard", "guard_protocol"}


def test_correlations_agree_with_numpy():
    rng = np.random.default_rng(5)
    base = rng.integers(0, 256, (6, 64, 64))
    thumbs = np.stack([np.clip(base[k % 6] + rng.normal(0, 3 * (k // 6), (64, 64)), 0, 255) for k in range(24)]).astype("uint8")
    names = [f"{k:02d}" for k in range(24)]
    want = np.corrcoef(thumbs.reshape(24, -1).astype(float))
    found = {(a, b): c for a, b, c in grouping_program.similar_pairs(names, thumbs, block=7)}
    assert set(found) == {(names[a], names[b]) for a in range(24) for b in range(a + 1, 24) if want[a, b] >= 0.95}
    assert found and all(abs(c - want[int(a), int(b)]) < 1e-9 for (a, b), c in found.items())


def test_constant_thumbnails_are_linked_only_if_identical():
    thumbs = np.stack([np.full((64, 64), v, "uint8") for v in (90, 90, 91)] + [np.arange(4096).reshape(64, 64) % 251]).astype("uint8")
    assert grouping_program.similar_pairs(list("abcd"), thumbs) == [("a", "b", 1.0)]


def test_correlations_are_rounded_down():
    a, b = sorted((fake("d0"), fake("d1")))
    assert gp.render_links([(b, a, 0.9799999)]).splitlines()[1] == f"{a},{b},0.979999"
    assert gp.render_links([(a, b, 1.0000001)]).splitlines()[1] == f"{a},{b},1.000000"


# ------------------------------------------------------------------ form and origin of the tables

GOOD = gp.render_links(LINKS)
SMUGGLED = {  # contents that are no link table
    "pixels without identifiers": "row,mean\n0,90\n",
    "further column": GOOD.replace("correlation", "correlation,mean"),
    "free text": GOOD + "mean 90\n",
    "comment": "# mean 90\n" + GOOD,
    "dissimilar pair": GOOD.replace("0.990000", "0.900000", 1),
    "further digits": GOOD.replace("0.990000", "0.99000090", 1),
    "order of rows": "\n".join(GOOD.split("\n")[k] for k in (0, 2, 1, 3, 4, 5, 6)),
    "pair twice": gp.render_links(LINKS + LINKS[-1:]),
    "unknown image": gp.render_links(LINKS + [("0" * 32, "f" * 32, 1.0)]),
}


@pytest.mark.parametrize("kind", ["links", "components", None, "other"])
@pytest.mark.parametrize("case", SMUGGLED)
def test_only_the_two_tables_have_an_accepted_form(world, case, kind):
    path = world.study / "table.csv"
    path.write_text(SMUGGLED[case], newline="\n")
    with pytest.raises(gp.GuardDenied):
        gp.check_grouping_table(kind, path, world.links, INVENTORY)


@pytest.mark.parametrize("old,new", [("1,1,1", "7,7,7"), ("component_099", "mean"), ("\n", ",90\n")])
def test_component_table_must_follow_from_the_links(world, old, new):
    gp.check_grouping_table("components", world.components, world.links, INVENTORY)
    text = world.components.read_text()
    world.components.write_text(text.replace(old, new), newline="\n")
    assert world.components.read_text() != text
    with pytest.raises(gp.GuardDenied, match="not the partition"):
        gp.check_grouping_table("components", world.components, world.links, INVENTORY)


@pytest.mark.parametrize("kind", ["links", "components"])
def test_protocol_accepts_only_tables_of_the_program(world, kind):
    files = world.bindings("protocol_approved")
    side = world.study / f"{kind}.csv{gp.NOTE}"
    for study, more, message in ((None, {}, "provenance note"), ("metadata only", BY_PROGRAM, "not noted by a grouping"),
                                 ("historical", BY_PROGRAM, "not noted by a grouping"), ("grouping", {}, "fixed grouping program"),
                                 ("grouping", {"program_sha256": "0" * 64}, "fixed grouping program")):
        side.unlink()
        if study:
            note(files[kind], study, ["d0"], kind=kind, **more)
        with pytest.raises(gp.GuardDenied, match=message):
            world.state.advance("protocol_approved", files, world.approval("protocol_approved", files))
        note(files[kind], "grouping", kind=kind, **BY_PROGRAM)
    assert world.state.advance("protocol_approved", files, world.approval("protocol_approved", files))


@pytest.mark.parametrize("state", gp.STATES)
def test_no_outcome_process_reads_the_grouping_folder(world, state):
    """Not even with a note that was forged, in any state."""
    world.advance_to(state)
    path = world.root / "grouping" / "features.csv"
    path.parent.mkdir()
    path.write_text("mean\n90\n")
    read = "print(open(ROOT / 'grouping' / 'features.csv').read())"
    modes = [("development", "historical")] + ([("development", "prospective")] if state != "sealed" else []) + {
        "qualification_open": [("qualification", None)], "test_open": [("test", None)], "test_locked": [("report", None)],
        "post_test": [("report", None), ("posttest", None)]}.get(state, [])
    for study in (None, "grouping", "metadata only", "historical", "prospective", "qualification", "test"):
        if study:
            note(path, study, ["d0"], kind="links", **BY_PROGRAM)
        for mode in modes:
            r = world.run(read, *mode)
            assert r.denied and not r.out and "grouping output" in r.err, (study, mode, r.err)
        if study in (None, "grouping"):
            assert world.run(read, "identifier").denied


def test_sheet_of_pairs_is_closed_to_every_script(world):
    world.group()
    for mode in ("identifier", "development"):
        assert world.run("open(ROOT / 'grouping' / 'linked_pairs.png', 'rb').read()", mode).denied
        assert world.run("(ROOT / 'grouping' / 'x.csv').write_text('1')", mode).denied


def test_identifier_note_does_not_open_a_table_to_outcome_processes(world):
    r = world.run("import carinthia_guard as g\n(WORK / 'counts.csv').write_text('images\\n4\\n')\n"
                  "g.active().note_table(WORK / 'counts.csv')", "identifier")
    assert r.ok, r.err
    world.advance_to("qualification_open")
    for mode in (("development", "historical"), ("development", "prospective"), ("qualification", None)):
        assert world.run("print(open(WORK / 'counts.csv').read())", *mode).denied


def test_note_of_the_program_names_it(world):
    world.group()
    note_ = json.loads((world.root / "grouping" / "links.csv.guard.json").read_text())
    assert note_["program_sha256"] == gp.GROUPING_PROGRAM_DIGEST == gp.sha256_file(cg.GROUPING_PROGRAM)
