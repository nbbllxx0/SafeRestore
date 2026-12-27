"""Where a file comes from: unknown binaries, fitted models after development, component and record tables."""
import hashlib
import json
import shutil

import numpy as np
import pytest

import guard_protocol as gp
from conftest import dump, fake

READ = "open(WORK / {!r}, 'rb').read()\nprint('read')"
NOTE = ("import carinthia_guard as g\n(WORK / {0!r}).write_bytes({1!r})\n"
        "g.active().note_binary(WORK / {0!r}, [ID[{2!r}]])\nprint('noted')")
RESULT_MODES = {"qualification": "qualification_open", "test": "test_open", "posttest": "post_test"}


# ------------------------------------------------------------------ binaries under any name

@pytest.mark.parametrize("name", ["predictions.bin", "predictions.dat", "predictions.cache", "predictions", "predictions.csv",
                                  "predictions.json", "predictions.py", "predictions.NPZ", "predictions.txt.bak"])
@pytest.mark.parametrize("study,state", [("historical", "sealed"), ("prospective", "protocol_approved")])
def test_compressed_cache_is_refused_under_any_name(world, name, study, state):
    world.advance_to(state)
    with open(world.work / name, "wb") as stream:
        np.savez_compressed(stream, ids=np.array([fake("q0")]), score=np.array([0.9]))
    assert fake("q0").encode() not in (world.work / name).read_bytes()  # nothing for a text search to find
    r = world.run(READ.format(name), study=study)
    assert r.denied and not r.out and "without a provenance note" in r.err, r.err


def test_unlisted_type_is_refused_even_as_text(world):
    for name, ok in (("a.b64", False), ("a.csv", True)):
        (world.work / name).write_text("c2NvcmVz")
        assert world.run(READ.format(name)).ok == ok


def test_metadata_only_note_does_not_admit_a_binary(world):
    make = "import carinthia_guard as g\n(WORK / 'x.csv').write_bytes(b'\\x00\\x01')\ng.active().note_table(WORK / 'x.csv')"
    r_make = world.run(make, "identifier")
    assert r_make.denied and "plain-text tables" in r_make.err
    # Even if a forged metadata note existed on disk for a binary file, metadata-only and development modes refuse it.
    (world.work / "x.csv").write_bytes(b"\x00\x01")
    (world.work / "x.csv.guard.json").write_text(json.dumps({"sha256": gp.sha256_file(world.work / "x.csv"), "study": "metadata only"}))
    assert world.run(READ.format("x.csv"), "identifier").denied
    r = world.run(READ.format("x.csv"))
    assert r.denied and "without identifiers" in r.err


def test_plain_text_cache_without_provenance_is_refused_in_prospective_and_eval_modes(world):
    study_with_models(world)
    (world.work / "agg_cache.csv").write_text("metric,value\nauc,0.95\n")
    assert world.run(READ.format("agg_cache.csv"), study="prospective").denied
    assert world.run(READ.format("agg_cache.csv"), "qualification").denied
    world.step("test_open")
    assert world.run(READ.format("agg_cache.csv"), "test").denied


def test_development_output_kind_refused_outside_development_mode(world):
    study_with_models(world)
    r = world.run("import carinthia_guard as g\ng.active().check_output('development', [ID['d0']])", "qualification")
    assert r.denied and "not open in this mode" in r.err


def test_torch_from_file_is_checked(world):
    (world.work / "secret.bin").write_bytes(b"\x00\x01\x02\x03")
    r = world.run("import torch\ntorch.from_file(str(WORK / 'secret.bin'), size=4, dtype=torch.uint8)")
    assert r.denied and "without a provenance note" in r.err


# ------------------------------------------------------------------ fitted files after development

def study_with_models(world):
    """model.pt is prospective and approved, other.pt prospective only, old.pt a published checkpoint."""
    world.advance_to("protocol_approved")
    for name in ("model.pt", "other.pt"):
        assert world.run(NOTE.format(name, name.encode() + b"\0", "d0"), study="prospective").ok
    old, table = b"published weights\0", '{"threshold": 0.4}'
    (world.work / "old.pt").write_bytes(old)
    (world.work / "old.json").write_text(table)
    dump(world.root / "private" / "historical_files.json", {
        hashlib.sha256(data).hexdigest(): {"file": "old", "study": "historical"} for data in (old, table.encode())})
    files = world.bindings("qualification_open")
    digests = {n: gp.sha256_file(world.work / n) for n in ("model.pt", "old.pt")}
    dump(files["fitted_artifacts"], {"files": {f"../work/{n}": d for n, d in digests.items()}})
    with pytest.raises(gp.GuardDenied, match="old.pt has no provenance note"):  # a published checkpoint
        world.state.advance("qualification_open", files, world.approval("qualification_open", files))
    dump(files["fitted_artifacts"], {"files": {"../work/model.pt": digests["model.pt"]}})
    world.state.advance("qualification_open", files, world.approval("qualification_open", files))


@pytest.mark.parametrize("mode", RESULT_MODES)
def test_only_approved_prospective_models_open_after_development(world, mode):
    study_with_models(world)
    for state in gp.STATES[3:gp.STATES.index(RESULT_MODES[mode]) + 1]:
        world.step(state)
    assert world.run(READ.format("model.pt"), mode).ok
    shutil.copyfile(world.work / "old.pt", world.work / "renamed.bin")
    for name, reason in (("old.pt", "origin 'historical'"), ("renamed.bin", "origin 'historical'"),
                         ("old.json", "historical result"), ("other.pt", "origin 'prospective'")):
        r = world.run(READ.format(name), mode)
        assert r.denied and not r.out and reason in r.err, (name, r.err)
    r = world.run("import torch\ntorch.load(WORK / 'old.pt', weights_only=True)", mode)
    assert r.denied and "origin 'historical'" in r.err


def test_report_reads_no_historical_model(world):
    study_with_models(world)
    for state in ("test_open", "test_locked"):
        world.step(state)
    for name in ("old.pt", "old.json", "other.pt"):
        assert world.run(READ.format(name), "report").denied, name


def test_historical_files_by_study(world):
    study_with_models(world)
    for name in ("old.pt", "old.json"):
        assert world.run(READ.format(name)).ok
        assert world.run(READ.format(name), study="prospective").denied


def test_binaries_of_one_evaluation_stay_in_it(world):
    study_with_models(world)
    assert world.run(NOTE.format("q.npy", b"q\0", "q0"), "qualification").ok
    assert world.run(READ.format("q.npy"), "qualification").ok
    # A process that has read qualification outcomes may not pass its output off as development.
    assert world.run(NOTE.format("d.npy", b"d\0", "d0"), "qualification").denied
    assert world.run(READ.format("q.npy")).denied
    world.step("test_open")
    assert world.run(READ.format("q.npy"), "test").denied
    assert world.run(NOTE.format("t.npy", b"t\0", "t0"), "test").ok
    world.step("test_locked")
    for name in ("q.npy", "t.npy"):
        assert world.run(READ.format(name), "report").ok


# ------------------------------------------------------------------ paths given to the guard's own readers

COMPONENTS = "import carinthia_guard as g\nprint(len(g.active().components_for({}, [ID['d0']])))"
RECORDS = "import carinthia_guard as g\nprint(len(g.active().record_identifiers({})))"
# Reports every open of the target, also those made by the guard itself.
SPY = ("import os\nTARGET = os.path.normcase(os.path.realpath({}))\n"
       "def spy(event, args):\n    if event == 'open' and isinstance(args[0], (str, os.PathLike)):\n"
       "        if os.path.normcase(os.path.realpath(args[0])) == TARGET:\n            print('OPENED', flush=True)\n"
       "sys.addaudithook(spy)\n")
MASK = "FULL / 'masks' / (ID['q0'] + '.png')"


@pytest.mark.parametrize("target", [MASK, MASK.replace("q0", "d0"), "VIEW / 'masks' / (ID['d0'] + '.png')",
                                    "FULL / 'images' / (ID['q0'] + '.jpg')", "WORK / 'mask_copy.csv'",
                                    "ROOT / 'private' / 'reserved.json'", "WORK / 'unnoted.csv'", "ROOT / 'linked' / 'x.csv'"])
@pytest.mark.parametrize("mode", ["identifier", "development"])
def test_component_reader_refuses_a_path_before_opening_it(world, mode, target):
    shutil.copyfile(world.original / "masks" / f"{fake('q0')}.png", world.work / "mask_copy.csv")
    shutil.copyfile(world.components, world.work / "unnoted.csv")
    (world.root / "linked").mkdir()
    shutil.copyfile(world.components, world.root / "linked" / "x.csv")
    r = world.run(SPY.format(target) + COMPONENTS.format(target), mode)
    assert r.denied and "[guard:" in r.err and not r.out, r.err


@pytest.mark.parametrize("mode", ["identifier", "development"])
def test_record_reader_refuses_images_and_masks_before_opening_them(world, mode):
    for target in (MASK, MASK.replace("q0", "d0"), "FULL / 'images' / (ID['q0'] + '.jpg')", "ROOT / 'linked' / 'x.csv'"):
        r = world.run(SPY.format(target) + RECORDS.format(target), mode)
        if mode == "development" and "linked" not in target:
            assert "dataset root of another mode" in r.err, r.err
        assert r.denied and not r.out, r.err


def test_the_spy_sees_an_open(world):
    (world.work / "r.csv").write_text(f"sample_id\n{fake('d0')}\n")
    r = world.run(SPY.format("WORK / 'r.csv'") + RECORDS.format("WORK / 'r.csv'"), "identifier")
    assert r.out.split() == ["OPENED", "1"], r.err


ASK = "import carinthia_guard as g\nprint(len(g.active().{}_for(ROOT / {!r} / '{}.csv', [ID[n] for n in ('d0', 'd1', 'd5', 'd6')])))"


def test_grouping_tables_noted_or_approved(world):
    world.group()
    ask = {(kind, folder): ASK.format(kind, folder, kind) for kind in ("links", "components") for folder in ("grouping", "study")}
    for mode in ("identifier", "development"):
        assert world.run(ask["components", "grouping"], mode).out == "4", mode
        assert world.run(ask["links", "grouping"], mode).out == "2", mode  # the pairs with linked images are left out
    for kind in ("links", "components"):
        assert world.run(ask[kind, "study"]).denied  # not in the grouping folder, and no approval yet
    world.advance_to("protocol_approved")
    for study in ("historical", "prospective"):
        for kind, n in (("links", "2"), ("components", "4")):
            assert world.run(ask[kind, "study"], study=study).out == n
            assert world.run(ask[kind, "grouping"], study=study).denied  # only the approved table from now on


@pytest.mark.parametrize("name", ["components.csv", "links.csv"])
def test_changed_grouping_table_is_refused(world, name):
    world.group()
    path = world.root / "grouping" / name
    path.write_text(path.read_text() + "\n")
    assert world.run(ASK.format("components", "grouping", "components")).denied


def test_note_is_valid_json_with_origin(world):
    assert world.run(NOTE.format("f.bin", b"f\0", "d0")).ok
    note = json.loads((world.work / "f.bin.guard.json").read_text())
    assert note["study"] == "historical" and note["sample_ids"] == [fake("d0")]
    assert world.run(READ.format("f.bin")).ok
