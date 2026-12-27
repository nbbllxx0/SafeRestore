"""Approval, changed settings and the open findings on the guard, on a synthetic study."""
import json
import os
import subprocess
import sys

import pytest

import guard_protocol as gp
import run_guarded
from common import StudyStop
from conftest import TASK

STEP = "protocol_approved"


def test_approval_must_be_complete(fresh):
    s = fresh
    for bad, message in (({"decision": ""}, "not a completed"), ({"approved_by": " "}, "not a completed"),
                         ({"statement": "TBD"}, "not a completed"), ({"stage": "qualification_open"}, "not a completed"),
                         ({"accepts": {}}, "not accepted"), ({"answers": {}}, "not answered")):
        s.approve(STEP, **bad)
        with pytest.raises(StudyStop, match=message):
            s.control().advance(STEP)
    (s.task / "approvals" / f"{STEP}.json").write_text((s.control().request(STEP)).read_text())  # the empty form
    with pytest.raises(StudyStop, match="not a completed"):
        s.control().advance(STEP)
    s.approve(STEP, binds={})
    with pytest.raises(PermissionError, match="other file versions"):
        s.control().advance(STEP)
    assert s.control().verify() == "sealed"


@pytest.mark.parametrize("name", ["configuration.json", "PROTOCOL.md", "ANALYSIS_PLAN.md", "role_manifest.json"])
def test_changed_file_after_approval_closes_the_study(fresh, name):
    s = fresh
    s.approve(STEP)
    s.control().advance(STEP)
    path = s.task / name
    text = path.read_text()
    path.write_text(text.replace('"delta": 0.1', '"delta": 0.2') if name == "configuration.json" else text + " ")
    for action in (lambda: s.control().run("train", 1), lambda: s.control().verify()):
        with pytest.raises((StudyStop, PermissionError), match="changed"):
            action()
    path.write_text(text)
    assert s.control().verify() == STEP


def test_manifest_is_mandatory_and_complete(fresh):
    """Before an approval: no manifest, a shortened manifest or a changed evidence file stops everything."""
    s = fresh
    manifest = s.task / "MANIFEST.json"
    before = manifest.read_bytes()
    s.approve(STEP)
    manifest.unlink()
    for action in (lambda: s.control().verify(), lambda: s.control().request(STEP), lambda: s.control().advance(STEP)):
        with pytest.raises(StudyStop, match="manifest is missing"):
            action()
    s.write_manifest(leave_out=["evidence.txt"])
    with pytest.raises(StudyStop, match="exactly the planned files"):
        s.control().verify()
    with pytest.raises(StudyStop, match="does not cover this private manifest"):
        s.control().advance(STEP)
    manifest.write_bytes(before)
    (s.task / "evidence.txt").write_text("changed")
    with pytest.raises(StudyStop, match="frozen file changed or missing: evidence.txt"):
        s.control().advance(STEP)


def test_approval_binds_the_manifest(fresh):
    """After the approval a rebuilt manifest is refused, even one that agrees with the changed evidence."""
    s = fresh
    s.approve(STEP, manifest_sha256="")
    with pytest.raises(StudyStop, match="does not cover this private manifest"):
        s.control().advance(STEP)
    s.approve(STEP)
    assert s.control().advance(STEP) == STEP
    manifest = s.task / "MANIFEST.json"
    before = manifest.read_bytes()
    (s.task / "evidence.txt").write_text("changed")
    s.write_manifest()
    for action in (lambda: s.control().verify(), lambda: s.control().run("train", 1)):
        with pytest.raises(StudyStop, match="does not cover this private manifest"):
            action()
    # nor can the approval be adapted: the state log binds its digest
    approval = s.task / "approvals" / f"{STEP}.json"
    kept = approval.read_bytes()
    s.dump(approval, {**json.loads(kept), "manifest_sha256": gp.sha256_file(manifest)})
    with pytest.raises(PermissionError, match="changed"):
        s.control().verify()
    approval.write_bytes(kept)
    manifest.unlink()
    with pytest.raises(StudyStop, match="manifest is missing"):
        s.control().verify()
    manifest.write_bytes(before)
    (s.task / "evidence.txt").write_text("synthetic evidence")
    assert s.control().verify() == STEP


def test_stage_script_started_directly_takes_only_the_approved_configuration(fresh):
    """Going round study.py does not help: the stage asks the guard for the approved digest."""
    s = fresh
    s.approve(STEP)
    s.control().advance(STEP)
    changed = json.loads(s.configuration.read_text())
    changed["settings"]["recall_floor"] = 0.5
    other = s.dump(s.task / "other.json", changed)
    script = TASK / "code" / "stage_train.py"
    env = run_guarded.environment("development", "prospective", None, s.guard_config, script)
    command = [sys.executable, str(script), "--config", str(other), "--repetition", "1"]
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    assert done.returncode and "GuardDenied" in done.stderr  # a file of unknown origin
    s.dump(f"{other}{gp.NOTE}", {"sha256": gp.sha256_file(other), "study": "prospective", "sample_ids": s.ids["training"][:1]})
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    assert done.returncode and "not the approved one" in done.stderr  # not even with a forged note
    assert not (s.root / "development").exists()
    # a changed code file is noticed even with the approved configuration
    frozen = json.loads(s.configuration.read_text())["frozen_files"]
    from common import check_frozen_files
    name = next(iter(frozen))
    with pytest.raises(StudyStop, match="frozen file changed"):
        check_frozen_files(s.task, {name: "0" * 64})


def test_other_environment_is_refused(fresh, monkeypatch):
    s = fresh
    c = s.control()
    c.config["environment"]["torch"] = "0.0"
    with pytest.raises(StudyStop, match="environment differs"):
        c.verify()


# ------------------------------------------------------------------ open findings on the guard

def test_finding_1_no_second_dataset_root(fresh, monkeypatch):
    s = fresh
    s.approve(STEP)
    s.control().advance(STEP)
    monkeypatch.setenv("KOLEKTOR_SDD2_ROOT", str(s.root / "evaluation"))
    with pytest.raises(StudyStop, match="KOLEKTOR"):
        s.control().run("train", 1)
    script = TASK / "code" / "stage_train.py"
    env = run_guarded.environment("development", "prospective", None, s.guard_config, script)
    assert "KOLEKTOR_SDD2_ROOT" in env  # the launcher of the guard passes it on, so the stage itself refuses it
    done = subprocess.run([sys.executable, str(script), "--config", str(s.configuration), "--repetition", "1"], env=env, capture_output=True, text=True)
    assert done.returncode and "must not be set" in done.stderr


def test_finding_2_no_file_is_read_before_approval_and_no_dataset_file_is_bound(fresh, monkeypatch):
    s = fresh
    mask = next((s.original / "masks").iterdir())
    c = s.control()
    c.config["paths"]["protocol"]["protocol"] = os.path.relpath(mask, s.task)
    with pytest.raises(StudyStop, match="dataset file"):
        c.request(STEP)
    opened = []
    sys.addaudithook(lambda event, args: opened.append(str(args[0])) if event == "open" else None)
    with pytest.raises(StudyStop, match="waits for the authors"):
        c.advance(STEP)
    seen = len(opened)
    assert not any("masks" in p or "role_manifest" in p for p in opened), seen
    s.dump(s.task / "approvals" / f"{STEP}.json", {"stage": STEP, "decision": "approved", "approved_by": "x", "statement": "y",
                                                  "manifest_sha256": gp.sha256_file(s.task / "MANIFEST.json"),
                                                  "accepts": {k: True for k in s.settings["approval"][STEP]["accepts"]},
                                                  "answers": {k: "z" for k in s.settings["approval"][STEP]["answers"]}})
    with pytest.raises(StudyStop, match="dataset file"):
        c.advance(STEP)
    assert not any("masks" in p for p in opened)


def test_finding_3_post_test_has_one_fixed_script():
    """It applies locked rules. It holds no fit, no decision and no claim, and nothing can be started in its place."""
    import study
    assert [k for k, v in study.STAGES.items() if v[1] == "posttest"] == ["posttest"]
    text = (TASK / "code" / "stage_posttest.py").read_text()
    for word in ("fit_scores", "train_pair", "import procedures", "import claims", "import locking", "gate_order", "prepare("):
        assert word not in text


def test_finding_4_images_are_read_to_the_last_byte(tmp_path):
    import models
    path = tmp_path / "x.jpg"
    path.write_bytes(b"1" * 1000)
    assert len(models.read_whole(path).getvalue()) == 1000
    text = (TASK / "code" / "models.py").read_text()
    assert text.count("Image.open(") == text.count("Image.open(read_whole(") == 2
