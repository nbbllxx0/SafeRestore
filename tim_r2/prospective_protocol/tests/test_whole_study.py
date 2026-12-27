"""One synthetic study from sealed to post-test, with probes for forbidden access in every state."""
import csv
import json

import pytest

import guard_protocol as gp
from common import StudyStop
import procedures as pr

OPEN = "open(FULL / '{folder}' / (ID('{name}') + '{suffix}'), 'rb').read()"
MODES = (("development", "prospective"), ("development", "historical"), ("qualification", None), ("test", None),
         ("report", None), ("posttest", None))


def opening(name, folder="masks"):
    return OPEN.format(folder=folder, name=name, suffix=".png" if folder == "masks" else ".jpg")


def refused(study, name, but=()):
    """No mode, except those in ``but``, hands over the image or the mask."""
    for mode, kind in MODES:
        if mode in but:
            continue
        for folder in ("images", "masks"):
            seen = study.probe(opening(name, folder), mode, kind)
            assert seen.closed or seen.denied, (mode, kind, name, folder, seen.err)


def run(study, stage, repetition=None):
    done = study.control().run(stage, repetition)
    assert done.returncode == 0, done.stderr
    return done.stdout


def rows(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_whole_study(synthetic):
    s, c = synthetic, synthetic.control
    # ---------------------------------------------------------------- sealed
    assert c().verify() == "sealed"
    for stage in ("train", "qualify", "test", "posttest"):
        with pytest.raises(StudyStop, match="runs in state"):
            c().run(stage, 1)
    for name in ("q7", "t7", "l1"):
        refused(s, name)
    for step in ("qualification_open", "test_open", "post_test"):
        with pytest.raises(StudyStop, match="no step"):
            c().advance(step)
    with pytest.raises(StudyStop, match="waits for the authors"):
        c().advance("protocol_approved")
    s.approve("protocol_approved")
    assert c().advance("protocol_approved") == "protocol_approved"

    # ---------------------------------------------------------------- development
    for name in ("q7", "t7", "l1"):
        refused(s, name)
    for r in (1, 2):
        run(s, "train", r)
    first = (s.root / "development" / "repetition_1" / "detector.pt").read_bytes()
    run(s, "train", 1)  # a repeated run must give the same files, or it stops
    assert (s.root / "development" / "repetition_1" / "detector.pt").read_bytes() == first
    print(run(s, "preview"))
    run(s, "freeze")
    with pytest.raises(StudyStop, match="waits for the authors"):
        c().advance("qualification_open")
    s.approve("qualification_open")
    assert c().advance("qualification_open") == "qualification_open"

    # ---------------------------------------------------------------- qualification
    refused(s, "t7")
    refused(s, "l1")
    refused(s, "q7", but=("qualification",))
    print(run(s, "qualify"))
    locked_file = s.root / "evaluation" / "locked_decisions.json"
    original, locked = locked_file.read_text(), json.loads(locked_file.read_text())
    assert len(locked["main"]) == len(locked["sensitivity"]) == 2 * 2 * 2 * 6
    qualified = [k for k, d in locked["main"].items() if d["qualified"]]
    assert qualified, "the synthetic study must qualify something, or the test stage is not exercised"
    # an altered lock does not follow from the table any more
    note = locked_file.with_name(locked_file.name + gp.NOTE)
    note_before, bad = note.read_text(), json.loads(original)
    bad["main"][qualified[0]]["gate"] *= 1.5
    locked_file.write_text(json.dumps(bad))
    note.write_text(json.dumps({**json.loads(note_before), "sha256": gp.sha256_file(locked_file)}))
    with pytest.raises(StudyStop, match="do not follow"):
        c().advance("test_open")
    locked_file.write_bytes(original.encode())
    note.write_text(note_before)
    assert gp.sha256_file(locked_file) == json.loads(note_before)["sha256"]
    assert c().advance("test_open") == "test_open"

    # ---------------------------------------------------------------- test
    refused(s, "l1")
    refused(s, "t7", but=("test",))
    refused(s, "q7")
    with pytest.raises(StudyStop, match="runs in state"):
        c().run("qualify")
    print(run(s, "test"))
    assert c().advance("test_locked") == "test_locked"
    refused(s, "l1")
    refused(s, "t7")

    # ---------------------------------------------------------------- report
    print(run(s, "report"))
    report = s.root / "evaluation" / "report"
    cells = rows(report / "all_cells.csv")
    assert len(cells) == 48 + 8
    for row in cells:
        assert int(row["images"]) == s.settings["role_representatives"]["eligible_test"]
        if row["qualified"] == "False":
            assert row["accepted"] == "0" and row["loss_rate"] == row["activation_rate"] == "undefined"
    assert [r["status"] for r in cells].count("primary") == 1
    sensitivity = rows(report / "sensitivity_095.csv")
    assert all(int(r["qualification_components"]) == len(s.surviving["eligible_qualification"]) for r in sensitivity)
    assert all(int(r["requalified_rule_images"]) == len(s.surviving["eligible_test"]) for r in sensitivity)
    primary = json.loads((report / "primary.json").read_text())
    contrast = primary["contrast_with_tuning_selected"]
    both = contrast["first_qualified"] and contrast["second_qualified"]
    assert (contrast["interval_95"] is not None) == both == (contrast["verdict"] != "no inference")
    assert "interval_95" not in primary["contrast_with_acquired_image"]
    assert c().advance("post_test") == "post_test"

    # ---------------------------------------------------------------- post-test
    refused(s, "q7")
    refused(s, "t7")
    refused(s, "l1", but=("posttest",))
    print(run(s, "posttest"))
    linked = rows(s.root / "linked" / "locked_rules_on_quarantined_images.csv")
    assert len(linked) == 48 * 2 and sum(int(r["images"]) for r in linked) == 48 * 6
    assert c().verify() == "post_test"


def test_a_failed_preview_stops_the_study(unattainable):
    s = unattainable
    s.approve("protocol_approved")
    s.control().advance("protocol_approved")
    for r in (1, 2):
        run(s, "train", r)
    run(s, "preview")
    assert json.loads((s.root / "development" / "go_decision.json").read_text())["go"] is False
    done = s.control().run("freeze")
    assert done.returncode and "keep the seal" in done.stderr
    s.dump(s.root / "development" / "fitted_artifacts.json", {"files": {"repetition_1/detector.pt": gp.sha256_file(
        s.root / "development" / "repetition_1" / "detector.pt")}})
    s.approve("qualification_open")
    with pytest.raises(gp.GuardDenied, match="does not state go"):
        s.control().advance("qualification_open")


def test_representatives_and_digest(synthetic):
    s = synthetic
    for role, chosen in s.representatives.items():
        groups = [s.table["0.98"][i] for i in chosen]
        assert len(set(groups)) == len(groups) == len({s.table["0.98"][i] for i in s.ids[role]})
    assert len(s.representatives["eligible_qualification"]) == 159 and len(s.representatives["eligible_test"]) == 79
    # 159 - q3 (tuning) - q4 (test) - one of q5, q6
    assert len(s.surviving["eligible_qualification"]) == 156 and len(s.surviving["eligible_test"]) == 78
    assert pr.digest({"a": 1.5}) == pr.digest(json.loads(json.dumps({"a": 1.5})))
