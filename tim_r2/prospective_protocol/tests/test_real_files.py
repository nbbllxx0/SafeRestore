"""The frozen files of the real study: identifiers, labels and settings. No image, no mask, no outcome."""
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict

import pytest

import build_configuration as bc
import carinthia_guard as cg
import common
import guard_protocol as gp
import run_guarded
import study
from conftest import TASK

T2 = TASK.parent / "T2"
CONFIG = json.loads((TASK / "configuration.json").read_text(encoding="utf-8"))
SETTINGS = CONFIG["settings"]
MANIFEST = json.loads((TASK / "role_manifest.json").read_text(encoding="utf-8"))
RECORDS = MANIFEST["records"]
COUNTS = {  # Section 4 of the plan: components and images; images by class 3, 4, 6
    "training": (1633, 1788, (1362, 289, 137)), "checkpoint_selection": (254, 254, (250, 0, 4)),
    "score_fitting": (406, 406, (400, 0, 6)), "tuning": (352, 352, (350, 0, 2)), "preview_source": (404, 404, (400, 0, 4)),
    "eligible_qualification": (836, 837, (833, 0, 4)), "eligible_test": (390, 391, (391, 0, 0))}


@pytest.fixture(scope="module")
def guard():
    return cg.Guard()


@pytest.fixture(scope="module")
def table():
    with (T2 / "grouping" / "components.csv").open(newline="") as stream:
        return {r["sample_id"]: r for r in csv.DictReader(stream)}


def test_seven_roles_share_no_component(table):
    owner = defaultdict(set)
    for r in RECORDS:
        assert r["component"] == table[r["sample_id"]]["component_098"]
        if r["role"] != "quarantined":
            owner[r["component"]].add(r["role"])
    assert all(len(roles) == 1 for roles in owner.values())
    assert {next(iter(r)) for r in owner.values()} == set(gp.ACTIVE_ROLES)


def test_counts_equal_the_plan():
    for role, (components, images, classes) in COUNTS.items():
        rows = [r for r in RECORDS if r["role"] == role]
        labels = Counter(r["label"] for r in rows)
        assert (len({r["component"] for r in rows}), len(rows), tuple(labels[c] for c in (3, 4, 6))) == (components, images, classes)
        assert sum(labels.values()) == labels[3] + labels[4] + labels[6]
        assert SETTINGS["role_images"][role] == images


def test_quarantined_links_go_to_training_only(table):
    linked = {r["component"] for r in RECORDS if r["role"] == "quarantined"}
    assert len(linked) == 13
    assert {r["role"] for r in RECORDS if r["component"] in linked} == {"quarantined", "training"}


def test_guard_accepts_the_roles_and_the_plan_of_cells(guard, table):
    components = gp.load_components(T2 / "grouping" / "components.csv", guard.inventory)
    gp.verify_roles(RECORDS, components, guard.inventory, guard.reserved, minimum=guard.config["minimum"], need_development=True)
    assert MANIFEST["components_sha256"] == gp.sha256_file(T2 / "grouping" / "components.csv")
    gp.evaluation_plan(CONFIG)


def test_manifest_lists_all_evidence():
    assert CONFIG["manifest_files"] == bc.manifest_files(CONFIG["frozen_files"])
    assert set(json.loads((TASK / "MANIFEST.json").read_text(encoding="utf-8"))["files"]) == set(CONFIG["manifest_files"])


def test_moving_one_component_member_is_refused(guard):
    components = gp.load_components(T2 / "grouping" / "components.csv", guard.inventory)
    pairs = defaultdict(list)
    for r in RECORDS:
        if r["role"] == "eligible_qualification":
            pairs[r["component"]].append(r)
    split = next(g for g in pairs.values() if len(g) == 2)
    moved = [{**r, "role": "eligible_test"} if r is split[0] else r for r in RECORDS]
    with pytest.raises(gp.GuardDenied, match="component shared"):
        gp.verify_roles(moved, components, guard.inventory, guard.reserved, minimum=guard.config["minimum"], need_development=True)


def test_representatives_follow_from_the_frozen_order():
    for role in gp.ELIGIBLE_ROLES:
        groups = {r["sample_id"]: r["component"] for r in RECORDS if r["role"] == role}
        chosen = common.first_of_each(groups, SETTINGS["representative"])
        assert chosen == sorted(r["sample_id"] for r in RECORDS if r["role"] == role and r["representative"])
        assert len(chosen) == SETTINGS["role_representatives"][role]


def test_one_representative_per_surviving_095_component(guard, table):
    listed = SETTINGS["sensitivity"]["components"]
    assert {k: len(v) for k, v in listed.items()} == {"eligible_qualification": 384, "eligible_test": 169}
    members, role = defaultdict(set), {r["sample_id"]: r["role"] for r in RECORDS if r["representative"]}
    for i, r in table.items():
        members[r["component_095"]].add(i)
    seen = set()
    for name, components in listed.items():
        representatives = [i for i, r in role.items() if r == name]
        chosen = common.first_of_each({i: table[i]["component_095"] for i in representatives
                                       if table[i]["component_095"] in components}, SETTINGS["representative"])
        assert [table[i]["component_095"] for i in chosen] and len(chosen) == len(components) == len({table[i]["component_095"] for i in chosen})
        assert all(guard.inventory[i] == 3 for i in chosen)
        for c in components:
            assert members[c] <= set(guard.reserved)  # touches no development image
            assert {role[i] for i in members[c] if i in role} == {name}  # one role only
        assert not seen & set(components)
        seen |= set(components)
    # and no component that should survive was left out
    survivors = {c for c, m in members.items() if m <= set(guard.reserved) and len({role[i] for i in m if i in role}) == 1}
    assert survivors == seen


def test_settings_are_those_of_the_plan():
    assert {k: v for k, v in SETTINGS.items() if k in bc.SETTINGS} == json.loads(json.dumps(bc.SETTINGS))
    assert common.sha256_file(TASK / "ANALYSIS_PLAN.md") == bc.PLAN_SHA256 == CONFIG["frozen_files"]["ANALYSIS_PLAN.md"]
    assert CONFIG["evaluation"] == json.loads(json.dumps(bc.evaluation_plan(SETTINGS)))
    text = (TASK / "ANALYSIS_PLAN.md").read_text(encoding="utf-8")
    for words in ("601, 603, 609, 621 and 623", "`r2study:eval`", "default_rng(20260116)", "at least 180 of 200", "k = 5",
                  "0.6 / 0.010, 1.2 / 0.025, 2.0 / 0.045", "tuning 351 class 3 and 1 class 6; preview source 833 class 3 and 3 class 6",
                  "Fewer than 200 qualification or 100 test components"):
        assert words in text


def test_copied_code_is_the_authors_code():
    source = common.Path(r".")
    places = {"familywise_certification.py": "tim_upgrade/scripts", "wp3_methods.py": "tim_rr/wp3"}
    copied = [p for p in (TASK / "code" / "authors").rglob("*.py")]
    assert len(copied) == 20
    for p in copied:
        inside = p.relative_to(TASK / "code" / "authors")
        original = source / places[p.name] / p.name if p.name in places else source / inside
        assert p.read_bytes() == original.read_bytes(), p.name


@pytest.mark.parametrize("mode", ["qualification", "test", "report", "posttest"])
def test_real_study_is_sealed(mode, tmp_path):
    """The evaluation modes do not even start. The script would do nothing if they did."""
    script = tmp_path / "nothing.py"
    script.write_text("pass\n")
    done = subprocess.run([sys.executable, str(script)], env=run_guarded.environment(mode, script=script), capture_output=True, text=True)
    assert done.returncode == 97


def test_real_study_waits_for_the_authors(tmp_path):
    control = study.Control(TASK / "configuration.json")
    assert control.verify() == "sealed"
    if control.approval_file("protocol_approved").is_file():
        pytest.skip("the authors have answered")
    with pytest.raises(common.StudyStop, match="waits for the authors"):
        control.advance("protocol_approved")
    for stage in study.STAGES:
        with pytest.raises(common.StudyStop, match="runs in state"):
            control.run(stage, 1)


def test_real_protocol_step_lacks_nothing_but_the_approval():
    """The guard checks tables, roles, cells and origins of the real files first and stops at the missing approval."""
    control = study.Control(TASK / "configuration.json")
    if control.approval_file("protocol_approved").is_file():
        pytest.skip("the authors have answered")
    with pytest.raises(gp.GuardDenied, match="needs the authors' approval file"):
        control.state.advance("protocol_approved", control.bindings("protocol_approved"), None)
    assert not (TASK.parent / "T13" / "state").exists()
