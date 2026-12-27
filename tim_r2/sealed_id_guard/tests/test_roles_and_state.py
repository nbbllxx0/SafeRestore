"""Role rules, approvals and state order, on a synthetic dataset."""
import json

import pytest

import carinthia_guard as cg
import guard_protocol as gp
import rebuild_reserved
from conftest import WORLD, dump, fake, manifest_records

COMPONENTS = {fake(n): v[1] for n, v in WORLD.items()}
FIRST = {v[2]: n for n, v in reversed(list(WORLD.items()))}


def verify(world, records, components=None):
    return gp.verify_roles(records, components or COMPONENTS, world.inventory, world.reserved,
                           minimum=world.config["minimum"], need_development=True)


def change(name, **fields):
    records = manifest_records()
    for r in records:
        if r["sample_id"] == fake(name):
            r.update(fields)
    return records


def test_valid_manifest_with_linked_quarantined_members_is_accepted(world):
    roles = verify(world, manifest_records())
    assert set(roles) == set(gp.ACTIVE_ROLES) | {"quarantined"}
    assert fake("d0") in roles["training"] and fake("l0") in roles["quarantined"]  # same component c1


@pytest.mark.parametrize("a,b", [(x, y) for x in gp.ACTIVE_ROLES for y in gp.ACTIVE_ROLES if x != y])
def test_every_pair_of_active_roles_sharing_a_component_is_rejected(world, a, b):
    components = dict(COMPONENTS)
    components[fake(FIRST[b])] = components[fake(FIRST[a])]
    records = manifest_records()
    for r in records:
        r["component"] = components[r["sample_id"]]
    # A reserved image linked to development breaks the quarantine rule first.
    mixed = (a in gp.DEVELOPMENT_ROLES) != (b in gp.DEVELOPMENT_ROLES)
    with pytest.raises(gp.GuardDenied, match="quarantine status|component shared" if mixed else "component shared"):
        verify(world, records, components)


@pytest.mark.parametrize("records,message", [
    (lambda: manifest_records() + manifest_records()[:1], "listed twice"),
    (lambda: manifest_records() + [{**manifest_records()[0], "role": "tuning"}], "listed twice"),
    (lambda: change("d0", sample_id=fake("stranger")), "unknown identifier"),
    (lambda: change("d0", role="spare"), "unknown role"),
    (lambda: change("d0", label=6), "class label"),
    (lambda: change("d0", component="c9"), "component differs"),
    (lambda: change("t0", role="training"), "may not hold"),
    (lambda: change("d0", role="eligible_test"), "may not hold"),
    (lambda: change("d0", role="quarantined"), "may not hold"),
    (lambda: change("l0", role="eligible_test", representative=True), "quarantine status"),
    (lambda: change("t0", role="quarantined"), "quarantine status"),
    (lambda: [r for r in manifest_records() if r["sample_id"] != fake("l0")], "without a status"),
    (lambda: change("q1", representative=True), "exactly one representative"),
    (lambda: change("q0", representative=False), "exactly one representative"),
    (lambda: change("q1", representative="false"), "true or false"),
    (lambda: [r for r in manifest_records() if r["role"] != "tuning"], "development role is empty"),
])
def test_faulty_manifests_are_rejected(world, records, message):
    with pytest.raises(gp.GuardDenied, match=message):
        verify(world, records())


def test_incomplete_component_table_is_rejected(world):
    lines = world.components.read_text().splitlines()
    world.components.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(gp.GuardDenied, match="cover the dataset"):
        gp.load_components(world.components, world.inventory)


@pytest.mark.parametrize("target", gp.NEEDS_APPROVAL)
def test_missing_approval_blocks_the_step(world, target):
    before = gp.STATES[gp.STATES.index(target) - 1]
    world.advance_to(before)
    with pytest.raises(gp.GuardDenied, match="approval"):
        world.state.advance(target, world.bindings(target))
    assert world.state.current()[0] == before


@pytest.mark.parametrize("changes", [
    {"decision": "pending"}, {"stage": "qualification_open"}, {"approved_by": " "}, {"statement": ""}, {"binds": {}},
    {"approved_by": None, "statement": None}, {"approved_by": None}, {"statement": None}, {"statement": "None"},
    {"approved_by": 1}, {"approved_by": ["A"]}, {"statement": {}}, {"statement": True}, {"approved_by": "TBD"}])
def test_defective_approvals_are_rejected(world, changes):
    files = world.bindings("protocol_approved")
    with pytest.raises(gp.GuardDenied, match="approval"):
        world.state.advance("protocol_approved", files, world.approval("protocol_approved", files, **changes))


def test_steps_cannot_be_skipped_or_repeated(world):
    world.step("protocol_approved")
    with pytest.raises(gp.GuardDenied, match="no step"):
        world.state.advance("test_open", world.bindings("test_open"))
    for state in gp.STATES[2:5]:
        world.step(state)
    for state in ("qualification_open", "test_open", "test_locked"):
        with pytest.raises(gp.GuardDenied, match="no step"):
            world.state.advance(state, world.bindings(state))


@pytest.mark.parametrize("name", [
    "roles.json", "t2_roles.json", "components.csv", "feasibility.txt", "protocol.txt", "analysis_plan.txt",
    "configuration.json", "links.csv", "links.csv.guard.json", "components.csv.guard.json", "approval_protocol_approved.json", "approval_qualification_open.json", "fitted.json",
    "detector.bin", "detector.bin.guard.json", "go.json", "qout.json", "qualification.csv", "qualification.csv.guard.json",
    "locked.json", "tout.json", "test.csv", "test.csv.guard.json", "complete.json",
    "../state/access/qualification_fixture.jsonl", "../state/access/test_fixture.jsonl"])
def test_any_altered_file_closes_the_study(world, name):
    world.advance_to("post_test")
    path = world.study / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(gp.GuardDenied):
        world.state.current()


def test_shortened_or_deleted_log_is_rejected(world):
    world.advance_to("test_open")
    dump(world.state.log, json.loads(world.state.log.read_text())[:-1])
    with pytest.raises(gp.GuardDenied, match="shortened or altered"):
        world.state.current()
    world.state.log.unlink()
    with pytest.raises(gp.GuardDenied, match="without its log"):
        world.state.current()


def test_reserved_membership_must_match_the_earlier_manifest(world):
    files = world.bindings("protocol_approved")
    manifest = json.loads(files["role_manifest"].read_text())
    swap = {"eligible_test": "eligible_qualification", "eligible_qualification": "eligible_test"}
    for r in manifest["records"]:
        r["role"] = swap.get(r["role"], r["role"])
    dump(files["role_manifest"], manifest)
    with pytest.raises(gp.GuardDenied, match="membership differs"):
        world.state.advance("protocol_approved", files, world.approval("protocol_approved", files))


def test_no_go_decision_does_not_advance(world):
    world.advance_to("protocol_approved")
    files = world.bindings("qualification_open")
    dump(files["go_decision"], {"go": False})
    with pytest.raises(gp.GuardDenied, match="does not state go"):
        world.state.advance("qualification_open", files, world.approval("qualification_open", files))


def test_unfinished_test_does_not_release_linked_images(world):
    world.advance_to("test_locked")
    record = dump(world.study / "complete.json", {"test_evaluation_complete": False})
    with pytest.raises(gp.GuardDenied, match="does not agree"):
        world.state.advance("post_test", {"completion_record": record})


@pytest.mark.parametrize("form", ["images/{}.jpg", "images\\{}.jpg", "{}.jpg", "{}", " {}.png ", "a/b/{}.tar.gz"])
def test_name_forms_reduce_to_the_same_identifier(form):
    i = fake("d0")
    for text in (form.format(i), form.format(i.upper())):
        assert cg.bare_identifier(text) == i == rebuild_reserved.bare_identifier(text)


@pytest.mark.parametrize("bad", ["", "images/", "wafer_1.jpg", "0" * 31, "0" * 33, "g" * 32])
def test_other_names_are_refused(bad):
    with pytest.raises(gp.GuardDenied):
        cg.bare_identifier(bad)
    with pytest.raises(ValueError):
        rebuild_reserved.bare_identifier(bad)
