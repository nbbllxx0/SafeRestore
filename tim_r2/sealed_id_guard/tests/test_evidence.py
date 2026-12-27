"""What a finished stage must show before the study moves on."""
import json

import pytest

import guard_protocol as gp
from conftest import CONFIGURATION, DECISIONS, STAGE, dump, fake, note, observations

LISTING = {"test_open": "qualification_outputs", "test_locked": "test_outputs"}
OWN = {"test_open": ["q0", "q1", "q2"], "test_locked": ["t0", "t1"]}
STATES = ("test_open", "test_locked")



def ready(world, state):
    """The study one step before ``state``, with complete and valid evidence for it."""
    world.advance_to(gp.STATES[gp.STATES.index(state) - 1])
    return world.bindings(state)


def relist(world, state, files, extra=(), **changes):
    """Rewrite the list of outputs after a test has changed them."""
    listing = json.loads(files[LISTING[state]].read_text())
    names = [*listing["files"], *extra]
    dump(files[LISTING[state]], {**listing, "files": {n: gp.sha256_file(world.study / n) for n in names}, **changes})


def refused(world, state, files, message):
    before = world.state.current()[0]
    with pytest.raises(gp.GuardDenied, match=message):
        world.state.advance(state, files)
    assert world.state.current()[0] == before


# ------------------------------------------------------------------ a stage is not finished by a statement

def test_a_statement_does_not_finish_the_test(world):
    """The checker's case: one text file saying 'done' and a declaration that the test is complete."""
    files = ready(world, "test_locked")
    (world.study / "done.txt").write_text("done")
    dump(files["test_outputs"], {"files": {"done.txt": gp.sha256_file(world.study / "done.txt")}})
    refused(world, "test_locked", files, "name the observation table")
    dump(files["test_outputs"], {"files": {"done.txt": gp.sha256_file(world.study / "done.txt")}, "records": "done.txt"})
    refused(world, "test_locked", files, "no provenance note")
    note(world.study / "done.txt", "test", OWN["test_locked"])
    refused(world, "test_locked", files, "planned columns")
    for name in ("l0", "l1"):
        assert world.run(f"open(FULL / 'images' / (ID[{name!r}] + '.jpg'), 'rb')", "posttest").code == 97


def table(state, **kwargs):
    return observations(STAGE[state], **kwargs)


FAULTS = {  # change of the observation table -> reason of the refusal
    "one image missing": (lambda s: table(s, names=OWN[s][:-1]), "incomplete"),
    "one cell missing": (lambda s: table(s, cells=[{"test_open": "gate 1", "test_locked": "portfolio"}[s]]), "incomplete"),
    "no rows": (lambda s: table(s).split("\n")[0] + "\n", "incomplete"),
    "row twice": (lambda s: table(s) + table(s).splitlines()[1] + "\n", "repeated or unplanned"),
    "unplanned cell": (lambda s: table(s) + table(s, cells=["other rule"]).split("\n", 1)[1], "repeated or unplanned"),
    "incident not 0 or 1": (lambda s: table(s).replace(",1,1", ",1,", 1), "not 0 or 1"),
    "column missing": (lambda s: table(s).replace("activation", "activations", 1), "planned columns"),
}


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("state", STATES)
def test_faulty_observation_table_is_refused(world, state, fault):
    files = ready(world, state)
    make, message = FAULTS[fault]
    path = world.study / json.loads(files[LISTING[state]].read_text())["records"]
    path.write_text(make(state))
    note(path, STAGE[state], OWN[state])
    relist(world, state, files)
    refused(world, state, files, message)


def test_missing_number_in_a_planned_column_is_refused(world):
    files = ready(world, "test_open")
    path = world.study / "qualification.csv"
    for bad in ("", "nan", "inf", "high"):
        path.write_text(observations("qualification").replace(",0.5", f",{bad}", 1))
        note(path, "qualification", OWN["test_open"])
        relist(world, "test_open", files)
        refused(world, "test_open", files, "missing number")


@pytest.mark.parametrize("names,kinds", [(-1, ("image", "mask")), (None, ("image",)), (None, ("mask",)), (0, ())])
@pytest.mark.parametrize("state", STATES)
def test_journal_must_show_every_image_and_mask(world, state, names, kinds):
    """A complete table is not enough: the guard itself must have handed the files over."""
    files = ready(world, state)
    world.journal(STAGE[state], OWN[state][:names], kinds)
    refused(world, state, files, "access journal")
    world.journal(STAGE[state], OWN[state] + ["l0"])
    refused(world, state, files, "access journal")


def test_journal_of_another_stage_does_not_count(world):
    files = ready(world, "test_locked")
    (world.root / "state" / "access" / "test_fixture.jsonl").unlink()
    refused(world, "test_locked", files, "access journal")


@pytest.mark.parametrize("change", ["claim only", "no count", "other count", "other test", "no cell"])
def test_completion_record_must_agree_with_the_observations(world, change):
    files = ready(world, "post_test")
    record = json.loads(files["completion_record"].read_text())
    assert record["cells"]["portfolio"] == {"images": 2, "accepted": 2, "evidence_loss": 1, "activation": 1}
    assert record["not_qualified"] == ["tuning-selected"] and record["test_images"] == 2
    if change == "claim only":
        record = {"test_evaluation_complete": True}
    elif change == "no count":
        del record["cells"]["portfolio"]["accepted"]
    elif change == "other count":
        record["cells"]["portfolio"]["evidence_loss"] = 0
    elif change == "other test":
        record["test_outputs_sha256"] = "0" * 64
    else:
        del record["cells"]["portfolio"]
    dump(files["completion_record"], record)
    refused(world, "post_test", files, "does not agree")


# ------------------------------------------------------------------ origin of every output

@pytest.mark.parametrize("state,strangers", [("test_open", ("l0", "l1", "d0", "t0")), ("test_locked", ("l0", "l1", "d0", "q0"))])
def test_outputs_of_a_stage_name_its_own_images_only(world, state, strangers):
    files = ready(world, state)
    extra = world.study / "extra.csv"
    for stranger in strangers:
        for in_note in (False, True):  # named in the table itself, or only in its note
            extra.write_text("rate\n0.1\n" if in_note else f"sample_id\n{fake(stranger)}\n")
            note(extra, STAGE[state], OWN[state] + [stranger] * in_note)
            relist(world, state, files, ["extra.csv"])
            refused(world, state, files, "outside its evidence class")
    extra.write_text("rate\n0.1\n")
    note(extra, STAGE[state], OWN[state])
    relist(world, state, files)
    assert world.state.advance(state, files) == state


@pytest.mark.parametrize("contents", [b"rate\n0.1\n", b"\x00\x01scores"], ids=["text", "binary"])
@pytest.mark.parametrize("state", STATES)
def test_outputs_without_identifiers_need_the_note_of_their_stage(world, state, contents):
    files = ready(world, state)
    path = world.study / "summary.txt"
    path.write_bytes(contents)
    relist(world, state, files, ["summary.txt"])
    refused(world, state, files, "no provenance note")
    other = {"qualification": "test", "test": "qualification"}[STAGE[state]]
    for study in (other, "historical", "prospective", "metadata only", "grouping", "report"):
        note(path, study, OWN[state])
        refused(world, state, files, "not written by a guarded")
    note(path, STAGE[state])
    refused(world, state, files, "names no image")
    note(path, STAGE[state], OWN[state])
    path.write_bytes(contents + b" ")
    relist(world, state, files)
    refused(world, state, files, "changed after its provenance note")
    note(path, STAGE[state], OWN[state])
    assert world.state.advance(state, files) == state


def test_locked_decisions_settle_every_planned_cell_and_come_from_qualification(world):
    files = ready(world, "test_open")
    path = files["locked_decisions"]
    cells = DECISIONS["cells"]
    for bad, message in (({"gate": 1}, "do not settle"), ({"cells": {"portfolio": "evaluate"}}, "do not settle"),
                         ({"cells": {**cells, "portfolio": "maybe"}}, "do not settle"),
                         ({"cells": {**cells, "acquired, ungated": "not_qualified"}}, "reference rule"),
                         ({**DECISIONS, "examples": [fake("l0")]}, "outside its evidence class")):
        note(dump(path, bad), "qualification", OWN["test_open"])
        refused(world, "test_open", files, message)
    note(dump(path, DECISIONS), "prospective", ["d0"])
    refused(world, "test_open", files, "not written by a guarded qualification")


@pytest.mark.parametrize("change", ["no plan", "no test cells", "no reference", "foreign reference", "cell twice", "repeated column"])
def test_protocol_needs_a_complete_evaluation_plan(world, change):
    files = world.bindings("protocol_approved")
    plan = json.loads(json.dumps(CONFIGURATION))
    test = plan["evaluation"]["test"]
    if change == "no plan":
        plan = {"seedless": True}
    elif change == "no test cells":
        test["cells"] = []
    elif change == "no reference":
        test["references"] = []
    elif change == "foreign reference":
        test["references"] = ["other"]
    elif change == "cell twice":
        test["cells"] *= 2
    else:
        test["columns"] = ["accepted"]
    dump(files["configuration"], plan)
    with pytest.raises(gp.GuardDenied, match="evaluation plan"):
        world.state.advance("protocol_approved", files, world.approval("protocol_approved", files))


# ------------------------------------------------------------------ the whole course with guarded processes

EVALUATE = """
import carinthia_guard as g
guard = g.active()
ids = guard.role_ids('eligible_{stage}')[{part}]
for i in ids:
    for folder, suffix in (('images', '.jpg'), ('masks', '.png')):
        (FULL / folder / (i + suffix)).read_bytes()
path = WORK / '{stage}.csv'
path.write_text({table})
guard.note_binary(path, ids)
"""


def evaluate(world, stage, part=":"):
    columns, values = {"qualification": ("evidence_loss,activation,score", "0,0,0.5"),
                       "test": ("accepted,evidence_loss,activation", "1,0,1")}[stage]
    cells = CONFIGURATION["evaluation"][stage]["cells"] if stage == "qualification" else ["portfolio", "acquired, ungated"]
    text = f"""'sample_id,cell,{columns}\\n' + ''.join(f'{{i}},"{{c}}",{values}\\n' for c in {cells!r} for i in ids)"""
    r = world.run(EVALUATE.format(stage=stage, part=part, table=text), stage)
    assert r.ok, r.err
    return dump(world.study / f"{stage}_outputs.json", {
        "files": {f"../work/{stage}.csv": gp.sha256_file(world.work / f"{stage}.csv")}, "records": f"../work/{stage}.csv"})


def test_whole_study_with_guarded_processes(world):
    """Journals, notes and records all come from guarded processes here, none from the fixture."""
    world.advance_to("qualification_open")
    evaluate(world, "qualification", ":-1")  # a first process that leaves an image out
    r = world.run(f"""import carinthia_guard as g
(WORK / 'locked.json').write_text(json.dumps({DECISIONS!r}))
g.active().note_binary(WORK / 'locked.json', g.active().role_ids('eligible_qualification'))""", "qualification")
    assert r.ok, r.err
    files = {"qualification_outputs": world.study / "qualification_outputs.json", "locked_decisions": world.work / "locked.json"}
    refused(world, "test_open", files, "incomplete")
    evaluate(world, "qualification")
    assert world.state.advance("test_open", files) == "test_open"

    files = {"test_outputs": evaluate(world, "test")}
    assert world.state.advance("test_locked", files) == "test_locked"
    r = world.run("""import carinthia_guard as g
(WORK / 'complete.json').write_text(json.dumps(g.active().completion_record()))
print('written')""", "report")
    assert r.out == "written", r.err
    assert json.loads((world.work / "complete.json").read_text())["cells"]["portfolio"]["activation"] == 2
    assert world.run("print('ran')", "posttest").code == 97
    assert world.state.advance("post_test", {"completion_record": world.work / "complete.json"}) == "post_test"
    read = "print(len((FULL / 'masks' / (ID['{}'] + '.png')).read_bytes()) > 0)"
    assert world.run(read.format("l0"), "posttest").out == "True"
    assert world.run(read.format("t0"), "posttest").denied


def test_process_left_over_from_an_earlier_state_opens_nothing_more(world):
    """The study moves on while a qualification process is still running."""
    world.advance_to("qualification_open")
    r = world.run("""import carinthia_guard as g
first, second = [FULL / 'images' / (ID[n] + '.jpg') for n in ('q0', 'q2')]
first.read_bytes()
print('first')
with g._internal():
    head = ROOT / 'state' / 'head.json'
    head.write_text(head.read_text() + ' ')
second.read_bytes()
print('second')""", "qualification")
    assert r.denied and r.out == "first" and "moved on" in r.err


def test_opening_after_the_lock_closes_the_study(world):
    world.advance_to("test_locked")
    (world.root / "state" / "access" / "test_late.jsonl").write_text(json.dumps(
        {"kind": "image", "sample_id": fake("t0"), "sha256": world.digest("t0", "image")}))
    with pytest.raises(gp.GuardDenied, match="after their evaluation"):
        world.state.current()
