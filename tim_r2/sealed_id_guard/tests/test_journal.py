"""The access journal records contents that were handed over, not permissions that were asked for."""
import io
import json

import pytest

import carinthia_guard as cg
import guard_protocol as gp
from conftest import WORLD, dump, fake
from test_evidence import EVALUATE, OWN, evaluate, ready, refused

HEAD = """
import carinthia_guard as g
from PIL import Image
guard = g.active()
IMAGE, MASK = FULL / 'images' / (ID['{0}'] + '.jpg'), FULL / 'masks' / (ID['{0}'] + '.png')
"""
STATE = {"qualification": "qualification_open", "test": "test_open", "posttest": "post_test"}
IMAGE_OF = {"qualification": "q0", "test": "t0", "posttest": "l0"}


def entries(world, stage):
    lines = [json.loads(line) for p in (world.root / "state" / "access").glob(f"{stage}_*.jsonl")
             if "fixture" not in p.name for line in p.read_text().splitlines()]
    return sorted((e["kind"], e["sample_id"], e["sha256"]) for e in lines)


# Everything that falls short of reading a file. Errors of the attempt itself are ignored.
SHORT_OF_READING = {
    "permission only": "guard.check_read(IMAGE); guard.check_read(MASK)",
    "permission, internally": "with g._internal():\n    guard.check_read(IMAGE); guard.check_read(MASK)",
    "role list": "guard.authorise(guard.mode.join(['eligible_', '']), [ID['{0}']])",
    "opened, not read": "a, b = open(IMAGE, 'rb'), open(MASK, 'rb')",
    "first bytes": "open(IMAGE, 'rb').read(40); open(MASK, 'rb').read(20)",
    "last bytes": "s = open(IMAGE, 'rb'); s.seek(-5, 2); s.read(); s = open(MASK, 'rb'); s.seek(-5, 2); s.read()",
    "header": "Image.open(IMAGE).size; Image.open(MASK).size",
    "low-level open": "import os\nos.open(IMAGE, os.O_RDONLY)",
    "unbuffered open": "import io\nio.FileIO(str(MASK)).read()",
    "text mode": "open(MASK, encoding='latin-1').read()",
    "copy": "import shutil\nshutil.copyfile(MASK, WORK / 'x.png')",
    "fast copy": "import shutil\nshutil.copy2(MASK, WORK / 'x.png')",
    "size and time": "IMAGE.stat(); MASK.exists()",
}


@pytest.mark.parametrize("way", SHORT_OF_READING)
@pytest.mark.parametrize("stage", ["qualification", "test"])
def test_nothing_short_of_reading_is_recorded(world, stage, way):
    world.advance_to(STATE[stage])
    code = SHORT_OF_READING[way].replace("{0}", IMAGE_OF[stage])
    lines = code.replace("\n", "\n    ") if not code.startswith("with") else "\n    ".join(code.split("\n"))
    r = world.run(HEAD.format(IMAGE_OF[stage]) + f"try:\n    {lines}\nexcept PermissionError as e:\n    print(e)\nprint('end')", stage)
    assert r.out.endswith("end"), r.err
    assert entries(world, stage) == []
    if way in ("low-level open", "unbuffered open", "text mode", "copy", "fast copy"):
        assert 'read with open(path, "rb") only' in r.out
        assert not (world.work / "x.png").exists()


READING = {
    "read": "open(IMAGE, 'rb').read(); open(MASK, 'rb').read()",
    "path": "IMAGE.read_bytes(); MASK.read_bytes()",
    "pieces": "for p in (IMAGE, MASK):\n    with open(p, 'rb') as s:\n        while s.read(7):\n            pass",
    "lines": "for p in (IMAGE, MASK):\n    for line in open(p, 'rb'):\n        pass",
    "buffer": "for p in (IMAGE, MASK):\n    s = open(p, 'rb'); s.readinto(bytearray(10 ** 6))",
    "PIL": "Image.open(IMAGE).load(); Image.open(MASK).convert('L')",
    "torchvision": "from torchvision.io import read_image\nread_image(str(IMAGE)); read_image(str(MASK))",
    "torchvision operator": "import torchvision, torch\nfor p in (IMAGE, MASK): torch.ops.image.read_file(str(p))",
}


@pytest.mark.parametrize("way", READING)
@pytest.mark.parametrize("stage", STATE)
def test_complete_reading_is_recorded_with_the_contents(world, stage, way):
    world.advance_to(STATE[stage])
    name = IMAGE_OF[stage]
    r = world.run(HEAD.format(name) + READING[way], stage)
    assert r.ok, r.err
    assert entries(world, stage) == [(kind, fake(name), world.digest(name, kind)) for kind in ("image", "mask")]


def test_contents_arrive_unchanged(world):
    world.advance_to("test_open")
    r = world.run(HEAD.format("t0") + "import hashlib, numpy as np\nprint(hashlib.sha256(MASK.read_bytes()).hexdigest(), "
                  "np.asarray(Image.open(IMAGE)).sum())", "test")
    from PIL import Image
    import numpy as np
    want = np.asarray(Image.open(world.original / "images" / f"{fake('t0')}.jpg")).sum()
    assert r.out == f"{world.digest('t0', 'mask')} {want}"


def test_absent_files_leave_no_entry_and_do_not_finish_the_test(world):
    """The checker's case: permission for files that do not exist, then a complete table and a valid note."""
    world.advance_to("test_open")
    for name in OWN["test_locked"]:
        for folder, suffix in gp.DATASET_FILES.values():
            (world.original / folder / f"{fake(name)}{suffix}").unlink()
    asked = EVALUATE.replace("(FULL / folder / (i + suffix)).read_bytes()", "guard.check_read(FULL / folder / (i + suffix))")
    assert asked != EVALUATE
    table = "'sample_id,cell,accepted,evidence_loss,activation\\n' + ''.join(f'{i},\"{c}\",1,0,1\\n' " \
            "for c in ['portfolio', 'acquired, ungated'] for i in ids)"
    r = world.run(asked.format(stage="test", part=":", table=table), "test")
    assert r.ok, r.err
    assert entries(world, "test") == []
    listing = dump(world.study / "test_outputs.json", {
        "files": {"../work/test.csv": gp.sha256_file(world.work / "test.csv")}, "records": "../work/test.csv"})
    refused(world, "test_locked", {"test_outputs": listing}, "access journal")
    r = world.run(HEAD.format("t0") + "try:\n    IMAGE.read_bytes()\nexcept FileNotFoundError:\n    print('absent')", "test")
    assert r.out == "absent" and entries(world, "test") == [], r.err
    # Even entries written by hand do not help while the files are missing.
    lines = [json.dumps({"kind": k, "sample_id": fake(n), "sha256": "0" * 64}) for n in OWN["test_locked"] for k in gp.DATASET_FILES]
    (world.root / "state" / "access").mkdir(exist_ok=True)
    (world.root / "state" / "access" / "test_forged.jsonl").write_text("\n".join(lines) + "\n")
    refused(world, "test_locked", {"test_outputs": listing}, "cannot be compared")


def test_complete_table_with_permissions_only_does_not_finish_the_test(world):
    """The files exist here, but the process never read them."""
    world.advance_to("test_open")
    listing = {"test_outputs": evaluate(world, "test")}
    for path in (world.root / "state" / "access").glob("test_*.jsonl"):
        path.unlink()
    r = world.run("import carinthia_guard as g\nfor i in g.active().role_ids('eligible_test'):\n"
                  "    g.active().check_read(FULL / 'images' / (i + '.jpg')); g.active().check_read(FULL / 'masks' / (i + '.png'))", "test")
    assert r.ok and entries(world, "test") == []
    refused(world, "test_locked", listing, "access journal")
    evaluate(world, "test")
    listing = {"test_outputs": world.study / "test_outputs.json"}
    assert world.state.advance("test_locked", listing) == "test_locked"


@pytest.mark.parametrize("change,message", [
    ("other contents", "not those of the dataset file"), ("no digest", "without the contents read"),
    ("no json", "without the contents read"), ("unknown image", "names no dataset file"), ("empty digest", "not those")])
def test_journal_entry_must_carry_the_contents(world, change, message):
    files = ready(world, "test_locked")
    path = world.root / "state" / "access" / "test_fixture.jsonl"
    first, *rest = path.read_text().splitlines()
    entry = json.loads(first)
    if change == "other contents":
        entry["sha256"] = world.digest("t1", "image")
    elif change == "no digest":
        del entry["sha256"]
    elif change == "empty digest":
        entry["sha256"] = None
    elif change == "unknown image":
        entry["sample_id"] = "0" * 32
    path.write_text("\n".join(["x" if change == "no json" else json.dumps(entry), *rest]) + "\n")
    refused(world, "test_locked", files, message)


def test_empty_dataset_file_is_refused(world):
    world.advance_to("test_open")
    (world.original / "masks" / f"{fake('t0')}.png").write_bytes(b"")
    r = world.run(HEAD.format("t0") + "MASK.read_bytes()", "test")
    assert r.denied and "empty dataset file" in r.err and entries(world, "test") == []


def test_recording_starts_at_the_first_byte():
    calls = []
    s = cg._HandedOver(bytes(100), "x", lambda: calls.append(1))
    s.seek(50)
    s.read()
    assert not calls and isinstance(s, io.BytesIO)
    s.seek(0)
    s.read(87)
    assert not calls
    s.read(1)  # all but the twelve bytes of the end chunk
    s.read()
    assert calls == [1]


def test_every_role_has_an_image_here():
    assert all(WORLD[n][2] for n in IMAGE_OF.values())
