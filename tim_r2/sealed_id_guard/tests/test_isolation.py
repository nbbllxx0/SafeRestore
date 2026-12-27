"""Routes around the file rules: other import names, kept cache contents, plain-text records, the trace file."""
import json
import subprocess
import sys

import pytest

import run_guarded
from conftest import dump, fake

CODE = "def incident(x):\n    return x\nprint('outcome code ran')\n"


def project(world):
    """A project copy beside the script, with the layout of the real one, and a harmless alias."""
    package = world.work / "copy" / "src" / "saferestore"
    package.mkdir(parents=True)
    for folder in (package.parent, package):
        (folder / "__init__.py").write_text("")
    (package / "scores.py").write_text(CODE)
    (world.work / "helper.py").write_text(CODE)
    return package / "scores.py"


@pytest.mark.parametrize("code", [
    "sys.path.insert(0, str(WORK / 'copy'))\nimport src.saferestore.scores",
    "sys.path.insert(0, str(WORK / 'copy' / 'src' / 'saferestore'))\nimport scores",
    "import helper",
    "import importlib.util as u\ns = u.spec_from_file_location('x', WORK / 'helper.py')\n"
    "s.loader.exec_module(u.module_from_spec(s))",
    "import runpy\nrunpy.run_path(str(WORK / 'helper.py'))",
    "exec((WORK / 'helper.py').read_text())",
    "import shutil\nshutil.copyfile(WORK / 'helper.py', WORK / 'table.txt')",
    "import subprocess\nsubprocess.run([sys.executable, str(WORK / 'helper.py')], check=True)",
    "import os, subprocess\nos.environ['CARINTHIA_GUARD_SCRIPT'] = str(WORK / 'helper.py')\n"
    "subprocess.run([sys.executable, str(WORK / 'helper.py')], check=True)",
])
def test_project_code_is_unreachable_under_any_name(world, code):
    project(world)
    r = world.run(code + "\nprint('passed')", "identifier")
    assert not r.ok and "passed" not in r.out and "outcome code ran" not in r.out, r.err
    # A child's own start-up reports only "can't open file"; the refusal is then in the trace.
    trace = (world.root / "trace.jsonl").read_text().splitlines()
    assert any(json.loads(line)["event"] == "denied" for line in trace), r.err


def test_project_code_cannot_be_the_started_script(world):
    scores = project(world)
    named = world.work / "wp5_eval.py"
    named.write_text(CODE)
    for script in (scores, named):
        env = run_guarded.environment("identifier", None, None, world.config_file, script)
        done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
        assert done.returncode == 97 and not done.stdout, done.stderr


def test_only_named_or_noted_tables_are_readable(world):
    (world.work / "records.csv").write_text(f"sample_id,invention_error\n{fake('d0')},1\n")
    (world.work / "notes.txt").write_text("rate 0.2")
    for name in ("records.csv", "notes.txt"):
        for code in (f"open(WORK / {name!r}).read()", f"open(WORK / {name!r}, 'a').write('x')"):
            r = world.run(code, "identifier")
            assert r.denied and "noted plain-text table" in r.err, r.err
    r = world.run("import carinthia_guard as g\ng.active().load_records(WORK / 'records.csv')", "identifier")
    assert r.denied and "metadata-only" in r.err
    r = world.run("import carinthia_guard as g\nprint(len(g.active().record_identifiers(WORK / 'records.csv')))", "identifier")
    assert r.out == "1", r.err


def test_noted_table_passes_between_identifier_processes(world):
    make = ("import carinthia_guard as g\n(WORK / 'roles.csv').write_text('a,b\\n')\n"
            "print((WORK / 'roles.csv').read_text().strip())\ng.active().note_table(WORK / 'roles.csv')")
    read = "print(open(WORK / 'roles.csv').read().strip())"
    assert world.run(make, "identifier").out == "a,b"
    assert world.run(read, "identifier").out == "a,b"
    path = world.work / "roles.csv"
    path.write_text("a,b,incident\n")
    assert world.run(read, "identifier").denied
    # Development code can write a table, but cannot vouch for it.
    assert world.run("import carinthia_guard as g\n(WORK / 'd.csv').write_text('1')\ng.active().note_table(WORK / 'd.csv')").denied
    assert world.run("(WORK / 'd.csv.guard.json').write_text('{}')").denied


# Each line announces a write that leaves the old contents in place, then reads them.
KEEPING = {
    "append": "open(P, 'ab').close()",
    "append and read": "open(P, 'a+b').close()",
    "update": "open(P, 'r+b').close()",
    "low-level append": "import os\nos.close(os.open(P, os.O_WRONLY | os.O_APPEND))",
    "low-level write": "import os\nos.close(os.open(P, os.O_WRONLY | os.O_CREAT))",
    "touch": "Path(P).touch()",
    "failed new file": "try:\n    open(P, 'xb')\nexcept FileExistsError:\n    pass",
    "failed new file, new time": "import os\ntry:\n    open(P, 'xb')\nexcept FileExistsError:\n    pass\nos.utime(P, (1, 1))",
    "failed overwrite": "import os\nos.chmod(P, 0o444)\ntry:\n    open(P, 'wb')\nexcept PermissionError as e:\n"
                        "    assert 'guard' not in str(e)",
    "truncate": "import os\nos.truncate(P, os.path.getsize(P))",
}


@pytest.mark.parametrize("name", ["cache.npy", "records.csv"])
@pytest.mark.parametrize("way", KEEPING)
def test_announcing_a_write_does_not_make_old_contents_trusted(world, way, name):
    path = world.work / name
    before = f"sample_id,x\n{fake('q0')},1\n".encode() if name.endswith("csv") else b"no provenance"
    path.write_bytes(before)
    r = world.run(f"P = str(WORK / {name!r})\n{KEEPING[way]}\nopen(P, 'rb').read()\nprint('read')")
    path.chmod(0o666)
    assert r.denied and "read" not in r.out.split(), r.err
    assert path.read_bytes() == before


def test_own_binary_output_is_readable_and_can_be_extended(world):
    (world.work / "a.npy").write_bytes(b"left over")
    r = world.run("import os, shutil\nP, Q = WORK / 'a.npy', WORK / 'b.npy'\nP.write_bytes(b'12')\n"
                  "with open(P, 'ab') as s:\n    s.write(b'3')\nshutil.copy2(P, Q)\nos.replace(Q, WORK / 'c.npy')\n"
                  "print((WORK / 'c.npy').read_bytes())")
    assert r.out == "b'123'", r.err


def test_own_text_output_is_checked_like_any_other(world):
    assert world.run("p = WORK / 't.csv'\np.write_text(ID['q0'])\np.read_text()").denied


def test_installed_libraries_are_not_a_store(world):
    assert world.run("open(Path(sys.prefix) / 'guard_probe.txt', 'x')").denied


def start(world, trace, mode="development", study="historical"):
    script = world.work / "empty.py"
    script.write_text("print('ran')")
    env = run_guarded.environment(mode, study, trace, world.config_file, script)
    return subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)


def test_trace_cannot_be_directed_at_protected_or_foreign_files(world):
    (world.work / "result.jsonl").write_text('{"accepted": 1}\n')
    for target in ("authors/a.trace", "authors/data/a.trace", "private/a.trace", "private/view/a.trace", "allowlists/a.trace",
                   "state/a.trace", "linked/a.trace", "work/result.jsonl", "work/a.csv", "work/a.npy.guard.json"):
        path = world.root / target
        existed = path.exists()
        done = start(world, path)
        assert done.returncode == 97 and not done.stdout, target
        assert path.exists() == existed, target
    assert (world.work / "result.jsonl").read_text() == '{"accepted": 1}\n'
    for _ in range(2):  # an earlier trace may be extended
        assert start(world, world.work / "new" / "a.trace").returncode == 0
    assert len((world.work / "new" / "a.trace").read_text().splitlines()) == 2


def test_a_fixture_run_cannot_write_into_the_real_folders(world):
    import carinthia_guard as cg
    for root in (cg.REMOTE / "inputs", cg.WORK.parent / "input", cg.WORK.parent / "revision", cg.TASK / "private"):
        target = root / "guard_probe.trace"
        assert start(world, target).returncode == 97 and not target.exists()


def test_post_test_trace_stays_in_the_descriptive_folder(world):
    world.advance_to("post_test")
    assert start(world, world.work / "a.trace", "posttest", None).returncode == 97
    assert start(world, world.root / "linked" / "a.trace", "posttest", None).returncode == 0
    assert not (world.work / "a.trace").exists()


def test_script_cannot_touch_its_own_trace(world):
    for code in ("open(ROOT / 'trace.jsonl', 'w')", "import os\nos.remove(ROOT / 'trace.jsonl')"):
        assert world.run(code).denied
    events = [json.loads(line)["event"] for line in (world.root / "trace.jsonl").read_text().splitlines()]
    assert events == ["start", "denied"] * 2


def test_plain_text_config_is_no_metadata(world):
    dump(world.work / "settings.json", {"threshold": 0.4})
    assert world.run("open(WORK / 'settings.json')", "identifier").denied
