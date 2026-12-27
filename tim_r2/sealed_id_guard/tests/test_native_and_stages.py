"""Code that opens files without Python, tables without identifiers, and the search of locked outputs."""
import ctypes
import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path

import pytest

import guard_protocol as gp
import run_guarded
from conftest import dump, fake, note
from test_origins import study_with_models

IN_USE = 32
HOLD = "print('ready', flush=True)\nsys.stdin.readline()"
_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                                wintypes.HANDLE]
_kernel.CreateFileW.restype = wintypes.HANDLE


def native(path):
    """Ask Windows for the file, as a compiled library would. No content is read."""
    handle = _kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error()
    _kernel.CloseHandle(wintypes.HANDLE(handle))
    return "open"


@contextmanager
def running(command, env):
    """A guarded process that waits. Windows applies its refusal to every process, this one included."""
    child = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready", child.stderr.read()
        yield
    finally:
        child.communicate("\n")


@pytest.mark.parametrize("state,mode,study,images,masks", [
    ("sealed", "identifier", None, "d", ""),
    ("sealed", "development", "historical", "d", "d"), ("protocol_approved", "development", "prospective", "d", "d"),
    ("qualification_open", "qualification", None, "dq", "dq"), ("test_open", "test", None, "dt", "dt"),
    ("test_locked", "report", None, "d", "d"), ("post_test", "posttest", None, "dl", "dl")])
def test_windows_refuses_closed_files_to_native_code(world, state, mode, study, images, masks):
    """Non-reserved originals are left to the hook, which refuses them wherever the mode does."""
    world.advance_to(state)
    script = world.work / "wait.py"
    script.write_text("import sys\n" + HOLD)
    with running([sys.executable, str(script)], run_guarded.environment(mode, study, None, world.config_file, script)):
        for name in ("d0", "q0", "t0", "l0"):
            for folder, suffix, permitted in (("images", ".jpg", images), ("masks", ".png", masks)):
                got = native(world.original / folder / (fake(name) + suffix))
                assert got == ("open" if name[0] in permitted else IN_USE), (name, folder)


def test_withheld_files_are_unchanged_and_free_again_afterwards(world):
    files = sorted(p for p in world.original.rglob("*") if p.is_file())
    before = [(p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ctime_ns, p.stat().st_mode) for p in files]
    assert world.run("print('ran')").out == "ran"
    assert before == [(p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ctime_ns, p.stat().st_mode) for p in files]


def test_process_does_not_start_while_a_closed_file_is_in_use(world):
    with open(world.original / "masks" / f"{fake('q0')}.png", "rb"):
        r = world.run("print('ran')")
    assert r.code == 97 and not r.out and "cannot withhold" in r.err
    (world.original / "masks" / f"{fake('q0')}.png").unlink()
    r = world.run("print('ran')")
    assert r.code == 97 and "not found" in r.err


NATIVE_READERS = {
    "torch.from_file": "torch.from_file(P, size=4, dtype=torch.uint8)",
    "from_file by keyword": "torch.from_file(filename=P, size=4, dtype=torch.uint8)",
    "variable functions": "torch._C._VariableFunctions.from_file(P, size=4, dtype=torch.uint8)",
    "operator": "torch.ops.aten.from_file(P, False, 4, dtype=torch.uint8)",
    "operator overload": "torch.ops.aten.from_file.default(P, False, 4, dtype=torch.uint8)",
    "untyped storage": "torch.UntypedStorage.from_file(P, False, 4)",
    "typed storage": "torch.FloatStorage.from_file(P, False, 1)",
    "torch.load": "torch.load(P)",
    "torch.load mapped": "torch.load(P, mmap=True)",
    "jit": "torch.jit.load(P)",
    "jit module": "torch._C._load_jit_module_from_file(P)",
    "lite interpreter": "from torch.jit.mobile import _load_for_lite_interpreter as f\nf(P)",
    "archive reader": "torch._C.PyTorchFileReader(P)",
    "package": "import torch.package\ntorch.package.PackageImporter(P)",
    "torchvision": "import torchvision\ntorchvision.io.read_file(P)",
    "torchvision operator": "import torchvision\ntorch.ops.image.read_file(P)",
    "torchvision overload": "import torchvision\ntorch.ops.image.read_file.default(P)",
}
SCRIPTED = {  # compiled TorchScript calls its operators without Python
    "from_file": "f = torch.from_file\n@torch.jit.script\ndef go(p: str):\n    return f(p, False, 4, dtype=torch.uint8)",
    "read_file": "import torchvision\n@torch.jit.script\ndef go(p: str):\n    return torch.ops.image.read_file(p)",
}


@pytest.mark.parametrize("name", NATIVE_READERS)
def test_native_readers_follow_the_file_rules(world, name):
    (world.work / "cache.bin").write_bytes(bytes(8))
    r = world.run(f"import torch\nP = str(WORK / 'cache.bin')\n{NATIVE_READERS[name]}\nprint('read')")
    assert r.denied and not r.out and "without a provenance note" in r.err, r.err


@pytest.mark.parametrize("name", SCRIPTED)
def test_compiled_torchscript_follows_the_file_rules(world, name):
    (world.work / "cache.bin").write_bytes(b"12345678")
    code = f"import torch\n{SCRIPTED[name]}\nprint(bytes(go(str(WORK / 'cache.bin'))[:4].tolist()))"
    r = world.run(code)
    assert not r.ok and not r.out and "without a provenance note" in r.err, r.err
    note(world.work / "cache.bin", "historical", ["d0"])
    assert world.run(code).out == "b'1234'"


# Libraries and functions that open a file in compiled code and that nobody checks. P is an undeclared cache.
UNREVIEWED = {
    "Matrix Market": "from scipy.io import mmread\nprint(mmread(P))",
    "ODR": "import scipy.odr\nprint('loaded')",
    "ONNX": "import onnxruntime\nprint('loaded')",
    "database": "import sqlite3\nprint(sqlite3.connect(':memory:').execute('ATTACH ? AS c', (P,)))",
    "Tcl": "import tkinter\nprint(tkinter.Tcl().eval('read [open {%s}]' % P))",
    "certificates": "import ssl\nprint(ssl.create_default_context(cafile=P))",
    "font": "from PIL import ImageFont\nprint(ImageFont.truetype(P))",
    "colour profile": "from PIL import ImageCms\nprint(ImageCms.getOpenProfile(P))",
    "test module of Python": "import _testcapi\nprint('loaded')",
    "psutil": "import psutil\nprint('loaded')",
}
CTYPES = {
    "C library": "ctypes.cdll.msvcrt.fopen",
    "C library by name": "ctypes.CDLL('msvcrt')['fopen']",
    "Windows": "ctypes.windll.kernel32.CreateFileW",
    "Windows, own handle": "ctypes.WinDLL('kernel32').CreateFileW",
    "Python": "ctypes.pythonapi.PyRun_SimpleString",
    "through NumPy": "__import__('numpy').ctypeslib.load_library('msvcrt', r'C:\\Windows\\System32').fopen",
}


@pytest.mark.parametrize("mode,study,state", [("development", "historical", "sealed"), ("qualification", None, "qualification_open")])
@pytest.mark.parametrize("name", UNREVIEWED)
def test_unreviewed_native_readers_do_not_load(world, name, mode, study, state):
    world.advance_to(state)
    (world.work / "cache.mtx").write_text("%%MatrixMarket matrix array real general\n1 1\n0.03\n")
    r = world.run(f"P = str(WORK / 'cache.mtx')\n{UNREVIEWED[name]}", mode, study)
    assert not r.ok and r.code != 97 and "0.03" not in r.out and not r.out, r.out
    assert "compiled library not reviewed" in r.err or "import of" in r.err, r.err


@pytest.mark.parametrize("name", CTYPES)
def test_task_code_cannot_call_windows_through_ctypes(world, name):
    r = world.run(f"import ctypes\nprint({CTYPES[name]})")
    assert r.denied and not r.out and ("through ctypes" in r.err or "compiled library not reviewed" in r.err), r.err


def test_direct_windows_calls_of_python_are_refused(world):
    (world.work / "cache.bin").write_bytes(bytes(8))
    r = world.run("import _winapi\n_winapi.CreateFile(str(WORK / 'cache.bin'), 0x80000000, 0, 0, 3, 0, 0)\nprint('open')")
    assert r.denied and not r.out
    r = world.run("import _overlapped\n_overlapped.ConnectPipe(str(WORK / 'cache.bin'))\nprint('open')")
    assert r.denied and not r.out and "as a pipe" in r.err


@pytest.mark.parametrize("call", ["_Highs().readModel(P)", "_Highs().readOptions(P)", "_Highs().readBasis(P)", "_Highs().writeModel(P)"])
def test_optimiser_files_are_refused(world, call):
    r = world.run(f"from scipy.optimize._highspy._core import _Highs\nP = str(WORK / 'cache.lp')\n{call}\nprint('done')")
    assert r.denied and not r.out and "file function of a compiled library" in r.err, r.err


def test_unknown_or_changed_library_is_refused(world):
    """A library that is not in the list, wherever it lies, and a listed one with other contents."""
    import _queue
    source = Path(_queue.__file__)
    shutil.copyfile(source, world.work / "_queue.pyd")
    r = world.run("import importlib.util as u\ns = u.spec_from_file_location('_queue', WORK / '_queue.pyd')\n"
                  "u.module_from_spec(s)\nprint('loaded')")
    assert not r.ok and not r.out and "not reviewed" in r.err, r.err
    (world.work / "_queue.pyd").unlink()
    swap = ("import carinthia_guard as g, sys\nsys.modules.pop('_queue', None)\n"
            "name = next(k for k in g.active().compiled if k.endswith('_queue.pyd'))\n{}\nimport _queue\nprint('loaded')")
    assert world.run(swap.format("")).out == "loaded"
    r = world.run(swap.format("g.active().compiled[name] = {'sha256': '0' * 64}"))
    assert r.denied and not r.out and "differs from the reviewed" in r.err, r.err


def test_libraries_of_the_study_still_work(world):
    """What the tasks need: statistics, optimisation, image processing, tables, figures, networks."""
    r = world.run("""
import asyncio, multiprocessing
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.fft, scipy.integrate, scipy.ndimage, scipy.optimize, scipy.stats
import skimage.measure, skimage.metrics, skimage.restoration
import sklearn.isotonic, sklearn.linear_model, sklearn.metrics
import torch, torchvision
x = np.arange(20.)
print(round(scipy.stats.beta.ppf(0.95, 1, 20), 3), scipy.optimize.linprog([1, 1], [[-1, 0], [0, -1]], [-1, -2]).fun,
      round(sklearn.linear_model.LogisticRegression().fit(x[:, None], x > 9).score(x[:, None], x > 9), 1),
      skimage.measure.label(np.eye(3)).max(), float(torch.nn.functional.conv2d(torch.ones(1, 1, 3, 3), torch.ones(1, 1, 3, 3))))
pd.DataFrame({'a': x}).to_csv(WORK / 't.csv')
fig, ax = plt.subplots()
ax.plot(x, label='a')
ax.legend()
fig.savefig(WORK / 'f.pdf')
fig.savefig(WORK / 'f.png')
""")
    assert r.out == "0.139 3.0 1.0 1 9.0", r.err


def test_torch_files_still_work_when_noted(world):
    code = ("import torch, carinthia_guard as g\np = str(WORK / 'm.pt')\ntorch.save({'w': torch.ones(2)}, p)\n"
            "g.active().note_binary(p, [ID['d0']])\nscripted = torch.jit.script(torch.nn.Linear(2, 1))\n"
            "s = str(WORK / 's.pt')\ntorch.jit.save(scripted, s)\ng.active().note_binary(s, [ID['d0']])")
    assert world.run(code).ok, world.run(code).err
    r = world.run("import torch\nprint(torch.load(WORK / 'm.pt', mmap=False)['w'].sum().item(), "
                  "type(torch.jit.load(str(WORK / 's.pt'))).__name__)")
    assert r.out.startswith("2.0"), r.err


# ------------------------------------------------------------------ tables without identifiers

STAGES = [("development", "prospective"), ("development", "historical"), ("qualification", None)]


@pytest.mark.parametrize("name", ["rates.csv", "rates.tsv", "rates.json", "rates.jsonl", "rates.yaml", "rates.xml", "rates.toml",
                                  "rates.ini", "rates.trace", "rates.tex", "rates.md"])
@pytest.mark.parametrize("mode,study", STAGES)
def test_text_without_origin_is_refused_once_qualification_is_open(world, name, mode, study):
    world.advance_to("qualification_open")
    (world.work / name).write_text("0.03")
    r = world.run(f"print(open(WORK / {name!r}).read())", mode, study)
    assert r.denied and not r.out and "without a provenance note" in r.err, r.err


def test_aggregate_of_an_evaluation_stays_in_it(world):
    study_with_models(world)
    make = ("import carinthia_guard as g\n(WORK / 'rates.csv').write_text('rate\\n0.03\\n')\n"
            "g.active().note_binary(WORK / 'rates.csv', [ID['q0']])")
    read = "print(open(WORK / 'rates.csv').read())"
    assert world.run(make, "qualification").ok
    assert world.run(read, "qualification").ok
    for study in ("historical", "prospective"):
        assert world.run(read, study=study).denied
    world.step("test_open")
    assert world.run(read, "test").denied
    world.step("test_locked")
    assert world.run(read, "report").ok


def test_historical_text_is_free_before_and_noted_text_after(world):
    (world.work / "old.csv").write_text("rate\n0.1\n")
    read = "print(len(open(WORK / {!r}).read()))"
    assert world.run(read.format("old.csv")).ok
    world.advance_to("qualification_open")
    assert world.run(read.format("old.csv")).denied
    make = ("import carinthia_guard as g\n(WORK / 'new.csv').write_text('rate\\n0.1\\n')\n"
            "g.active().note_binary(WORK / 'new.csv', [ID['d0']])")
    assert world.run(make).ok
    assert world.run(read.format("new.csv")).ok


def test_approved_settings_need_no_note(world):
    world.advance_to("qualification_open")
    read = "print(open(ROOT / 'study' / 'configuration.json').read())"
    for mode, study in STAGES[::2]:
        assert world.run(read, mode, study).ok
    (world.work / "configuration.json").write_text("other settings")
    assert world.run("open(WORK / 'configuration.json')", "qualification").denied


# ------------------------------------------------------------------ outputs

def test_prospective_development_output_is_limited_to_the_five_roles(world):
    world.advance_to("protocol_approved")
    ask = "import carinthia_guard as g\ng.active().check_output('development', [ID[{!r}]])\nprint('ok')"
    assert world.run(ask.format("d4"), study="prospective").ok
    for name in ("d7", "q0", "t0", "l0"):  # d7 is a development image without a role
        assert world.run(ask.format(name), study="prospective").denied, name
    assert world.run(ask.format("d7")).ok


def test_fitted_files_name_no_reserved_image_and_come_from_prospective_development(world):
    world.advance_to("protocol_approved")
    files = world.bindings("qualification_open")
    table = world.study / "scores.csv"
    for name, study, message in (("q0", "prospective", "outside its evidence class"), ("l0", "prospective", "outside its"),
                                 ("d0", "historical", "not written by a guarded prospective"), ("d0", None, "no provenance note"),
                                 ("d0", "prospective", None)):
        table.write_text(f"sample_id,score\n{fake(name)},0.4\n")
        (world.study / f"scores.csv{gp.NOTE}").unlink(missing_ok=True)
        if study:
            note(table, study, ["d0"])
        dump(files["fitted_artifacts"], {"files": {"scores.csv": gp.sha256_file(table)}})
        approval = world.approval("qualification_open", files)
        if message is None:
            assert world.state.advance("qualification_open", files, approval) == "qualification_open"
        else:
            with pytest.raises(gp.GuardDenied, match=message):
                world.state.advance("qualification_open", files, approval)
