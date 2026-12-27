"""The real lists. Paths are only submitted to the check; no reserved image or mask is opened."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

import carinthia_guard as cg
import run_guarded

TASK = Path(__file__).resolve().parents[1]
REMOTE = cg.REMOTE
COPY = TASK / "private" / "suite_project"


@pytest.fixture
def child(tmp_path):
    def run(code, mode="development", study="historical"):
        script = tmp_path / "probe.py"
        script.write_text(code, encoding="utf-8")
        env = run_guarded.environment(mode, study if mode == "development" else None, script=script)
        return subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True)
    return run


CHECK = """
import carinthia_guard as g
from pathlib import Path
guard = g.active()
full, view = Path(g.DEFAULT_CONFIG["full_root"]), Path(g.DEFAULT_CONFIG["view_root"])
def allowed(p):
    try:
        with g._internal():
            guard.check_read(p)
        return True
    except PermissionError:
        return False
count = lambda root, folder, suffix, ids: sum(allowed(root / folder / (i + suffix)) for i in ids)
"""


def test_reserved_list_and_every_allowlist(real):
    sealed = json.loads((REMOTE / "inputs" / "fresh_pool.json").read_text(encoding="utf-8"))["records"]
    assert {r["sample_id"]: r["label"] for r in sealed} == real.reserved and len(real.reserved) == 1320
    labels = list(real.reserved.values())
    assert labels.count(3) == 1246 and labels.count(6) == 74
    assert len(real.development) == 3271
    files = list((TASK / "allowlists").glob("*.json"))
    assert len(files) == 18
    for path in files + list((TASK / "allowlists" / "splits").glob("*.json")):
        assert not cg.identifiers_in(path.read_bytes()) & set(real.reserved)


def test_study_is_sealed(real, child):
    assert real.state.current()[0] == "sealed"
    for mode in ("qualification", "test", "report", "posttest"):
        assert child("print('ran')", mode).returncode == 97
    assert child("print('ran')", study="prospective").returncode == 97


def test_development_denies_all_reserved_images_and_masks(child):
    r = child(CHECK + """
print([count(root, f, s, ids) for ids in (guard.reserved, guard.development)
       for root in (full, view) for f, s in (("images", ".jpg"), ("masks", ".png"))])""")
    assert r.stdout.strip() == "[0, 0, 0, 0, 0, 0, 3271, 3271]", r.stderr


def test_no_script_runs_in_grouping_on_the_real_images(child):
    """The program itself is not started here either: grouping the real images is the task of T2."""
    r = child("print('ran')", "grouping")
    assert r.returncode == 97 and not r.stdout and "only the fixed grouping program" in r.stderr


def test_real_scoring_module_is_unreachable_in_identifier_mode(child):
    for repo in (COPY, REMOTE / "SafeRestore"):
        assert (repo / "src" / "saferestore" / "scores.py").is_file()
        for path, module in ((repo, "src.saferestore.scores"), (repo / "src" / "saferestore", "scores")):
            r = child(f"import sys\nsys.path.insert(0, {str(path)!r})\nimport {module}\nprint('imported')", "identifier")
            assert "[guard:identifier]" in r.stderr and not r.stdout, r.stderr


@pytest.mark.parametrize("path", [
    *(REMOTE / "SafeRestore" / "splits" / f"carinthia_s_v{v}.json" for v in (1, 3, 4)),
    REMOTE / "inputs" / "fresh_pool.json", REMOTE / "data" / "carinthia_s" / "data" / "carinthia-s.csv",
    REMOTE / "data" / "carinthia_s" / "data.zip", Path(r"."),
    TASK / "private" / "reserved.json"], ids=lambda p: p.name)
def test_development_cannot_read_files_that_name_reserved_images(child, path):
    r = child(f"open({str(path)!r}, 'rb').read(1)\nprint('read')")
    assert "[guard:development]" in r.stderr and not r.stdout


def test_authors_folders_are_not_writable(child):
    for folder in (REMOTE / "SafeRestore", REMOTE / "inputs", TASK.parents[2] / "input", TASK.parents[2] / "revision"):
        assert folder.is_dir()
        r = child(CHECK + f"""
try:
    with g._internal():
        guard.check_write({str(folder / 'guard_probe.txt')!r})
    print('open')
except PermissionError:
    print('closed')""")
        assert r.stdout.strip() == "closed", r.stderr


LOADER = """
import os, sys
sys.path[:0] = [{repo!r}, {repo!r} + "/src"]
from saferestore.torch_data import PublicSegmentationDataset
data = PublicSegmentationDataset(dataset="carinthia_s", root={root}, split_file={split!r}, split={role!r})
item = data[0]
print(len(data), tuple(item["image"].shape))
"""
ROOT = 'os.environ["CARINTHIA_S_ROOT"]'
GUARDED_SPLIT = str(COPY / "splits" / "carinthia_s_v4.json")


@pytest.mark.parametrize("role,n", [("train", 1866), ("detector_val", 431), ("calibration", 461), ("test", 446),
                                    ("shift_test", 67)])
def test_guarded_project_loader_serves_the_filtered_roles(child, role, n):
    r = child(LOADER.format(repo=str(COPY), root=ROOT, split=GUARDED_SPLIT, role=role))
    assert r.stdout.strip() == f"{n} (1, 256, 256)", r.stderr


@pytest.mark.parametrize("repo", [COPY, REMOTE / "SafeRestore"], ids=["guarded copy", "authors' code"])
def test_published_training_default_is_refused(child, repo):
    split = str(REMOTE / "SafeRestore" / "splits" / "carinthia_s_v4.json")
    r = child(LOADER.format(repo=str(repo), root=ROOT, split=split, role="train"))
    assert "contains reserved identifiers" in r.stderr and not r.stdout


def test_guarded_loader_refuses_to_run_unguarded():
    code = LOADER.format(repo=str(COPY), root=repr(str(TASK)), split=GUARDED_SPLIT, role="train")
    plain = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert plain.returncode and "carinthia_guard" in plain.stderr


def test_historical_records_and_models_remain_usable(child):
    folder = REMOTE / "SafeRestore" / "experiments" / "v4_carinthia_primary_trainseed201"
    r = child(f"""
import torch, carinthia_guard as g
rows = g.active().load_records({str(folder / 'test_records.csv')!r})
torch.load({str(folder / 'detector.pt')!r}, weights_only=True, map_location="cpu")
print(len({{r['sample_id'] for r in rows}}))""")
    assert r.stdout.strip() == "446", r.stderr


def test_windows_refuses_the_reserved_files_to_native_code(real, tmp_path):
    """A handle is asked for and refused. No content is read."""
    from test_native_and_stages import HOLD, IN_USE, native, running
    script, full = tmp_path / "wait.py", Path(cg.DEFAULT_CONFIG["full_root"])
    script.write_text("import sys\n" + HOLD)
    files = [full / f / (i + s) for i in real.reserved for f, s in (("images", ".jpg"), ("masks", ".png"))]
    with running([sys.executable, str(script)], run_guarded.environment("development", "historical", script=script)):
        assert len(files) == 2640 and all(native(p) == IN_USE for p in files) and native(full.parent / "data.zip") == IN_USE


def test_library_list_matches_the_environment():
    """Every listed module is present and unchanged, so that a guarded process can load it."""
    listed = json.loads(cg.COMPILED.read_text(encoding="utf-8"))
    roots = {"venv": Path(sys.prefix) / "Lib" / "site-packages", "python": Path(sys.base_prefix)}
    modules = [k for k in listed if k.endswith(".pyd")]
    assert len(modules) == 335 and not any(k.endswith(("_fmm_core.cp312-win_amd64.pyd", "_sqlite3.pyd")) for k in modules)
    for name in modules:
        label, path = name.split("/", 1)
        assert cg.sha256_file(roots[label] / path) == listed[name]["sha256"], name


def test_whole_pictures_are_read_by_the_usual_readers(real):
    """On non-reserved images: the readers of the project take in every byte that the journal waits for."""
    import numpy as np
    from PIL import Image
    view = Path(cg.DEFAULT_CONFIG["view_root"])
    for i in sorted(real.development)[::30]:
        for folder, suffix in cg.DATASET_FILES.values():
            data, calls = (view / folder / f"{i}{suffix}").read_bytes(), []
            assert np.asarray(Image.open(cg._HandedOver(data, i, lambda: calls.append(1))).convert("L")).shape == (480, 480)
            assert calls == [1], (folder, i)
