"""Copy the authors' project into a task folder with the guard wired into its data paths.

  python make_guarded_copy.py DESTINATION

The authors' folder is only read. Left out: version history, manuscript sources, caches.
Changed in the copy: the three Carinthia-S partition files lose their reserved rows, both dataset
readers ask the guard first, and the evaluation library takes its roots from the environment.
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SOURCE = Path(r".")
PATCHES = {
    "src/saferestore/torch_data.py": [
        ("import numpy as np\n", "import carinthia_guard\nimport numpy as np\n"),
        ('            raise ValueError(f"no records for split {split}")\n',
         '            raise ValueError(f"no records for split {split}")\n'
         '        if dataset == "carinthia_s":\n'
         '            carinthia_guard.require_loader(self.records, split, payload.get("version", 4))\n')],
    "src/saferestore/datasets/carinthia_s.py": [
        ("from pathlib import Path\n", "from pathlib import Path\n\nimport carinthia_guard\n"),
        ('        raise ValueError("Carinthia-S inventory is empty")\n',
         '        raise ValueError("Carinthia-S inventory is empty")\n'
         '    carinthia_guard.active().check_inventory(root_path, seen)\n')],
    "tim_rr/wp5/wp5_eval.py": [
        ("import math\n", "import math\nimport os\n"),
        ('Path("<path to your Carinthia-S data directory>")', 'Path(os.environ["CARINTHIA_S_ROOT"])'),
        ('Path("<path to your KolektorSDD2 dataset directory>")', 'Path(os.environ["KOLEKTOR_SDD2_ROOT"])')],
}


def main(destination):
    destination = Path(destination).resolve()
    if destination.exists() or SOURCE.parent in destination.parents:
        sys.exit("the destination must be new and outside the authors' folder")
    shutil.copytree(SOURCE, destination, copy_function=shutil.copyfile, ignore=lambda folder, names: [
        n for n in names if n in (".git", "__pycache__", ".pytest_cache")
        or (n == "tim_r2" and Path(folder) == SOURCE)])
    for v in (1, 3, 4):
        shutil.copyfile(HERE / "allowlists" / "splits" / f"carinthia_s_v{v}.json",
                        destination / "splits" / f"carinthia_s_v{v}.json")
    for name, changes in PATCHES.items():
        path = destination / name
        text = path.read_text(encoding="utf-8")
        for old, new in changes:
            if text.count(old) != 1:
                sys.exit(f"{name}: expected one place to change")
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
