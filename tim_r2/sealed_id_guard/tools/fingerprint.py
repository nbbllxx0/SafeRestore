"""Fingerprint the authors' files before and after the task.

Code, results and inputs are hashed. Dataset files are listed by name, size and
time only: hashing them would read reserved masks. Both snapshots are kept in
private/fingerprints (they list reserved file names), so the comparison can be repeated.
Usage: python fingerprint.py before|after|compare
"""
import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["AUTHORS_BUNDLE"])
RUN = HERE.parents[2]
STORE = HERE / "private" / "fingerprints"
STORE.mkdir(parents=True, exist_ok=True)


def snapshot():
    out = {}
    for base in (ROOT, RUN / "input", RUN / "revision"):
        for folder, _, names in os.walk(base):
            for name in names:
                path = Path(folder) / name
                stat = path.stat()
                key = path.relative_to(base.parent).as_posix()
                out[key] = [stat.st_size, stat.st_mtime_ns]
                if not path.is_relative_to(ROOT / "data"):
                    out[key].append(hashlib.sha256(path.read_bytes()).hexdigest())
    return out


mode = sys.argv[1]
if mode in ("before", "after"):
    snap = snapshot()
    (STORE / f"{mode}.json").write_text(json.dumps(snap, indent=0), encoding="utf-8")
    print(mode, len(snap), "files")
else:
    a, b = (json.loads((STORE / f"{m}.json").read_text(encoding="utf-8")) for m in ("before", "after"))
    changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    digests = {m: hashlib.sha256((STORE / f"{m}.json").read_bytes()).hexdigest() for m in ("before", "after")}
    result = {"files_before": len(a), "files_after": len(b), "hashed_files": sum(len(v) == 3 for v in a.values()),
              "changed_added_or_removed": changed,
              "snapshots": {f"private/fingerprints/{m}.json": d for m, d in digests.items()}}
    (HERE / "out" / "unchanged_files.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    sys.exit(bool(changed))
