"""Record the specification before the first association is computed. Refuses once an outcome file exists."""
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
LOCK = HERE / "specification.lock.json"
if LOCK.exists() or {p.name for p in (HERE / "out").iterdir()} != {"synthetic_checks.csv"}:
    sys.exit("a lock or an outcome exists already")
files = ["SPECIFICATION.md", *(f"scripts/{n}.py" for n in ("structure", "agreement", "synthetic", "published", "dependence", "survival")),
         "structure/role_links.csv"]
LOCK.write_text(json.dumps({"frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "sha256": {
    n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in files}}, indent=1))
