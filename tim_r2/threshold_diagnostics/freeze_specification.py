"""Record the specification before the first computation. Refuses to run once an outcome file exists."""
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / "specification.lock.json"
if LOCK.exists() or any((HERE / "out").iterdir()):
    sys.exit("outcomes or a lock exist already")
files = ("SPECIFICATION.md", "components.py", "bounds.py", "test_components.py")
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
LOCK.write_text(json.dumps({"frozen_utc": now, "sha256": {
    n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in files}}, indent=1))
print("frozen", now)
