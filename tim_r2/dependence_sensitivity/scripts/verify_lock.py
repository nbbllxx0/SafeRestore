"""The specification and the scripts are those that were recorded before the first association was computed."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
for name, digest in json.loads((HERE / "specification.lock.json").read_text())["sha256"].items():
    assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
print("unchanged")
