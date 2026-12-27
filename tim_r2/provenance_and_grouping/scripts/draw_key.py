"""Draw the private allocation key, once. Identifier mode. Refuses to run a second time."""
import json
import os
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "private" / "allocation_key.json"
if TARGET.exists():
    sys.exit("STOP: the key was drawn already")
import carinthia_guard  # noqa: E402

TARGET.write_text(json.dumps({"key": os.urandom(32).hex()}), encoding="utf-8")
carinthia_guard.active().note_table(TARGET)
print("key drawn")
