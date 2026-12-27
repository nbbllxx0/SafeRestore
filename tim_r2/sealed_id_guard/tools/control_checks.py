"""Control: remove one check of the guard at a time from a private copy and count the tests that notice.

A test file that still passes without a check would show nothing about it.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
COPY = HERE / "private" / "control"
PROTOCOL, GUARD = "guard_protocol.py", "carinthia_guard.py"
EVIDENCE, JOURNAL, GROUPING, NATIVE = (f"tests/test_{n}.py" for n in ("evidence", "journal", "grouping", "native_and_stages"))
REMOVED = {  # check: (file, its code, what stands there without it, the tests that must notice)
    "complete observations": (PROTOCOL, "        read_observations(records, stage, cells, images, plan[stage]", "        (records, stage, cells, images, plan[stage]", EVIDENCE),
    "access journal": (PROTOCOL, "        if any(ids != images for ids in read.values()):", "        if False:", JOURNAL),
    "contents in the journal": (PROTOCOL, "                if digest != self._dataset_digest(kind, i):", "                if False:", JOURNAL),
    "journal after reading": (GUARD, "            if stop >= self._end and self._done:", "            if self._done:", JOURNAL),
    "one way to evaluated files": (GUARD, "        if self._evaluated(_norm(path)):", "        if False:", JOURNAL),
    "fixed grouping command": (GUARD, "        if len(command) != 1 or _norm(command[0]) != _norm(GROUPING_PROGRAM):", "        if False:", GROUPING),
    "digest of the grouping program": (GUARD, "        if sha256_file(GROUPING_PROGRAM) != GROUPING_PROGRAM_DIGEST:", "        if False:", GROUPING),
    "program named in the tables": (PROTOCOL, '    if note.get("program_sha256") != GROUPING_PROGRAM_DIGEST:', "    if False:", GROUPING),
    "list of compiled libraries": (GUARD, "        if listed is None:", "        if listed is None and self._library_name(p):\n            return\n        if listed is None:", NATIVE),
    "digest of compiled libraries": (GUARD, '        if sha256_file(p) != listed["sha256"]:', "        if False:", NATIVE),
    "ctypes": (GUARD, "        if frame is None or not self._installed(_norm(frame.f_code.co_filename)):", "        if False:", NATIVE),
    "operators of torch": (GUARD, "        self._replace_operator(torch, \"aten\", \"from_file\"", "        (torch, \"aten\", \"from_file\"", NATIVE),
    "completion record": (PROTOCOL, '            if _load(files["completion_record"]) != self._completion(files):', "            if False:", EVIDENCE),
    "origin of outputs": (PROTOCOL, '                if note.get("study") != origin:', "                if False:", EVIDENCE),
    "images of the stage": (PROTOCOL, "            if named - permitted:", "            if False:", EVIDENCE),
    "form of grouping tables": (PROTOCOL, '    if kind == "links":\n        read_links(path, inventory)', '    if True:\n        return', GROUPING),
    "closed grouping folder": (GUARD, '        if _under(p, self.grouping) and self.mode not in ("identifier", "grouping"):', "        if False:", GROUPING),
    "grouping writes": (GUARD, '        if not trace and _under(p, self.grouping) != (self.mode == "grouping"):', "        if False:", GROUPING),
}

unnoticed = []
for name, (file, old, new, tests) in REMOVED.items():
    shutil.rmtree(COPY, ignore_errors=True)
    for folder in ("guard", "tests", "tools"):
        shutil.copytree(HERE / folder, COPY / folder)
    shutil.copy(HERE / "run_guarded.py", COPY)
    (COPY / "private").mkdir()
    for table in ("reserved.json", "inventory.json"):
        shutil.copy(HERE / "private" / table, COPY / "private")
    path = COPY / "guard" / file
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, name
    path.write_text(text.replace(old, new), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "pytest", tests, "-q", "-p", "no:cacheprovider"],
                          cwd=COPY, capture_output=True, text=True)
    last = done.stdout.strip().splitlines()[-1]
    print(f"without {name}: {re.sub(r' in .*', '', last)}", flush=True)
    if " failed" not in last:
        unnoticed.append(name)
shutil.rmtree(COPY)
sys.exit(f"not noticed: {unnoticed}" if unnoticed else 0)
