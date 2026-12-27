"""MANIFEST.json: digests of every frozen artifact, and the approval status.

With --before-tests the test summary is replaced by a placeholder, so that the tests of the real files can run
against a manifest. The final manifest is written after all tests have passed.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "code"), str(HERE / "tools")]
import study  # noqa: E402
from common import sha256_file  # noqa: E402


def main():
    summary = HERE / "out" / "test_summary.json"
    control = study.Control(HERE / "configuration.json")
    given = {s: control.approval_file(s).is_file() for s in study.NEEDS_APPROVAL}
    if any(given.values()):
        sys.exit("STOP: an approval exists; the manifest may not be rewritten")
    if "--before-tests" in sys.argv:
        summary.write_text(json.dumps({"passed": 0, "failed": 0, "note": "the tests are running"}), encoding="utf-8")
    else:
        tests = json.loads(summary.read_text(encoding="utf-8"))
        if tests["failed"] or not tests["passed"]:
            sys.exit("STOP: the tests have not passed")
    names = control.config["manifest_files"]
    value = {"files": {n: sha256_file(HERE / n) for n in names}, "study_state_when_written": control.state.current()[0],
             "approvals_when_written": given}
    (HERE / "MANIFEST.json").write_text(json.dumps(value, indent=1), encoding="utf-8")
    print(len(names), "files;", value["study_state_when_written"], given)


if __name__ == "__main__":
    main()
