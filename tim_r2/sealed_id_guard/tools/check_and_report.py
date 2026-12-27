"""Confirm that the authors' files are unchanged and write the policy and test summary."""
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "guard"))
import carinthia_guard as cg  # noqa: E402
import guard_protocol as gp  # noqa: E402

PROJECT = cg.REMOTE / "SafeRestore"
frozen = json.loads((HERE.parents[2] / "frozen" / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
changed, unreadable, caches, matching = [], [], {}, 0
for p, v in frozen.items():
    try:
        digest = gp.sha256_file(p)
        same = digest == v["digest"]
    except FileNotFoundError:
        same = False
    except OSError:
        unreadable.append(p)  # not verified, and not counted as unchanged
        continue
    if not same:
        changed.append(p)
    elif ".pytest_cache" in Path(p).parts:
        caches[p] = digest
    else:
        matching += 1
bundle, bad = 0, []
for line in (cg.REMOTE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    digest, name = line.split(maxsplit=1)
    bundle += 1
    path = cg.REMOTE / name.lstrip("*")
    if not path.is_file() or gp.sha256_file(path) != digest:
        bad.append(name)
start = min(p.stat().st_ctime for p in (HERE / "tools").iterdir())  # first file of this task
new = [str(p) for root in (PROJECT, cg.REMOTE / "inputs", cg.REMOTE / "data") for p in root.rglob("*")
       if ".git" not in p.parts and max(p.stat().st_ctime, p.stat().st_mtime) > start]
suites = {}
for name in ("guard_tests", "suite_project", "suite_upgrade"):
    s = ET.parse(HERE / "logs" / f"{name}.xml").getroot().find("testsuite")
    suites[name] = {k: int(s.get(k)) for k in ("tests", "failures", "errors", "skipped")}
    if name == "guard_tests":
        suites[name]["by_file"] = dict(Counter(c.get("classname").split(".")[-1] for c in s.iter("testcase")))
summary = {"suites": suites, "frozen_files_listed": len(frozen), "frozen_files_matching_excluding_test_cache": matching,
           "frozen_test_cache_files_matching": len(caches),
           "frozen_test_cache_digests": caches, "frozen_files_unreadable": unreadable,
           "frozen_files_changed": changed,
           "bundle_files_checked": bundle, "bundle_files_changed": bad, "files_created_or_changed_since_task_start": new,
           "study_state": cg.Guard().state.current()[0]}
(HERE / "out" / "test_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

config = cg.DEFAULT_CONFIG
finished = ["test_locked", "post_test"]
policy = {
    "default": "deny",
    "active_roles": gp.ACTIVE_ROLES, "separate_status": gp.QUARANTINED,
    "invariant": "no 0.98 component in two active roles; quarantined members may share one with development",
    "states": gp.STATES, "each_step_binds": gp.BINDINGS, "steps_needing_author_approval": gp.NEEDS_APPROVAL,
    "modes": {
        "identifier": {"images": "none", "masks": "none", "states": gp.STATES},
        "grouping": {"images": "all 4,591", "masks": "none", "writes": "grouping folder only", "states": gp.STATES,
                     "program": "guard/grouping_program.py only, recognised by its digest"},
        "development historical": {"images": "3,271 non-reserved", "masks": "same", "states": gp.STATES},
        "development prospective": {"images": "five approved development roles", "masks": "same",
                                    "states": gp.STATES[1:]},
        "qualification": {"images": "eligible qualification", "masks": "same", "states": ["qualification_open"]},
        "test": {"images": "eligible test", "masks": "same", "states": ["test_open"]},
        "report": {"images": "none", "masks": "none", "records": "qualification and test", "states": finished},
        "posttest": {"images": "quarantined", "masks": "same", "writes": "descriptive folder only",
                     "states": ["post_test"]}},
    "other_files": {
        "plain text of a listed type": "searched for reserved identifiers",
        "plain text, provenance": "in the prospective study and in every later mode, and in historical work once "
                                  "qualification is open, a file needs a note, except program code and approved files",
        "any other file, known type or not": "needs a provenance note bound to its hash",
        "historical results": "historical study only, recognised by hash",
        "fitted binaries from qualification on": "only those listed in the approved fitted_artifacts",
        "grouping folder": "closed to every mode that can reach outcomes, whatever note a file carries",
        "link and component tables": "rows of permitted images only, through links_for and components_for; the approved "
                                     "tables, or before approval those noted by a grouping process",
        "text types": sorted(cg.TEXT_INPUT)},
    "enforced_by_windows": "reserved images and masks closed to the mode, and the dataset archive, are held without "
                           "sharing, so native code and other programs cannot read them while the process runs",
    "compiled_libraries": "loaded only if guard/compiled_libraries.json lists them with their digest; file functions of the "
                          "listed ones are checked or refused; task code may not use ctypes",
    "journal": "in qualification, test and posttest the guard hands over the contents of each image and mask and records "
               "their digest once all have been read; the next step compares the digests with the dataset files",
    "evidence_required_when_a_step_is_recorded": {
        "protocol_approved": "links.csv holds nothing but similar pairs, components.csv is exactly the partition they give, "
                             "both noted by the fixed grouping program; the configuration states the evaluation plan",
        "qualification_open": "fitted files noted by prospective development (program code excepted); no reserved image named",
        "test_open": "every output and the locked decisions noted by a qualification process and naming eligible qualification "
                     "images only; one observation per image and planned cell; journal shows the contents of exactly these images and masks read",
        "test_locked": "the same for the test: test processes, eligible test images, every cell the decisions send to test",
        "post_test": "the completion record equals the counts recomputed from the locked test observations"},
    "observation_columns": {"fixed": ["sample_id", "cell"], **gp.INCIDENTS, "further": "named in the configuration"},
    "feasibility_minimum_in_representatives": config["minimum"],
    "paths": {k: config[k] for k in ("full_root", "view_root", "allowlists", "state_dir", "descriptive_dir", "grouping_dir",
                                     "protected_roots")},
    "guard_code_sha256": {p.name: gp.sha256_file(p) for p in sorted((HERE / "guard").glob("*.*"))},
    "reserved_list_sha256": cg.RESERVED_DIGEST}
(HERE / "access_policy.json").write_text(json.dumps(policy, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
