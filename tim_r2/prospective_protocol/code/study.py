"""Control of the study. The only way to start a stage or to move the study forward.

  python study.py verify                    all frozen files, the environment, state and approvals
  python study.py request STEP              write approvals/STEP.request.json for the authors
  python study.py advance STEP              record a step; approval first, then all files
  python study.py run STAGE [--repetition]  start one stage in its guarded mode

It opens no image and no mask, except that the guard compares digests when a finished evaluation is recorded.
It never writes an approval: the authors do.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from common import HERE, StudyStop, check_frozen_files, environment_now, sha256_file

GUARD = HERE.parents[1] / "T13"
sys.path[:0] = [str(GUARD), str(GUARD / "guard")]
import carinthia_guard  # noqa: E402
import run_guarded  # noqa: E402
from guard_protocol import NEEDS_APPROVAL, STATES, _is_text  # noqa: E402

# stage: script, mode of the guard, the only state in which it runs
STAGES = {
    "train": ("stage_train.py", "development", "protocol_approved"),
    "preview": ("stage_preview.py", "development", "protocol_approved"),
    "freeze": ("stage_freeze.py", "development", "protocol_approved"),
    "qualify": ("stage_qualify.py", "qualification", "qualification_open"),
    "check_lock": ("stage_check_lock.py", "qualification", "qualification_open"),
    "test": ("stage_test.py", "test", "test_open"),
    "report": ("stage_report.py", "report", "test_locked"),
    "posttest": ("stage_posttest.py", "posttest", "post_test"),
}


class Control:
    def __init__(self, config, guard_config=None):
        self.config_file = Path(config).resolve()
        self.folder = self.config_file.parent
        self.config = json.loads(self.config_file.read_text(encoding="utf-8"))
        self.guard_config = Path(guard_config).resolve() if guard_config else None
        guard = carinthia_guard.Guard(json.loads(self.guard_config.read_text(encoding="utf-8")) if guard_config else None)
        self.state, self.guard = guard.state, guard

    def path(self, name):
        return (self.folder / name).resolve()

    # ------------------------------------------------------------------ checks
    def verify(self):
        """Every frozen file, the environment and the private manifest. A missing or shortened manifest stops the study."""
        check_frozen_files(self.folder, self.config["frozen_files"])
        if environment_now() != self.config["environment"]:
            raise StudyStop(f"environment differs from the approved one: {environment_now()}")
        digest = self.manifest_digest()
        state = self.state.current()[0]
        for step in NEEDS_APPROVAL:  # the state log binds the approval file, and the approval binds the manifest
            if STATES.index(step) <= STATES.index(state):
                self.check_manifest_approved(json.loads(self.approval_file(step).read_text(encoding="utf-8")), step, digest)
        listed = json.loads((self.folder / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
        if set(listed) != set(self.config["manifest_files"]):
            raise StudyStop("the private manifest does not list exactly the planned files")
        check_frozen_files(self.folder, listed)
        return state

    def manifest_digest(self):
        path = self.folder / "MANIFEST.json"
        if not path.is_file():
            raise StudyStop("the private manifest is missing")
        return sha256_file(path)

    @staticmethod
    def check_manifest_approved(approval, step, digest):
        if approval.get("manifest_sha256") != digest:
            raise StudyStop(f"the approval of {step} does not cover this private manifest")

    def bindings(self, step):
        """The files of a step have fixed places. No path comes from the command line, and none lies in a dataset."""
        development, results = (self.path(self.config["paths"][k]) for k in ("development", "evaluation"))
        files = {
            "protocol_approved": {**{k: self.path(p) for k, p in self.config["paths"]["protocol"].items()},
                                  "configuration": self.config_file},
            "qualification_open": {k: development / f"{k}.json" for k in ("fitted_artifacts", "go_decision")},
            "test_open": {k: results / f"{k}.json" for k in ("qualification_outputs", "locked_decisions")},
            "test_locked": {"test_outputs": results / "test_outputs.json"},
            "post_test": {"completion_record": results / "completion_record.json"}}[step]
        data = [Path(self.guard.config[k]).resolve() for k in ("full_root", "view_root")]
        for path in files.values():
            if any(root == path or root in path.parents for root in data):
                raise StudyStop(f"a dataset file cannot be bound: {path.name}")
        return files

    # ------------------------------------------------------------------ approval
    def approval_file(self, step):
        return self.folder / "approvals" / f"{step}.json"

    def request(self, step):
        """A form for the authors. It is not an approval: decision, names and answers are empty."""
        needs = self.config["settings"]["approval"][step]
        form = {"stage": step, "decision": "", "approved_by": "", "statement": "",
                "accepts": {k: False for k in needs["accepts"]}, "what_is_accepted": needs["accepts"],
                "answers": {k: "" for k in needs["answers"]}, "questions": needs["answers"],
                "manifest_sha256": self.manifest_digest(),
                "binds": {k: sha256_file(p) for k, p in self.bindings(step).items()}}
        target = self.folder / "approvals" / f"{step}.request.json"
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(form, indent=1, ensure_ascii=False), encoding="utf-8")
        return target

    def check_approval(self, step):
        """Read before any other file of the step."""
        path = self.approval_file(step)
        if not path.is_file():
            raise StudyStop(f"{step} waits for the authors: {path.name} does not exist")
        approval, needs = json.loads(path.read_text(encoding="utf-8")), self.config["settings"]["approval"][step]
        if approval.get("stage") != step or approval.get("decision") != "approved" \
                or not all(_is_text(approval.get(k)) for k in ("approved_by", "statement")):
            raise StudyStop(f"{path.name} is not a completed approval of {step}")
        refused = [k for k in needs["accepts"] if approval.get("accepts", {}).get(k) is not True]
        silent = [k for k in needs["answers"] if not _is_text(approval.get("answers", {}).get(k))]
        if refused or silent:
            raise StudyStop(f"not accepted: {refused}; not answered: {silent}")
        self.check_manifest_approved(approval, step, self.manifest_digest())
        return path

    # ------------------------------------------------------------------ steps and stages
    def advance(self, step):
        now = self.state.current()[0]
        if step not in STATES or STATES.index(step) != STATES.index(now) + 1:
            raise StudyStop(f"no step from {now} to {step}")
        approval = self.check_approval(step) if step in NEEDS_APPROVAL else None
        self.verify()
        if step == "test_open" and self.run("check_lock").returncode:
            raise StudyStop("the locked decisions do not follow from the qualification table")
        return self.state.advance(step, self.bindings(step), approval)

    def run(self, stage, repetition=None):
        script, mode, state = STAGES[stage]
        now = self.verify()
        if now != state:
            raise StudyStop(f"stage {stage} runs in state {state} only, the study is in {now}")
        if os.environ.get("KOLEKTOR_SDD2_ROOT"):
            raise StudyStop("unset KOLEKTOR_SDD2_ROOT: the study reads one dataset")
        trace = (Path(self.guard.config["descriptive_dir"]) if mode == "posttest" else self.folder / "logs") / f"{stage}.trace"
        env = run_guarded.environment(mode, "prospective" if mode == "development" else None, trace, self.guard_config,
                                      HERE / script)
        command = [sys.executable, str(HERE / script), "--config", str(self.config_file)]
        if stage == "train":
            if repetition not in range(1, len(self.config["settings"]["repetitions"]) + 1):
                raise StudyStop("train needs a planned repetition")
            command += ["--repetition", str(repetition)]
        return subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("verify", "request", "advance", "run"))
    parser.add_argument("name", nargs="?")
    parser.add_argument("--repetition", type=int)
    parser.add_argument("--config", default=str(HERE.parent / "configuration.json"))
    parser.add_argument("--guard-config", help="synthetic fixtures only")
    args = parser.parse_args()
    try:
        control = Control(args.config, args.guard_config)
        if args.action == "verify":
            print("frozen files and environment agree; state:", control.verify())
            for step in NEEDS_APPROVAL:
                print(f"approval of {step}:", "given" if control.approval_file(step).is_file() else "missing")
        elif args.action == "request":
            print("written:", control.request(args.name))
        elif args.action == "advance":
            print("state:", control.advance(args.name))
        else:
            done = control.run(args.name, args.repetition)
            print(done.stdout + done.stderr)
            return done.returncode
    except (StudyStop, PermissionError) as error:
        print("STOP:", error)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
