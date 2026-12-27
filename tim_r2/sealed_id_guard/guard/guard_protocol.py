"""Roles, approvals and the one-way study state behind the Carinthia-S guard.

States, in order: sealed -> protocol_approved -> qualification_open -> test_open ->
test_locked -> post_test. Each step binds the SHA-256 of the files it relies on; every later
read of the state verifies all of them again, so an altered file closes the study.

A step also examines its evidence. Grouping tables must be a pure list of similar pairs and the
partition that follows from it. Outputs of qualification and test must have been written by a guarded
process of that stage, name its images only, and hold one observation for every image and planned cell,
and the guard's own journal must show that the contents of every one of those images and masks were handed
over: each entry carries the digest of the bytes, which must be those of the dataset file.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path


class GuardDenied(PermissionError):
    """Access refused. Raised before the file is opened or the outcome is computed."""


DEVELOPMENT_ROLES = ("training", "checkpoint_selection", "score_fitting", "tuning", "preview_source")
ELIGIBLE_ROLES = ("eligible_qualification", "eligible_test")
ACTIVE_ROLES = DEVELOPMENT_ROLES + ELIGIBLE_ROLES
QUARANTINED = "quarantined"

STATES = ("sealed", "protocol_approved", "qualification_open", "test_open", "test_locked", "post_test")
BINDINGS = {
    "protocol_approved": ("t2_role_manifest", "links", "components", "feasibility", "role_manifest",
                          "protocol", "analysis_plan", "configuration"),
    "qualification_open": ("fitted_artifacts", "go_decision"),
    "test_open": ("qualification_outputs", "locked_decisions"),
    "test_locked": ("test_outputs",),
    "post_test": ("completion_record",),
}
NEEDS_APPROVAL = ("protocol_approved", "qualification_open")
NOTE = ".guard.json"  # provenance notes; only the guard writes them
FILE_LISTS = ("fitted_artifacts", "qualification_outputs", "test_outputs")
DECLARATIONS = {"go_decision": "go"}
# step -> (stage that produced its outputs, the role it evaluates, the list of its output files)
EVALUATED = {"test_open": ("qualification", "eligible_qualification", "qualification_outputs"),
             "test_locked": ("test", "eligible_test", "test_outputs")}
# Columns every observation table holds, as 0 or 1. The configuration may name further numeric columns.
INCIDENTS = {"qualification": ("evidence_loss", "activation"), "test": ("accepted", "evidence_loss", "activation")}
THRESHOLDS = ("0.95", "0.98", "0.99")
DATASET_FILES = {"image": ("images", ".jpg"), "mask": ("masks", ".png")}


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


HEX_RUN = re.compile(rb"[0-9a-fA-F]{32,}")
DASHED = re.compile(rb"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")


def identifiers_in(data: bytes) -> set[str]:
    """Every 32-digit hexadecimal string in the bytes, at any offset, also as UTF-16/32 text."""
    found = set()
    for view in (data, data.replace(b"\0", b"")) if b"\0" in data else (data,):
        for run in HEX_RUN.findall(view):
            text = run.decode().lower()
            found.update(text[k:k + 32] for k in range(len(text) - 31))
        found.update(m.decode().replace("-", "").lower() for m in DASHED.findall(view))
    return found


def is_plain_text(data: bytes) -> bool:
    try:
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8")
    except UnicodeDecodeError:
        return False
    return not CONTROL.search(text)


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GuardDenied(f"unreadable control file {path}: {error}") from error


def _is_text(value) -> bool:
    """A real, filled-in text: no null, number, blank or placeholder."""
    return isinstance(value, str) and value.strip().lower() not in ("", "none", "null", "nan", "n/a", "tbd", "todo")


def read_note(path) -> dict:
    """The provenance note of a file; refused when it is missing or belongs to other contents."""
    side = Path(f"{path}{NOTE}")
    if not side.is_file():
        raise GuardDenied(f"{Path(path).name} has no provenance note")
    note = _load(side)
    if not isinstance(note, dict) or note.get("sha256") != sha256_file(path):
        raise GuardDenied(f"{Path(path).name} changed after its provenance note")
    return note


# --------------------------------------------------------------------------- grouping
# Grouping reads the pixels of reserved images, so its tables may carry nothing but the grouping. Both
# have one possible form for given contents: no free text, no further column, no order of choice.

# Only guard/grouping_program.py may group. Its tables carry this digest, so a changed program is refused.
GROUPING_PROGRAM_DIGEST = "5b3253dc9401c273019ead883bb73d323bf63ead30ffdd6f100c4fc016731386"
CORRELATION = re.compile(r"0\.9[5-9]\d{4}|1\.000000")


def _table_text(path):
    try:
        return Path(path).read_bytes().decode("ascii").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError) as error:
        raise GuardDenied(f"grouping table is not plain ASCII text: {error}") from error


def render_links(pairs) -> str:
    """Text of links.csv from (identifier, identifier, correlation). Correlations are rounded down."""
    rows = sorted((min(a, b), max(a, b), min(math.floor(c * 10 ** 6 + 1e-6) / 10 ** 6, 1.0)) for a, b, c in pairs)
    return "sample_a,sample_b,correlation\n" + "".join(f"{a},{b},{c:.6f}\n" for a, b, c in rows)


def read_links(path, inventory) -> list[tuple[str, str, str]]:
    """Pairs of different images with a correlation of at least 0.95, each once and in order."""
    header, *lines = _table_text(path).split("\n")
    if header != "sample_a,sample_b,correlation" or lines[-1:] != [""]:
        raise GuardDenied("the link table does not have the form of a link table")
    pairs, previous = [], ("", "")
    for line in lines[:-1]:
        fields = tuple(line.split(","))
        if len(fields) != 3 or not (fields[0] in inventory and fields[1] in inventory and fields[0] < fields[1]
                                    and CORRELATION.fullmatch(fields[2]) and fields[:2] > previous):
            raise GuardDenied("the link table holds a row that is not a new pair of similar images")
        previous = fields[:2]
        pairs.append(fields)
    return pairs


def components_from_links(pairs, inventory) -> dict[str, dict[str, str]]:
    """{threshold: {identifier: component}}; components are numbered by their first member."""
    out = {}
    for threshold in THRESHOLDS:
        parent = {i: i for i in inventory}

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b, correlation in pairs:
            if float(correlation) >= float(threshold):
                a, b = sorted((root(a), root(b)))
                parent[b] = a
        numbers = {}
        out[threshold] = {i: str(numbers.setdefault(root(i), len(numbers) + 1)) for i in sorted(inventory)}
    return out


def render_components(pairs, inventory) -> str:
    """Text of components.csv, which follows from the link table alone."""
    groups = components_from_links(pairs, inventory)
    return "sample_id,component_095,component_098,component_099\n" + "".join(
        f"{i},{','.join(groups[t][i] for t in THRESHOLDS)}\n" for i in sorted(inventory))


def check_grouping_origin(note, kind):
    if (note.get("study"), note.get("kind")) != ("grouping", kind):
        raise GuardDenied(f"the {kind} table was not noted by a grouping process")
    if note.get("program_sha256") != GROUPING_PROGRAM_DIGEST:
        raise GuardDenied(f"the {kind} table was not written by the fixed grouping program")


def check_grouping_table(kind, path, links, inventory):
    """``links``: the link table that a component table must follow from."""
    if kind == "links":
        read_links(path, inventory)
    elif kind == "components":
        if _table_text(path) != render_components(read_links(links, inventory), inventory):
            raise GuardDenied("the component table is not the partition given by the link table")
    else:
        raise GuardDenied(f"unknown grouping table {kind!r}")


# ------------------------------------------------------------------------- evaluation

def evaluation_plan(configuration) -> dict:
    """The planned cells and further columns of both stages, from the approved configuration."""
    plan = configuration.get("evaluation") if isinstance(configuration, dict) else None
    if not isinstance(plan, dict) or set(plan) != set(INCIDENTS):
        raise GuardDenied("the configuration states no evaluation plan for qualification and test")
    for stage, part in plan.items():
        for key in ("cells", "columns") + (("references",) if stage == "test" else ()):
            names = part.get(key)
            if not isinstance(names, list) or not all(_is_text(n) for n in names) or len(set(names)) != len(names):
                raise GuardDenied(f"the evaluation plan of the {stage} needs a list of different {key}")
        if not part["cells"] or set(part["columns"]) & {"sample_id", "cell", *INCIDENTS[stage]}:
            raise GuardDenied(f"the evaluation plan of the {stage} is empty or repeats a fixed column")
    if not plan["test"]["references"] or set(plan["test"]["references"]) - set(plan["test"]["cells"]):
        raise GuardDenied("the evaluation plan needs reference rules among its test cells")
    return plan


def cells_to_test(plan, decisions) -> set[str]:
    """Every planned test cell must be decided; the reference rules are always evaluated."""
    cells = decisions.get("cells") if isinstance(decisions, dict) else None
    if not isinstance(cells, dict) or set(cells) != set(plan["test"]["cells"]) \
            or any(v not in ("evaluate", "not_qualified") for v in cells.values()):
        raise GuardDenied("the locked decisions do not settle every planned test cell")
    if any(cells[r] != "evaluate" for r in plan["test"]["references"]):
        raise GuardDenied("a reference rule must be evaluated at test")
    return {c for c, v in cells.items() if v == "evaluate"}


def read_observations(path, stage, cells, images, columns) -> list[dict]:
    """One row for every image and cell, neither fewer nor more, with a number in every column."""
    data = Path(path).read_bytes()
    if not is_plain_text(data):
        raise GuardDenied("the observation table is not plain text")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if reader.fieldnames != ["sample_id", "cell", *INCIDENTS[stage], *columns]:
        raise GuardDenied(f"the observation table of the {stage} does not have the planned columns")
    rows, seen = list(reader), set()
    for row in rows:
        key = row["sample_id"], row["cell"]
        if key in seen or key[0] not in images or key[1] not in cells:
            raise GuardDenied(f"the observation table of the {stage} holds a repeated or unplanned observation")
        seen.add(key)
        if None in row or any(row[c] not in ("0", "1") for c in INCIDENTS[stage]):
            raise GuardDenied(f"the observation table of the {stage} holds an incident that is not 0 or 1")
        try:
            finite = all(math.isfinite(float(row[c])) for c in columns)
        except (TypeError, ValueError):
            finite = False
        if not finite:
            raise GuardDenied(f"the observation table of the {stage} holds a missing number")
    if len(seen) != len(cells) * len(images):
        raise GuardDenied(f"the observation table of the {stage} is incomplete: {len(seen)} of "
                          f"{len(cells) * len(images)} observations")
    return rows


# ------------------------------------------------------------------------------ roles

def load_components(path, inventory) -> dict[str, str]:
    """The 0.98 components; exactly one row for every image of the dataset."""
    components = {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["sample_id"] in components:
                raise GuardDenied("duplicate identifier in the component table")
            components[row["sample_id"]] = row["component_098"]
    if set(components) != set(inventory):
        raise GuardDenied("the component table does not cover the dataset exactly")
    if any(not c for c in components.values()):
        raise GuardDenied("empty component name")
    return components


def verify_roles(records, components, inventory, reserved, *, minimum, need_development):
    """Return {role: (ids)}; raise unless every role rule holds.

    ``minimum`` holds eligible_components, eligible_qualification and eligible_test, counted in
    representatives (one per component).
    """
    roles, seen = defaultdict(list), set()
    owner = {}
    representatives = defaultdict(int)
    linked = {components[i] for i in inventory if i not in reserved}
    for record in records:
        i, role = record["sample_id"], record["role"]
        if i not in inventory:
            raise GuardDenied("unknown identifier in the role manifest")
        if i in seen:
            raise GuardDenied("identifier listed twice in the role manifest")
        seen.add(i)
        if int(record["label"]) != inventory[i]:
            raise GuardDenied("class label differs from the inventory")
        if str(record["component"]) != components[i]:
            raise GuardDenied("component differs from the component table")
        if role not in ACTIVE_ROLES + (QUARANTINED,):
            raise GuardDenied(f"unknown role {role!r}")
        if (i in reserved) != (role in ELIGIBLE_ROLES + (QUARANTINED,)):
            raise GuardDenied(f"identifier may not hold the role {role}")
        if i in reserved and (components[i] in linked) != (role == QUARANTINED):
            raise GuardDenied("quarantine status contradicts the component table")
        if type(record.get("representative", False)) is not bool:
            raise GuardDenied("representative must be true or false")
        roles[role].append(i)
        if role == QUARANTINED:
            continue  # may share a component with development without blocking it
        if owner.setdefault(components[i], role) != role:
            raise GuardDenied(f"component shared by {owner[components[i]]} and {role}")
        if role in ELIGIBLE_ROLES and record.get("representative"):
            representatives[components[i]] += 1
    if not set(reserved) <= seen:
        raise GuardDenied("reserved identifier without a status")
    eligible = {c for c, role in owner.items() if role in ELIGIBLE_ROLES}
    if any(representatives[c] != 1 for c in eligible):
        raise GuardDenied("an eligible component needs exactly one representative")
    if len(eligible) < minimum["eligible_components"]:
        raise GuardDenied("too few eligible components")
    for role in ELIGIBLE_ROLES:
        if sum(owner[c] == role for c in eligible) < max(1, minimum[role]):
            raise GuardDenied(f"too few representatives in {role}")
    if need_development and any(not roles[role] for role in DEVELOPMENT_ROLES):
        raise GuardDenied("a development role is empty")
    return {role: tuple(ids) for role, ids in roles.items()}


# ------------------------------------------------------------------------------ state

class StudyState:
    """Append-only, hash-chained log. ``current`` raises if any bound file changed."""

    def __init__(self, folder, inventory, reserved, minimum, dataset):
        self.folder = Path(folder)
        self.dataset = Path(dataset)
        self.log = self.folder / "state_log.json"
        self.journals = self.folder / "access"  # written by the guard during qualification and test
        self.inventory, self.reserved, self.minimum = inventory, reserved, minimum

    def _entries(self):
        if not self.log.exists():
            if self.folder.exists() and any(self.folder.iterdir()):
                raise GuardDenied("state folder without its log")
            return []
        entries = _load(self.log)
        previous = "start"
        for position, entry in enumerate(entries, 1):
            if entry.get("state") != STATES[position] or entry.get("previous") != previous:
                raise GuardDenied("state log broken or out of order")
            previous = self._digest(entry)
        head = _load(self.folder / "head.json")
        if head != {"entries": len(entries), "digest": previous}:
            raise GuardDenied("state log was shortened or altered")
        return entries

    @staticmethod
    def _digest(entry):
        return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _check_file(bound, key):
        if not Path(bound["path"]).is_file() or sha256_file(bound["path"]) != bound["sha256"]:
            raise GuardDenied(f"bound file changed or missing: {key}")

    def _check_contents(self, state, bound):
        for key in FILE_LISTS:
            if key in bound:
                listed = _load(bound[key]["path"]).get("files")
                if not listed:
                    raise GuardDenied(f"{key} lists no file")
                base = Path(bound[key]["path"]).parent
                for name, digest in listed.items():
                    self._check_file({"path": str(base / name), "sha256": digest}, f"{key}: {name}")
        for key, field in DECLARATIONS.items():
            if key in bound and _load(bound[key]["path"]).get(field) is not True:
                raise GuardDenied(f"{key} does not state {field}")
        if state == "protocol_approved":
            components = load_components(bound["components"]["path"], self.inventory)
            membership = {}
            for key, development in (("t2_role_manifest", False), ("role_manifest", True)):
                manifest = _load(bound[key]["path"])
                if manifest.get("components_sha256") != bound["components"]["sha256"]:
                    raise GuardDenied(f"{key} was built from another component table")
                verify_roles(manifest["records"], components, self.inventory, self.reserved,
                             minimum=self.minimum, need_development=development)
                membership[key] = {r["sample_id"]: (r["role"], bool(r.get("representative")))
                                   for r in manifest["records"] if r["sample_id"] in self.reserved}
            if membership["t2_role_manifest"] != membership["role_manifest"]:
                raise GuardDenied("reserved membership differs between the two role manifests")

    def _check_evidence(self, state, files) -> dict[str, str]:
        """Establish where the files of a step come from and that they are complete.

        ``files``: everything bound so far. Returns the notes and journals relied on, with their hashes.
        """
        used = {}

        def note_of(path):
            note = read_note(path)
            used[str(Path(f"{path}{NOTE}").resolve())] = sha256_file(f"{path}{NOTE}")
            return note
        if state == "protocol_approved":
            for kind in ("links", "components"):
                note = note_of(files[kind])
                check_grouping_origin(note, kind)
                check_grouping_table(kind, files[kind], files["links"], self.inventory)
            evaluation_plan(_load(files["configuration"]))
        elif state == "qualification_open":
            permitted = set(self.inventory) - set(self.reserved)
            self._check_origin("fitted_artifacts", [files["fitted_artifacts"]], permitted)
            for path in self._listed(files["fitted_artifacts"]):
                code = path.suffix == ".py" and is_plain_text(path.read_bytes())
                self._check_origin("fitted_artifacts", [path], permitted, None if code else "prospective", note_of)
        elif state in EVALUATED:
            self._check_evaluation(state, files, used, note_of)
        elif state == "post_test":
            if _load(files["completion_record"]) != self._completion(files):
                raise GuardDenied("the completion record does not agree with the locked test observations")
        return used

    def _check_evaluation(self, state, files, used, note_of):
        stage, role, key = EVALUATED[state]
        images = self._members(files, role)
        plan = evaluation_plan(_load(files["configuration"]))
        cells = cells_to_test(plan, _load(files["locked_decisions"]))
        if stage == "qualification":
            cells = set(plan[stage]["cells"])
        listing = _load(files[key])
        if set(listing) != {"files", "records"} or listing["records"] not in list(listing["files"]):
            raise GuardDenied(f"{key} must list its files and name the observation table among them")
        self._check_origin(key, [files[key]], images)
        self._check_origin(key, self._listed(files[key]), images, stage, note_of)
        if stage == "qualification":
            self._check_origin("locked_decisions", [files["locked_decisions"]], images, stage, note_of)
        records = Path(files[key]).parent / listing["records"]
        read_observations(records, stage, cells, images, plan[stage]["columns"])
        if not images <= set(read_note(records)["sample_ids"]):
            raise GuardDenied(f"{key}: the note of the observation table leaves out images")
        read = {"image": set(), "mask": set()}
        for path in self._journal_files(stage):
            used[str(path.resolve())] = sha256_file(path)
            for kind, i, digest in self._journal_entries(path):
                if digest != self._dataset_digest(kind, i):
                    raise GuardDenied(f"the access journal holds a {kind} whose contents are not those of the dataset file")
                read[kind].add(i)
        if any(ids != images for ids in read.values()):
            raise GuardDenied(f"the access journal does not show that the {stage} read exactly its images and masks")

    @staticmethod
    def _listed(manifest) -> list[Path]:
        return [Path(manifest).parent / name for name in _load(manifest)["files"]]

    @staticmethod
    def _members(files, role) -> set[str]:
        return {r["sample_id"] for r in _load(files["role_manifest"])["records"] if r["role"] == role}

    def _check_origin(self, key, paths, permitted, origin=None, note_of=None):
        """Search each file for images outside ``permitted`` and, with an ``origin``, check its note."""
        for path in map(Path, paths):
            named = identifiers_in(path.read_bytes()) & set(self.inventory)
            if origin:
                note = note_of(path)
                if note.get("study") != origin:
                    raise GuardDenied(f"{key}: {path.name} was not written by a guarded {origin} process")
                noted = note.get("sample_ids")
                if not isinstance(noted, list) or not noted:
                    raise GuardDenied(f"{key}: the note of {path.name} names no image it was built from")
                named |= set(noted)
            if named - permitted:
                raise GuardDenied(f"{key}: {path.name} names an image outside its evidence class")

    def _journal_files(self, stage):
        return sorted(self.journals.glob(f"{stage}_*.jsonl"))

    def _journal_entries(self, path):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                kind, i, digest = entry["kind"], entry["sample_id"], entry["sha256"]
            except (ValueError, KeyError, TypeError) as error:
                raise GuardDenied(f"the access journal {path.name} holds an entry without the contents read") from error
            if kind not in DATASET_FILES or i not in self.inventory:
                raise GuardDenied(f"the access journal {path.name} names no dataset file")
            yield kind, i, digest

    def _dataset_digest(self, kind, i):
        folder, suffix = DATASET_FILES[kind]
        try:
            return sha256_file(self.dataset / folder / f"{i}{suffix}")
        except OSError as error:  # absent, or withheld by a guarded process that is still running
            raise GuardDenied(f"the access journal cannot be compared with the dataset {kind}: {error}") from error

    def _completion(self, files) -> dict:
        """The completion record: per cell, what the locked test observations hold."""
        plan = evaluation_plan(_load(files["configuration"]))
        images = self._members(files, "eligible_test")
        cells = cells_to_test(plan, _load(files["locked_decisions"]))
        table = Path(files["test_outputs"]).parent / _load(files["test_outputs"])["records"]
        counts = {cell: {"images": 0, "accepted": 0, "evidence_loss": 0, "activation": 0} for cell in sorted(cells)}
        for row in read_observations(table, "test", cells, images, plan["test"]["columns"]):
            count = counts[row["cell"]]
            count["images"] += 1
            if row["accepted"] == "1":  # incidents are counted among accepted images
                for key in ("accepted", "evidence_loss", "activation"):
                    count[key] += int(row[key])
        return {"test_evaluation_complete": True, "test_outputs_sha256": sha256_file(files["test_outputs"]),
                "test_images": len(images), "cells": counts,
                "not_qualified": sorted(set(plan["test"]["cells"]) - cells)}

    def completion(self) -> dict:
        """The record that the last step must bind, computed from the locked observations."""
        state, files = self.current()
        if state not in STATES[4:]:
            raise GuardDenied(f"no locked test evaluation in state {state}")
        return self._completion(files)

    def _check_approval(self, state, bound, path):
        approval = _load(path)
        if not isinstance(approval, dict):
            raise GuardDenied("the approval file is not a record")
        if approval.get("stage") != state or approval.get("decision") != "approved":
            raise GuardDenied("the approval is for another stage or does not approve")
        if not all(_is_text(approval.get(key)) for key in ("approved_by", "statement")):
            raise GuardDenied("the approval names no author or carries no statement")
        if approval.get("binds") != {key: b["sha256"] for key, b in bound.items()}:
            raise GuardDenied("the approval covers other file versions")

    def current(self) -> tuple[str, dict]:
        entries = self._entries()
        files = {}
        for entry in entries:
            for key, bound in entry["bindings"].items():
                self._check_file(bound, key)
            self._check_contents(entry["state"], entry["bindings"])
            if entry["state"] in NEEDS_APPROVAL:
                if not entry.get("approval"):
                    raise GuardDenied("state entry without its approval")
                self._check_file(entry["approval"], "approval")
                self._check_approval(entry["state"], entry["bindings"], entry["approval"]["path"])
            for path, digest in entry["evidence"].items():
                self._check_file({"path": path, "sha256": digest}, f"evidence {Path(path).name}")
            if entry["state"] in EVALUATED:
                journals = {str(p.resolve()) for p in self._journal_files(EVALUATED[entry["state"]][0])}
                if journals - set(entry["evidence"]):
                    raise GuardDenied("images were opened after their evaluation was recorded")
            files.update({key: bound["path"] for key, bound in entry["bindings"].items()})
        return (entries[-1]["state"] if entries else "sealed"), files

    def advance(self, state, bindings, approval=None):
        """Move one step forward. Nothing is written unless every check passes."""
        now, files = self.current()
        position = STATES.index(now) + 1
        if position == len(STATES) or state != STATES[position]:
            raise GuardDenied(f"no step from {now} to {state}")
        if set(bindings) != set(BINDINGS[state]):
            raise GuardDenied(f"{state} must bind exactly {BINDINGS[state]}")
        bound = {}
        for key, path in bindings.items():
            if not Path(path).is_file():
                raise GuardDenied(f"missing file for {key}")
            bound[key] = {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}
        self._check_contents(state, bound)
        evidence = self._check_evidence(state, {**files, **{key: b["path"] for key, b in bound.items()}})
        entries = self._entries()
        entry = {"state": state, "bindings": bound, "evidence": evidence,
                 "previous": self._digest(entries[-1]) if entries else "start"}
        if state in NEEDS_APPROVAL:
            if approval is None or not Path(approval).is_file():
                raise GuardDenied(f"{state} needs the authors' approval file")
            self._check_approval(state, bound, approval)
            entry["approval"] = {"path": str(Path(approval).resolve()), "sha256": sha256_file(approval)}
        entries.append(entry)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log.write_text(json.dumps(entries, indent=1), encoding="utf-8")
        (self.folder / "head.json").write_text(
            json.dumps({"entries": len(entries), "digest": self._digest(entry)}), encoding="utf-8")
        return state

    def roles(self) -> dict[str, tuple]:
        state, files = self.current()
        if state == "sealed":
            raise GuardDenied("no approved role manifest")
        out = defaultdict(list)
        for record in _load(files["role_manifest"])["records"]:
            out[record["role"]].append(record["sample_id"])
        return {role: tuple(ids) for role, ids in out.items()}
