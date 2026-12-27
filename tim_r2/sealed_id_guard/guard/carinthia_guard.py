"""Access guard for the reserved Carinthia-S images.

A guarded process is started by run_guarded.py in one fixed mode. A Python audit hook then
checks every file open, copy, link, rename, import and child process of that process, before
it happens. Anything not permitted for the mode raises GuardDenied. The reserved files closed to the mode are
also held without sharing, so that Windows refuses them to native code (file_locks.py).

Modes
  identifier     split, pilot, sealed-pool and inventory files; no image, no mask, no outcome code
                 The only readable files are these, the started script itself, installed libraries, and
                 noted tables. Project code is therefore unreachable under any import name.
  grouping       the image files (never a mask) of all 4,591 images, for one program only:
                 grouping_program.py, recognised by its digest. No other script, module or child process
                 runs in this mode, so nothing else ever computes on the pixels of a reserved image.
                 It writes only into the grouping folder, which no process that can reach outcomes may
                 read. Such a process gets rows of its tables through links_for and components_for.
  development    non-reserved images and masks from the filtered dataset copy;
                 study "historical" (published roles) or "prospective" (five approved roles)
  qualification  eligible qualification images and masks, only in state qualification_open
  test           eligible test images and masks, only in state test_open
  report         finished qualification and test records, no image or mask, from state test_locked
                 From qualification on, a process loads only the fitted files that were approved
                 and noted files of the same evaluation. Historical results are closed to it.
  posttest       quarantined images and masks, only in state post_test, writing only to the
                 separate descriptive folder that no other mode can read

In the modes qualification, test and posttest an image or mask is handed over by the guard itself:
open(path, "rb") returns its contents from memory, and the journal gets an entry with their digest once
all of them have been read. Asking for permission, opening without reading, or a failed open leaves none.

Compiled code opens files out of the hook's sight. A compiled library is therefore loaded only if
compiled_libraries.json lists it with its digest (tools/review_compiled.py). Listed are libraries that
cannot open files and the few whose file functions the guard checks. Task code may not use ctypes.

It stops mistakes, inherited defaults and ordinary bypasses. It is not a sandbox against code
written to defeat it, and a script started without run_guarded.py is not covered.
"""
from __future__ import annotations

import builtins
import csv
import functools
import hashlib
import importlib.abc
import importlib.machinery
import io
import json
import os
import re
import sys
import threading
import warnings
from pathlib import Path

import file_locks
from guard_protocol import (DATASET_FILES, DEVELOPMENT_ROLES, ELIGIBLE_ROLES, GROUPING_PROGRAM_DIGEST, NOTE,
                            QUARANTINED, STATES, THRESHOLDS, GuardDenied, StudyState, check_grouping_origin,
                            check_grouping_table, components_from_links, identifiers_in, is_plain_text,
                            read_links, read_note, sha256_file)

GUARD_DIR = Path(__file__).resolve().parent
GROUPING_PROGRAM = GUARD_DIR / "grouping_program.py"
GROUPING_SHEET = "linked_pairs.png"  # examples for the eye; no guarded process reads it
COMPILED = GUARD_DIR / "compiled_libraries.json"
TASK = GUARD_DIR.parent
WORK = TASK.parents[1]
REMOTE = Path(r".")
RESERVED_DIGEST = "f89166e545c09bc45c707a99fea542d571634e3a275f0609516688de8333a8a1"
INVENTORY_DIGEST = "30bf892e6e6e4e43162eb05ef1b3244e432117a42e21b7e47f71ef9413af2a79"

DEFAULT_CONFIG = {
    "full_root": str(REMOTE / "data" / "carinthia_s" / "data"),
    "view_root": str(TASK / "private" / "development_view"),
    "private": str(TASK / "private"),
    "allowlists": str(TASK / "allowlists"),
    "state_dir": str(TASK / "state"),
    "descriptive_dir": str(WORK / "tasks" / "T5" / "linked_cases"),
    "grouping_dir": str(WORK / "tasks" / "T2" / "grouping"),
    "metadata_files": [str(REMOTE / "SafeRestore" / "splits" / f"carinthia_s_v{v}.json") for v in (1, 3, 4)]
    + [str(REMOTE / "inputs" / n) for n in ("fresh_pool.json", "pilot_splits.json")]
    + [str(REMOTE / "data" / "carinthia_s" / "data" / "carinthia-s.csv")],
    "protected_roots": [str(REMOTE), str(WORK.parent / "input"), str(WORK.parent / "revision"),
                        str(WORK.parent / "reviews"), str(WORK.parent / "frozen"),
                        r".", r"."],
    "minimum": {"eligible_components": 700, "eligible_qualification": 500, "eligible_test": 200},
    "reserved_digest": RESERVED_DIGEST, "inventory_digest": INVENTORY_DIGEST,
}
MODES = ("identifier", "grouping", "development", "qualification", "test", "report", "posttest")

# Only these files, and only if their contents are plain text, can be judged by searching them for
# identifiers. Every other file, known type or not, needs a hash-bound provenance note.
TEXT_INPUT = {".csv", ".tsv", ".json", ".jsonl", ".trace", ".md", ".txt", ".log", ".py", ".toml", ".yaml", ".yml",
              ".ini", ".cfg", ".xml", ".tex", ".bib"}
# Origins of a noted binary that the modes after development accept, besides the approved fitted files.
RESULT_ORIGINS = {"qualification": {"qualification"}, "test": {"test"}, "posttest": {"posttest"},
                  "report": {"qualification", "test", "report"}}
TEXT_OUTPUT = {".csv", ".json", ".md", ".txt", ".log"}
NATIVE_READERS = {"cv2", "h5py", "tables", "pyarrow", "netCDF4", "fitz", "pymupdf", "polars", "duckdb"}
EVALUATION = ("qualification", "test", "posttest")
# A PNG reader stops before the checksum of the empty end chunk (12 bytes). Nothing of the picture is in it.
TAIL = 12
PIPE = "\\\\.\\pipe\\"
OUTCOME_CODE = {"torch", "torchvision", "sklearn", "saferestore", "scripts", "run_dataset_pipeline",
                "run_ksdd2_pipeline", "wp5_eval", "wp5_analysis", "run_native", "run_family_shift",
                "run_tim_analysis", "run_reported_analysis", "familywise_certification", "wp3_data",
                "wp3_methods", "compare_records", "regenerate_ksdd2_records"}
NAMES_OF_PATHS = {"f", "path", "filename", "name", "file", "filename_input"}
TRACE_SUFFIXES = {".trace", ".jsonl"}
IDENTIFIER = re.compile(r"[0-9a-f]{32}\Z")

_local = threading.local()
_journal_lock = threading.RLock()
_active: "Guard | None" = None


class GuardImportDenied(ImportError):
    """An import refused by the guard."""


class _internal:
    """The guard's own reads and writes are not checked by the hook."""

    def __enter__(self):
        _local.depth = getattr(_local, "depth", 0) + 1

    def __exit__(self, *exc):
        _local.depth -= 1


def bare_identifier(name) -> str:
    bare = str(name).strip().replace("\\", "/").rsplit("/", 1)[-1].split(".", 1)[0].lower()
    if not IDENTIFIER.match(bare):
        raise GuardDenied(f"not a Carinthia-S identifier: {name!r}")
    return bare


def label_digest(labels) -> str:
    return hashlib.sha256("".join(f"{i}|{labels[i]}\n" for i in sorted(labels)).encode()).hexdigest()


def _norm(path) -> str:
    text = os.fsdecode(os.fspath(path))
    return os.path.normcase(os.path.realpath(text))


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("\\/") + os.sep)


class Guard:
    def __init__(self, config=None):
        config = {**DEFAULT_CONFIG, **(config or {})}
        self.config = config
        private = Path(config["private"])
        with _internal():
            self.reserved = json.loads((private / "reserved.json").read_text(encoding="utf-8"))
            self.inventory = json.loads((private / "inventory.json").read_text(encoding="utf-8"))
        if label_digest(self.reserved) != config["reserved_digest"]:
            raise GuardDenied("the reserved list was altered")
        if label_digest(self.inventory) != config["inventory_digest"]:
            raise GuardDenied("the inventory was altered")
        if any(self.inventory.get(i) != c for i, c in self.reserved.items()):
            raise GuardDenied("reserved list and inventory disagree")
        self.development = frozenset(set(self.inventory) - set(self.reserved))
        self.state = StudyState(config["state_dir"], self.inventory, self.reserved, config["minimum"], config["full_root"])
        self.full_root = _norm(config["full_root"])
        self.view_root = _norm(config["view_root"])
        self.descriptive = _norm(config["descriptive_dir"])
        self.grouping = _norm(config["grouping_dir"])
        self.metadata = {_norm(p) for p in config["metadata_files"]}
        self.protected = [_norm(p) for p in config["protected_roots"]] + [
            _norm(config["private"]), _norm(config["allowlists"]), _norm(config["state_dir"]), _norm(GUARD_DIR)]
        self.trusted = [_norm(p) for p in {sys.prefix, sys.base_prefix, os.environ.get("SystemRoot", r"C:\Windows")}]
        self.mode = self.study = self.trace = None

    # -------------------------------------------------------------------- installation

    def install(self, mode, *, study=None, trace=None, script=None):
        global _active
        if _active is not None:
            raise GuardDenied("a guarded process keeps the mode it was started in")
        if mode not in MODES:
            raise GuardDenied(f"unknown mode {mode!r}")
        if (study in ("historical", "prospective")) != (mode == "development"):
            raise GuardDenied("development needs study historical or prospective; other modes take none")
        root = os.environ.get("CARINTHIA_S_ROOT")
        expected = self.view_root if mode in ("development", "report") else self.full_root
        if not root or _norm(root) != expected:
            raise GuardDenied("CARINTHIA_S_ROOT does not point to the root of this mode")
        self.other_roots = []
        kolektor = os.environ.get("KOLEKTOR_SDD2_ROOT")
        if kolektor:
            other = _norm(kolektor)
            if _under(self.full_root, other) or _under(other, self.full_root):
                raise GuardDenied("KOLEKTOR_SDD2_ROOT overlaps Carinthia-S")
            self.other_roots.append(other)
        self.mode, self.study = mode, study
        self.script = _norm(script) if script else None
        if mode == "identifier" and self.script:
            self._check_script(Path(self.script))
        if mode == "grouping":
            self._check_grouping_program()
        self.pixels, self.masks, self.readable = frozenset(), frozenset(), frozenset()
        with _internal():
            self.compiled = {os.path.normcase(k): v for k, v in json.loads(COMPILED.read_text(encoding="utf-8")).items()}
            state, bound = self.state.current()
            self.grouping_files = {k: _norm(bound[k]) for k in ("links", "components") if k in bound}
            self.head = self._state_head()
            self.study_opened = STATES.index(state) >= STATES.index("qualification_open")
            self.approved = frozenset(sha256_file(b) for b in bound.values())  # by content, not by name
            self.fitted = frozenset()
            if "fitted_artifacts" in bound:
                listed = json.loads(Path(bound["fitted_artifacts"]).read_text(encoding="utf-8"))["files"]
                self.fitted = frozenset(listed.values())
            if mode == "grouping":
                self.pixels = frozenset(self.inventory)
            elif mode == "development":
                ids = self.development
                if study == "prospective":
                    self._need(state, STATES[1:])
                    roles = self.state.roles()
                    ids = frozenset(i for r in DEVELOPMENT_ROLES for i in roles[r])
                self.pixels = self.masks = ids
            elif mode == "qualification":
                self._need(state, ("qualification_open",))
                self.pixels = self.masks = self.readable = frozenset(self.state.roles()[ELIGIBLE_ROLES[0]])
            elif mode == "test":
                self._need(state, ("test_open",))
                self.pixels = self.masks = self.readable = frozenset(self.state.roles()[ELIGIBLE_ROLES[1]])
            elif mode == "report":
                self._need(state, ("test_locked", "post_test"))
                roles = self.state.roles()
                self.readable = frozenset(i for r in ELIGIBLE_ROLES for i in roles[r])
            elif mode == "posttest":
                self._need(state, ("post_test",))
                self.pixels = self.masks = self.readable = frozenset(self.state.roles().get(QUARANTINED, ()))
        blocked = NATIVE_READERS | (OUTCOME_CODE if mode in ("identifier", "grouping") else set())
        loaded = {name.split(".")[0] for name in sys.modules} & blocked
        if loaded:
            raise GuardDenied(f"already imported: {sorted(loaded)}")
        self.blocked = blocked
        self.written, self.checked = {}, {}
        self.journaled, self.token = set(), os.urandom(4).hex()
        self.withheld = self._withhold()
        if trace:
            with _internal():
                self.trace = self._checked_trace(trace)
        self.launch = {k: os.environ.get(k) for k in
                       ("CARINTHIA_GUARD_MODE", "CARINTHIA_GUARD_STUDY", "CARINTHIA_GUARD_CONFIG",
                        "CARINTHIA_GUARD_TRACE", "CARINTHIA_GUARD_SCRIPT", "PYTHONPATH",
                        "CARINTHIA_S_ROOT", "KOLEKTOR_SDD2_ROOT")}
        sys.meta_path.insert(0, _NativeFilePatch())
        if mode in EVALUATION:
            self._plain_open = builtins.open
            builtins.open = io.open = self._open
        _active = self
        sys.addaudithook(self._hook)
        self._log("start", state)

    def _withhold(self):
        """Let Windows refuse the closed files too: native code opens files out of the hook's sight."""
        root = Path(self.full_root)
        paths = [root / "images" / f"{i}.jpg" for i in self.reserved if i not in self.pixels]
        masks = self.inventory if self.mode in ("identifier", "grouping") else self.reserved
        paths += [root / "masks" / f"{i}.png" for i in masks if i not in self.masks]
        paths += sorted(root.parent.glob("*.zip"))
        try:
            handles, absent = file_locks.withhold(paths)
        except OSError as error:
            raise GuardDenied(str(error)) from error
        if absent:
            raise GuardDenied(f"{len(absent)} closed files not found under {root}")
        return handles

    def _need(self, state, wanted):
        if state not in wanted:
            raise GuardDenied(f"mode {self.mode} is closed in state {state}")

    def _check_script(self, script):
        """Project code may not be the started script of a metadata-only mode either."""
        project = any((folder / inner / "saferestore" / "scores.py").is_file()
                      for folder in script.parents for inner in ("", "src"))
        if project or script.stem in OUTCOME_CODE or any(_under(str(script), root) for root in self.protected):
            raise GuardDenied(f"project code cannot be started in mode {self.mode}")

    def _check_grouping_program(self):
        """The command that Python was started with must be the grouping program and nothing else."""
        command = getattr(sys, "orig_argv", [])[1:]
        if len(command) != 1 or _norm(command[0]) != _norm(GROUPING_PROGRAM):
            raise GuardDenied("only the fixed grouping program runs in mode grouping")
        if sha256_file(GROUPING_PROGRAM) != GROUPING_PROGRAM_DIGEST:
            raise GuardDenied("the grouping program was altered")

    def _checked_trace(self, trace):
        """The trace follows the write rules, and may only extend an earlier trace."""
        p = _norm(trace)
        if os.path.splitext(p)[1] not in TRACE_SUFFIXES:
            raise GuardDenied("the trace file must end in .trace or .jsonl")
        self.check_write(p, record=False, output=False, trace=True)
        if any(_under(p, root) for root in (self.full_root, self.view_root, *self.other_roots)):
            raise GuardDenied("the trace may not be written into a dataset")
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as stream:
                    earlier = all(set(json.loads(line)) == {"mode", "study", "event", "what"} for line in stream)
            except (OSError, ValueError, TypeError):
                earlier = False
            if not earlier:
                raise GuardDenied("the trace path holds another file")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    # -------------------------------------------------------------------- audit hook

    def _hook(self, event, args):
        if getattr(_local, "depth", 0):
            return
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int) or path is None:
                return
            mode, flags = mode or "", flags or 0
            writes = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            writes = writes or bool(set(mode) & set("wax+"))
            # A write that empties the file or insists on a new one carries nothing over. Any other
            # write (append, update) keeps the old contents, so they are checked like a read.
            fresh = bool(flags & (os.O_TRUNC | os.O_EXCL)) or bool(set(mode) & set("wx"))
            with _internal():
                if not writes or (not fresh and os.path.exists(path)):
                    self.check_direct(path)
                    if writes:
                        self.check_write(path, verified=True)
                else:
                    self.check_write(path)
        elif event in ("shutil.copyfile", "shutil.move", "os.rename", "os.link", "os.symlink", "_winapi.CopyFile2",
                       "shutil.copytree"):
            source, target = args[0], args[1]
            with _internal():
                if os.path.isdir(source):
                    raise self._deny("moving, linking or copying a folder", source)
                self.check_direct(source)
                self.check_write(target)
        elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod", "os.utime", "shutil.rmtree"):
            if not isinstance(args[0], int):
                with _internal():
                    self.check_write(args[0], record=False, output=False)
                    if event in ("os.truncate", "os.utime"):  # these change the stamp, not the origin
                        p = _norm(args[0])
                        if self._own(p):
                            self.written[p] = None
                        else:
                            self.written.pop(p, None)
        elif event == "import":
            name = args[0].split(".")[0]
            if name in self.blocked:
                self._log("denied", f"import {name}")
                raise GuardImportDenied(f"import of {name} is blocked in mode {self.mode}")
            library = args[1] if len(args) > 1 else None
            if library:  # a compiled one: source files come through "open"
                with _internal():
                    self._check_compiled(library)
        elif event in ("ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle"):
            with _internal():
                self._check_ctypes(event, args)
        elif event == "_winapi.CreateFile":
            if not str(args[0]).startswith(PIPE):
                raise self._deny("direct call of Windows to open a file", args[0])
        elif event == "subprocess.Popen":
            if self.mode == "grouping":
                raise self._deny("child process of the grouping program", args[0])
            env = args[3]
            if env is not None:
                self._same_environment({k.upper(): v for k, v in dict(env).items()})
            else:
                self._same_environment(os.environ)
            self._python_child(args[1], args[0])
            _local.child = True
        elif event == "_winapi.CreateProcess":
            # Python 3.12 reports no usable command line here, so subprocess is checked above
            # and only multiprocessing, which names its interpreter, may come directly.
            if not getattr(_local, "child", False):
                self._same_environment(os.environ)
                self._python_child(f'"{args[0]}"')
            _local.child = False
        elif event in ("os.system", "os.startfile", "os.startfile/2", "os.exec", "os.spawn", "os.posix_spawn"):
            raise self._deny("unguarded child process", event)

    def _same_environment(self, env):
        if any(env.get(k) != v for k, v in self.launch.items()):
            raise self._deny("child process without the guard settings", "environment")

    def _python_child(self, command, executable=None):
        parts = re.findall(r'"[^"]*"|\S+', command if isinstance(command, str) else " ".join(map(str, command)))
        program = _norm(executable or (parts[0].strip('"') if parts else ""))
        if not (os.path.basename(program).startswith("python") and any(_under(program, r) for r in self.trusted)):
            raise self._deny("child process other than guarded Python", program)
        for part in parts[1:]:
            if not part.startswith("-") or part in ("-c", "-m"):
                break
            if not part.startswith("--") and set(part) & set("IES"):
                raise self._deny("Python child that skips the guard", part)

    # -------------------------------------------------------------------- compiled code

    def _library_name(self, p):
        """Name in compiled_libraries.json, for a file of the environment or of Python itself."""
        for label, root in (("venv", os.path.join(sys.prefix, "Lib", "site-packages")), ("python", sys.base_prefix)):
            if _under(p, _norm(root)):
                return os.path.normcase(f"{label}/{os.path.relpath(p, _norm(root))}")
        return None

    def _check_compiled(self, library):
        """Fail closed: a library that was not reviewed, or that differs from the reviewed one, is not loaded."""
        p = _norm(library)
        listed = self.compiled.get(self._library_name(p))
        if listed is None:
            self._log("denied", f"compiled library not reviewed: {p}")
            raise GuardImportDenied(f"[guard:{self.mode}] compiled library not reviewed: {p}")
        if sha256_file(p) != listed["sha256"]:
            raise self._deny("compiled library differs from the reviewed one", p)

    def _check_ctypes(self, event, args):
        """ctypes reaches every function of Windows. Installed libraries may use it, task code may not."""
        own = _norm(os.path.dirname(sys.modules["ctypes"].__file__))
        frame = sys._getframe(2)
        while frame and _under(_norm(frame.f_code.co_filename), own):
            frame = frame.f_back
        if frame is None or not self._installed(_norm(frame.f_code.co_filename)):
            raise self._deny("Windows functions called through ctypes", args[-1])
        if event == "ctypes.dlopen" and args[0] and re.search(r"[\\/]", os.fsdecode(args[0])):
            self._check_compiled(args[0])

    # -------------------------------------------------------------------- handing over evaluated files

    def _evaluated(self, p):
        """('image'|'mask', id) if the file is one whose reading must be recorded in this mode."""
        return self._dataset_member(p, self.full_root) if self.mode in EVALUATION and _under(p, self.full_root) else None

    def check_direct(self, path):
        """The rule of check_read for every way in that does not pass through ``_open``."""
        self.check_read(path)
        if self._evaluated(_norm(path)):
            raise self._deny('evaluated images and masks are read with open(path, "rb") only', path)

    def refuse_native(self, path):
        raise self._deny("file function of a compiled library", path)

    def _open(self, file, mode="r", *args, **kwargs):
        """Stands in for ``open``. An evaluated image or mask comes from memory, and its reading is recorded."""
        if isinstance(file, int) or getattr(_local, "depth", 0):
            return self._plain_open(file, mode, *args, **kwargs)
        with _internal():
            p = _norm(file)
            member = self._evaluated(p)
            if member:
                if set(mode) != set("rb"):
                    raise self._deny('evaluated images and masks are read with open(path, "rb") only', p)
                self.check_read(p)
                self._still_current(p)
                with self._plain_open(p, "rb") as stream:
                    data = stream.read()
                if not data:
                    raise self._deny("empty dataset file", p)
                self._log(*member)
                return _HandedOver(data, p, lambda: self._journal(*member, hashlib.sha256(data).hexdigest()))
        return self._plain_open(file, mode, *args, **kwargs)

    # -------------------------------------------------------------------- file rules

    def _deny(self, reason, what) -> GuardDenied:
        self._log("denied", f"{reason}: {what}")
        return GuardDenied(f"[guard:{self.mode}] {reason}: {what}")

    def _log(self, kind, what):
        if self.trace:
            with _internal():
                with open(self.trace, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"mode": self.mode, "study": self.study, "event": kind,
                                             "what": str(what)}) + "\n")

    def _dataset_member(self, path, root):
        """('image'|'mask', id) for a file of the dataset, else None."""
        relative = os.path.relpath(path, root).replace("\\", "/")
        for kind, (folder, suffix) in DATASET_FILES.items():
            stem = relative[len(folder) + 1:-len(suffix)]
            if relative == f"{folder}/{stem}{suffix}" and stem in self.inventory:
                return kind, stem
        return None

    def check_read(self, path):
        p = _norm(path)
        if p.endswith("\\nul") or p in ("nul", "\\\\.\\nul"):
            return
        if p.startswith("\\\\.\\"):
            raise self._deny("device path", p)
        if self._installed(p):
            return
        if _under(p, self.descriptive) and self.mode != "posttest":
            raise self._deny("post-test descriptive output of quarantined images", p)
        if _under(p, self.grouping) and self.mode not in ("identifier", "grouping"):
            raise self._deny("grouping output, open only through links_for and components_for", p)
        for root in (self.full_root, self.view_root):
            if _under(p, root):
                return self._check_dataset(p, root)
        named = identifiers_in(p.encode("utf-8", "replace")) & set(self.reserved)
        if named - self.readable:
            raise self._deny("reserved identifier in the path", p)
        if p in self.metadata and self.mode in ("identifier", "grouping"):
            return
        if self.mode in ("identifier", "grouping"):
            # Closed list: a text file is no evidence of being metadata, whatever its name or folder.
            if p == self.script or self._own(p) or _under(p, _norm(GUARD_DIR)) or not os.path.exists(p):
                return
            return self._check_metadata_note(p)
        if any(_under(p, root) for root in self.other_roots):
            return
        if not os.path.isfile(p):
            return
        self._check_file(p)

    def _installed(self, p):
        temporary = os.path.join(_norm(os.environ.get("SystemRoot", r"C:\Windows")), "temp")
        return any(_under(p, root) for root in self.trusted) and not _under(p, temporary)

    def _own(self, p):
        """True when this process produced the present contents of the file.

        ``written`` holds the stamp found when the write was announced. An unchanged stamp means that
        the write failed, so the file still holds whatever was there before.
        """
        if p not in self.written or not os.path.isfile(p):
            return False
        return self.written[p] is None or self.written[p] != self._stamp(p)

    def _check_metadata_note(self, p):
        """A table noted by an identifier process, or a grouping table that still has its fixed form."""
        if os.path.splitext(p)[1] in TEXT_OUTPUT and os.path.isfile(p + NOTE):
            if _under(p, self.grouping):
                return self._check_grouping_note(p)
            note = json.loads(Path(p + NOTE).read_text(encoding="utf-8"))
            if (note.get("study"), note.get("sha256")) == ("metadata only", sha256_file(p)) \
                    and is_plain_text(Path(p).read_bytes()):
                return
        raise self._deny("not an identifier file or a noted plain-text table of this mode", p)

    def _check_grouping_note(self, p, kind=None):
        try:
            note = read_note(p)
            check_grouping_origin(note, kind or note.get("kind"))
            check_grouping_table(note.get("kind"), p, os.path.join(os.path.dirname(p), "links.csv"), self.inventory)
        except GuardDenied as error:
            raise self._deny(str(error), p) from None

    def _check_dataset(self, p, root):
        if p == _norm(os.path.join(root, "carinthia-s.csv")):
            if root == self.view_root or self.mode in ("identifier", "grouping"):
                return
            raise self._deny("full inventory file", p)
        member = self._dataset_member(p, root)
        if member is None:
            raise self._deny("file outside images/ and masks/", p)
        kind, i = member
        if (root == self.view_root) != (self.mode == "development"):
            raise self._deny("dataset root of another mode", p)
        if i not in (self.pixels if kind == "image" else self.masks):
            raise self._deny(f"{kind} not permitted", p)

    def _state_head(self):
        path = Path(self.config["state_dir"]) / "head.json"
        return path.read_bytes() if path.is_file() else None

    def _still_current(self, what):
        if self._state_head() != self.head:
            raise self._deny("the study has moved on since this process started", what)

    def _journal(self, kind, i, digest):
        """The guard's own record of what an evaluation has read. The next study step relies on it."""
        with _journal_lock, _internal():
            self._still_current(i)
            if (kind, i) not in self.journaled:
                self.state.journals.mkdir(exist_ok=True)
                name = f"{self.mode}_{os.getpid()}_{self.token}.jsonl"  # one file per process
                with open(self.state.journals / name, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"kind": kind, "sample_id": i, "sha256": digest}) + "\n")
                self.journaled.add((kind, i))

    def _stamp(self, p):
        s = os.stat(p)
        return s.st_mtime_ns, s.st_size

    def _check_file(self, p):
        stamp = self._stamp(p)
        if self.checked.get(p) == stamp:
            return
        try:
            with open(p, "rb") as stream:
                data = stream.read()
        except PermissionError:  # the dataset archive, for example, is withheld by the guard itself
            raise self._deny("file closed by Windows", p) from None
        if (identifiers_in(data) & set(self.reserved)) - self.readable:
            raise self._deny("file contains reserved identifiers", p)
        if not self._own(p):
            digest = hashlib.sha256(data).hexdigest()
            ext = os.path.splitext(p)[1]
            if ext not in TEXT_INPUT or not is_plain_text(data):
                self._check_opaque(p, digest)
            elif self.study != "historical" and self._historical_note(digest):
                raise self._deny("historical result outside the historical study", p)
            elif self._needs_text_note(p, ext, digest):
                # A table without identifiers could carry outcomes of another stage: its origin must be noted.
                if not Path(p + NOTE).is_file():
                    raise self._deny("text cache without a provenance note", p)
                self._check_opaque(p, digest)
        self.checked[p] = stamp

    def _needs_text_note(self, p, ext, digest):
        """Every text file except program code, approved files and the authors' own folders.

        Historical work is exempt until qualification opens: before that, no outcome on a reserved
        image exists that a file could carry.
        """
        if ext == ".py" or digest in self.approved or digest in self.fitted:
            return False
        if self.study == "historical" and (not self.study_opened or self._historical_note(digest)):
            return False
        return not any(_under(p, root) for root in self.protected)

    def _check_opaque(self, p, digest):
        """The origin of the file must be noted and must be open to this mode and study."""
        note = self._historical_note(digest)
        if note is None:
            side = Path(p + NOTE)
            if not side.is_file():
                raise self._deny("binary file without a provenance note", p)
            note = json.loads(side.read_text(encoding="utf-8"))
            if note.get("sha256") != digest:
                raise self._deny("binary file changed after its provenance note", p)
            if not isinstance(note.get("sample_ids"), list):
                raise self._deny("provenance note without identifiers", p)
        origin = note.get("study")
        if self.study == "historical":
            permitted = origin in ("historical", "prospective")
        elif self.study == "prospective":
            permitted = origin == "prospective"
        else:  # after development: the approved fitted files, and files of the same evaluation
            permitted = origin in RESULT_ORIGINS[self.mode] or (origin == "prospective" and digest in self.fitted)
        if not permitted:
            raise self._deny(f"binary of origin {origin!r} not open to this mode and study", p)
        ids = set(note.get("sample_ids", ()))
        if (ids & set(self.reserved)) - self.readable or ids - set(self.inventory):
            raise self._deny("binary file built from identifiers not permitted here", p)

    def _historical_note(self, digest):
        if not hasattr(self, "_historical"):
            path = Path(self.config["private"]) / "historical_files.json"
            self._historical = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        return self._historical.get(digest)

    def check_write(self, path, record=True, output=True, verified=False, trace=False):
        """``verified``: the present contents were checked and are kept."""
        p = _norm(path)
        if p.endswith("\\nul") or p in ("nul", "\\\\.\\nul"):
            return
        if p == self.trace or (output and p.endswith(NOTE)):
            raise self._deny("access trace and provenance notes are written by the guard", p)
        if self._installed(p):
            raise self._deny("write into an installed library", p)
        for root in self.protected:
            if _under(p, root):
                raise self._deny("write into a protected folder", p)
        if _under(p, self.descriptive) != (self.mode == "posttest"):
            raise self._deny("descriptive output has its own folder and mode", p)
        if not trace and _under(p, self.grouping) != (self.mode == "grouping"):
            raise self._deny("grouping writes into its own folder, and no other mode does", p)
        if output and self.mode in ("identifier", "grouping") and os.path.splitext(p)[1] not in TEXT_OUTPUT \
                and not (self.mode == "grouping" and p == os.path.join(self.grouping, GROUPING_SHEET)):
            raise self._deny("only text tables may be written here", p)
        if record:
            kept = verified or self._own(p) or not os.path.exists(p)
            self.written[p] = None if kept else self._stamp(p)
            self.checked.pop(p, None)

    # -------------------------------------------------------------------- calls for task code

    def authorise(self, role, sample_ids) -> tuple[str, ...]:
        """Check a whole list before the first image is loaded. Never drops a member silently."""
        ids = tuple(bare_identifier(i) for i in sample_ids)
        if not ids or len(ids) != len(set(ids)):
            raise self._deny("empty list or repeated identifier", role)
        if set(ids) - set(self.inventory):
            raise self._deny("unknown identifier", role)
        if set(ids) - self.masks:
            raise self._deny("identifier not permitted in this mode", role)
        if self.mode == "development" and self.study == "historical":
            path = Path(self.config["allowlists"]) / f"{role}.json"
            if not re.fullmatch(r"\w+", str(role)) or not path.is_file():
                raise self._deny("unknown historical role", role)
            with _internal():
                members = set(json.loads(path.read_text(encoding="utf-8")))
        else:
            wanted = {"development": DEVELOPMENT_ROLES, "qualification": ELIGIBLE_ROLES[:1],
                      "test": ELIGIBLE_ROLES[1:], "posttest": (QUARANTINED,)}.get(self.mode, ())
            if role not in wanted:
                raise self._deny("role not open in this mode", role)
            with _internal():
                members = set(self.state.roles()[role])
        if set(ids) - members:
            raise self._deny("identifier outside the role", role)
        self._log("authorised", f"{role}: {len(ids)}")
        return ids

    def check_inventory(self, root, sample_ids):
        """For the project's inventory reader."""
        ids = {str(i).lower() for i in sample_ids}
        if (ids & set(self.reserved)) - self.readable:
            raise self._deny("reserved identifiers in an inventory", root)
        if any(_under(_norm(root), r) for r in (self.full_root, self.view_root)) and ids - set(self.inventory):
            raise self._deny("unknown identifiers in an inventory", root)

    def role_ids(self, role) -> tuple[str, ...]:
        with _internal():
            ids = self.state.roles()[role]
        return self.authorise(role, ids)

    def load_records(self, path, *, id_column="sample_id") -> list[dict]:
        """Per-image table: identifiers are checked before any outcome column is returned."""
        if self.mode in ("identifier", "grouping"):
            raise self._deny("outcome records in a metadata-only mode", path)
        ids = self.record_identifiers(path, id_column=id_column)
        if ids - set(self.inventory):
            raise self._deny("unknown identifier in a record table", path)
        with open(path, encoding="utf-8-sig", newline="") as stream:  # checked by the hook
            return list(csv.DictReader(stream))

    def record_identifiers(self, path, *, id_column="sample_id") -> set[str]:
        """The identifier column alone. Closed to grouping, which needs no record table."""
        if self.mode == "grouping":
            raise self._deny("record table not open in this mode", path)
        with _internal():
            if self.mode == "identifier":  # may name reserved images, so only its place and kind are checked
                self._check_table_path(path)
            else:
                self.check_read(path)
            with open(path, "rb") as stream:
                data = stream.read()
        if not is_plain_text(data):
            raise self._deny("record table is not plain text", path)
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        header = next(reader, [])
        if id_column not in header:
            raise self._deny("record table without identifiers", path)
        column = header.index(id_column)
        return {bare_identifier(row[column]) for row in reader}

    def _check_table_path(self, path):
        """Refuse, before opening it, anything but a .csv file outside every data and guard folder."""
        p = _norm(path)
        closed = [self.full_root, self.view_root, self.descriptive, *self.other_roots,
                  *(_norm(self.config[k]) for k in ("private", "allowlists", "state_dir")), _norm(GUARD_DIR)]
        if os.path.splitext(p)[1] != ".csv" or p.startswith("\\\\.\\") or any(_under(p, root) for root in closed):
            raise self._deny("not a table that may be opened", p)
        return p

    def components_for(self, path, sample_ids, threshold="0.98") -> dict[str, str]:
        """Components of permitted images, without exposing reserved rows."""
        ids = self._permitted(sample_ids)
        if threshold not in THRESHOLDS:
            raise self._deny("no such similarity threshold", threshold)
        groups = components_from_links(self._grouping_pairs(path, "components"), self.inventory)[threshold]
        return {i: groups[i] for i in ids}

    def links_for(self, path, sample_ids) -> list[tuple[str, str, float]]:
        """Similar pairs among permitted images. Pairs with any other image are left out."""
        ids = self._permitted(sample_ids)
        return [(a, b, float(c)) for a, b, c in self._grouping_pairs(path, "links") if a in ids and b in ids]

    def _permitted(self, sample_ids):
        ids = {bare_identifier(i) for i in sample_ids}
        if ids - (self.development | self.readable):
            raise self._deny("identifier not permitted in this mode", "grouping table")
        return ids

    def _grouping_pairs(self, path, kind):
        """The tables name reserved images, so the ordinary read rule cannot admit them. The file must be
        the approved table or, before approval, one that a grouping process wrote and noted. Any other
        file is refused before it is opened. The component table follows from the links, so those are read."""
        with _internal():
            p = self._check_table_path(path)
            if self.grouping_files:
                if p != self.grouping_files[kind]:
                    raise self._deny("not the approved grouping table", p)
                return read_links(self.grouping_files["links"], self.inventory)
            if not (_under(p, self.grouping) and os.path.isfile(p + NOTE)):
                raise self._deny("not a noted grouping table", p)
            links = os.path.join(os.path.dirname(p), "links.csv")
            self._check_grouping_note(links, "links")
            self._check_grouping_note(p, kind)
            return read_links(links, self.inventory)

    def completion_record(self) -> dict:
        """For the report: the record that releases the linked images, computed from the locked test."""
        if self.mode != "report":
            raise self._deny("completion record not open in this mode", "test")
        with _internal():
            return self.state.completion()

    def check_output(self, kind, sample_ids):
        """Refuse a per-image output that holds an identifier of another evidence class."""
        ids = {bare_identifier(i) for i in sample_ids}
        if kind == "development" and self.mode == "development":
            permitted = self.masks  # in the prospective study: the five approved roles
        elif kind == "inferential" and self.mode in ("qualification", "test", "report"):
            permitted = self.readable
        elif kind == "descriptive_linked" and self.mode == "posttest":
            permitted = self.readable
        else:
            raise self._deny("output kind not open in this mode", kind)
        if ids - permitted:
            raise self._deny("identifier not permitted in this output", kind)

    def note_binary(self, path, sample_ids):
        """Write <file>.guard.json so that a later guarded process may read a binary or text output."""
        ids = sorted({bare_identifier(i) for i in sample_ids})
        if set(ids) - (self.masks | self.readable):
            raise self._deny("identifier not permitted in this mode", path)
        self._write_note(path, {"study": self.study or self.mode, "sample_ids": ids})

    def note_table(self, path, kind=None):
        """Let a later identifier or grouping process read a table written by this one.

        The grouping program has seen the pixels of reserved images. It can note only its ``links``
        and ``components`` tables, whose whole contents are checked. An identifier process has seen
        names and labels only. No process that can reach outcomes accepts either note."""
        if self.mode not in ("identifier", "grouping"):
            raise self._deny("only metadata-only modes note tables", path)
        with _internal():
            p = _norm(path)
            if os.path.splitext(p)[1] not in TEXT_OUTPUT or not os.path.isfile(p) or not is_plain_text(Path(p).read_bytes()):
                raise self._deny("only plain-text tables can be noted with note_table", path)
            note = {"study": "metadata only"}
            if self.mode == "grouping":
                links = os.path.join(os.path.dirname(p), "links.csv")
                try:
                    if kind == "links" and p != links:
                        raise GuardDenied("the link table must be called links.csv")
                    if kind == "components":  # it stands or falls with a link table that was noted too
                        read_note(links)
                    check_grouping_table(kind, p, links, self.inventory)
                except GuardDenied as error:
                    raise self._deny(str(error), path) from None
                note = {"study": "grouping", "kind": kind, "program_sha256": GROUPING_PROGRAM_DIGEST}
        self._write_note(path, note)

    def _write_note(self, path, note):
        with _internal():
            p = _norm(path)
            if not self._own(p):
                raise self._deny("only a file written by this process can be noted", path)
            Path(p + NOTE).write_text(json.dumps({"sha256": sha256_file(p), **note}), encoding="utf-8")


class _HandedOver(io.BytesIO):
    """Contents of an evaluated file. Calls ``done`` once they have been read from the first byte to the last."""

    def __init__(self, data, name, done):
        super().__init__(data)
        self.name, self._end, self._read, self._done = name, max(len(data) - TAIL, 1), 0, done

    def _hand_over(self, start, stop):
        if start <= self._read < stop:  # a part read ahead of the rest does not count
            self._read = stop
            if stop >= self._end and self._done:
                self._done()
                self._done = None

    def getvalue(self):
        self._hand_over(0, len(super().getvalue()))
        return super().getvalue()

    def getbuffer(self):
        self._hand_over(0, len(super().getvalue()))
        return super().getbuffer()


def _reading(name):
    original = getattr(io.BytesIO, name)

    @functools.wraps(original)
    def method(self, *args):
        start = self.tell()
        result = original(self, *args)
        self._hand_over(start, self.tell())
        return result
    return method


for _name in ("read", "read1", "readinto", "readline", "readlines", "__next__"):
    setattr(_HandedOver, _name, _reading(_name))


class _NativeFilePatch(importlib.abc.MetaPathFinder):
    """The reviewed libraries that open files in compiled code: check their path argument first, or refuse."""

    FUNCTIONS = {"torch.serialization": {"load": (0, "check_direct"), "save": (1, "check_write")},
                 "torch.jit._serialization": {"save": (1, "check_write")},
                 "torch": {}, "torchvision.io.image": {}, "_overlapped": {}, "scipy.optimize._highspy._core": {}}
    # Functions of torch._C that take a file name. Each is replaced where torch looks it up.
    NATIVE = {"import_ir_module": (1, "check_direct"), "_load_for_lite_interpreter": (0, "check_direct"),
              "_load_jit_module_from_file": (0, "check_direct"), "_load_mobile_module_from_file": (0, "check_direct"),
              "_get_model_bytecode_version": (0, "check_direct"), "_get_model_ops_and_info": (0, "check_direct"),
              "_get_mobile_model_contained_types": (0, "check_direct"), "_get_model_extra_files": (0, "check_direct"),
              "_backport_for_mobile": (0, "check_direct"), "_backport_for_mobile_to_buffer": (0, "check_direct"),
              "_cuda_tunableop_read_file": (0, "check_direct"), "_cuda_tunableop_write_file": (0, "check_write"),
              "_cuda_tunableop_set_filename": (0, "check_write"), "_save_parameters": (1, "check_write"),
              "_save_mobile_module": (1, "check_write"), "_save_jit_module": (1, "check_write")}
    # Classes of torch._C whose first argument is a file name.
    CLASSES = {"": (("PyTorchFileReader", "check_direct"), ("PyTorchFileWriter", "check_write")),
               "_distributed_c10d": (("FileStore", "refuse_native"),),
               "_aoti": tuple((name, "refuse_native") for name in (
                   "AOTIModelPackageLoader", "AOTIModelContainerRunnerCpu", "AOTIModelContainerRunnerCuda"))}

    def find_spec(self, name, path=None, target=None):
        if name not in self.FUNCTIONS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            for function, (position, rule) in self.FUNCTIONS[name].items():
                setattr(module, function, self._checked(getattr(module, function), position, rule))
            special = {"torch": self._patch_torch, "torchvision.io.image": self._patch_image,
                       "_overlapped": self._patch_pipes, "scipy.optimize._highspy._core": self._patch_highs}.get(name)
            if special:
                special(module)
        spec.loader.exec_module = exec_module
        return spec

    def _patch_torch(self, torch):
        native = torch._C
        for function, (position, rule) in self.NATIVE.items():
            if hasattr(native, function):
                setattr(native, function, self._checked(getattr(native, function), position, rule))
        torch.UntypedStorage.from_file = self._checked(torch.UntypedStorage.from_file, 0, "check_direct")
        for holder, classes in self.CLASSES.items():
            place = getattr(native, holder, None) if holder else native
            for class_name, rule in classes:
                if hasattr(place, class_name):
                    self._patch_class(place, class_name, rule)

        def from_file(filename, shared=None, size=0, *, dtype=None, **_):
            dtype = dtype or torch.get_default_dtype()
            with open(filename, "rb") as stream:
                data = bytearray(stream.read((size or 0) * dtype.itemsize))
            return torch.frombuffer(data, dtype=dtype)
        self._replace_operator(torch, "aten", "from_file", from_file, ("BackendSelect", "CPU"))

    def _patch_image(self, module):
        import torch

        def read_file(path):
            with open(path, "rb") as stream:
                return torch.frombuffer(bytearray(stream.read()), dtype=torch.uint8)

        def write_file(path, data):
            with open(path, "wb") as stream:
                stream.write(data.contiguous().numpy().tobytes())
        self._replace_operator(torch, "image", "read_file", read_file, ("CompositeImplicitAutograd",))
        self._replace_operator(torch, "image", "write_file", write_file, ("CompositeImplicitAutograd",))

    def _replace_operator(self, torch, space, name, function, keys):
        """In the dispatcher of torch, so that every route arrives here, compiled TorchScript included."""
        library = torch.library.Library(space, "IMPL")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torch warns that a kernel is replaced
            for key in keys:
                library.impl(name, function, key)
        self.__dict__.setdefault("libraries", []).append(library)  # the replacement ends with this object

    def _patch_class(self, place, name, rule):
        original = getattr(place, name)
        check = self._checked(lambda *args, **kwargs: None, 0, rule)

        def start(this, *args, **kwargs):
            check(*args, **kwargs)
            original.__init__(this, *args, **kwargs)
        setattr(place, name, type(name, (original,), {"__init__": start}))

    def _patch_pipes(self, module):
        connect = module.ConnectPipe

        def ConnectPipe(address):
            if not str(address).startswith(PIPE):
                raise _active._deny("file opened as a pipe", address)
            return connect(address)
        module.ConnectPipe = ConnectPipe

    def _patch_highs(self, module):
        for name in dir(module._Highs):
            if name.startswith(("read", "write")):
                setattr(module._Highs, name, self._checked(getattr(module._Highs, name), 1, "refuse_native"))

    @staticmethod
    def _checked(original, position, rule):
        @functools.wraps(original)
        def call(*args, **kwargs):
            values = args[position:position + 1] or [v for k, v in kwargs.items() if k in NAMES_OF_PATHS]
            for value in values:
                if isinstance(value, (str, os.PathLike)):
                    with _internal():
                        getattr(_active, rule)(value)
            return original(*args, **kwargs)
        return call


def active() -> Guard:
    if _active is None:
        raise GuardDenied("Carinthia-S data can only be read in a process started by run_guarded.py")
    return _active


def require_loader(records, split, version=4):
    """For the project's own dataset class: the published split names map to the allowlists."""
    guard = active()
    role = f"v{version}_{split}" if guard.study == "historical" else split
    guard.authorise(role, [r["sample_id"] for r in records])


def install_from_environment():
    path = os.environ.get("CARINTHIA_GUARD_CONFIG")
    config = None
    if path:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        real = Guard()
        fixture = json.loads((Path(config["private"]) / "inventory.json").read_text(encoding="utf-8"))
        if set(fixture) & set(real.inventory) or _under(_norm(config["full_root"]), real.full_root):
            raise GuardDenied("another configuration may only describe synthetic fixtures")
        # A fixture run can never reach the real images.
        real_roots = [real.full_root, real.view_root]
    guard = Guard(config)
    if path:
        guard.reserved_real = frozenset(real.reserved)
        guard.protected += real.protected  # a fixture run cannot write to the real folders either
        check = guard.check_read

        def check_read(p):
            n = _norm(p)
            if any(_under(n, r) for r in real_roots) or identifiers_in(n.encode()) & guard.reserved_real:
                raise guard._deny("real dataset in a fixture run", n)
            return check(p)
        guard.check_read = check_read
    guard.install(os.environ["CARINTHIA_GUARD_MODE"], study=os.environ.get("CARINTHIA_GUARD_STUDY") or None,
                  trace=os.environ.get("CARINTHIA_GUARD_TRACE") or None,
                  script=os.environ.get("CARINTHIA_GUARD_SCRIPT") or None)
    if path:  # native code in a fixture run cannot reach the real files either
        real.mode, real.pixels, real.masks = "identifier", frozenset(), frozenset()
        with _internal():
            guard.withheld += real._withhold()
