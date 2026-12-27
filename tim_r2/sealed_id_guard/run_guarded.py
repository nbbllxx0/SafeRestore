"""Start a script in a guarded process.

  python run_guarded.py --mode development --study historical -- script.py [arguments]
  python run_guarded.py --mode grouping          (always runs guard/grouping_program.py, nothing else)
  python run_guarded.py --mode development --study historical -- -m pytest tests

CARINTHIA_S_ROOT is set here to the root that the mode allows; KOLEKTOR_SDD2_ROOT is passed on.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

GUARD = Path(__file__).resolve().parent / "guard"
sys.path.insert(0, str(GUARD))
sys.dont_write_bytecode = True
import carinthia_guard  # noqa: E402


def environment(mode, study=None, trace=None, config=None, script=None):
    settings = dict(carinthia_guard.DEFAULT_CONFIG)
    if config:
        import json
        settings.update(json.loads(Path(config).read_text(encoding="utf-8")))
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("CARINTHIA_", "PYTHON"))}
    env.update(PYTHONPATH=str(GUARD), PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
               CARINTHIA_GUARD_MODE=mode,
               CARINTHIA_S_ROOT=settings["view_root" if mode in ("development", "report") else "full_root"])
    for key, value in (("STUDY", study), ("TRACE", trace), ("CONFIG", config), ("SCRIPT", script)):
        if value:
            env[f"CARINTHIA_GUARD_{key}"] = str(value)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=carinthia_guard.MODES)
    parser.add_argument("--study", choices=("historical", "prospective"))
    parser.add_argument("--trace", help="append the access trace to this file")
    parser.add_argument("--config", help="synthetic fixtures only")
    parser.add_argument("--cwd")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.mode == "grouping":
        if command:
            parser.error("grouping runs its own program and takes no script")
        command = [str(carinthia_guard.GROUPING_PROGRAM)]
    if not command or (command[0].startswith("-") and command[0] != "-m"):
        parser.error("give a script, or -m and a module")
    script = Path(args.cwd or ".").resolve() / command[0] if command[0] != "-m" else None
    trace = Path(args.trace).resolve() if args.trace else None
    env = environment(args.mode, args.study, trace, args.config and Path(args.config).resolve(), script)
    return subprocess.run([sys.executable, *command], env=env, cwd=args.cwd).returncode


if __name__ == "__main__":
    sys.exit(main())
