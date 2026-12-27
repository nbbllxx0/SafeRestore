"""Loaded by Python at start-up because run_guarded.py puts this folder on PYTHONPATH."""
import os
import sys
import traceback

try:
    import carinthia_guard
    carinthia_guard.install_from_environment()
except BaseException:
    traceback.print_exc()
    sys.stderr.write("guard not installed: process stopped\n")
    sys.stderr.flush()
    os._exit(97)
