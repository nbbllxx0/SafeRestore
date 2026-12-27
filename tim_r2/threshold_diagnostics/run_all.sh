#!/bin/sh
# Run from tasks/T8 with Git Bash. The specification lock is kept: freeze_specification.py ran once, before collect.py.
set -e
P="${P:-/d/TIM R2/venv_tim/Scripts/python.exe}"
export KOLEKTOR_SDD2_ROOT="${KOLEKTOR_SDD2_ROOT:-data/kolektor_sdd2}"
guarded() { "$P" -B ../T13/run_guarded.py --mode development --study historical -- "$@"; }
[ -d private/project ] || "$P" -B ../T13/tools/make_guarded_copy.py private/project
"$P" -B -m pytest -q -p no:cacheprovider test_components.py test_derivation.py test_stored.py test_exact_matching.py > logs/tests.log
guarded collect.py > logs/collect.log 2>&1
guarded reconcile_rows.py > logs/reconcile.log 2>&1
guarded summarise.py > logs/summarise.log 2>&1
guarded checks.py > logs/checks.log 2>&1
guarded settings.py
guarded numerics.py > logs/numerics.log 2>&1
guarded stored_retention.py > logs/stored_retention.log 2>&1
guarded exact_matching.py > logs/exact_matching.log 2>&1
"$P" -B component_records.py > logs/component_records.log
"$P" -B headline.py > logs/headline.log
