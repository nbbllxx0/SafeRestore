#!/usr/bin/env bash
# Repeat this task (Git Bash, from tasks/T7). freeze.py ran once, after synthetic.py and before dependence.py and
# survival.py, and refuses to run again. No model is run and no image or mask is opened.
set -euo pipefail
P="${P:-python}"
G() { "$P" ../T13/run_guarded.py "$@"; }
H() { G --mode development --study historical -- "$@"; }
G --mode identifier -- scripts/structure.py > logs/structure.log 2>&1
(cd scripts && "$P" -B -m pytest -q -p no:cacheprovider test_agreement.py) > logs/tests.log
"$P" -B scripts/synthetic.py > logs/synthetic.log
"$P" -B scripts/verify_lock.py > logs/lock.log
H scripts/dependence.py > logs/dependence.log 2>&1
H scripts/survival.py > logs/survival.log 2>&1
H scripts/check_survival.py > logs/check_survival.log 2>&1
H scripts/size_and_class.py > logs/size_and_class.log 2>&1
"$P" -B scripts/summarise.py
