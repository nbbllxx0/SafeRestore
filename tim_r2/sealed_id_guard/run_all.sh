#!/usr/bin/env bash
# Rebuild and test everything of this task. Git Bash, from this folder.
set -euo pipefail
P="${P:-python}"
REMOTE='.'
export KOLEKTOR_SDD2_ROOT="$REMOTE/data/kolektor_sdd2/dataset" CARINTHIA_S_ROOT="$REMOTE/data/carinthia_s/data"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
"$P" tools/rebuild_reserved.py > logs/rebuild.log          # stops on any discrepancy with the sealed list
"$P" tools/build_view.py > logs/build_view.log
"$P" tools/review_compiled.py > logs/review_compiled.log     # compiled libraries that may load
rm -rf private/suite_project private/suite_upgrade
"$P" tools/make_guarded_copy.py private/suite_project
"$P" tools/make_guarded_copy.py private/suite_upgrade
rm -f logs/suite_*.trace logs/smoke.trace
T="$(pwd -W)"
G() { "$P" run_guarded.py --mode development --study historical "$@"; }
G --trace logs/suite_project.trace --cwd private/suite_project -- -m pytest tests -v -p no:cacheprovider \
  --junitxml "$T/logs/suite_project.xml" > logs/suite_project.log 2>&1
G --trace logs/suite_upgrade.trace --cwd private/suite_upgrade -- -m pytest tim_upgrade/tests tim_rr/wp3/test_wp3_methods.py -v \
  -p no:cacheprovider --junitxml "$T/logs/suite_upgrade.xml" > logs/suite_upgrade.log 2>&1
G --trace logs/smoke.trace -- tools/smoke_reproduction.py > logs/smoke.log 2>&1
"$P" -m pytest tests -v -p no:cacheprovider --junitxml logs/guard_tests.xml > logs/guard_tests.log 2>&1
"$P" tools/control_checks.py > logs/control_checks.log    # each new check removed in turn; the tests must notice
"$P" tools/check_and_report.py > logs/check_and_report.log
tail -qn 1 logs/guard_tests.log logs/suite_project.log logs/suite_upgrade.log
