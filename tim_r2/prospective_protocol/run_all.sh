#!/usr/bin/env bash
# Rebuild and test the frozen package. Git Bash, from the work folder. Opens no reserved image and gives no approval.
# After an approval do not run this: the frozen files must stay as they are.
set -euo pipefail
P="${P:-python}"
T=tasks/T3_gpt
export PYTHONDONTWRITEBYTECODE=1
[ ! -e $T/approvals/protocol_approved.json ] || { echo "approved: nothing may be rebuilt"; exit 1; }
rm -f $T/MANIFEST.json
"$P" tasks/T13/run_guarded.py --mode identifier --trace $T/logs/build_roles.trace -- $T/tools/build_roles.py > $T/logs/build_roles.log
"$P" $T/tools/build_configuration.py > $T/logs/build_configuration.log
"$P" $T/tools/design_numbers.py > $T/logs/design_numbers.log
"$P" -W ignore tasks/T13/run_guarded.py --mode development --study historical --trace $T/logs/historical_checks.trace \
    -- $T/tests/historical_checks.py > $T/logs/historical_checks.log 2>&1
"$P" -W ignore tasks/T13/run_guarded.py --mode development --study historical --trace $T/logs/planning.trace \
    -- $T/tools/planning_calculation.py > $T/logs/planning.log 2>&1
"$P" $T/tools/build_manifest.py --before-tests           # without the test summary, which the next steps write
"$P" -m pytest $T/tests -v -p no:cacheprovider --basetemp $T/private/tmp --junitxml $T/logs/tests.xml > $T/logs/tests.log 2>&1
"$P" $T/tools/summarise_tests.py
rm -rf $T/private/tmp
"$P" $T/tools/build_manifest.py > $T/logs/build_manifest.log
"$P" -m pytest $T/tests/test_real_files.py -q -p no:cacheprovider > $T/logs/tests_final_manifest.log 2>&1   # once more, on the final manifest
"$P" $T/code/study.py request protocol_approved          # the empty form for the authors
"$P" $T/code/study.py verify | tee $T/logs/verify.log
