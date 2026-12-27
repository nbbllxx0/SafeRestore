#!/usr/bin/env bash
# Repeat this task. Git Bash, from the work folder. The key is drawn once and never again (scripts/draw_key.py),
# so the allocation is the same each time. Do not start two guarded processes of different modes together.
set -euo pipefail
P="${P:-python}"
T=tasks/T2_gpt
G() { "$P" tasks/T13/run_guarded.py "$@"; }
mkdir -p tasks/T2                      # the guard fixes the place of the grouping tables: tasks/T2/grouping
G --mode grouping --trace $T/logs/grouping.trace > $T/logs/grouping.log 2>&1
G --mode development --study historical --trace $T/logs/checks.trace -- $T/scripts/training_passes.py
G --mode development --study historical --trace $T/logs/checks.trace -- $T/scripts/check_links.py > $T/logs/check_links.log
[ -f $T/private/allocation_key.json ] || G --mode identifier -- $T/scripts/draw_key.py
G --mode identifier --trace $T/logs/tables.trace -- $T/scripts/provenance.py > $T/logs/provenance.log
G --mode identifier --trace $T/logs/tables.trace -- $T/scripts/feasibility.py > $T/logs/feasibility.log
