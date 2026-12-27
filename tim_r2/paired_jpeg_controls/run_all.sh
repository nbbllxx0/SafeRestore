#!/usr/bin/env bash
# Repeat this task (Git Bash, from tasks/T9). Every step that touches Carinthia-S runs through the T13 guard.
set -euo pipefail
P="${P:-/d/TIM R2/venv_tim/Scripts/python.exe}"
# asked for by the copied library, not read here
export KOLEKTOR_SDD2_ROOT="${KOLEKTOR_SDD2_ROOT:-data/kolektor_sdd2}"
G() { "$P" -B ../T13/run_guarded.py --mode development --study historical -- "$@"; }
mkdir -p out logs private records
[ -d private/project ] || "$P" -B ../T13/tools/make_guarded_copy.py private/project
G reconcile.py > logs/reconcile.log 2>&1
G reconcile.py submitted > logs/reconcile_submitted.log 2>&1
# The acceptance statement asks for a match before the paired analysis. Without one, stop here unless the caller chooses
# to go on; the paired results are then conditional on the recomputed records.
if ! grep -q '"reconciled": true' logs/reconcile.log; then
  echo "The original results do not reconcile exactly (out/reconciliation_summary.json)."
  [ "${CONTINUE_UNRECONCILED:-0}" = 1 ] || { echo "Stopped. CONTINUE_UNRECONCILED=1 runs the conditional analysis."; exit 3; }
fi
G mismatch.py > logs/mismatch.log
G probe_settings.py > logs/probe_settings.log 2>&1
G probe_arithmetic.py > logs/probe_arithmetic.log 2>&1
G paired.py > logs/paired.log 2>&1
G contrasts.py > logs/contrasts.log
G sensitivity.py > logs/sensitivity.log 2>&1
for s in channels_last no_cudnn; do G reconcile.py $s > logs/reconcile_$s.log 2>&1; done
G submitted_beside.py > logs/submitted_beside.log 2>&1
"$P" -B headline.py > logs/headline.log
"$P" -B headline_sets.py > logs/headline_sets.log
# library_versions.py (synthetic images, untrained networks): save once in a throw-away environment with torch
# 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.4.3 and pillow 12.1.1, once here, then compare.
# jpeg_versions.py (synthetic images only): run once per Pillow version, 13.0.0 and 12.1.1, the second in a
# throw-away environment, then compare the two saved files.
"$P" -B quoted.py > logs/quoted.log
cp out/paired_shift.csv out/shift_contrasts.csv out/reconciliation.csv .  # the place the task names
