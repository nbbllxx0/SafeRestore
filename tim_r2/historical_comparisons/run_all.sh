#!/usr/bin/env bash
# Repeat this task (Git Bash, from tasks/T10). Historical records only, through the T13 guard.
set -euo pipefail
export P="${P:-/d/TIM R2/venv_tim/Scripts/python.exe}"
export KOLEKTOR_SDD2_ROOT="${KOLEKTOR_SDD2_ROOT:-data/kolektor_sdd2}"
mkdir -p logs out private
bash rerun.sh > logs/rerun.log 2>&1
for s in comparisons ordering radius_check shift_mvtec allocation_check; do
  "$P" -B ../T13/run_guarded.py --mode development --study historical -- $s.py > logs/$s.log 2>&1
done
"$P" -B make_tables.py
cd out/tex
pdflatex -interaction=nonstopmode trial.tex > ../../logs/trial.log 2>&1
rm -f ./*.aux ./*.log
if grep -E "Overfull|^!" ../../logs/trial.log; then echo "a table does not fit"; exit 1; fi
