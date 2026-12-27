#!/usr/bin/env bash
# Rebuild everything of this task (Git Bash, from this folder).
# code/ is the output of ../T13/tools/make_guarded_copy.py, without model files and images.
set -euo pipefail
P="${P:-python}"
G() { "$P" ../T13/run_guarded.py --mode development --study historical "$@"; }
rm -f logs/class_counts.trace
G --trace logs/class_counts.trace -- class_counts.py > logs/class_counts.log 2>&1
G -- diff_stored.py > logs/diff_stored.log 2>&1
"$P" make_tables.py
cd out/tex
for t in trial_main trial_supp; do
  pdflatex -interaction=nonstopmode "$t.tex" > "../../logs/$t.log"
done
rm -f ./*.aux ./*.log
if grep -E "Overfull|too large|^!" ../../logs/trial_*.log; then echo "a table does not fit"; exit 1; fi
if grep FAIL ../../logs/class_counts.log; then exit 1; fi
