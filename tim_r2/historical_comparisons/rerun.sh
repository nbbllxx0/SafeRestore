#!/usr/bin/env bash
# Rerun the authors' analyses on the stored records, in the guarded private copy (Git Bash, from tasks/T10).
# The copied result files are deleted first, so a failed rerun cannot pass as a match; the submitted ones stay in the authors' folder and are compared later.
set -uo pipefail
P="${P:-/d/TIM R2/venv_tim/Scripts/python.exe}"
export KOLEKTOR_SDD2_ROOT="${KOLEKTOR_SDD2_ROOT:-data/kolektor_sdd2}"
R="private/project/tim_rr"
G() { d=$1; shift; "$P" -B ../T13/run_guarded.py --mode development --study historical --cwd "$R/$d" -- "$@"; }
[ -d private/project ] || "$P" -B ../T13/tools/make_guarded_copy.py private/project
rm -f $R/wp2/{grid,sweep}_seed_*.csv $R/wp3/{records_comparison,montecarlo_results}.json $R/wp6/mvtec/power_preview_seed403*.json
for d in carinthia_s kolektor_sdd2; do
  G wp2 run_grid.py --mode sweep --domain $d > logs/rerun_sweep_$d.log 2>&1 &
  G wp2 run_grid.py --mode grid --domain $d > logs/rerun_grid_$d.log 2>&1 &
done
(G wp3 compare_records.py > logs/rerun_procedures.log 2>&1; G wp3 montecarlo.py --reps 10000 > logs/rerun_resampling.log 2>&1) &
(G wp6/mvtec power_preview.py --seed 403 > logs/rerun_mvtec_shallow.log 2>&1
 G wp6/mvtec power_preview.py --seed 403 --tag _u4 > logs/rerun_mvtec_deep.log 2>&1) &
wait
for f in $R/wp2/{grid,sweep}_seed_{carinthia_s,kolektor_sdd2}.csv $R/wp3/{records_comparison,montecarlo_results}.json $R/wp6/mvtec/power_preview_seed403{,_u4}.json; do
  [ -s "$f" ] || { echo "missing: $f"; exit 1; }
done
echo "all eight result files recomputed"
