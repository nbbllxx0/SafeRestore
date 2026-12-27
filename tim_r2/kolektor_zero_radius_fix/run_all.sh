#!/bin/bash
# Run from tasks/T1. Set P to the original-version interpreter for steps 1 and 3 (see env.sh).
set -e; . ./env.sh
run(){ KSDD2_TOLERANCE_RECORDS="$1" EXP_A_OUTPUT="$T1/out/$2" EXP_A_REGENERATED="$3" "$P" code/tim_rr/wp5/exp_a_analysis.py > logs/$(basename $2).log 2>&1; }
KSDD2_TOLERANCE_RECORDS="$T1/out/regenerated_full" "$P" code/tim_rr/wp5/run_ksdd2_tolerance.py > logs/regenerate.log 2>&1   # 1 GPU
"$P" compare_records.py; "$P" build_records.py; "$P" consistency.py                                                                             # 2
run "$SAFERESTORE_ARCHIVE/tim_rr/wp5" analysis_stored 1; run "$T1/out/corrected_records" analysis_corrected 1; run "$T1/out/regenerated_full" analysis_regenerated 1   # 3
"$P" summarise.py; run "$T1/out/corrected_records" env_check/analysis_project_env 1; "$P" extras.py; "$P" final_checks.py; "$P" zero_radius_variants.py; "$P" -m pytest -q tests -p no:cacheprovider
