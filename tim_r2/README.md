# Round 2 Revision Code, Protocols, and Compact Numerical Summaries (`tim_r2`)

This branch (`tim-r2-revision`) archives the code, frozen protocols, unit tests, and compact
numerical summaries produced for the Round 2 revision of *"Qualified Acceptance Decision Rules
for Vision-Based Surface Inspection with Learned Image Enhancement"* (*IEEE Transactions on
Instrumentation and Measurement*, TIM-26-14084).

No dataset imagery, binary model checkpoints (`.pt`), manuscript files, or peer-review
correspondence are redistributed in this repository. Earlier Round 1 retrospective code and
frozen records remain unchanged on branch `tim-rr-resubmission`.

## Contents

- `kolektor_zero_radius_fix/`: Corrected KolektorSDD2 zero-radius dilation and strict off-mask
  denominator implementation, unit tests, and regenerated summary tables.
- `provenance_and_grouping/` & `sealed_id_guard/`: Carinthia-S historical exposure inventory,
  0.98/0.95 thumbnail-correlation grouping, role allocation rule, and read-time access guard.
- `prospective_protocol/`: Frozen Protocol v2 analysis plan, study controller (`code/study.py`),
  configuration, 81-file hash manifest, role manifest, and 112 unit tests.
- `prospective_development/` & `prospective_development_v1_5epoch_stop/`: Development preview
  diagnostics for the initial 5-epoch stop (`117/200` draws) and the amended 10-epoch Protocol v2
  run (`200/200` draws across all five repetitions).
- `prospective_evaluation/`: Locked Carinthia-S qualification and test tables (`main_table.csv`,
  `paired_acceptance.csv`, `qualification.csv`, `test_by_class.csv`, `procedure_comparison.csv`,
  `dependence_sensitivity.csv`, `linked_cases.csv`, `support_095.csv`), table generator, unit
  tests, and independent verification script (`2,457` checks, `0` discrepancies).
- `class_separated_tables/`: Class-separated Carinthia-S Tables III--IV summaries and exact clean
  upper bounds.
- `dependence_sensitivity/`: Historical near-duplicate dependence and survival analyses at 0.98
  and 0.95.
- `threshold_diagnostics/`: Annotated-pixel retention vs. localization component diagnostics and
  threshold/sample-size calculations.
- `paired_jpeg_controls/`: Exploratory paired 2x4 JPEG vs. additive-noise control scripts and
  compact summaries.
- `historical_comparisons/`: Historical procedure comparison, KolektorSDD2 ordering traces, and
  MVTec development summaries.
- `figure4_tolerance_plot/`: Plotting script and numerical inputs for the regenerated Fig. 4
  KolektorSDD2 tolerance comparison (data figure only).
