"""Write configuration.json: all settings of the analysis plan, the planned cells, the code digests, the environment."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "code"))
from common import cell_name, cells_of, environment_now, sha256_file  # noqa: E402

PLAN_SHA256 = "987e368481ab8e81c8618951556cc0132c6431f904138d2a9c46a7ac382c2561"
RESTORATIONS = ["bilinear", "bicubic", "smooth_bicubic", "unsharp_bicubic", "learned"]
NATIVE = ["smooth_bicubic", "unsharp_bicubic", "learned"]
GUARD = ("run_guarded.py", "guard/carinthia_guard.py", "guard/guard_protocol.py", "guard/file_locks.py",
         "guard/sitecustomize.py", "guard/compiled_libraries.json", "guard/grouping_program.py")
SETTINGS = {
    "device": "cuda",
    "repetitions": [601, 603, 609, 621, 623],
    "primary": {"arm": "degraded", "repetition": 1, "target": 0.15, "rule": "portfolio_fixed_sequence"},
    "targets": [0.15, 0.10],
    "delta": 0.10,
    "recall_floor": 0.25,
    "activation_limit": 0.002,
    "min_accepted": 15,
    "min_accepted_defective": 15,
    "working_size": 256,
    "batch_size": 8,
    "target_pixel_rate": 0.001,
    "detector": {"family": "tiny_unet", "base": 16, "epochs": 10},
    "restorer": {"family": "compact", "channels": 32, "blocks": 6, "epochs": 10},
    "degradation": {"key": "r2study:eval", "evaluation_split": "eval", "training_split": "train",
                    "levels": [["mild", 0.6, 0.010], ["moderate", 1.2, 0.025], ["severe", 2.0, 0.045]]},
    "arms": {
        "degraded": {"actions": ["raw_nearest", *RESTORATIONS],
                     "pools": {"restoration_pool": RESTORATIONS, "action_pool": ["raw_nearest", *RESTORATIONS]}},
        "native": {"actions": ["raw_nearest", *NATIVE],
                   "pools": {"restoration_pool": NATIVE, "action_pool": ["raw_nearest", *NATIVE]}}},
    "rules": ["portfolio_fixed_sequence", "tuning_selected", "portfolio_fallback", "acquired", "learned", "restoration_pool"],
    "references": {"acquired_without_gate": "raw_nearest", "learned_without_gate": "learned"},
    "fallback_gates": 5,
    "preview": {"draws": 200, "seed": 20260116, "required": 180,
                "units": {"tuning": {"3": 351, "6": 1}, "preview_source": {"3": 833, "6": 3}}},
    "role_images": {"training": 1788, "checkpoint_selection": 254, "score_fitting": 406, "tuning": 352, "preview_source": 404,
                    "eligible_qualification": 837, "eligible_test": 391, "quarantined": 92},
    "role_representatives": {"eligible_qualification": 836, "eligible_test": 390},
    "claims": {"one_sided_test_level": 0.05, "paired_interval": 0.95, "cell_limits": 0.975, "test": "exact two-sided binomial"},
    "approval": {
        "protocol_approved": {
            "accepts": {
                "clean_items": "The test set holds no class-6 image and the qualification set holds four. The study gives no evidence on clean images.",
                "minimum_sizes": "Minima of 700 eligible components, 500 qualification and 200 test representatives (found: 1,226, 836 and 390).",
                "go_criterion": "Stop unless the designated portfolio qualifies in at least 180 of 200 preview draws.",
                "claim_rule": "A gain needs both rules qualified, a lower interval limit above 0 and p below 0.05. Without two qualified rules nothing is inferred.",
                "stop_is_final": "A stop or an unfavourable result is reported as it is. No second allocation, no extension, no replaced comparator."},
            "answers": {
                "earlier_partitions_use": "Were models trained or evaluated on the first two Carinthia-S partitions, and which outcomes were seen?",
                "earlier_partitions_reason": "Why was each of the two earlier partitions replaced?",
                "visible_outcomes": "Which outcomes were visible when 0.25, 0.002, 0.15, 0.10, the 15/15 minima, the eight policies and the network settings were chosen?",
                "benchmark_influence": "Did knowledge of the companion benchmark influence the dataset, the degradation, the endpoints or the limits?",
                "benchmark_non_use": "Is it still true for this study that no fitted model, operating point, split or number of the benchmark entered it?"}},
        "qualification_open": {
            "accepts": {
                "go": "The preview reached the required frequency, and the fitted files are the ones to be qualified.",
                "one_opening": "Qualification and test are opened once each, and every planned cell is reported."},
            "answers": {}}},
}
PATHS = {"development": "../T4_gpt/study", "evaluation": "../T5_gpt/study", "components": "../T2/grouping/components.csv",
         "protocol": {"t2_role_manifest": "../T2_gpt/role_manifest.json", "links": "../T2/grouping/links.csv",
                      "components": "../T2/grouping/components.csv", "feasibility": "../T2_gpt/feasibility.md",
                      "role_manifest": "role_manifest.json", "protocol": "PROTOCOL.md", "analysis_plan": "ANALYSIS_PLAN.md"}}


def evaluation_plan(settings):
    """Names of all planned cells and the further columns of the two observation tables."""
    policies = {arm: sorted([*spec["actions"], *spec["pools"]]) for arm, spec in settings["arms"].items()}
    main = [cell_name(*cell, rule) for cell in cells_of(settings) for rule in settings["rules"]]
    references = [cell_name(arm, r, name) for arm in settings["arms"] for r in range(1, len(settings["repetitions"]) + 1)
                  for name in settings["references"]]
    return {"qualification": {"cells": [cell_name(arm, r, t, p) for arm, r, t in cells_of(settings) for p in policies[arm]],
                              "columns": ["positive", "score", "action"]},
            "test": {"cells": main + [cell_name("s95", c) for c in main] + references, "references": references,
                     "columns": ["positive", "action"]}}


def configuration(settings, paths, frozen_files, manifest_files):
    return {"study": "prospective Carinthia-S study", "settings": settings, "evaluation": evaluation_plan(settings),
            "paths": paths, "frozen_files": frozen_files, "manifest_files": sorted(manifest_files), "environment": environment_now()}


# Evidence and inputs that the private manifest lists beside the frozen files, the tests and the tools.
EVIDENCE = ["PROTOCOL.md", "ANALYSIS_PLAN.md", "configuration.json", "role_manifest.json", "private/components_095.json",
            "out/role_counts.csv", "out/historical_checks.json", "out/design_numbers.json", "out/interval_coverage.csv",
            "out/planning_draws.csv", "out/planning_comparison.csv", "private/planning/records_degraded.csv",
            "private/planning/records_native.csv", "out/test_summary.json", "../T2/grouping/links.csv.guard.json",
            "../T2/grouping/components.csv.guard.json", "../T2_gpt/ALLOCATION_RULE.md", "../T2_gpt/private/allocation_key.json",
            "../T2_gpt/exposure_table.csv", "../T2_gpt/quarantine.csv", "../T2_gpt/components.csv",
            "../T13/private/reserved.json", "../T13/private/inventory.json"]


def manifest_files(frozen):
    own = [p.relative_to(HERE).as_posix() for folder in ("tests", "tools") for p in (HERE / folder).glob("*.py")]
    return sorted({*EVIDENCE, *PATHS["protocol"].values(), *frozen, *own})


def code_files():
    return sorted((HERE / "code").rglob("*.py"))


def main():
    plan = HERE / "ANALYSIS_PLAN.md"
    if sha256_file(plan) != PLAN_SHA256:
        sys.exit("STOP: the analysis plan is not the frozen one")
    key = json.loads((HERE.parent / "T2_gpt" / "private" / "allocation_key.json").read_text(encoding="utf-8"))["key"]
    components = json.loads((HERE / "private" / "components_095.json").read_text(encoding="utf-8"))
    settings = {**SETTINGS, "representative": {"key": key, "purpose": "representative"},
                "sensitivity": {"threshold": "0.95", "components": components,
                                "minimum": {"eligible_qualification": 200, "eligible_test": 100}}}
    frozen = {p.relative_to(HERE).as_posix(): sha256_file(p) for p in [plan, *code_files()]}
    frozen.update({f"../T13/{name}": sha256_file(HERE.parent / "T13" / name) for name in GUARD})
    (HERE / "configuration.json").write_text(json.dumps(configuration(settings, PATHS, frozen, manifest_files(frozen)), indent=1), encoding="utf-8")
    plan = evaluation_plan(settings)
    print("qualification cells", len(plan["qualification"]["cells"]), "test cells", len(plan["test"]["cells"]))


if __name__ == "__main__":
    main()
