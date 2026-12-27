"""Part 1: partitions, pilot, historical roles and saved outputs, by identifier only. Identifier mode.

Of a record table only the identifier column is read (guard function record_identifiers). No outcome, image or
mask is opened. Writes role_history.csv, exposure_table.csv, out/record_files.csv and out/provenance_counts.csv.
"""
import csv
import hashlib
import json
from pathlib import Path

import carinthia_guard

HERE = Path(__file__).resolve().parents[1]
REMOTE = Path(r".")
CODE = REMOTE / "SafeRestore"
guard = carinthia_guard.active()
label, reserved = guard.inventory, set(guard.reserved)
bare = carinthia_guard.bare_identifier


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)
    guard.note_table(path)


# ---------------------------------------------------------------- partitions and pilot
role = {}
for v in (1, 3, 4):
    records = json.loads((CODE / "splits" / f"carinthia_s_v{v}.json").read_text(encoding="utf-8"))["records"]
    role[v] = {bare(r["sample_id"]): r["split"] for r in records}
    assert len(records) == len(role[v]) and set(role[v]) == set(label)
pilot = {}
pilot_file = json.loads((REMOTE / "inputs" / "pilot_splits.json").read_text(encoding="utf-8"))
for section, name in (("pool_files", "pilot pool"), ("test_files", "pilot test")):
    for names in pilot_file[section].values():
        for n in names:
            assert bare(n) not in pilot
            pilot[bare(n)] = name


def is_tuning(i):  # scripts/run_reported_analysis.py:60-76, key of the published analysis
    return int.from_bytes(hashlib.sha256(f"v4tunecert:{i}".encode()).digest()[:8], "big") % 10 < 3


sub = {i: ("tuning" if is_tuning(i) else "hold-out") if role[4][i] == "calibration" else "" for i in label}
ROLES = ("train", "detector_val", "calibration", "test", "shift_test")
members = {k: {i for i in label if role[4][i] == k} for k in ROLES}
members["tuning"] = {i for i in label if sub[i] == "tuning"}
members["hold-out"] = {i for i in label if sub[i] == "hold-out"}
assert reserved == {i for i in label if all(role[v][i] == "train" for v in role) and i not in pilot}

# ---------------------------------------------------------------- saved per-image outputs
KINDS = [("published models, degraded inputs", "experiments/v4_carinthia_primary_trainseed*/*_records.csv"),
         ("published models, inputs without added degradation", "tim_rr/wp5/native_carinthia_s_seed*/*_records.csv"),
         ("published models, other degradations", "tim_rr/wp5/family_shift/carinthia_seed*_records.csv"),
         ("inpainted clean copies", "experiments/v4_clean_proxy_sensitivity_seed*/proxy_clean_decisions.csv"),
         ("figure source", "paper/figure_sources/fig_severity_behavior_source.csv"),
         ("figure source", "paper/figure_sources/fig_domain_shift_source.csv"),
         ("figure source", "paper/figure_sources/fig_qualitative_cases_source.csv")]
# fig_study_design_source.csv is left out: most of its rows hold counts and no identifier.
named, files = {}, []
for kind, pattern in KINDS:
    for path in sorted(CODE.glob(pattern)):
        ids = guard.record_identifiers(
            path, id_column="source_sample_id" if path.name == "proxy_clean_decisions.csv" else "sample_id")
        assert ids <= set(label)
        matching = [k for k, m in members.items() if ids == m]
        inside = [k for k in ROLES if ids & members[k]]
        files.append([path.relative_to(CODE).as_posix(), kind, len(ids),
                      " + ".join(matching) or "part of " + " + ".join(inside),
                      len(ids & reserved), len(ids & members["train"])])
        for i in ids:
            named.setdefault(i, set()).add(kind)
write(HERE / "out" / "record_files.csv",
      ["file", "kind", "images", "reported_role", "reserved_images", "images_of_the_reported_training_role"], files)
assert not reserved & set(named)

# ---------------------------------------------------------------- one row per image
write(HERE / "role_history.csv",
      ["sample_id", "label", "reserved", "partition_1", "partition_3", "partition_4_reported", "qualification_part",
       "pilot", "training_assignments_before_reported", "in_training_role_of_published_models", "saved_outputs"],
      [[i, label[i], int(i in reserved), role[1][i], role[3][i], role[4][i], sub[i], pilot.get(i, ""),
        sum(role[v][i] == "train" for v in (1, 3)), int(role[4][i] == "train"), "; ".join(sorted(named.get(i, ())))]
       for i in sorted(label)])

# ---------------------------------------------------------------- overlap of roles between partitions
rows = []
for name in ("detector_val", "calibration", "tuning", "hold-out", "test", "shift_test"):
    m = members[name]
    a, b = ({i for i in m if role[v][i] == "train"} for v in (1, 3))
    other = {i for i in m if any(role[v][i] not in ("train", role[4][i]) for v in (1, 3))}
    rows.append([name, len(m), len(a), len(b), len(a & b), len(a | b), len(other)])
write(HERE / "out" / "provenance_counts.csv",
      ["reported_role", "images", "training_in_partition_1", "training_in_partition_3", "training_in_both",
       "training_in_either", "in_another_evaluated_role_before"], rows)

# ---------------------------------------------------------------- exposure table
DOC, NON, OPEN = "documented exposure", "author-confirmed non-use", "unresolved dependence"
sets = {"all": set(label), "v1": {i for i in label if role[1][i] == "train"},
        "v3": {i for i in label if role[3][i] == "train"}, "v4": members["train"], "pilot": set(pilot),
        "saved": set(named), "reserved": reserved, "qualification": members["calibration"], "none": set()}
EVALUATION = "input/prior/2026-12-26-tim-26-14084-major-revision-evaluation.md, section 2"
LINKS = [
 ("published detectors and restorers", "training population", "v4", DOC,
  "All images of the reported training role were passed five times through each detector and restorer.",
  "scripts/run_dataset_pipeline.py:126,160 (role 'train'); src/saferestore/sampling.py:23-24 (no resampling on "
  "Carinthia-S); out/training_passes.csv",
  "The published models may not be used to score reserved images."),
 ("second model family (attention detector, U-Net restorer)", "training population", "v4", DOC,
  "The launcher trains this family on the same partition. A summary exists; weights and per-image records are not in "
  "the archive.",
  "scripts/run_v4_confirmatory.py; experiments/v4_reported_analysis_attn/summary.json",
  "Rests on the launcher and the summary only."),
 ("first partition", "training assignment", "v1", OPEN,
  "The assignment is on file. No model, record or log shows whether it was used.",
  "splits/carinthia_s_v1.json; scripts/prepare_splits.py:195-214",
  "Authors to state actual use and visible outcomes."),
 ("second partition", "training assignment", "v3", OPEN,
  "The assignment is on file. Left-over settings of a third protocol round, and a remark on a figure example that is "
  "no longer in the test role, show that work was done with it, but not which outcomes were seen.",
  "splits/carinthia_s_v3.json; scripts/run_reported_analysis.py:65; src/saferestore/degradation_schedule.py:25-27; "
  "scripts/make_study_design_figure.py:42",
  "Authors to state actual use and visible outcomes."),
 ("choice of the reported partition", "design choice", "all", OPEN,
  "Two partitions preceded it. The reason for replacing them is not on file.",
  "scripts/prepare_splits.py:195-214; the three partition files", "Authors to give the reason."),
 ("companion benchmark", "evaluation of fixed methods on the image inventory", "all", DOC,
  "The authors state that it evaluated every image and reported aggregates. Its per-image outcomes are not in the "
  "archive.",
  "input/manuscript/sections/02_related_work.tex, relationship to prior work (same inventory); " + EVALUATION
  + " (all 4,591 images)", "Covers every reserved image."),
 ("companion benchmark: fitted model, operating point, split, numerical result",
  "input to fitting, thresholds or qualification", "all", NON,
  "The submitted paper states that none of these entered.",
  "input/manuscript/sections/02_related_work.tex, relationship to prior work; README.md, section Related work",
  "A statement of the authors. Files cannot verify it, and it has not been renewed for the new study."),
 ("companion benchmark: knowledge of its results", "choice of dataset, degradation, endpoints and limits", "all", OPEN,
  "The same authors ran both studies. The statement above does not cover this.", "no record", "Authors to state."),
 ("segmentation pilot of October", "development and test images", "pilot", DOC,
  "All its images are outside the reserved set. 225 of them would otherwise have belonged to it.",
  "inputs/pilot_splits.json; tasks/T13/out/reconstruction.json", "Excluded from the reserved set."),
 ("saved per-image outputs of all Carinthia-S analyses", "evaluation", "saved", DOC,
  "The files cover the four reported non-training roles and no other image.",
  "out/record_files.csv", "No output on a reserved image is in the archive."),
 ("recall floor 0.25, activation limit 0.002, targets 0.15, delta 0.10, minimum evidence 15/15, eight policies",
  "design choice kept in the new study", "all", OPEN,
  "The paper says they were fixed in the earlier protocol. The pipeline still carries other defaults (recall floor "
  "0.50, evidence-loss target 0.25), and the analysis script still names an earlier set of runs.",
  "input/manuscript/sections/03_problem.tex:145-148; scripts/run_dataset_pipeline.py:55-57; "
  "scripts/run_reported_analysis.py, default folder",
  "Authors to state which outcomes were visible when the values were set."),
 ("network sizes, epochs and six score features on Carinthia-S", "design choice kept in the new study", "all", OPEN,
  "No record of alternatives or of the reason.", "scripts/run_dataset_pipeline.py:44-53", "Authors to state."),
 ("order of the candidate gates by predicted margin", "design choice kept in the new study", "qualification", DOC,
  "Adopted after the ascending order had qualified no portfolio on the same hold-out images.",
  "input/manuscript/tables/tab_provenance.tex; tim_rr/wp1/ordering_variants.py:1-10", "Already in Table II."),
 ("smoothed rates in that order", "design choice kept in the new study", "none", DOC,
  "Adopted with KolektorSDD2 hold-out outcomes visible.", "input/manuscript/tables/tab_provenance.tex",
  "Already in Table II. No Carinthia-S image concerned."),
 ("tuning-selected single policy as main comparator", "comparator selection", "saved", DOC,
  "Chosen for the new study after its historical hold-out and test results, including reversals at two targets, "
  "were known.", "revision plan, entries E.1 and R3.4", "Chosen before any reserved outcome exists."),
 ("size and targets of the new study", "design choice", "saved", DOC,
  "Set after resampling the saved records of the published models.", EVALUATION, "Uses non-reserved outcomes only."),
 ("grouping, quarantine and role sizes of the new study", "design choice", "reserved", DOC,
  "Depend on pixels and class labels of the reserved images. No outcome was computed.",
  "feasibility.md", "Rules out a claim of full independence from the reserved images."),
]
write(HERE / "exposure_table.csv",
      ["source", "link", "classification", "images_concerned", "reserved_images_concerned", "finding", "evidence",
       "limit_or_open_point"],
      [[s, l, c, len(sets[k]), len(sets[k] & reserved), f, e, o] for s, l, k, c, f, e, o in LINKS])

print("roles", {k: len(m) for k, m in members.items()}, "pilot", len(pilot), "saved", len(named), "files", len(files))
for r in rows:
    print(*r)
for c in (DOC, NON, OPEN):
    print(c, sum(x[3] == c for x in LINKS))
