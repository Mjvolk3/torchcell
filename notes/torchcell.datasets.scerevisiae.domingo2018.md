---
id: sfvtmi8d3dhvz3gj82fyxed
title: Domingo2018
desc: ''
updated: 1796440188975
created: 1796440188975
---

## 2026.12.04 - Dev store build and L0-L4 verification

Build: slurm job 8408 (`TrnaFitnessDomingo2018Dataset`, `--retire-existing --verify`), 4,176 released rows, 4,176 stored records, 0 held out, 0 withdrawn. Store: `$DATA_ROOT/data/torchcell/trna_fitness_domingo2018`. The CLI reported `no_per_dataset_verifier`; the family runner (`ENVIRONMENT_RESPONSE_DATASETS["trna_fitness_domingo2018"]`, `verify_environment_response_entry`) wrote `preprocess/verification_report.json`: PASS.

| Level | Rule | Result |
| --- | --- | --- |
| L0 | structural | 4176 records validated |
| L1 | count | observed 4176, expected 4176 |
| L1 | pair_uniqueness | 4176 unique records |
| L1 | provenance_gaps | 8352 documented gaps over 4176/4176 records, 0 deferred |
| L2 | value_fidelity, se_nonnegative | 4176 values checked |
| L2 | interval_orientation | 0 of 0 intervals misoriented |
| L2 | uncertainty_sanity | 4176 labeled, none zero dispersion |
| L3 | measurement_type_consistent | `relative_fitness` |
| L3 | reference_zero | reference response 0 for all 4176 |
| L3 | environment_perturbed | all 4176 carry an environmental edit |
| L3 | compound_identity, media_compound_identity, media_membership | ok (1 distinct medium) |
| L1 (finding) | canonical_gene_names | reported, not gated: HSX1 not the genome's current name |
| L1 (finding) | construct_placement_states | reported: 4176 additions composition-only with typed gap |
| L4 (finding) | gene_containment_sgd | reported, not gated: 0 of 1 measured gene is an S288C reference gene (HSX1 is a tRNA locus name) |
| L4 (finding) | current_genome_genes | reported, not gated: HSX1 x8352 absent from current genome |

Genome-reference rules are findings and gate nothing.

## 2026.12.04 - Independent review

Recount from the pinned file (`si/si2.xlsx`, sha256 `2a65f5a1...f75b`, read with openpyxl, not through the loader): `Sheet1` has 4,182 rows, namely 4 legend rows, 1 blank row, 1 header row and 4,176 data rows. Every data row has a `fitness` and an `SE`, all 4,176 `seq` and `id` values are distinct, and exactly one row (the wild type) has an empty `id`. Columns Q to T are empty in every row. The dev store LMDB holds 4,176 entries, the same as `dropped_records.json` (`kept_records` 4176, `dropped_records` 0). Released 4,176, stored 4,176, difference 0.

All five `paper.md` quotes (strain, plasmid, condition, duration, replicates) appear verbatim exactly once in the OCR (sha256 `8b2cff56...495e`). The table-legend quote behind `FITNESS_DEFINITION` and `UNCERTAINTY_TYPE` is legend row 3 of the sheet, verbatim.

What the release carries that the store does not hold (every record is stored; these are columns and legend values with no served field):

| Item | Count | Why not stored |
| --- | --- | --- |
| `reads_IN_1`, `reads_IN_2`, `reads_OUT_11` ... `reads_OUT_23` | 8 columns x 4,176 rows = 33,408 integers | read counts are the inputs `fitness` and `SE` were computed from; no served phenotype field holds a pooled read count; they stay in the pinned file |
| `seq`, `num_vars`, `pos_vars`, `ntd_vars`, `ntd_wt` | 5 columns x 4,176 rows | fully determined by `id` and the wild-type row's `seq`; `audit_rows` proves this for every row at build time |
| legend row 4, the seven culture ODs (`OD_initial=0.015`, `OD_out_11=1.39` ... `OD_out_23=1.14`) | 7 values | per-culture inputs to the generation counts; no served field |

Owner-review items (not rule violations): `MeasurementType.relative_fitness` was defined for Hale 2024 as fitness relative to the pooled population's mean; Domingo's `fitness` is `ln(n_g / n_wt)` relative to the wild-type genotype in the same pool, and `UNITS` states that definition. The gate's G5 named `FitnessPhenotype`; the loader uses `EnvironmentResponsePhenotype` because `FitnessPhenotype` clamps a non-positive value to 0 and 4,111 released values are negative.
