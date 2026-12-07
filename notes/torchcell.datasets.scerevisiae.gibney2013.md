---
id: x9nreadyxjmedpw66qpbdqz
title: Gibney2013
desc: ''
updated: 1796684856571
created: 1796684856571
---

## 2026.12.07 - Dev store build and L0-L4 verification

Build: slurm job 8713 (`HeatShockSurvivalGibney2013Dataset`, `--retire-existing --verify`), 14 s. Verification: family runner (`verify_environment_response_entry`, job 8714), report at `$DATA_ROOT/data/torchcell/heat_shock_survival_gibney2013/preprocess/verification_report.json`. Verdict: PASS.

Counts: Datasets S1 + S2 release 3,875 + 3,910 = 7,785 rows; 7,217 stored (one per row with a stated Death Rate); 568 rows state `n/a` and are held out (typed reason `death_rate_not_released`, listed in `preprocess/dropped_records.json`). Gene set 3,684; 2 experiment references. Dev store 29 MB.

| Level | Rule | Result | Class |
|---|---|---|---|
| L0 | structural | 7217 records validated | gate |
| L1 | count | observed 7217, expected 7217 | gate |
| L1 | pair_uniqueness | 7217 unique (study, strain, condition) | gate |
| L1 | provenance_gaps | 36085 documented gaps; deferred: barcode, downtag_barcode | gate |
| L2 | value_fidelity | 7217 values checked | gate |
| L2 | se_nonnegative / interval_orientation / uncertainty_sanity | 0 uncertainties released, none violated | gate |
| L3 | measurement_type_consistent | single type `relative_fitness` | gate |
| L3 | reference_zero | reference response 0 for all 7217 | gate |
| L3 | environment_perturbed | 7217 carry no environmental edit, as declared | gate |
| L3 | compound_identity, media_compound_identity, media_membership | 50519 media compound refs with structure identifier; 7217 on one shared MEDIA_LIBRARY medium | gate |
| L1 | canonical_gene_names | 1 gene with conflicting spellings (2 records); 48 systematic names not current; 44 common names resolve elsewhere | finding |
| L4 | gene_containment_sgd | 0.987 of 3684 genes are S288C reference genes (>= 0.9) | finding |
| L4 | current_genome_genes | 48 systematic names absent from the current genome over 97 records | finding |

Genome-reference rows are findings, reported and never gated; the released names are stored as released.
