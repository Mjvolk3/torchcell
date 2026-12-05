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
