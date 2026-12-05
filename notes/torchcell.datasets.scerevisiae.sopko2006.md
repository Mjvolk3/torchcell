---
id: 4tsaia061segr14euctpftg
title: Sopko2006
desc: ''
updated: 1796465781344
created: 1796465781344
---

## 2026.12.05 - Dev store build and L0-L4 verification

Build: slurm job 8505, `OverexpressionToxicitySopko2006Dataset`, 1537 records stored from 1537 released score rows (Table S6 769 + Table S9 768). Counted and not stored: Table S7 184 rows, Table S8 120 rows (release ledger). Gene set 768, references 1. Estimated store size 0.0127 GB.

Verification: family runner `verify_environment_response_entry` (job 8507), report at `$DATA_ROOT/data/torchcell/overexpression_toxicity_sopko2006/preprocess/verification_report.json`. The build CLI reported no per-dataset verifier, so the family runner was run for this entry alone.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | 1537 records validated |
| L1 | count | gate | observed 1537, expected 1537 |
| L1 | pair_uniqueness | gate | 1537 unique (study, strain, condition) |
| L1 | provenance_gaps | gate | 6148 documented gaps over 1537/1537 records |
| L2 | value_fidelity | gate | 1537 values checked |
| L2 | se_nonnegative, interval_orientation, uncertainty_sanity | gate | 0 values (no uncertainty released) |
| L3 | measurement_type_consistent | gate | single type `ordinal` |
| L3 | reference_zero | gate | all references `no_change` |
| L3 | environment_perturbed, compound_identity, media_compound_identity, media_membership | gate | pass |
| L1 | canonical_gene_names | finding | 768 systematic names; 3 common names unplaced |
| L1 | construct_placement_states | finding | 1537 composition-only with typed gap |
| L4 | gene_containment_sgd | finding | 1.000 of 768 in S288C |
| L4 | current_genome_genes | finding | all 768 current |

Genome-reference rules are findings and gate nothing.
