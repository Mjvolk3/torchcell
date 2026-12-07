---
id: e6valr1yx96oabws503e8hy
title: Bennett2001
desc: ''
updated: 1796607093945
created: 1796607093945
---

## 2026.12.06 - Dev store build and verification

Store: `$DATA_ROOT/data/torchcell/dna_damage_sensitivity_bennett2001` (slurm job 8628, `--retire-existing --verify`). Released: 138 rows x 6 agent columns of Web Table A. Stored: 828 `DnaDamageSensitivityBennett2001Dataset` records. Not stored: 276 G2/M checkpoint cells (counted in `preprocess/dropped_records.json`). Gene set 138, experiment references 6. Report: `preprocess/verification_report.json` (family runner `verify_environment_response_entry`; the dataset module has no own verifier).

| Level | Rule | Class | Result | Detail |
| --- | --- | --- | --- | --- |
| L0 | `structural` | gate | ok | 828 records validated |
| L1 | `count` | gate | ok | observed 828, expected 828 |
| L1 | `pair_uniqueness` | gate | ok | 828 unique (study, strain, condition) records |
| L1 | `provenance_gaps` | gate | ok | 4140 documented gaps over 828/828 records |
| L2 | `value_fidelity` | gate | ok | 820 values checked |
| L2 | `se_nonnegative`, `interval_orientation`, `uncertainty_sanity` | gate | ok | 0 uncertainties or intervals released |
| L3 | `measurement_type_consistent` | gate | ok | single type: ordinal |
| L3 | `reference_zero` | gate | ok | reference response 0 for all 828 |
| L3 | `environment_perturbed` | gate | ok | 828 experiments carry an environmental edit |
| L3 | `compound_identity` | gate | ok | 552 references identified; 138 typed gaps (1 compound) |
| L3 | `media_compound_identity`, `media_membership` | gate | ok | 1656 identified, 0 gaps; 828 on a shared medium |
| L1 | `canonical_gene_names` | report | finding | 114 systematic names not current; 112 common names resolve to another gene |
| L4 | `gene_containment_sgd` | report | finding | 0.174 of 138 measured genes are S288C reference genes |
| L4 | `current_genome_genes` | report | finding | 114 names absent from the current genome over 684 records |
