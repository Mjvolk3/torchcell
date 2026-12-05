---
id: jo4622md93pdothrxt3xpm3
title: Mavor2016
desc: ''
updated: 1796458110700
created: 1796458110700
---

## 2026.12.05 - Dev build and verification (DmsUbiquitinMavor2016Dataset)

Build: slurm job 8462, 7,007 records (released 7,980 matrix cells, 973 `--` cells with no fitness value; DMSO 1,449, caffeine 1,405, DTT 1,401, HU 1,389, MG132 1,363). Store: `data/torchcell/dms_ubiquitin_mavor2016`, about 0.029 GB. Family runner `dms_ubiquitin_mavor2016` (`ENVIRONMENT_RESPONSE_DATASETS`): PASS.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 7007 records validated |
| L1 | count | observed 7007, expected 7007 |
| L1 | pair_uniqueness | 7007 unique (study, strain, condition) |
| L1 | provenance_gaps | 34,901 documented gaps over 7007 records |
| L2 | value_fidelity | 7007 values checked |
| L2 | se_nonnegative, interval_orientation, uncertainty_sanity | 0 values, none violating |
| L3 | measurement_type_consistent | relative_fitness |
| L3 | reference_zero | reference response 0 for all 7007 |
| L3 | environment_perturbed | 7007 of 7007 |
| L3 | compound_identity, media_compound_identity, media_membership | pass |
| L1 | canonical_gene_names (finding) | 1 systematic name not the genome's current name |
| L4 | gene_containment_sgd (finding) | 0 of 1 measured genes S288C reference (the plasmid-borne `ubiquitin`) |
| L4 | current_genome_genes (finding) | ubiquitin x7007 absent from the current genome |

The genome-reference rows are findings, reported and never gated.
