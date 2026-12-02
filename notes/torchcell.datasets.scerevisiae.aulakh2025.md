---
id: ezk9liyhfj2dgof4r2i6tfr
title: Aulakh2025
desc: ''
updated: 1796243287209
created: 1796243287209
---

## 2026.12.02 - Dev build and L0-L4 verification

Both stores built under slurm (jobs 8292 fitness, 8293 effect) with `--retire-existing --verify`; 80833 released ST_15 rows, 80833 stored records per store, no difference (0 blank rows).

| Level | Rule | Result (both stores) |
|---|---|---|
| L0 | structural | 80833 records validated |
| L1 | count | observed 80833, expected 80833 |
| L1 | pair_uniqueness | 80833 unique (study, strain, condition) |
| L1 | provenance_gaps | 95054 documented gaps; deferred field inchikey |
| L2 | value_fidelity | 80833 values checked |
| L2 | uncertainty_sanity | 0 labeled uncertainties; 80833 records report n_samples >= 2 with no uncertainty |
| L3 | measurement_type_consistent | log2_ratio (fitness) / differential_fitness (effect) |
| L3 | reference_zero | reference response 0 for all 80833 |
| L3 | media_membership | 4759 on shared MEDIA_LIBRARY medium, 76074 on a derived medium (17 media) |
| L1 | canonical_gene_names | finding (reported, not gated): 66 systematic names not current; 54 common names resolve elsewhere |
| L4 | gene_containment_sgd | ok: 0.986 of 4759 genes in S288C |
| L4 | current_genome_genes | finding (reported, not gated): 66 names absent from current genome over 1122 records |

Reports: `/scratch/projects/torchcell-scratch/data/torchcell/env_metal_depletion_fitness_aulakh2025/preprocess/verification_report.json` and `.../env_metal_depletion_effect_aulakh2025/preprocess/verification_report.json`.
