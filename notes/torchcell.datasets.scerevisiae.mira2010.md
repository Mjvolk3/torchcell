---
id: 4ic9aynz4vocq0un2qvesag
title: Mira2010
desc: ''
updated: 1796453732120
created: 1796453732120
---

## 2026.12.05 - Dev store build and L0-L4 verification

Store: `/scratch/projects/torchcell-scratch/data/torchcell/env_chemgen_mira2010` (slurm job 8449, `--retire-existing --verify`). Released rows in Table S1: 636; stored records: 636 (629 graded, 7 ungraded; 625 distinct strains, 11 duplicate-token rows stored as released). Nothing held out. Report: `preprocess/verification_report.json` (family runner `env_chemgen_mira2010`, job 8450). Estimated size 0.008 GB.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 636 records validated |
| L1 | count | observed 636, expected 636 |
| L1 | pair_uniqueness | 11 duplicates declared by the loader, 625 unique triples |
| L1 | provenance_gaps | 1915 documented gaps over 636/636 records |
| L2 | value_fidelity | 629 values checked |
| L2 | se_nonnegative, interval_orientation, uncertainty_sanity | 0 values (ordinal, no uncertainty) |
| L3 | measurement_type_consistent | single type `ordinal` |
| L3 | reference_zero | reference response 0 for all 636 |
| L3 | environment_perturbed | all 636 carry an environmental edit |
| L3 | compound_identity, media_compound_identity, media_membership | pass |
| L1 (finding) | canonical_gene_names | 545 systematic names not current, 544 common names resolve elsewhere; reported, not gated |
| L4 (finding) | gene_containment_sgd | 0.128 of 625 genes are S288C reference genes; reported, not gated |
| L4 (finding) | current_genome_genes | 545 names absent from current genome over 555 records; reported, not gated |
