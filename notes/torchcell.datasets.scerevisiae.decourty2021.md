---
id: p7a0079sn2muj781jfu1jk8
title: Decourty2021
desc: ''
updated: 1796451578995
created: 1796451578995
---

## 2026.12.05 - Dev store build and L0-L4 verification

Both stores built under slurm (jobs 8424, 8425; `--retire-existing --verify`), 730,139 records each, released rows 730,139 (5,063 target mutants x 154 query screens, 49,563 'NA' cells not released as values). Gene set 5,090, 2 references. Reports written by the gene-interaction family runner (job 8426, `torchcell.verification.runners.run_gene_interaction` restricted to the two stores): 41 checks ok per both stores, 0 failures.

| Level | Rule | Class | Result (both stores) |
|---|---|---|---|
| L0 | structural, reference_structural | gate | 730,139 validated as GeneInteractionExperiment and Reference |
| L1 | count | gate | observed 730,139, expected 730,139 |
| L1 | pair_uniqueness, interaction_order | gate | 730,139 unique records, all 2-gene edge level |
| L1 | provenance_gaps | gate | typed gaps on aerobicity, inchikey, temperature |
| L1 | canonical_gene_names | finding | 15 systematic names not current in the genome |
| L2 | score_finite, released_values | gate | all finite; stored (score, p) multiset equals released Table S3 / S5 cells |
| L2 | p_value_in_unit_interval | gate | no p-values released |
| L3 | reference_zero, reference_environment, signed_unclamped | gate | 332,327 aggravating, 397,812 alleviating, 0 exactly zero |
| L3 | provenance_audit, media, compound identity | gate | 4 quotes verified in paper.md |
| L4 | gene_containment_sgd | gate | 0.997 of 5,090 genes in S288C |
| L4 | current_genome_genes | finding | 15 snoRNA names absent from current genome (snR3, snR33, ...) over 69,161 records; stored as released |

Store size on disk: 2.9 GB each (estimate 3.02 GB).
