---
id: t3gu8s51j5hfhivuaaa02vq
title: Reyes2011
desc: ''
updated: 1796691067532
created: 1796691067532
---

## 2026.12.07 - Dev store build and verification (ButanolLibraryEnrichmentReyes2011Dataset)

Build: slurm job 8796, 27 s, 63716 records stored (63716 released rows), gene set 4060, 1 reference. Store 253 MB at `/scratch/projects/torchcell-scratch/data/torchcell/butanol_library_enrichment_reyes2011`. Verdict: PASS, 3 genome findings reported, not gated.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | 63716 records validated |
| L1 | count | gate | observed 63716, expected 63716 |
| L1 | pair_uniqueness | gate | 63716 unique (study, strain, condition) |
| L1 | provenance_gaps | gate | 286414 documented gaps over 63716/63716 records |
| L1 | canonical_gene_names | finding | 0 conflicting spellings; 4060 systematic names not current; 3933 common names resolve elsewhere |
| L1 | construct_placement_states | gate | 0 sequence-backed, 63716 composition-only with typed gap |
| L2 | value_fidelity | gate | 63716 values checked |
| L2 | se_nonnegative / interval_orientation / uncertainty_sanity | gate | 0 values, none violated |
| L3 | measurement_type_consistent | gate | single type `log2_ratio` |
| L3 | reference_zero | gate | reference response 0 for all 63716 |
| L3 | environment_perturbed | gate | 32166 experiments with no edit, as declared |
| L3 | compound_identity, media_compound_identity, media_membership | gate | pass |
| L4 | gene_containment_sgd | finding | 0.000 of 4060 genes are BW25113 locus genes |
| L4 | current_genome_genes | finding | 4060 systematic names absent from the current genome (ECs/ABE-style names released as is) |

Genome-reference rules are findings and never gate a store.
