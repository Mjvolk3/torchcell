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
| L4 | current_genome_genes | finding | 4060 systematic names absent from the BW25113 annotation: the release keys probes by MG1655 b-numbers (3,550 with a stored value) and CFT073, EDL933, Sakai and ABE accessions (510), none of them BW25113 locus tags; stored as released |

Genome-reference rules are findings and never gate a store.

## 2026.12.07 - Independent review: counts, quotes and the step order

Measured by `experiments/database/scripts/reyes2011_release_checks.py` on
`GSE26223_family.soft.gz` (sha256 `b8702b54...a001be`).

- Counts. 16 arrays x 4,062 probes = 64,992 released cells; 1,276 are empty (no value
  for that probe on that array) and 63,716 are numeric. The dev store holds 63,716
  records (LMDB entries counted). Every difference is the 1,276 empty cells, listed by
  array in `preprocess/not_stored.json`.
- Gene set 4,060, not 4,062. Two probes carry no value on any of the 16 arrays
  (platform id 3882, `b3904`; platform id 14572, `Z5447`), so no record names them.
- Quotes. All 11 paper quotes are verbatim in `paper.md` (sha256 `cf6e6be4...074647`)
  and all 6 GEO quotes verbatim in the SOFT file. The PDF (page 6) prints the Methods
  dose list as "0%, 0.9%, 1.3% and 1.7%"; the OCR text matches it, and the loader takes
  0.5 from the Results and the GEO growth protocol.
- Step order, a follow-up. The loader gives GEO `Butanol_Challenge_Step_k` the k-th of
  the four doses the GEO growth protocol lists in increasing order. GEO numbers the steps
  as a coherent chain (replicate-averaged Pearson r of adjacent butanol steps 0.83, 0.78,
  0.63; of adjacent control steps 0.74, 0.74, 0.72), and butanol Step 1 is the butanol
  step closest to control Step 1 (r 0.71, against 0.67, 0.68 and 0.45 for Steps 2 to 4).
  But the paper's own averaged profiles run the other way. The 84 depleted genes of
  Figure 2A average -0.96, -0.88, -0.78 and -0.13 over GEO butanol Steps 1 to 4, while
  Figure 2C plots about -0.15, -0.05, -0.8 and -0.9 for B1 to B4; the 96 enriched genes
  of Figure 1A's first two columns average 0.65, 0.67, 0.39 and 0.13, while Figure 1C
  plots about 0.25, 0.1, 0.38 and 0.67. Selection in the release is weakest at GEO
  Step 4, the step the loader files at 1.7% n-butanol. The released step labels are
  stored as released (`screen_id`, `replicate_id`); whether GEO's step numbering or the
  figures' column order is the authors' error is not decidable from the sources, and a
  user of the dose should read this paragraph first.
