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

## 2026.12.02 - Independent review: counts, quotes and what is not stored

Recount from the raw mirror (`metallica_manuscript_supplementary_tables.xlsx`, sha256 `517fd765...f518`), sheet ST_15: 80,833 rows with a measurement (openpyxl also sees two formatted, wholly empty rows after the last record; `read_excel` reads neither), 4,759 ORFs, 17 conditions, no partly blank row, no repeated (ORF, condition), `observation_count` sums to 352,380. Both dev LMDBs hold 80,833 records, and every stored (ORF, condition) record matches its released row exactly on the stored column, `observation_count`, and (effect store) `p_Welch` and `p_Welch_BH`. Released 80,833, stored 80,833 per store, difference 0.

All 14 paper quotes in the loader and the media block are verbatim in `paper.md` (sha256 `a1887a24...b5f6`); the recipe cells are pinned against ST_M9 by `test_every_quoted_recipe_cell_is_the_cell_of_methods_table_s9`. Review fix: the 0.05 mM 2,2'-dipyridyl of `Fe_DiP` is now the sourced value `_DIP_MILLIMOLAR` (ST_M9 cell `0.05mM ( 7.809 ug/mL)`) instead of a bare literal; stored records are unchanged.

What the release carries that these stores do not hold, and why:

| Item | Count | Reason |
|---|---|---|
| ST_15 columns `significant`, `metal`, `sig_in_metal`, `sig_in_any_metal` | 4 columns x 80,833 rows | derived: the significance rule reproduces `significant` on every row, the rest are its roll-ups and the condition's element |
| (ORF, condition) cells absent from ST_15 | 70 of 4,759 x 17 | not released (50 of them on K50, whose plate was excluded) |
| Media Ca_0x+EGTA, SM+DiP, SM+EGTA | 3 of the 20 media | not in ST_15; the paper: "across 17 cultivation media conditions, remained after data processing" |
| Per-colony sizes | 357,972 (paper) | not in any deposit |
| ST_4, ST_5 (WT cellular metallomics along metal gradients) | 1,846 and 65 rows | a wild-type metal-titration measurement, not this growth screen; a separate candidate |
| ST_8 (WT proteome along metal gradients) | 38,202 rows | wild-type environment x protein abundance; a separate candidate |
| ST_9 (protein abundance binned along the cellular metal axis) | 83,698 rows | derived from ST_8 and ST_4 |
| ST_17 (deletion-mutant proteomes) | 16,612 rows | a subset of Messner 2023 (ref. 27), served by its own module |
| ST_2, ST_3 (media ICP-MS, WT growth parameters) | 103 and 91 rows | wild-type condition characterization; a separate candidate |
| ST_6, ST_7, ST_10 to ST_14, ST_16, ST_18 to ST_24 | analysis tables | correlations, enrichments, clusters and counts, no per-record measurement |

The genome-scale metallomics of deletion and overexpression mutants the paper integrates are Iacovacci et al. Z-scores of Danku 2009 and Yu 2012 measurements (paper.md line 977), not data this paper released.

Rebuilt after the review commit under slurm (jobs 8294 fitness, 8295 effect) with `--retire-existing --verify`: both PASS, 80,833 records from 80,833 released rows each, 2 genome-reference findings reported and not gated. The re-joined stores again match ST_15 row for row (0 missing, 0 extra).
