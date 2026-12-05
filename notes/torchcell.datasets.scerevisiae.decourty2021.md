---
id: p7a0079sn2muj781jfu1jk8
title: Decourty2021
desc: ''
updated: 1796451578995
created: 1796451578995
---

## 2026.12.05 - Dev store build and L0-L4 verification

Both stores built under slurm (jobs 8424, 8425; `--retire-existing --verify`), 730,139 records each, released rows 730,139 (5,063 target mutants x 154 query screens, 49,563 'NA' cells not released as values). Gene set 5,090, 2 references. Reports written by the gene-interaction family runner (job 8426, `torchcell.verification.runners.run_gene_interaction` restricted to the two stores): 41 checks ok across the two stores (22 rows for S3, 23 for S5, less the two report-class findings per store below), 0 gate failures.

| Level | Rule | Class | Result (both stores) |
|---|---|---|---|
| L0 | structural, reference_structural | gate | 730,139 validated as GeneInteractionExperiment and Reference |
| L1 | count | gate | observed 730,139, expected 730,139 |
| L1 | pair_uniqueness, interaction_order | gate | 730,139 unique records, all 2-gene edge level |
| L1 | provenance_gaps | gate | typed gaps on aerobicity, inchikey, temperature |
| L1 | canonical_gene_names | finding | 15 systematic names not current in the genome |
| L2 | score_finite, released_values | gate | all finite; stored (score, p) multiset equals released Table S3 / S5 cells |
| L2 | p_value_in_unit_interval | gate | no p-values released |
| L3 | reference_zero, reference_environment, signed_unclamped | gate | S3: 332,326 aggravating, 397,813 alleviating; S5: 332,327 aggravating, 397,812 alleviating (the YDR155C x YMR300C_ADE4_DEL cell is +1.1831 in S3 and -25201 in S5); 0 exactly zero in either |
| L3 | provenance_audit, media, compound identity | gate | quotes verified in paper.md: 3 for S3, 4 for S5 (adds the (1 - PI)^3 sentence) |
| L4 | gene_containment_sgd | finding | 0.997 of 5,090 genes in S288C |
| L4 | current_genome_genes | finding | 15 snoRNA names absent from current genome (snR3, snR33, ...) over 69,161 records; stored as released |

Store size on disk: 2.9 GB each (estimate 3.02 GB).

## 2026.12.05 - Independent review

Recount from the mirror zip (sha256 `77f97527...f613`) with openpyxl, not the loader: S3 `raw_results` and S5 `table` are each 5,063 target rows (4,201 DEL, 862 DAMP; no duplicate names, the same rows in the same order) x 154 screen columns (identical headers once S3's `_mean` is removed, all 154 in S2) = 779,702 cells, of which 730,139 are numeric and 49,563 are the string `NA`; no other cell value occurs. Both stores hold 730,139 records (`release_accounting.json`, L1 count). Released numeric cells 730,139, stored 730,139, difference 0; the 49,563 `NA` cells are the release's missing-value marker, not measurements.

S5 against S3 times `(1 - PI)^3` with PI from S4 `Pleiotropy index`: 730,138 cells agree to 1e-9; the one exception is YDR155C x YMR300C_ADE4_DEL (S3 1.1831, S5 -25201, PI 0), stored as released in both stores.

All 15 `SourcedValue` quotes in the loader occur verbatim in `paper.md` (sha256 `fd9745c2...4b3c`). The registry files match `python -m torchcell.onboarding register --check` for both classes.

Fixed in review: the L0-L4 table above had the S5 sign counts for both stores and listed `gene_containment_sgd` as a gate; the report classes it `report`. Open for the owner, unchanged: the nourseothricin dose is stored as `DoseBasis.fixed` with no number because the OCR prints `20 \x03g/ml`; the query strains' hygromycin B centromeric plasmid (used only to select diploids) is not on the genotype, since the paper does not say whether the haploid double mutants retain it.
