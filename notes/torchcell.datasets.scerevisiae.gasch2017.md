---
id: 597l0ewkhommezom0m66jvg
title: Gasch2017
desc: ''
updated: 1796027724634
created: 1796027724634
---

## 2026.11.30 - Dev build and L0-L4 verification

Class `SingleCellNaClGasch2017Dataset`, slurm job 8173, source commit 42cb9036c. Stored records: 163 (released: 163 cell columns, 6789 rows x 163 cells; 1106607 values, 681862 zeros). Difference: 0. References: 2 (Unstressed 83 cells, Stressed 80 cells). Verdict: PASS.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 163 records and 2 references validated |
| L1 | count | observed 163, expected 163 |
| L1 | cell_uniqueness | one record per released cell column |
| L1 | wild_type_genotype | 163 records, no perturbation (BY4741 background) |
| L1 | provenance_gaps | 0 documented gaps; 4377 undeclared None values over 17 carrier fields (mostly Compound identifiers) |
| L2 | release_fidelity | 163 records equal their released cell column |
| L2 | reference_fidelity | 2 references, each the exact sum of its culture's cell columns |
| L2 | release_totals | 1106607 values, 6789 rows x 163 cells |
| L2 | uncertainty_sanity | 0 labeled uncertainties, none zero dispersion |
| L3 | measurement_type_consistent | full_length_scrnaseq_normalized_read_count |
| L3 | conditions_documented | 2 environments |
| L3 | sourced_values | 17 sourced values audited against the mirror |
| L3 | compound_identity / media_compound_identity | 80 / 163 references carry a structure identifier, 0 typed gaps |
| L3 | media_membership | 163 records on a medium deriving from MEDIA_LIBRARY (1 distinct medium) |
| L4 | feature_containment (report) | 1.00000 of 6697 released gene ids are SGD systematic names |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/single_cell_nacl_gasch2017/preprocess/verification_report.json`

## 2026.11.30 - Independent review

Recount off the pinned bytes (`GSE102475_GASCH_NaCl-scRNAseq_NormData.txt.gz`, sha256 `7959f3fc...`): 6789 feature rows (6697 yeast features, 92 ERCC) by 163 cell columns (83 Unstressed, 80 Stressed), 1106607 values, 681862 zeros, 279 features zero in every cell, no non-numeric value. GEO serves only this one supplementary file. Every stored record was compared value by value with its released column: 163 records in release order, 1106607 values, 0 mismatches. Released rows 163 cell columns, stored records 163, difference 0.

All 17 quotes in `PAPER_QUOTES` occur exactly once in `paper.md` (sha256 `87fc596e...`).

Fix: the loader stored `aerobicity="aerobic"`, but the Methods state "rich YPD medium in batch culture" with no vessel, agitation or oxygen regime for the scRNA-seq culture ("with shaking" is stated only for the microscopy strains AGY1328 and AGY1331). Both culture environments now carry `aerobicity=None` beside `ProvenanceGap(field="aerobicity", reason=not_reported_by_primary)` pinned to `paper.md`. Rebuilt under slurm job 8174 at source commit 7d1c1d1e7: 163 records, 2 references, 163 documented gaps, verdict PASS.

## 2026.12.07 - Owner ruling: one full-length single-cell leaf

Owner ruling of 2026-12-07 on schema audit findings P4, P5 and P9: a single cell is a different measurement from bulk and never sits in the bulk RNA-seq leaf, and full-length, plate-based single-cell RNA-seq gets one leaf. This branch (PR #1297) is the anchor; Wang 2022 (#1344, Smart-seq2), Su 2023 (#1343) and Nadal-Ribelles 2019 (#1293) build on it.

`FullLengthSingleCellExpressionPhenotype` after the ruling:

| field | type | Gasch 2017 |
|---|---|---|
| `read_count` | `dict[str, int] \| None`, value or typed gap | `None`, gap `not_released_by_primary` pinned to the GEO matrix |
| `normalized_read_count` | `dict[str, float] \| None`, value or typed gap | 6697 gene values per cell |
| `normalization` | `ReadCountNormalization` (`none`, `scnorm`, `deseq2_median_ratio_size_factor`, `deseq2_median_ratio_size_factor_log2p1`) | `scnorm` |
| `spike_in_normalized_read_count` | `dict[str, float] \| None`, optional | 92 ERCC values per cell |
| `total_reads`, `spike_in_reads`, `n_genes_detected` | `int \| None`, optional | `None` (not in the GEO release) |
| `n_cells`, `cell_ids` | `int`, `list[str]` | 1 and the released column name |
| `measurement_type` | `full_length_scrnaseq_read_count` | same |

At least one of `read_count` and `normalized_read_count` is a value, `normalization` is `none` exactly when `normalized_read_count` is a gap, and `label_name` names the one that is a value.

Cell identity is `cell_ids`, not the served 10x leaf's `cell_barcodes` plus `cell_libraries`: a plate platform has no droplet barcode and one library per cell, and the release prints one label per cell whose inner tokens (`1784042160`, `C50` in `BY4741_Stressed_1784042160_C50_BY1`) neither the paper nor the GEO file defines, so the pair cannot be stated without guessing.

Counts are unchanged: 6789 released rows by 163 cells, 163 stored records, 1106607 stored values, no difference. A store built from the mirror by `test_a_store_built_from_the_mirror_holds_every_released_value` is 22387162 bytes for 163 records (137345 bytes per record, 0.022 GB). The dev store and the L0-L4 table above predate this change (they carry the old tag `full_length_scrnaseq_normalized_read_count`), so the dev store is rebuilt under slurm with `--retire-existing --verify` before landing.

## 2026.12.07 - Rebuilt dev store and L0-L4 table (slurm job 8694)

Built with `--retire-existing --verify` after the leaf change; the old store was set aside as `processed.superseded.20261207-160518`. 163 records stored of 163 released cells, 2 references, no difference. Dev store 69083233 bytes on disk (0.069 GB with LMDB overhead and preprocess files).

| Level | Rule | Result |
| --- | --- | --- |
| L0 | structural | 163 records and 2 references validated |
| L1 | count | observed 163, expected 163 |
| L1 | cell_uniqueness | one record per released cell column |
| L1 | wild_type_genotype | 163 records, BY4741 background, no perturbation |
| L1 | provenance_gaps | 326 documented gaps over 163/163 records |
| L2 | release_fidelity | 163 records equal their released cell column |
| L2 | reference_fidelity | 2 references, each the sum of its culture's cells |
| L2 | release_totals | 1106607 values (681862 zeros), 6789 rows x 163 cells |
| L2 | uncertainty_sanity | no labeled uncertainties |
| L3 | measurement_type_consistent | `full_length_scrnaseq_read_count` |
| L3 | conditions_documented, sourced_values, compound_identity, media_membership | pass |
| L4 | feature_containment (genome-reference finding, not a gate) | 1.00000 of 6697 released gene ids are SGD systematic names |
| L1 | canonical_gene_names (finding) | no gene perturbations to check |

## 2026.12.07 - Review: S1 Table genes detected, candidate row (slurm job 8700)

Independent recount of the pinned GEO matrix (sha256 `7959f3fc...`): 6789 rows (6697 genes, 92 ERCC, 279 zero in every cell) by 163 cells (83 Unstressed, 80 Stressed), 1106607 values, 681862 zeros, no ragged row, no repeated id. Every stored record was compared value by value with its released column: 0 mismatches, 163 of 163 columns stored, 1106607 values stored.

Finding: S1 Table ("Statistics on sequencing features", `pbio.2004050.s001.xlsx`) releases one row per cell, and its column "# genes covered by at least 5 de-duplicated reads" spans 735 to 5,437 with median 2,351, the paper's "Each transcriptome encompassed 735–5,437 mRNAs (median $= 2 , 3 5 1$ )" (Results, `paper.md` sha256 `87fc596e...`). The leaf's `n_genes_detected` ("the source's own count of genes detected") had been left `None` as "not in the GEO release". Fix: S1 Table is pinned in the raw mirror (PMC Article Datasets key `PMC5746276.1/pbio.2004050.s001.xlsx`, sha256 `6e4ffdee...`, the same bytes as the library mirror's `si/si1.xlsx`) and each record stores its cell's count; the two references pool cells and carry none. The 163 S1 rows join the 163 matrix columns one to one by name.

Not stored from S1 Table: six of its seven per-cell columns, 978 values (total reads, reads after de-duplication, percent removed by de-duplication, percent mapped, percent on rDNA, genes covered by at least 50 reads). The leaf has no field for them; `total_reads` holds mapped reads over counted features, and S1's "Total # reads" is sequenced reads before de-duplication and mapping, so it is not stored there. They wait on an additive field. S9 Table (cell classifications) is an analysis output and is not stored.

Candidate table: the gate commit had also changed this row's `instances_n` (2 to 163) and `instances_basis` (estimate to reported); both are reverted, leaving the host-name edit ("wild type, BY4741 background", from "All experiments were done in the BY4741 background.") as the one change to that file.

Rebuilt under slurm job 8700 at 9cd26e582 with `--retire-existing --verify` (old store set aside as `processed.superseded.20261207-161610`): 163 records, 2 references, `n_genes_detected` on 163 of 163 records, verdict PASS. L3 `sourced_values` now audits 18 quotes; every other L0-L4 row reads as in the job 8694 table above. Processed store 22387162 bytes.
