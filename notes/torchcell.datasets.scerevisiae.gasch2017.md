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
