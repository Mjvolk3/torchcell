---
id: gad5te3l29fpsao3txc5n4k
title: Nadal_ribelles2019
desc: ''
updated: 1796018613788
created: 1796018613788
---

## 2026.11.30 - Nadal-Ribelles 2019: 175 yscRNA-seq single cells, loaded

Loader: `torchcell/datasets/scerevisiae/nadal_ribelles2019.py` (`SingleCellExpressionNadalRibelles2019Dataset`, dev store `data/torchcell/single_cell_expression_nadal_ribelles2019`). Source: Nadal-Ribelles M, Islam S, Wei W, et al., Steinmetz LM. Nat. Microbiol. 2019;4:683-692, doi:10.1038/s41564-018-0346-9, citation key `nadal-ribellesSensitiveHighthroughputSinglecell2019`, GEO GSE122392. Verifier: `torchcell/verification/single_cell_normalized_expression.py`. Adapter: `torchcell/adapters/nadal_ribelles2019_adapter.py`. Schema leaf: `SingleCellNormalizedExpressionPhenotype` (issue #1292, record `database/schema_changes/2026-11-30-single-cell-normalized-expression-phenotype.json`). Every count below is measured on the pinned bytes by the loader's own readers (`tests/torchcell/datasets/scerevisiae/test_nadal_ribelles2019.py`, the `data`-marked tests) or read out of the built store's `preprocess/release_ledger.json`.

### Released rows and stored records

| quantity | released | stored | difference |
|---|---|---|---|
| BY4741 cell columns (`GSE122392_normExpression_YPD_NatMicro.tab.gz`) | 127 | 127 records | 0 |
| YJM789 cell columns (`GSE122392_normExpression_YJM_NatMicro.tab.gz`) | 48 | 48 records | 0 |
| feature rows per table | 7,272 | 7,272 values per record | 0 |
| values | 1,272,600 | 1,272,600 | 0 |
| distinct `geneName` strings | 7,247 | 7,247 keys per record | 0 |
| `geneName` strings on two rows | 25 | 25 keys with a two-element list | 0 |
| rows naming more than one ORF | 297 | 297 keys, verbatim | 0 |

A record is one released cell column. Nothing is filtered, summed or renamed; a zero is a stored value. The two references (one per strain) are the per-row mean of the strain's cells, a loader-computed summary.

Released and not on records, each with its count:

- `comGeneName`, the second name column: 7,272 strings per table, identical in both tables, written to `preprocess/features.csv`.
- The GEO sample accession of each cell: 175, written to `preprocess/data.csv`.

Not released (so not stored): 110 of the 285 sorted cells, which failed the authors' filter ("Overall, this resulted in 127 cells for BY4741 out of 190 and 48 out of 95 for YJM789."), and the integer UMI counts behind the normalized values.

### What the released number is

GEO describes the tables as "Table for normalized express value per gene per cell" and does not name the normalization. The Methods describe two. The loader states the median-ratio size factor ("Te estimateSizeFactorsForMatrix() function was used to compute cell-wise size factors for yeast RNA and for ERCC separately. Tese size factors were then applied to the raw UMI counts to obtain normalized expression values.", OCR spelling kept) on this measured evidence:

- Within each of the 175 cells every value is an integer multiple of the cell's smallest positive value (max deviation 5.46e-12), so a value is a count over one cell-wise factor.
- The column sums run 19,486 to 32,027 while the implied UMI totals run 5,054 to 152,063, so the factor equalizes depth across cells.
- The paper's own statistic reproduces on the BY4741 table: 252 of 7,272 rows are 0 in all 127 cells ("only 252 of 7,272 genes (or 8 ORFs) were not detected in any of the 127 cells").

The identification of the released scale with the first of the two Methods paragraphs is an inference from the bytes, not a statement of the release. It is recorded in the `normalization` SourcedValue note and is a point for owner review.

### Decisions for review

- **YJM789 on the S288C pin.** The YJM789 records carry `ReferenceGenome(strain="YJM789", ploidy="haploid", assembly_set=sgd_S288C_R64-4-1_20230830)` and an empty genotype. The pin states the reference the feature names are written against (GEO: "Genome_build: Saccharomyces cerevisiae S288C reference genome R64-1-1 (sacCer3)"), not YJM789's sequence; the paper says YJM789 "differs from the reference strain in approximately 60,000 single nucleotide polymorphisms and 6,000 indels13". Those variants are the paper's reference 13 and are not in this release, so no background object lists them.
- **Temperature and oxygen regime are typed gaps.** Methods "Cell growth and isolation" and the GEO growth protocol give optical densities only.
- **Feature names are transcripts of the Xu et al. annotation** ("The gene feature annotation was conducted based on Xu and colleagues12."): SUT and CUT names and multi-ORF strings do not resolve on the S288C gene set. The L4 `gene_containment_sgd` row reports 5,090 of 7,247 names (0.702) and is a finding, never a gate.

### L0-L4 on a build from the mirror (2026-11-30, `test_a_build_from_the_mirror_stores_every_released_value`)

| level | rule | result |
|---|---|---|
| L0 | structural | 175 records validated |
| L1 | count | 175 of 175 |
| L1 | cell_uniqueness | 175 distinct single cells |
| L2 | value_fidelity | 1,272,600 values finite and non-negative |
| L2 | released_values | 175 records equal their released columns, 1,272,600 of 1,272,600 values |
| L2 | cell_unit_lattice | max deviation 5.46e-12 |
| L3 | normalization_declared | 175 records |
| L3 | reference_is_the_mean_of_its_cells | 2 references over 127 and 48 cells, max abs delta 2.84e-13 |
| L3 | unstated_conditions_are_typed_gaps | temperature 175, aerobicity 175 |
| L3 | geo_statements_present | 2 of 2 |
| L3 | provenance_audit | 13 of 13 quotes verbatim in `paper.md` (sha256 87a53150...) |
| L4 | paper_undetected_feature_rows | 252 of 7,272, as the paper states |
| L4 | gene_containment_sgd (finding) | 0.702 of 7,247 names |

This build was made into a pytest temporary directory by the loader test. The dev store under `$DATA_ROOT/data/torchcell/` is not built yet.

## 2026.11.30 - Dev build verification (job 8167)

Stored 175 records (released 175 cells; 1,272,600 released values, 1,272,600 stored; no difference).

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 175 records validated |
| L1 | count | observed 175, expected 175 |
| L1 | cell_uniqueness | 175 records over 175 distinct single cells |
| L2 | value_fidelity | 1272600 values checked |
| L2 | released_values | all 175 records equal their released columns |
| L2 | cell_unit_lattice | integer multiples of one cell-wise unit (max deviation 5.46e-12) |
| L3 | normalization_declared | deseq2_median_ratio_size_factor / yscrnaseq_normalized_umi_count |
| L3 | reference_is_the_mean_of_its_cells | 2 references, max abs delta 2.84e-13 |
| L3 | unstated_conditions_are_typed_gaps | temperature 175, aerobicity 175 |
| L3 | geo_statements_present | 2 quoted GEO statements found |
| L3 | provenance_audit | 13 values backed by verbatim quotes |
| L4 | paper_undetected_feature_rows | 252 of 7272 rows, as the paper states |
| L4 (report) | gene_containment_sgd | 0.702 of 7247 measured genes are S288C reference genes (reported, not gated) |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/single_cell_expression_nadal_ribelles2019/preprocess/verification_report.json`

## 2026.11.30 - Independent Review

- **Recount from the raw mirror (independent script, not the loader).** YPD table: 7,272 data rows x 127 cell columns (923,544 values); YJM table: 7,272 x 48 (349,056 values); 175 series-matrix samples. Released 175 cells and 1,272,600 values; stored 175 records and 1,272,600 values. Every stored column equals its released column exactly (0 mismatches over 175 records), so there is no difference to explain. 25 names on two rows keep both values; no repeated name has two different `comGeneName` values, so keying by `geneName` loses no row identity.
- **Quotes.** All 13 paper quotes are verbatim in `paper.md` (sha256 `87a53150...`) and both GEO quotes are verbatim in the series matrix.
- **Fix.** The temperature and aerobicity gaps said the conditions were not stated anywhere. The main text, Methods and GEO record do not state them (the only 30 C is the Gal3-GFP plate-reader experiment), but the Supplementary Information PDF (`NIHMS80827-supplement-1.pdf`, PMC6433287) was never mirrored or read: PMC file downloads are not scriptable and Europe PMC returned HTTP 403. Both gap notes now say so. Rebuilt under slurm job 8168 (`--retire-existing --verify`, commit `1f4b05ea7`), verification passed, store reads fresh.
