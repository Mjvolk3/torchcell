---
id: dtea8i3sz4gffsfqr2lvl8l
title: Wang2022
desc: ''
updated: 1796232863922
created: 1796232863922
---

## 2026.12.02 - Loader: what the release holds and what is stored

Loader `torchcell/datasets/scerevisiae/wang2022.py`, class `AgingSingleCellWang2022Dataset`, citation key `wangSinglecellRNAseqReveals2022` (Wang 2022, Aging Cell, doi 10.1111/acel.13712). Counts below come from `preprocess/release_ledger.json` of a build on the pinned mirror files, written by the loader.

### Files

| mirror path | sha256 (first 8) | source | holds |
|---|---|---|---|
| `data/ACEL-21-e13712-s003.xlsx` | `472bad3c` | PMC Article Datasets bucket, `PMC9649600.1/ACEL-21-e13712-s003.xlsx` | Table S1: `Sheet1` per-cell summary (136 cells), `Sheet2` raw read counts (6,592 genes x 125 cells) |
| `data/GSE210032_Log2NormCounts_1W-A37B43C45_H2_NoERCC_CSV.csv.gz` | `4fca62fc` | GEO GSE210032 supplementary file | log2 normalized counts (5,997 genes x 125 cells) |
| `data/GSE210032_series_matrix.txt.gz` | `d0a05e14` | GEO GSE210032 series matrix | 136 samples: accession, strain, time |

Table S1 was not in the mirror when the candidate was gated; the loader's `deposit_table_s1` fetched it on 2026-12-02 and appended its retrieval record to the mirror manifest.

### The two matrices are one measurement

The paper says the normalized values are "presented in the log space (log NormCounts)" and does not print the transform. Measured on the pinned files: with one size factor per cell, every one of the 749,625 GEO values equals `log2(count / size factor + 1)` of the Table S1 count to 1e-6 (size factors 0.0848 to 3.4664). The build repeats that check and refuses the files when it fails. The GEO file drops 595 of Table S1's genes, 358 of which have a nonzero count in some cell.

### Counts

| quantity | count |
|---|---|
| sequenced cells (Table S1 `Sheet1` rows, GEO samples) | 136 |
| cells the authors filtered, no per-gene value released | 11 |
| cells with released per-gene values | 125 |
| records stored | 125 |
| references | 1 (the 37 cells of the 2 h group, summed) |
| read-count values stored | 824,000 (6,592 x 125) |
| log2 normalized values stored | 749,625 (5,997 x 125) |
| records per age | 2 h: 37, 16 h: 43, 36 h: 45 |

The 11 filtered cells are A24, B26, B36, B41, B44, B46, B49, C2, C4, C10 and C31. The paper's rule: "Sequenced single yeast aging cells were removed from the analysis if they have <1000 genes detected and 40,000 total mapped reads per cell, or if the proportion of ERCC spike-ins to total-mapped reads was >0.74." Their `Sheet1` rows (read totals and generation) and their GEO sample rows exist, and their raw reads are in SRA, but neither matrix carries them.

### Schema placement

The candidate gate named `SingleCellExpressionPhenotype`. That leaf is 10x Chromium 3' UMI counts and says a platform other than 10x gets a sibling leaf; a Smart-seq2 library has no UMIs, so the released number is a count of full-length reads. The loader therefore ships the additive sibling `SingleCellReadCountPhenotype` with its experiment pair, recorded in `database/schema_changes/2026-12-02-single-cell-read-count-leaf.json`.

### Findings for review

- **Strain contradiction inside GEO.** All 136 sample titles read "BY4741, WT"; the `strain` characteristic, the source name, the growth protocol and the paper ("WT BY4742 background was used in scRNAseq during aging.") say BY4742. Records state BY4742.
- **Age is on the environment.** `duration_hours` is the hours after birth at isolation (2, 16, 36) and `duration_generations` is the cell's own "Generation at the Time of Isolation" from `Sheet1`. This reads `duration_generations` as the divisions of the one observed mother cell, where earlier loaders use it for population doublings.
- **Medium.** The paper names "SD solid agar plates" and prints no recipe. BY4742 is auxotrophic, so supplements were present and unlisted; the medium is stored by name with no components.
- **Typed gaps.** Plate temperature and oxygen regime are not stated. The BY4742 alleles defer to Brachmann 1998, not yet mirrored.
- **`Sheet1` totals are stored as released.** `Raw Read Counts_Cell only` is smaller than the cell's `Sheet2` column sum (A1: 257,781 against 266,703), so the summary counts over a different feature set than the matrix and is not recomputed.
- **Not stored as fields.** The slow and fast subgroup label and the GEO accession are in `preprocess/data.csv`; `Raw Read Counts_Cell only` and `ERCC_Ratio` follow exactly from the two stored totals.

## 2026.12.02 - Dev build verification (L0-L4)

Dev store `aging_single_cell_wang2022`, slurm job 8291: 125 records stored, 1 reference. Released: 136 sequenced cells in the summary sheet = 125 stored + 11 the authors filtered (no per-gene value released).

| Level | Rule | Result |
|---|---|---|
| L0 | structural | pass, 125 records, 1 reference |
| L1 | count | pass, observed 125, expected 125 |
| L1 | cell_uniqueness | pass, one record per released cell |
| L1 | provenance_gaps | pass, 250 documented gaps over 125/125 records |
| L2 | release_fidelity | pass, 6592 read counts and 5997 log2 values equal the release |
| L2 | reference_fidelity | pass, summed counts of the 37 cells of the 2hr group |
| L2 | release_totals | pass, records sum to 35916147 reads |
| L2 | uncertainty_sanity | pass |
| L3 | measurement_type_consistent | pass |
| L3 | normalization_reproduced | pass, 749625 values within 1e-06 |
| L3 | sourced_values | pass, 15 audited |
| L3 | compound_identity, media_compound_identity, media_membership | pass |
| L1 | canonical_gene_names | finding (report), no gene perturbations |
| L4 | gene_containment_sgd | finding (report), 0.99985 of 6592 feature ids are SGD systematic names, 1 is not; never gated |

## 2026.12.02 - Independent review

An independent reviewer recounted the release from the raw mirror (openpyxl and csv, no loader code) and found no change was needed.

- Table S1 `Sheet1`: 136 sequenced cells; groups 2hr 37, 16hr/F 26, 16hr/S 17, 36hr/F 27, 36hr/S 18, `Filtered` 11 (A24, B26, B36, B41, B44, B46, B49, C2, C4, C10, C31).
- Table S1 `Sheet2`: 6,592 genes by 125 cells, no ERCC rows, no repeated gene, 35,916,147 reads in total; 237 genes are zero in every cell and are stored as released zeros.
- GEO matrix: 5,997 genes by 125 cells, in the same cell order as `Sheet2`; every GEO gene is a `Sheet2` gene; 595 `Sheet2` genes have no GEO value (237 all-zero, 358 not).
- Dev store: 125 records, 125 distinct cell labels. Every stored read count, log2 value, Sheet1 total, detected-gene count and generation was compared with the raw files: 0 mismatches, and the stored counts sum to 35,916,147.
- Released versus stored: 136 Sheet1 rows, 125 stored. The 11 not stored are the cells the authors filtered; they have no per-gene value in either file.
- All 15 paper quotes appear verbatim in `paper.md` (sha256 `4f48abac...`). The DESeq2 attribution in the schema docstring is in section 4.6. The temperature gap holds: section 4.3 names no plate temperature.
