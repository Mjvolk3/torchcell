---
id: dym4o1om3dr7qnr1dcy9exn
title: Weill2018
desc: ''
updated: 1796511410905
created: 1796511410905
---

## 2026.12.05 - Dev build and L0-L4 verification

Built under slurm jobs 8558 (Nop1pr-GFP), 8559 (Tef2pr-mCherry) and 8560 (Native-pr GFP) with `--retire-existing --verify`; family runner `run_protein` (job 8563). Source: Table S1, 5457 strain rows. Rows not stored are the cells the release leaves `NA` in the stored column (Nop1pr-GFP 2, Native-pr GFP 157, Tef2pr-mCherry 286); zeros are stored as released (297 for Tef2pr-mCherry). Split-Venus intensities and localization calls are not stored (no matching phenotype in the schema); counts are in each store's `preprocess/release_accounting.json`.

| Store | Released rows | Stored | L0 structural | L1 count / ORF uniqueness | L2 value fidelity | L3 reference + measurement type | L4 gene containment (finding, not gated) |
|---|---|---|---|---|---|---|---|
| protein_abundance_nop1pr_gfp_weill2018 | 5457 | 5455 | pass | pass | pass | pass | 0.745 in Ohya (reported) |
| protein_abundance_nativepr_gfp_weill2018 | 5457 | 5300 | pass | pass | pass | pass | reported |
| protein_abundance_tef2pr_mcherry_weill2018 | 5457 | 5171 | pass | pass | pass | pass | 0.751 in Ohya (reported) |

Store sizes on disk: 155 MB, 135 MB, 131 MB.

## 2026.12.05 - Independent review

Recount from the mirror file `si/si3.xlsx` (sha256 `485a80ce3c7d88338ad85dc26f569229f06aae42ff0830adcac9ec33da56999d`), read with openpyxl apart from the loader:

| Table S1 column (this study) | Numeric cells | Of which 0 | `#N/A` cells | Stored records |
|---|---|---|---|---|
| `NOP1pr-GFP Intensity` | 5455 | 42 | 2 | 5455 |
| `NATIVEpr-GFP intensity` | 5300 | 118 | 157 | 5300 |
| `Tef2pr-mCherry intensity` | 5171 | 297 | 286 | 5171 |
| `Tef2pr-VC and Cyto-VN intensity` | 5000 | 949 | 457 | 0 (held out) |

Stored records were read back from each dev LMDB (5455, 5300, 5171) and match each store's `release_accounting.json`. Three named strains carry the same values in the raw file and the store (YAL001C TFC3, YGR192C TDH3, and YNL055C POR1, whose ORF is released as `YNL055c`). A one-row shift between columns was ruled out: the log correlation of each stored column with the table's own `C' GFP intensity` and `Mass Spectroscopy` columns is 0.31 to 0.59 at offset 0 and at most 0.03 at offsets of plus or minus one. All 16 sourced quotes are found verbatim in the two pinned OCR files.

Released by the paper and not stored, with counts:

- `Tef2pr-VC and Cyto-VN intensity`, 5000 numeric cells: a split-Venus complementation signal in diploids mated with a cytosolic VN strain. It reports N' topology together with abundance, so it is not placed under protein abundance; no schema phenotype holds it. Owner decision whether it gets its own leaf.
- The four localization columns of this study (5457, 5457, 5457 and 3252 non-`#N/A` calls): the schema has no subcellular-localization phenotype (`Localization` is the replicon placement of added DNA, not a protein compartment).
- The eight columns Table S1 attributes to other papers: their values belong to those releases.
- Other supplementary tables, outside this candidate: Table S2 (MTS predictions, 6717 rows under a two-row header, computed annotation), Table S3 (check PCR and Anchor-seq validation, 5643 rows, quality control), Table S4 (DHFR PCA screen of 89 peroxisome-related genes, 23523 rows with two colony sizes each), Table S5 (split-Venus PCA co-localization calls, 6912 rows), Table S6 (topology assignments, 6721 rows), Tables S7 and S8 (plasmids, primers), Table S9 (251 genes that could not be N-terminally tagged). Tables S4 and S5 are per-record protein-fragment complementation data with no schema phenotype; they are a separate candidate if the owner wants them.

Follow-up, stored as released: 313 stored records sit beside the localization call `missing` in their own library's localization column (NATIVEpr-GFP 125, of which 115 score 0; Tef2pr-mCherry 188, of which 107 score 0; NOP1pr-GFP none). The legend does not define `missing`. Whether those strains were absent from the swapped library, and their scores are empty-well signal, is a modeling-time question.

Gates rerun on the branch: `test_weill2018.py` with `--data` (19 passed), the three adapter tests, the raw-pin, build-time projection and runner pin tests (all pass), strict mypy with CI's command on the 15 changed files (no issues), ruff check and format (clean), `scripts/check_schema_change_records.py` and `scripts/check_candidate_verdicts.py` (pass), and `python -m torchcell.onboarding register --check` with the three classes (no change). Loader coverage 97 percent without `--data`.
