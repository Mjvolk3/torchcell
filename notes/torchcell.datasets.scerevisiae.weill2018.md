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
