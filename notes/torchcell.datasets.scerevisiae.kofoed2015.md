---
id: 5v8jmj42h9gzzdkcu5xk31o
title: Kofoed2015
desc: ''
updated: 1796689014944
created: 1796689014944
---

## 2026.12.07 - Dev build and L0-L4 verification

Dev stores built under slurm (jobs 8769, 8768; `--retire-existing --verify`), reports from `verify_environment_response_entry` / `verify_morphology_assay_entry` in `torchcell/verification/runners.py`.

| Level | BarcodeIntensityKofoed2015Dataset | PBodyKofoed2015Dataset |
| --- | --- | --- |
| Stored records | 2358 (1175 scrapate, 1183 growth at 37C); 3549 row-blocks held out by the loader (see loader log and Table S4 alignment check) | 169 (Table S5: 170 rows, 1 wild-type reference row) |
| L0 structural | pass, 2358 validated | pass, 169 validated |
| L1 count / uniqueness / gaps | 2358 = expected; 8 declared duplicate triples; 5883 documented gaps | 169 = expected; 169 unique; assay coverage ok |
| L2 values | 2358 values, SE non-negative, no zero dispersion | 169 values finite and in bound |
| L3 consistency | single measurement type, reference zero, media membership ok | vocabulary parity, reference populated, media membership ok |
| L4 genome (finding, never a gate) | 1.000 of 594 genes in S288C | 0.988 of 170; 2 names not current (LSM1 x169, YDR180w x1), reported only |

Stores: `$DATA_ROOT/data/torchcell/barcode_intensity_kofoed2015`, `$DATA_ROOT/data/torchcell/pbody_kofoed2015`.

## 2026.12.07 - Independent review recount

Recounted from the pinned workbooks (`si7.xls` sha256 `dad1df57...`, `si8.xls` sha256 `6784c57f...`) with xlrd, outside the loader:

| Table | Released | Stored | Difference |
| --- | --- | --- | --- |
| S4 scrapate | 600 genes x 2 tags = 1200 cells | 1175 | 25 cells read `N/A` (no value) |
| S4 growth, 37C | 1183 rows | 1183 | 0 (8 repeated labels kept as their own records) |
| S4 growth, 34C / 30c / 25c | 3 x 1183 = 3549 row-blocks | 0 | held out: strain not identified by the row label |
| S5 | 170 rows | 169 | 1 `Wildtype` row stored as the reference phenotype |

The hold-out was rechecked on both columns of each block: Pearson r of log2(x + 1) against the scrapate reading of the labeled barcode is 0.846 (Ctrl) and 0.385 (Exp) at 37C, and between -0.021 and -0.001 for Ctrl and Exp at 34C, 30c and 25c. The 25c Exp column, where a ts allele should read like its scrapate, is r = -0.004. Reordering the labels by tag then gene, gene then reversed tag, reversed, or any cyclic shift gives at most r = 0.086, so no simple permutation recovers the labels. The dev stores hold 2358 and 169 records, equal to the counts above.
