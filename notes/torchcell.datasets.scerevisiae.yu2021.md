---
id: 34uau7kbmugqe7l4tjncu0z
title: Yu2021
desc: ''
updated: 1796254736024
created: 1796254736024
---

## 2026.12.02 - Dev store build and L0-L4 verification

Built under slurm (jobs 8316, 8320) with `--retire-existing --verify`. Genome-reference findings reported, not gated: 0 in both stores.

| Level | ProteomeYu2021Dataset (42 records) | AminoAcidYu2021Dataset (27 records) |
|---|---|---|
| L0 structural | 42 records validated | 27 records validated |
| L1 | count 42 of 42; one record per released culture (42) | count 27 of 27; 27 unique (strain, environment) pairs; one record per released culture (27) |
| L2 | 131334 values checked; 131334 stored cells match the release | 467 values checked; 467 stored cells match the release |
| L3 | reference finite; one measurement type; replicate id per record; environment and reference (mean of cultures 4, 5, 6) match the release; no perturbations | reference finite (449 values); one measurement type; environment and reference match the release; no perturbations |
| L4 | no genome-reference findings | 27 cultures in both stores, 0 with different environments |

Released culture profiles equal stored records for the two stored measurement types (42 and 27). The workbook carries further measured layers that are not stored; they are listed below.

## 2026.12.02 - Independent review: released versus stored

Counted from `data/elife-65722-supp1-v2.xlsx` (sha256 `353b11a6...0c413`) with openpyxl, separately from the loader, and read back from the dev LMDBs.

| Layer | Released | Stored | Difference and reason |
|---|---|---|---|
| Sheet 1b `prot.1`..`prot.42`, protein fmol/mgDW | 42 culture profiles, 3127 rows, 131334 numeric cells (3697 are 0) | 42 records, 131334 values | none |
| Sheet 1d amino acids, umol/gDW | 27 culture profiles (X4..X9, X22..X42), 18 rows, 467 numeric cells, 19 `NA` | 27 records, 467 values | 19 `NA` cells are absent keys, not values |
| Sheet 1b `RNA.1`..`RNA.42`, absolute mRNA fmol/mgDW | 42 culture profiles, 131334 numeric cells | 0 | no served leaf holds a spike-calibrated absolute mRNA concentration (`RNASeqExpressionPhenotype` is TPM, `MrnaNumberFractionPhenotype` is a dimensionless fraction); needs an additive leaf |
| Sheet 1e measured exchange rates, mmol/gDW/h | 42 culture rows, 13 columns, 420 numeric cells (126 blank) | 0 | `FluxPhenotype` is a fitted 13C-MFA network flux, a different measurement; needs an additive leaf (Ishii 2007 also leaves its `Specific_Rates` sheet unstored) |
| Sheet 1a total RNA and total protein content, g/gDW | 42 cultures x 2, 84 cells | 0 | no served leaf states a biomass composition fraction |
| Sheet 1c, mined from Xia et al | 2235 rows x 18 columns, 36458 numeric cells | 0 | another paper's data re-released here; it belongs to that source |
| Sheet 1b cluster and correlation columns | 8 columns | 0 | the paper's analyses, not measurements |

Spot checks from the LMDBs: proteome record 3 (culture 4) `O13297` 198.678217812311 and `D6W196` 8.08860429109122; amino acid record 0 (culture 4) `Ala` 38.5578747678019 and `Gly` 2.38277511919505 over 17 keys (`Leu` is `NA`); record 6 (culture 22) `Gln` 249.424098006894. All equal the workbook cells.

Follow-up for the owner: additive leaves for absolute mRNA concentration, measured chemostat exchange rates and biomass composition would let the 42 mRNA profiles, the 42 exchange-rate rows and the 84 composition cells enter.
