---
id: 7vlsr45hxv91fwwti29ivxn
title: Mukherjee2021
desc: ''
updated: 1796062212447
created: 1796062212447
---
## 2026.11.30 - Loader: five stores from the authors GitHub release

Mukherjee 2021 (mSystems, `10.1128/msystems.00418-21`), CRISPRi of essential genes on acetic acid. The loader reads `Data1.xlsx` (per-colony Scan-o-matic release, 73,728 rows = 24 plates x 2 rounds x 1,536 positions) and `Data5.xlsx` (Bioscreen validation, 200 wells) from the raw mirror, each pinned by sha256 against the mirror manifest.

- `GenerationTimeMukherjee2021Dataset`, `CellYieldMukherjee2021Dataset`, `LscGenerationTimeMukherjee2021Dataset`, `LscCellYieldMukherjee2021Dataset`: one record per (colony, condition), 144,079 of 147,456 released cells each. Held out: 1,644 cells on the 822 positions naming no strain (151 carry a value) and 1,733 blank cells.
- `BioscreenGenerationTimeMukherjee2021Dataset`: one record per culture, 2,015 of 2,400 cells (120 on BLANK wells, 265 blank).
- Not stored: `LPI_*` (exactly AA_NORM - CTRL_NORM, checked each build), Data2 (Data1 LSC less the plate median, measured), Data3/Data4 gene lists, Data5 Lag and Yield (no MeasurementType member; owner decision).
- Controls (20 nonhomologous guides, 18,432 spatial-control colonies) are records with an empty genotype. Targeting strains go on the placed CRISPRi leaf only when GENE, guide-name target and a 20-nt spacer agree; otherwise on `ReleasedIdentifierPerturbation` with the guide name as `strain_label`.

Every quote is checked verbatim against its pinned source by `test_every_sourced_quote_is_verbatim_in_its_pinned_source`.
