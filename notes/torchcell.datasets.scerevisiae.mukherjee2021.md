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

## Build verification (L0-L4)

Stores built under `$DATA_ROOT/data/torchcell/<slug>`; verified by the environment-response family runner. All five PASS.

| Store | Records | L0 | L1 | L2 | L3 | L4 (genome findings, not gated) |
|---|---|---|---|---|---|---|
| generation_time_mukherjee2021 | 144079 | ok | ok | ok | ok | 3 reported |
| cell_yield_mukherjee2021 | 144079 | ok | ok | ok | ok | 3 reported |
| lsc_generation_time_mukherjee2021 | 144079 | ok | ok | ok | ok | 3 reported |
| lsc_cell_yield_mukherjee2021 | 144079 | ok | ok | ok | ok | 3 reported |
| bioscreen_generation_time_mukherjee2021 | 2015 | ok | ok | ok | ok | 3 reported |

Scan-o-matic: 147456 released cells -> 144079 records (106997 targeting, 36842 spatial_control, 240 control_guide; 1644 unnamed and 1733 blank cells not stored as gene records). Bioscreen: 2400 cells -> 2015 (120 unnamed, 265 blank).
Genome findings: 1512 of 1616 systematic names (90 of 91 for Bioscreen) are not current S288C names (the strain is not S288C); reported only.
