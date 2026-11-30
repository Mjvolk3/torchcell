---
id: 7vlsr45hxv91fwwti29ivxn
title: Mukherjee2021
desc: ''
updated: 1796062212447
created: 1796062212447
---
## 2026.11.30 - Loader: seven stores from the authors GitHub release

Mukherjee 2021 (mSystems, `10.1128/msystems.00418-21`), CRISPRi of essential genes on acetic acid. The loader reads `Data1.xlsx` (per-colony Scan-o-matic release, 73,728 rows = 24 plates x 2 rounds x 1,536 positions) and `Data5.xlsx` (Bioscreen validation, 200 wells) from the raw mirror, each pinned by sha256 against the mirror manifest.

- `GenerationTimeMukherjee2021Dataset`, `CellYieldMukherjee2021Dataset`, `LscGenerationTimeMukherjee2021Dataset`, `LscCellYieldMukherjee2021Dataset`: one record per (colony, condition), 144,079 of 147,456 released cells each. Held out: 1,644 cells on the 822 positions naming no strain (151 carry a value) and 1,733 blank cells.
- `BioscreenGenerationTimeMukherjee2021Dataset`, `BioscreenLagTimeMukherjee2021Dataset`, `BioscreenYieldMukherjee2021Dataset`: one record per culture and quantity, 2,015 of 2,400 cells each (120 on BLANK wells, 265 blank). The lag's time unit is not printed by the article or the README, so its `units` is a typed gap.
- Not stored: `LPI_*` (exactly AA_NORM - CTRL_NORM, checked each build), Data2 (Data1 LSC less the plate median, measured), Data3/Data4 gene lists, Data5 `CTRL_GT_Mean_all` / `LPI_GT_Mean_all` (Data2 columns repeated).
- Controls (20 nonhomologous guides, 18,432 spatial-control colonies) are records with an empty genotype. Targeting strains go on the placed CRISPRi leaf only when GENE, guide-name target and a 20-nt spacer agree; otherwise on `ReleasedIdentifierPerturbation` with the guide name as `strain_label`.

Every quote is checked verbatim against its pinned source by `test_every_sourced_quote_is_verbatim_in_its_pinned_source`.

## Build verification (L0-L4)

Stores built under `$DATA_ROOT/data/torchcell/<slug>`; verified by the environment-response family runner. All seven PASS.

| Store | Records | L0 | L1 | L2 | L3 | L4 (genome findings, not gated) |
|---|---|---|---|---|---|---|
| generation_time_mukherjee2021 | 144079 | ok | ok | ok | ok | 3 reported |
| cell_yield_mukherjee2021 | 144079 | ok | ok | ok | ok | 3 reported |
| lsc_generation_time_mukherjee2021 | 144079 | ok | ok | ok | ok | 3 reported |
| lsc_cell_yield_mukherjee2021 | 144079 | ok | ok | ok | ok | 3 reported |
| bioscreen_generation_time_mukherjee2021 | 2015 | ok | ok | ok | ok | 3 reported |
| bioscreen_lag_time_mukherjee2021 | 2015 | ok | ok | ok | ok | 3 reported |
| bioscreen_yield_mukherjee2021 | 2015 | ok | ok | ok | ok | 3 reported |

Scan-o-matic: 147456 released cells -> 144079 records (106997 targeting, 36842 spatial_control, 240 control_guide; 1644 unnamed and 1733 blank cells not stored as gene records). Bioscreen: 2400 cells per quantity -> 2015 (120 unnamed, 265 blank), for each of GT, Lag and Yield.
Genome findings: 1512 of 1616 released GENE cells (90 of 91 for Bioscreen) are not current S288C systematic names, because the release's GENE column is mostly gene symbols (`AAR2`, `ACT1`), stored as released on `ReleasedIdentifierPerturbation`; reported only, never gated.

## 2026.11.30 - Review: the Bioscreen lag and yield are stored

The independent review recounted the release (Data1: 73,728 rows, 147,456 cells per quantity, 144,079 with a named strain and a value; Data5: 200 wells, 2,400 cells per quantity, 2,015 with a named strain and a value) and found one drop: the first loader stored Data5's generation times and held out its 2,015 `Lag` and 2,015 `Yield` values for want of a `MeasurementType` member. An added enum member is additive and is not a sign-off kind, so the review added `MeasurementType.lag_time` and `MeasurementType.optical_density_yield` (both absolute; SchemaChangeRecord `2026-11-30-mukherjee2021-lag-time-and-optical-density-yield`, rebuild scope `full_kg_rebuild`, `pr` unset until the PR is open) and two stores. All seven stores were rebuilt under the new schema.

Left for the owner:

- The candidate table row carries a wrong DOI (`10.1128/mSystems.00410-21`) and last author (`Nystrom T`); the paper is `10.1128/msystems.00418-21`, last author Nygard. The gate verdict's G4 key was built from the wrong DOI. No other module holds either DOI or the citation key, so the overlap conclusion stands.
- The schema-change record is agent-authored and unsigned, as the rules allow for an additive member; the names `lag_time` and `optical_density_yield` are the owner's to revise before landing.
