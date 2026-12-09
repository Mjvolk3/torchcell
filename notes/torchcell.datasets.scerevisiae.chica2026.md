---
id: uio9zjcxcdv67v7s3gtjh2d
title: Chica2026
desc: ''
updated: 1796817915714
created: 1796817915714
---
## 2026.12.09 - Chica 2026 autophagy imaging loader

`AutophagyImagingChica2026Dataset` (`torchcell/datasets/scerevisiae/chica2026.py`). Chica et al. 2026, *Nat Cell Biol* 28:465, doi:10.1038/s41556-025-01837-0. Genome-wide KO and DAmP screen with an mNeonGreen-Atg8 / Pep4-mCherry reporter, imaged hourly through 12 h of nitrogen starvation and 7 h of replenishment.

- **Source:** Dryad doi:10.5061/dryad.cfxpnvxdh (browser download, `DEPOSIT.md` in the raw mirror), `Data_File_S2.xlsx` (sha256 `a016f8b3...7dfb240`), sheet `Autophagy % DNN predictions`.
- **Records:** one per released row (well x phase x time point). 126,198 released = 125,849 stored + 349 held out.
- **Held out (349 rows, 18 wells):** `ORF` and `Gene` both empty, so the strain in the well is not stated (constitution principle 2). 14 wells with an empty `Type` (269 rows) and 4 flagged control wells of plate `KO Mix 2` (80 rows). Listed in `preprocess/held_out.csv`.
- **Phenotype:** `AutophagyImagingPhenotype` (new leaf, record `2026-12-09-autophagy-imaging-phenotype-leaf`), values keyed by classifier `30` and `22`. Empty `LO_*` cells are per-key typed gaps (19 `LO_30`, 23 `LO_err_30`, 4 `LO_err_22`).
- **Environment:** the medium at the time point (SD-N or SC), `duration_hours` the nominal time within the phase, the previous step as `pre_culture`.
- **Reference:** the `WT` wells pooled by cells at the same phase and time point (3,662 WT rows; at least 170 per time point).
- **Backgrounds:** JEY11511 (WT wells, 3,662 records), its SGA progeny (121,509 records: 106,901 kanMX4, 14,550 DAmP, 58 released identifiers), BY4741 with the reporters (678 records of the yel074w::his3MX6 control).
- **Store size estimate:** 3,193 bytes per record on a 9,642-record slice store (`du -sb processed`), so about 0.40 GB for 125,849 records.

### Follow-ups (contradictions stored as released)

- `Data_File_S1.xlsx` library maps disagree with the measurement sheet on some wells: the YEL074W control at positions the sheet labels `WT` (plates KO 45 to 50, 70 to 73, Mix 1), a BY4741-background WT on KO 29, and a different map for `DAmP Mix 10` (34 wells). The measurement row decides the record; ask the authors.
- `YPL154C` (PEP4) is a KO library member although every strain carries PEP4-mCherry.
- Three `ORF` cells are not systematic names (`YAL043C-a`, `YLR287-A`, `YML009c`); stored verbatim as released identifiers.

### Not loaded from the deposit

Curve fits (260,410 rows), goodness of fit (6,458), parameter statistics (101,529), parameter controls (12,636), mutant profiles (1,613), parameter groups (18): analysis of the stored measurements. Bayes factor tables (`Data_File_S7`), the repetition and validation screens (`Data_File_S10`), the rapamycin screen (`Data_File_S11`, 10,927 rows of the same quantity under four treatments) and the single-cell archive (`Data_File_S17.zip`) are left for follow-up loaders.
