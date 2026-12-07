---
id: 7but2edu6mo3ct7ppu1h4xn
title: Yofe2016
desc: ''
updated: 1796612505451
created: 1796612505451
---

## 2026.12.06 - Dev store build and L0-L4 verification

Build: slurm job 8637, `GfpAbundanceYofe2016Dataset`, 3197 records stored. Table S4 releases 1759 strains and 3518 cells; 3197 are numeric and stored, 321 are N/D and held out (released with no value).

| Level | Rule | Result |
|---|---|---|
| L0 | structural: records validate as `ExperimentType` | pass, 3197 records |
| L1 | count | pass, observed 3197, expected 3197 |
| L1 | release_cells_accounted | pass, 3518 cells = 3197 stored + 321 N/D |
| L2 | value_fidelity | pass, 3197 values |
| L2 | values_match_table_s4 | pass, 0 differing (sorted multiset comparison; LMDB order differs from release order) |
| L3 | one_tagged_orf_one_measurement | pass, 3197 of 3197 |
| L3 | reference_is_released_native_profile | pass, 3197 of 3197 |
| L4 | gene_containment_sgd (finding, not a gate) | 1629 of 1629 tagged ORFs are S288C systematic names |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/gfp_abundance_yofe2016/preprocess/verification_report.json`

## 2026.12.06 - Independent review

Recount from `si/si4.xlsx` (sha256 `fb6f8ac7...03be4`), read directly with openpyxl, not through the loader's parser: 1759 strain rows (1441 SWAT-GFP, 318 SWAT-SP-GFP), 3518 intensity cells. The generic (SWAT, SpNOP1) column holds 1629 numbers and 130 `N/D`; the native (seamless) column holds 1568 numbers and 191 `N/D`. Stored: 3197 = 1629 + 1568. Held out: 321 `N/D` cells, which the release header defines as "N/D - not determined" and which carry no value. 130 strains are `N/D` in both columns, so 1629 of the 1759 strains have at least one stored record; no strain has a native number without a generic one. One released value is exactly 0 and is stored as 0. The data test now compares every stored `(ORF, gene, library, measurement type)` key and value with this direct read.

Fixes made in review:

- `read_table_s4` used to fill a blank gene with the ORF and skip a row with a blank ORF. Neither occurs in the release, but both were silent rewrites; a blank gene or a row with content and no ORF now raises, and only a fully empty row is skipped.
- The L2 rule `values_match_table_s4` compared sorted lists pairwise, so one missing record misaligned every later pair and inflated the count (its own unit test failed). It now compares multisets and reports `n_missing` (released cells absent from the store) and `n_unexpected` (stored cells absent from the release).

What the release carries that this store does not hold (none of it is a GFP-abundance cell):

| Source | Rows | Content | Why not stored here |
|---|---|---|---|
| Table S4, columns 3-5 | 1759 each | SWAT GFP, mCherry and seamless GFP localization calls (manual, by eye) | a localization measurement, not abundance; a separate dataset class |
| Table S4, column 6 | 1759 | C' GFP localization quoted from Huh et al. 2003 | another paper's measurement |
| Table S5 | 316 | SP-library secretion (western blot ratio) under generic and native promoter, plus SWAT-SP-GFP and seamless intensity medians | secretion is another measurement; whether the S5 intensities duplicate the S4 cells is not yet checked |
| Table S6 | 727 | smORF localization (N' and C' tags) | localization |
| Table S7 | 57 | Pex3-RFP co-localization calls | co-localization |
| Table S8 | 25 genes | N'-GFP x N'-mCherry co-localization matrix | co-localization |
| Table S3 | 5796 | signal-peptide predictions by three programs | computational prediction, not a measurement |

Rebuild after the review fixes: slurm job 8638, `--retire-existing --verify` (the job 8637 store set aside as `processed.superseded.20261206-210745`), 3197 records, verify outcome passed.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | pass, 3197 records validated |
| L1 | count | pass, observed 3197, expected 3197 |
| L1 | release_cells_accounted | pass, 1759 strains, 3518 cells = 3197 stored + 321 N/D held out |
| L2 | value_fidelity | pass, 3197 values |
| L2 | values_match_table_s4 | pass, 0 released cells missing, 0 stored cells unexpected |
| L3 | one_tagged_orf_one_measurement | pass, 3197 of 3197 |
| L3 | reference_is_released_native_profile | pass, 3197 of 3197, 1568-protein native profile |
| L4 | gene_containment_sgd (finding, not a gate) | 1629 of 1629 tagged ORFs are S288C systematic names |
