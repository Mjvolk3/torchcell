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
