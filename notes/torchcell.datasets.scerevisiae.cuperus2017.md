---
id: 3g8qcya2ygi9afcaikmu641
title: Cuperus2017
desc: ''
updated: 1796618462302
created: 1796618462302
---

## 2026.12.06 - Dev store build and L0-L4 verification

Built under slurm with `--retire-existing --verify`. Both stores read 0 records lost in the build manifest. Reports:

- `/scratch/projects/torchcell-scratch/data/torchcell/random_utr_growth_cuperus2017/preprocess/verification_report.json`
- `/scratch/projects/torchcell-scratch/data/torchcell/native_utr_growth_cuperus2017/preprocess/verification_report.json`

| Level | Check | RandomUtrGrowthCuperus2017Dataset | NativeUtrGrowthCuperus2017Dataset | Class |
| --- | --- | --- | --- | --- |
| L0 | records validate against the schema | 489348 | 11856 | gate |
| L1 | stored count equals released rows; one record per distinct sequence id | 489348 / 489348 | 11856 / 11856 | gate |
| L2 | values checked; match the release rows (max abs delta) | 489348, 0.0 | 11856, 0.0 | gate |
| L3 | units, reporter, growth-selection readout, own sequence on genotype | all records | all records | gate |
| L3 | uncertainty typed gap (release states none) | 489348 gaps | 11856 gaps | gate |
| L3 | source values backed by verbatim quote in paper.md | 11 quotes pass | 11 quotes pass | gate |
| L4 | read-count floor (input / selection) | 1 / 0 | 0 / 0 | gate |

All 20 results per store are gate-class and pass. No genome-reference rule fired, so there are no findings to list. Released rows equal stored records for both stores; nothing was dropped.
