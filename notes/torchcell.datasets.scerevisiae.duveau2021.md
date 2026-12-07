---
id: vxhs6pzx7zvi5qhuo9p8okg
title: Duveau2021
desc: ''
updated: 1796605206918
created: 1796605206918
---

## 2026.12.06 - Dev store build and verification (L0-L4)

Built under slurm (jobs 8613, 8614, `--retire-existing --verify`); family runner `run_promoter_activity` run as job 8615. Records stored equal records released (no withdrawals, nothing held out).

| Level | Check | Single-site (41 records) | EMS (93 records) |
| --- | --- | --- | --- |
| L0 | structural: records validate | pass | pass |
| L1 | count: observed vs expected | 41 / 41 | 93 / 93 |
| L1 | reading_uniqueness | pass | pass |
| L2 | value_fidelity (finite, non-negative) | pass | pass |
| L3 | units_declared | pass | pass |
| L3 | reference_is_the_control_reading | pass | pass |
| L3 | provenance_audit (verbatim quote in paper.md) | pass | pass |
| L3 | promoter_gene_is_a_locus (genome-reference, finding only) | 0 genes; 41 records carry no gene | 0 genes; 93 records carry no gene |
| L4 | genome-reference rules | findings, never gates | findings, never gates |

Reports: `$DATA_ROOT/data/torchcell/promoter_activity_{single_site,ems}_duveau2021/preprocess/verification_report.json`.
