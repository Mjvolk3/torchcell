---
id: ueiorq7xoygu6coehfnnxww
title: Roy2018
desc: ''
updated: 1796689011519
created: 1796689011519
---

## 2026.12.07 - Dev store build and L0-L4 verification

Store: `/scratch/projects/torchcell-scratch/data/torchcell/sec14_growth_roy2018` (slurm job 8764, 34 MB). 7476 records stored, 7476 expected; gene set size 1, 178 references.

| Level | Rule | Result |
|---|---|---|
| L0 | record_count | pass, 7476 of 7476 |
| L1 | schema and typing | pass (store built and read back) |
| L2 | value_and_identity_fidelity_to_table_2 | pass, 7476 of 7476 equal their released cell and identity |
| L3 | provenance_audit | pass, 5 values backed by verbatim quotes in paper.md |
| L4 | genome-reference rules | 0 findings, reported not gated |

## 2026.12.07 - Independent review

- Recount of `si3.xlsx`, sheet `OD measurements`: 84 well columns x 89 cycles = 7476 numeric cells, none non-numeric, no duplicate well. Every row A-D header carries `-8uM` and no row E-H header does. Released 7476, stored 7476, difference 0.
- Each of the five paper quotes occurs exactly once in `paper.md`. The SEC14 validation paragraph states no temperature. The 30 C stated elsewhere in the Methods belongs to the Infinite-reader 48-well assays, so temperature remains a typed gap.
- Fixed: the temperature gap note said the logged reader `Temp` spans 29.9-30.2 C, but the sheet spans 29.7-30.2 C. The ledger entry for Supplementary Table 1 now carries its count: 24 per-plate rows in the OCR `si/si2.md`, not stored because they are an editing-efficiency validation.
- Rebuilt under slurm job 8779 with `--retire-existing --verify`: 7476 records; L0 and L2 pass 7476 of 7476; L3 five quotes verbatim; 0 genome-reference findings.
