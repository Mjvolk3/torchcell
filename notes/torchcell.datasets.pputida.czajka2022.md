---
id: jzx3yvumao8dbp5pambr1pw
title: Czajka2022
desc: ''
updated: 1797495452868
created: 1797495452868
---

## 2026.12.17 - Dev store build and L0-L4 verification

Build: slurm job 9869 (`gilahyper_build_dataset_lmdb.slurm`, `--retire-existing --verify`), 1 s, 3 records stored (WT, Eng, PSP net-flux maps), gene_set 15, 3 experiment references. Store: `/scratch/projects/torchcell-scratch/data/torchcell/flux_czajka2022` (about 0.0001 GB). Report: `preprocess/verification_report.json`.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 3 records validated |
| L1 | count | observed 3, expected 3 |
| L1 | one_record_per_released_table | strains Eng, PSP, WT |
| L2 | value_fidelity_to_released_tables | 687 stored values equal Tables S4-S6, 0 mismatched |
| L3 | flux_interval_and_gapped_reference | 0 best fits outside their bounds; 3 of 3 references carry the unreleased-map gap |
| L3 | provenance_audit | 12 values backed by verbatim quotes in paper.md |
| L4 | perturbed_locus_in_kt2440_annotation | 13 of 13 loci are KT2440 gene rows (finding, never a gate) |

Released rows: 3 flux tables; stored records: 3; difference 0. Standard-error values are stored as the released confidence interval (see `preprocess/not_stored.json`).
