---
id: s9btgwdtnxzxsq2n0qieczp
title: Gasch2001
desc: ''
updated: 1796992258937
created: 1796992258937
---

## 2026.12.11 - Dev store build and L0-L4 verification

Built under slurm (jobs 9243, 9244) with `--retire-existing --verify`.

| Level | MicroarrayRatioGasch2001Dataset | GenomicDnaRatioGasch2001Dataset |
|---|---|---|
| L0 structural | 49 records validated | 3 records validated |
| L1 count | observed 49, expected 49 | observed 3, expected 3 |
| L1 released_value_count | 289972 stored of 289972 released cells (49 mrna columns) | 18102 of 18102 (3 genomic_dna columns) |
| L2 released_column_fidelity | 49 of 49 columns verbatim | 3 of 3 columns verbatim |
| L3 sourced_value_audit | 34 of 34 quoted | 34 of 34 quoted |
| L4 released_name_containment_sgd (finding, not a gate) | 6121 of 6167 released ORF names are S288C gene ids | 6121 of 6166 |

Estimated store size: 0.0069 GB and 0.00054 GB; measured on disk 9 MB and 2 MB.
