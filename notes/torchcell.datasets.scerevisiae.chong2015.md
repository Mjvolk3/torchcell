---
id: 7d04lnsay85a2nf5o3p6v85
title: Chong2015
desc: ''
updated: 1796588765153
created: 1796588765153
---

## 2026.12.06 - Dev store build and L0-L4 verification

Built under slurm (jobs 8581-8584, `--retire-existing --verify`). Source: `torchcell/datasets/scerevisiae/chong2015.py`. Every gate-class rule passed on all four stores; the L4 genome rule is a finding, not a gate.

| Store | Stored records | L0 structural | L1 count (observed / expected) | L2 value fidelity | L3 genotype, environment, quotes | L4 gene_containment_sgd (report) |
|---|---|---|---|---|---|---|
| ProteinAbundanceChong2015Dataset | 70086 | pass | 70086 / 70086 | pass | pass | 4105 of 4117 released ORFs in S288C; 12 outside |
| ProteinMoleculesChong2015Dataset | 52608 | pass | 52608 / 52608 | pass | pass | 4090 of 4102; 12 outside |
| ProteinFoldChangeChong2015Dataset | 56061 | pass | 56061 / 56061 | pass | pass | 3909 of 3920; 11 outside |
| LocalizationChong2015Dataset | 50983 | pass | 50983 / 50983 | pass | pass | 4078 of 4090; 12 outside |

Outside ORFs (released names stored as released, nothing dropped): YAR044W, YBR100W, YDR474C, YFL006W, YFR024C, YGL046W, YGR272C, YJL012C-A, YJL018W, YJL021C, YPR090W (plus YJL017W in three stores).

Processed LMDB sizes on disk: 0.551 GB, 0.414 GB, 0.441 GB, 0.401 GB (abundance, molecules, fold change, localization).
