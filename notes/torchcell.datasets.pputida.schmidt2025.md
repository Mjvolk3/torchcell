---
id: ru97z7mfybq5u4irec1wjc4
title: Schmidt2025
desc: ''
updated: 1796689943089
created: 1796689943089
---

## 2026.12.07 - Dev store verification (L0-L4)

Store: `/scratch/projects/torchcell-scratch/data/torchcell/three_hydroxyacid_titer_schmidt2025` (3 records stored, 3 released numerically in the article body; slurm job 8787, `--retire-existing --verify`, outcome passed).

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural: 3 records validate as ProductTiterExperiment | gate | ok |
| L1 | count: observed 3, expected 3 | gate | ok |
| L2 | value fidelity: 3 values checked | gate | ok |
| L3 | titer unit is mg/L stored as ug/mL | gate | ok |
| L3 | every uncertainty is a released sample SD over n = 3 biological replicates | gate | ok |
| L3 | yield and productivity are typed gaps | gate | ok |
| L3 | every genotype carries one LipPKS and at least two chassis deletions | gate | ok (job 8786 failed on a wrong perturbation-type string, fixed to `deletion_strain`) |
| L4 | stored titer vs results prose: 3 entities agree within 1e-09 | gate | ok |
| L4 | perturbed gene containment in pputida_KT2440_ASM756v2: 1.000 of 6 | finding, never gated | ok |
