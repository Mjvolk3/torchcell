---
id: q5mleg75ehco9a5tafm703g
title: Jervis2019
desc: ''
updated: 1797492470572
created: 1797492470572
---

## 2026.12.17 - Dev store build and L0-L4 verification

Built under slurm (jobs 9863, 9864) with `--retire-existing --verify`. Both stores pass.

| Level | Rule | Class | pGLlib (Table S2) | pMVAlib (Table S4) |
|---|---|---|---|---|
| L0 | structural | gate | 60 records validated | 39 records validated |
| L1 | count | gate | 60 of 60 released | 39 of 39 released |
| L1 | one record per released clone (multiset of RBS signatures equals the mirror's) | gate | pass; 43 unique signatures, 17 records repeat one | pass; 38 unique, 1 repeats |
| L2 | value fidelity | gate | 60 values | 39 values |
| L3 | n=1 culture against unit reference | gate | pass | pass |
| L3 | records join mirror clones by RBS sequences | gate | pass (multiset equal) | pass (multiset equal) |
| L4 | stored fold change equals workbook cell | gate | 60 agree within 1e-9 | 39 agree within 1e-9 |
| L4 | perturbed-gene containment in DH10B ASM1942v1 | report | 0 measured genes, nothing to check | 0.000 of 1 gene (finding only) |

Distinct released clone ids can carry identical per-gene RBS sequences with different measured values, so the signature is not a unique key. Both stores keep every clone row; nothing is held out (released 60 + 39, stored 60 + 39).
The DH10B assembly was added to the verifier's gene-universe table (`BACTERIAL_GENE_ASSEMBLIES`).
