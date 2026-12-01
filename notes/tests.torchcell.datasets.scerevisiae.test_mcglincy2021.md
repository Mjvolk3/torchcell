---
id: 7ad8a4u1aqyd6x4tdwarwjx
title: Test_mcglincy2021
desc: ''
updated: 1796064589416
created: 1796064589416
---

## 2026.11.30 - Tests for the McGlincy 2021 CRISPRi loader

Pure tests: the Table S1/Table S4 agreement guard (the row-shift check), the spacer
extraction from the released oligo, the guide-id target name, the placement rule
(systematic name -> `CrisprInterferencePerturbation`, released feature name ->
`ReleasedIdentifierPerturbation`), the signed log2 phenotype with its standard error, the
NIY425 background, and the closed retention arithmetic.

`--data` tests: every `SourcedValue` quote audited against the pinned `paper.md`, and
Table S4 counted row by row so 35,248 released rows, 35,246 records, 39,644
perturbations, 6,639 targets, 3,615 unannotated rows, 25,440 negative values and the
123,506-barcode sum are measured on the mirror rather than asserted from the prose.
