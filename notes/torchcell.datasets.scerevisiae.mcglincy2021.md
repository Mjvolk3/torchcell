---
id: jbqqkmn4s1vz3x98q0xfkl8
title: Mcglincy2021
desc: ''
updated: 1796064581132
created: 1796064581132
---

## 2026.11.30 - McGlincy 2021 genome-scale CRISPRi guide fitness

`CrispriGuideFitnessMcGlincy2021Dataset` serves Table S4 (Additional file 5) of
McGlincy et al. 2021, BMC Genomics 22:205 (`10.1186/s12864-021-07518-0`), one
`EnvironmentResponseExperiment` per released guide RNA.

- Released rows 35,248 = 35,246 stored guide records + the `Empty` row (the no-guide
  internal negative controls, stored as the phenotype reference) + the `bad` row (the
  pooled estimate over the 20,933 barcodes whose linked guide carries a cloning or
  synthesis error, which names no guide and no gene).
- 39,644 perturbations: one per gene the release names for a guide (30,876 records with
  one target, 4,342 with two, 28 with three). 39,504 go on
  `CrisprInterferencePerturbation` and 140, whose released name is a non-ORF SGD feature
  name, on `ReleasedIdentifierPerturbation` with `released_kind=crispr_interference`.
- 3,615 records carry no released target gene (the authors' TSS/CDS window assigns none)
  and are keyed by the gene the released guide id names, which the perturbation
  description states in words.
- The `nbc` column ties the store to the paper: 102,406 stored + 20,933 + 167 = 123,506,
  the paper's own barcode count. The paper's prose "35,223 guide RNAs" is 23 below the
  released table's guide rows and no stated rule removes 23 rows, so every released row
  is stored and the difference is reported in `preprocess/build_accounting.json`.
- Value: `lfcMean`, the fitness score log2 s, signed (25,440 negative), with `lfcSE` as a
  standard error over `nbc` barcode lineages. Environment: the paper's minimal media
  (no readable amounts; the recipe sentence prints ten-fold strengths) at 30 C with
  250 ug/L anhydrotetracycline, 11.25 generations.
