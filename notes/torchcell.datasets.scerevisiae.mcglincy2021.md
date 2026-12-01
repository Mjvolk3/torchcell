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
- Review (2026-11-30): Table S4 is read with `float_precision="round_trip"`; the default
  pandas parser had misread 1,865 `lfcMean` and 70 `lfcSE` decimals by one ulp. All
  35,246 stored values now equal the released decimals exactly. The `bad` row is held
  out, with its released values in `build_accounting.json` `held_out_rows` and the
  authors' own exclusion quoted ("We excluded $\sim 1 0 \%$ of barcodes that were linked
  to guides with errors introduced in cloning and synthesis (Fig. 3c).").

## Build verification (CrispriGuideFitnessMcGlincy2021Dataset)

Stored records: 35,246 (released 35,248 rows of Table S4 minus the `Empty` and `bad` rows, see `preprocess/build_accounting.json`). Report: `preprocess/verification_report.json` (PASS).

| Level | Rule | Result |
| --- | --- | --- |
| L0 | structural | 35,246 records validated |
| L1 | count | 35,246 = expected 35,246 |
| L1 | pair_uniqueness | 35,246 unique |
| L1 | provenance_gaps | 140,984 documented gaps, 1 deferred field (inchikey) |
| L2 | value_fidelity | 35,246 values checked |
| L2 | se_nonnegative | pass |
| L2 | interval_orientation | 0 of 0 intervals |
| L2 | uncertainty_sanity | pass |
| L3 | measurement_type_consistent | log2_ratio |
| L3 | reference_zero | reference == 0 for all records (the score's defined zero, no SE, `n_samples` gap; released Empty row 0.0444 +/- 0.0050, n=167 kept verbatim in the reference `units` and in `held_out_rows`) |
| L3 | environment_perturbed | all 35,246 |
| L3 | compound_identity | pass |
| L3 | media_compound_identity | pass (typed gaps) |
| L3 | media_membership | 35,246 derive from SD |
| L4 | gene_containment_sgd | 0.995 of 6,639 genes (finding-class rows: 33 systematic names absent from current genome over 135 records; reported, not gated) |
