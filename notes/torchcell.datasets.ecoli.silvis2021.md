---
id: gy8f191wkq734t7ocxwrd8x
title: Silvis2021
desc: ''
updated: 1796689234364
created: 1796689234364
---

## 2026.12.07 - Dev store build and verification

Build job 8777 (`MorphologySilvis2021Dataset`), 579 records stored of 579 released strain-condition rows; store 2.4 MB.
Report: `/scratch/projects/torchcell-scratch/data/torchcell/ecoli_morphology_silvis2021/preprocess/verification_report.json`

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | pass, 579 records validated |
| L1 | count | gate | pass, 579 of 579 |
| L1 | pair_uniqueness | gate | pass, 579 unique (strain, environment) |
| L1 | assay_coverage | gate | pass, 4 features in all records |
| L1 | provenance_gaps | gate | pass, 237 documented gaps |
| L2 | value_fidelity | gate | pass, 2316 values finite |
| L2 | cv_nonnegative | gate | pass, 1158 CVs |
| L2 | uncertainty_sanity | gate | pass |
| L3 | vocabulary_parity | gate | pass |
| L3 | reference_populated | gate | pass |
| L3 | compound_identity | gate | pass |
| L3 | media_compound_identity | gate | pass |
| L3 | media_membership | gate | pass |
| L4 | canonical_gene_names | report | 357 systematic names, all current |
| L4 | gene_containment_sgd | report | 1.000 of 357 genes in BW25113 |
| L4 | current_genome_genes | report | all 357 current |
