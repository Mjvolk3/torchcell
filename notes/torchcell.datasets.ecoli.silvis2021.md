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

## 2026.12.07 - Review: every released row stored under its released name

The first build (job 8777) stored 579 of 585 released rows: it resolved each Table S3 `Gene` symbol to a BW25113 locus tag through the annotation and dropped the 6 rows whose label has no single locus (`C0614` x2, `rfp`, `sroE`, `tpke11` x2), a genome gate the 2026-10-12 owner rule forbids. The note above also gave 579 as the released count; Table S3 releases 585 (346 uninduced + 239 induced), counted from `si7.xlsx`.

The loader now reads no annotation. Each record carries one `ReleasedIdentifierPerturbation` of kind `crispr_interference`: `systematic_gene_name` and `perturbed_gene_name` are the released `Gene` symbol verbatim, `strain_label` the `Spacer.ID`, and the Table S1 spacer rides on the `CrisprConstruct`, as in Rousset 2018 and Cui 2018. Each condition's reference median is over all of its released strains.

Rebuild job 8784 (`--retire-existing --verify`): 585 records stored of 585 released rows, 0 dropped; store 2.2 MB.
Report: `/scratch/projects/torchcell-scratch/data/torchcell/ecoli_morphology_silvis2021/preprocess/verification_report.json`

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | pass, 585 records validated |
| L1 | count | gate | pass, 585 of 585 |
| L1 | pair_uniqueness | gate | pass, 585 unique (strain, environment) |
| L1 | assay_coverage | gate | pass, 4 features in all records |
| L1 | provenance_gaps | gate | pass, 239 documented gaps (the IPTG compound's deferred inchikey) |
| L2 | value_fidelity | gate | pass, 2340 values finite |
| L2 | cv_nonnegative | gate | pass, 1170 CVs |
| L2 | uncertainty_sanity | gate | pass |
| L3 | vocabulary_parity | gate | pass |
| L3 | reference_populated | gate | pass |
| L3 | compound_identity | gate | pass |
| L3 | media_compound_identity | gate | pass |
| L3 | media_membership | gate | pass |
| L1 | canonical_gene_names | report | finding: 361 released symbols are not BW25113 locus tags |
| L4 | gene_containment_sgd | report | finding: 0.000 of 361 symbols are BW25113 locus tags |
| L4 | current_genome_genes | report | finding: 361 symbols absent as locus tags |

The genome-reference rows are findings, not gates: the records are keyed by released symbol and the join to BW25113 loci happens downstream.
