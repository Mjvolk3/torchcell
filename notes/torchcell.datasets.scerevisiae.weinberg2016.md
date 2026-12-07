---
id: lc2d5y2ffhpi9zopvot8d3a
title: Weinberg2016
desc: ''
updated: 1796607398062
created: 1796607398062
---

## 2026.12.06 - Dev store build and verification (jobs 8622, 8623, 8629)

Stores under `/scratch/projects/torchcell-scratch/data/torchcell/`. Released rows equal stored values; no row is dropped (43 released zero RPF values are stored as zeros).

| Store | Records | Values stored | Released |
| --- | --- | --- | --- |
| ribosome_footprint_weinberg2016 | 1 | 5,295 RPF RPKM | 5,295 rows, 0 differences |
| rnaseq_rpkm_weinberg2016 | 4 | 21,172 RPKM (4 x 5,293) | 5,293 rows per table, 0 differences |

| Level | ribosome_footprint | rnaseq_rpkm |
| --- | --- | --- |
| L0 structural | pass, 1 record | pass, 4 records |
| L1 count | observed 1 = expected 1 | observed 4 = expected 4 |
| L1 replicate_groups | pass, 1 distinct profile | pass, 4 distinct profiles |
| L2 rpkm_value_fidelity | pass, 5,295 values | pass, 21,172 values |
| L3 measurement_type_consistent | pass, `ribosome_profiling_rpf_rpkm` | pass, `rnaseq_rpkm` |
| L3 reference_finite | pass | pass |
| L4 gene_containment_sgd (finding, never gates) | 1.000 of 5,295 | 0.962 of 5,293 (suffixed ORFs printed without the hyphen, stored as released) |

Reports: `<store>/preprocess/verification_report.json`. The CLI reports `no_per_dataset_verifier`, so the family runner (`verify_rnaseq_store`) was run for these two stores only, under slurm.
