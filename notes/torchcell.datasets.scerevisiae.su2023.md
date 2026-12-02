---
id: ro1ps8tw7pjj5b5dnkpoqi0
title: Su2023
desc: ''
updated: 1796233266522
created: 1796233266522
---

## 2026.12.02 - Dev build and L0-L4 verification

Source: GEO GSE201387 (Su 2023, BMC Genomics 24:88). Builds ran under slurm jobs 8285 (`ScRnaseqSu2023Dataset`) and 8286 (`BulkDilutionRnaseqSu2023Dataset`) with `--retire-existing --verify`; the family runner `run_rnaseq` (job 8287) wrote the reports. The CLI reports `no_per_dataset_verifier`, so the family runner is the verifier.

| Store | Records stored | Released libraries | Difference |
| --- | --- | --- | --- |
| `scrnaseq_su2023` | 117 | 117 `single-cell` libraries (AAS 20, GS 47, isotonic 38, hypotonic 12) | 0 |
| `bulk_dilution_rnaseq_su2023` | 59 | 59 `bulk` libraries | 0 |

| Level | Rule | Class | scrnaseq_su2023 | bulk_dilution_rnaseq_su2023 |
| --- | --- | --- | --- | --- |
| L0 | structural | gate | pass, 117 records | pass, 59 records |
| L1 | count | gate | 117 of 117 | 59 of 59 |
| L1 | replicate_groups | gate | 4 (genotype, environment) groups | 1 group |
| L1 | replicate_id_per_library | gate | pass | pass |
| L2 | tpm_value_fidelity | gate | 761,904 values | 384,208 values |
| L2 | count_value_fidelity | gate | 761,904 non-negative integers | 384,208 non-negative integers |
| L3 | measurement_type_consistent | gate | `scrnaseq_full_length_tpm` | `rnaseq_tpm` |
| L3 | reference_finite | gate | pass | pass |
| L4 | gene_containment_sgd | finding, never gates | 0.921 of 6,512 genes in S288C | 0.921 of 6,512 genes in S288C |

Reports:

- `/scratch/projects/torchcell-scratch/data/torchcell/scrnaseq_su2023/preprocess/verification_report.json`
- `/scratch/projects/torchcell-scratch/data/torchcell/bulk_dilution_rnaseq_su2023/preprocess/verification_report.json`
