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

## 2026.12.02 - Independent review

Recount from the mirror files: the TPM matrix has 176 library columns and 6,512 feature rows (92 `ERCC-*`), no repeated feature; `GSE201387_RAW.tar` holds 176 count files of 6,517 rows each (6,512 features plus the five HTSeq summary rows), no repeated row; the two series matrices title 176 unique libraries (single-cell AAS 20, GS 47, isotonic 38, hypotonic 12; bulk AAS 59). Stored LMDB entries: 117 and 59. Released 176, stored 176, difference 0.

Checked: no record is dropped, filtered or deduplicated; no annotation is read to key a record; `A23`/`YAL001C` = 18.77, `A23`/`YGR192C` = 48701.18 and `H6P11`/`ERCC-00002` = 315.44 TPM and 1192 counts match the raw files; four `SOURCED_VALUES` quotes were found verbatim in `paper.md` (sha256 `526b0056...`).

Fixed:

- `Environment.duration_hours` was an untyped None. It now carries a `not_reported_by_primary` gap that quotes the one range the Methods state ("Cells were exposed to the treatment for 0.5 \~ 2.0 h before manual harvest"); no per-library exposure time is released, and none is stated for the bulk population spheroplasts.
- `read_counts` kept the last value when a count file repeated a row; it now refuses, as `read_tpm` already did.

Rebuilt under slurm jobs 8288 (117 records) and 8289 (59 records) with `--retire-existing --verify`; `run_rnaseq` (job 8290) passed every rule of the table above on both stores.

Not stored, unchanged: the 880 HTSeq summary values (5 per library, written to `preprocess/libraries.json`), and the bulk RNA input amount, which is not a released column. The candidate table row lists accession `GSE201386`; the paper and the deposit are `GSE201387`. That row is left as the owner wrote it.
