---
id: 3g8qcya2ygi9afcaikmu641
title: Cuperus2017
desc: ''
updated: 1796618462302
created: 1796618462302
---

## 2026.12.06 - Dev store build and L0-L4 verification

Built under slurm with `--retire-existing --verify` (`gilahyper_build_dataset_lmdb.slurm`). Native: job 8586, 211 s. Random: the first build, job 8585, was OOM-killed at the 64 GB slurm cap in the reference-index step (maximum RSS 67 GB); job 8606 rebuilt it with `--mem=200G` (maximum RSS 131 GB, 3 h 39 min, no code change). Every record's reference restates its own reading, so the Random store holds 489,348 distinct references and `experiment_reference_index.json` is 19 GB. The store therefore measures about 27 GB (7.5 GB LMDB, 19 GB reference index, 26 MB raw), not the 8 GB estimated.

Neither class has a per-dataset verifier; the family runner `verify_pooled_growth_selection_dataset` covers both (Random job 8621, 3 h 24 min; Native run directly). The first Native run failed three `provenance_audit` checks because the pinned quotes differed from the OCR text (superscript markup `series<sup>10</sup>`, and the prime character in "5′ UTR"); the quotes were corrected to match `paper.md` verbatim and both stores then passed.

| Level | Check | Class | Random (stored 489,348; released 489,348) | Native (stored 11,856; released 11,856) |
| --- | --- | --- | --- | --- |
| L0 | structural | gate | 489,348 records validated | 11,856 records validated |
| L1 | count | gate | observed 489,348, expected 489,348 | observed 11,856, expected 11,856 |
| L1 | sequence_uniqueness | gate | 489,348 distinct sequence identifiers | 11,856 distinct sequence identifiers |
| L2 | value_fidelity | gate | 489,348 values checked | 11,856 values checked |
| L2 | released_values | gate | all match release, max abs delta 0.0 | all match release, max abs delta 0.0 |
| L3 | units_declared | gate | all records name units, reporter, readout | all records name units, reporter, readout |
| L3 | sequence_is_the_genotype | gate | all records carry their own sequence | all records carry their own sequence |
| L3 | uncertainty_is_typed_or_gapped | gate | 0 typed, 489,348 typed gap | 0 typed, 11,856 typed gap |
| L3 | provenance_audit (11 values) | gate | 11 of 11 quotes found in paper.md | 11 of 11 quotes found in paper.md |
| L4 | read_depth | gate | minimum input reads 1, selection reads 0 | minimum input reads 0, selection reads 0 |

No genome-reference rule applies to either store (no finding-class rule fired). Verdict: PASS for both. Reports:

- `/scratch/projects/torchcell-scratch/data/torchcell/random_utr_growth_cuperus2017/preprocess/verification_report.json`
- `/scratch/projects/torchcell-scratch/data/torchcell/native_utr_growth_cuperus2017/preprocess/verification_report.json`
