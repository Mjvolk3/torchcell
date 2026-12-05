---
id: s14q3a3wxtf2fiugquwd57r
title: Faure2022
desc: ''
updated: 1796486517885
created: 1796486517885
---

## 2026.12.05 - Dev store build and L0-L4 verification

Build: slurm job 8524, `--retire-existing --verify`, 179 s. Stored 112,038 records
(released rows for the four yeast libraries 112,038; the 495,533 GB1 rows of Table S6
are an in vitro selection with no host and are held out, as the runner records).
Store: `$DATA_ROOT/data/torchcell/protein_fragment_complementation_faure2022`, 1.8 GB processed.
Verification: family runner `run_protein_fragment_complementation`, slurm job 8525, 53 min.
All checks passed; no genome-reference finding was raised.

| Level | Check | Result |
|---|---|---|
| L0 | structural | 112,038 records validated |
| L1 | count | observed 112,038, expected 112,038 |
| L1 | variant_uniqueness | 112,038 distinct (protein, assay, variant) keys |
| L2 | value_fidelity | 112,038 values checked |
| L2 | released_values | all stored records equal their released row; all released rows stored |
| L3 | assay_fields_declared | units, reporter and partner named on all records |
| L3 | variant_is_the_genotype | variant sequence on every genotype |
| L3 | hamming_distance_matches_sequence | holds over 4 libraries |
| L3 | uncertainty_is_typed_or_gapped | 112,038 typed, 0 gapped |
| L3 | sample_size_is_stated_or_gapped | 0 stated, 112,038 typed gap |
| L3 | provenance_audit | 28 quotes found verbatim in paper.md, si1.docx, si9.xlsx |
| L4 | genome-reference rules | findings only, none raised |
