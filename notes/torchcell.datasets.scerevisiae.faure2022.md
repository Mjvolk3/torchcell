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

## 2026.12.05 - Independent review

Recount from `si/si9.xlsx` (sha256 `b5b244fb...`), read with openpyxl and not through the
loader: 607,571 released rows of Table S6, no blank rows, no duplicate (`protein`,
`pca_type`, `aa_seq`). GRB2-SH3 Binding 33,442, GRB2-SH3 Abundance 63,367, PSD95-PDZ3
Binding 8,252, PSD95-PDZ3 Abundance 6,977 (112,038 yeast rows, all stored) and GB1
Binding 495,533 (held out: in vitro selection, no host). An independent script compared
every yeast row with the rebuilt store: 112,038 stored, 0 value mismatches, 0 duplicates,
0 released yeast rows missing.

Fixed: the loader stored `Environment.temperature = 30 C` as a labeled inference. The
Supplementary Methods state 30 C and 200 rpm agitation only for the input cycle
("Cells were grown for 4 generations at 30ºC under constant agitation at 200 rpm."); the
competition cycle the fitness is measured in states neither. Temperature and aerobicity
are now typed `ProvenanceGap`s (the choe2019 precedent), and the dev store was rebuilt
(slurm job 8529, `--retire-existing --verify`). Three quotes were reopened in the mirror
and are verbatim: the strain (paper.md, Reporting Summary), the competition medium
(si1.docx) and the GB1 in vitro sentence (paper.md, with its no-break space).

Family runner `run_protein_fragment_complementation` on the rebuilt store: slurm job 8531,
47 min, exit 0, every L0 to L3 check passed (112,038 records typed or gapped, 21 quotes
verbatim); no genome-reference finding was raised.
