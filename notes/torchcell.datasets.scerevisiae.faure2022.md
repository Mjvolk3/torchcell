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

## 2026.12.07 - One leaf for DHFR complementation (owner ruling)

Owner ruling of 2026-12-07 (schema audit finding P3): the DHFR protein-fragment
complementation assay gets one leaf, `ProteinFragmentComplementationPhenotype`, and
Diss 2018 (#1411) builds on it instead of adding `ProteinInteractionScorePhenotype`.

Changes to the leaf:

- `pca_fitness` is now `pca_score` (with `pca_score_se`, `pca_score_uncertainty`,
  `pca_score_uncertainty_type`), `fitness_units` is `score_units`, and the scale is the
  required enum `ProteinFragmentComplementationScoreScale`:
  `log_enrichment_relative_to_wild_type` (Faure 2022, wild type = 0) or
  `generations_relative_to_wild_type` (Diss 2018, wild type = 1).
- `binding_partner` is now `interactor_b`; `interactor_a` (required) is the protein the
  library varies, here the released `protein` column.
- `input_count` and `output_count` are value-or-gap, `count_unit` is set exactly when
  a count is stored, and `library_id` and `replicate_id` are optional. A record is one
  replicate (`replicate_id`) or an aggregate (`n_samples`), never both.

The two score definitions, quoted:

- Faure 2022, Supplementary Methods (`si/si1.docx`, sha256 `2146fdb2...604f53`):
  "DiMSum calculates fitness scores for each variant i in replicate r as the natural
  logarithm of the enrichment score normalised to the wild-type or reference variant
  (wt):" and "Growth rates and fitness scores can therefore be seen to be related by a
  simple linear transformation:".
- Diss 2018, Figure 1 legend (`paper.md`, sha256 `e3e7da92...d20b8d`): "a PPI score
  that represents the number of generation of each variant relative to the wild-type
  interaction".

Both are a variant's growth in the DHFR selection, computed from input and output
sequencing frequencies and normalized to the wild type; one is a difference of logs and
the other a ratio of generations, so they share the leaf on two scales and are never
converted on the record.

For Faure 2022 the record count is unchanged (607,571 released rows, 112,038 stored,
495,533 GB1 in vitro rows held out). Each record gains two typed gaps (`input_count`,
`output_count`: Table S6 "contains DiMSum fitness estimates and associated errors for
all experiments" and no read counts). The dev store built on 2026-12-05 predates the
field renames and must be rebuilt before it is verified or admitted again.

## 2026.12.07 - Rebuilt dev store and L0-L4 verification

Build: slurm job 8692, `--retire-existing --verify`, 193 s, at commit fb7e4e84b (after the
schema rename). Stored 112,038 records; 495,533 GB1 in vitro rows held out (no host).
Verification: family runner `run_protein_fragment_complementation` (slurm job 8693, about
50 min; the build's own `--verify` reports no per-dataset verifier). PASS, no failed check,
no genome-reference finding.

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
| L3 | provenance_audit | all quotes found verbatim (paper.md, si1.docx, si9.xlsx) |
| L4 | genome-reference rules | none raised (findings only, never gates) |

## 2026.12.07 - Second independent review

Recount of `si/si9.xlsx` (sha256 `b5b244fb...`), sheet `TableS6`: 607,571 released rows,
no duplicate (`protein`, `pca_type`, `aa_seq`) key. Stored 112,038 (GRB2-SH3 Binding
33,442, Abundance 63,367; PSD95-PDZ3 Binding 8,252, Abundance 6,977). Held out 495,533
GB1 rows (in vitro selection, no host). A record-by-record comparison of the store with
the raw file (fitness, sigma, growth rate, its sigma, `Nham_aa`) found 0 missing and 0
mismatched records. All 24 `SOURCED_VALUES` quotes are verbatim in their pinned artifacts.

Fixed: `read_rows` now enforces `EXPECTED_HELD_OUT_ROWS` and `EXPECTED_RECORDS` (both were
declared and never checked); new tests pin those counts, and two `--data` tests check the
real Table S6 counts and wild-type values and every quote against its pinned artifact.
The adapter conf comment no longer says the environment is at 30 C.

Rebuild: slurm job 8699, `--retire-existing --verify`, 191 s, 112,038 records. Family
runner `run_protein_fragment_complementation`: slurm job 8701, 57 min, PASS. L0 112,038
validated; L1 count 112,038 of 112,038 and 112,038 distinct keys; L2 all 112,038 records
equal their released row and all released rows are stored; every L3 check and every
provenance audit passes; no genome-reference finding.
