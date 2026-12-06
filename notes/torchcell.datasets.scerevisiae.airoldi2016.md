---
id: p8rph6nql7xz5celqg55jyc
title: Airoldi2016
desc: ''
updated: 1796248372243
created: 1796248372243
---

## 2026.12.02 - Dev build and verification

`MicroarrayRatioAiroldi2016Dataset` (GSE57293): 102 arrays released, 102 records stored, no difference. Build job 8297; store `/scratch/projects/torchcell-scratch/data/torchcell/microarray_ratio_airoldi2016`.

| Level | Rule | Result |
| --- | --- | --- |
| L0 | structural | 102 records validated |
| L1 | count | observed 102, expected 102 |
| L2 | ratio_finite | 638112 values checked |
| L2 | reference_keys_match_experiment | all 102 references match |
| L2 | released_ratio_fidelity | 102 arrays (638112 values) stored exactly, each once |
| L3 | reference_ratio_zero | reference log2 ratio == 0 for all 638112 values |
| L3 | sourced_value_audit | 14 sourced values backed by verbatim quotes |
| L4 | genome-reference rules | 0 findings reported, none gate |

## 2026.12.02 - Independent review

Recount from the pinned files in `$DATA_ROOT/torchcell-raw/airoldiSteadystateDynamicGene2016/data/` with a separate parser (not the loader's): the four series matrices hold 42 + 46 + 8 + 6 = 102 arrays, 6,256 `ID_REF` rows each, no repeated `ID_REF` in any matrix, no empty or null cell, 638,112 values. The family SOFT file lists the same 102 `^SAMPLE` blocks, each table `ID_REF\tVALUE` with 6,256 rows. Opening the dev store's LMDB (102 records, keys `0`..`101`) and matching each record to its matrix column: all 102 `expression_log2_ratio` dicts equal the released column exactly. Released 102 arrays, stored 102 records, difference 0.

Title versus characteristic: the GPL7293 matrix shows the nutrient and the `steady-state or pulse` characteristics shifted by one sample at the start of each block (GSM1378709, 713, 717, 721, 725; GSM1378725 `400uM Glutamine Pulse t=0 min` carries `Glutamate` and `steady-state`). The supplementary file name of each of the five repeats its title, so the title is the sample's own statement.

Quotes re-read in the mirror: the common-reference sentence (`0.12 h<sup>−1</sup>`), the pulsed-chemostat sentence (`0.12 V/h`, the OCR's rendering) and the strain sentence are verbatim in `paper.md` (sha256 `84a65778...64724`); the GEO medium recipe is verbatim in the GPL7293 matrix. The Methods also state the pulse size: "a single bolus of proline, glutamine, or a mix of both was added to the chemostat to a final concentration of 80 or 800 μM nitrogen", consistent with the titled compound molarities (400 uM glutamine, 800 uM proline, 20 uM glutamine + 40 uM proline).

What the source carries that is not stored, with counts:

| Item | Count | Reason |
| --- | --- | --- |
| GEO per-sample supplementary files (`GSM..._<title>.txt.gz`, Agilent Feature Extractor output) | 102 files | channel intensities behind the released `VALUE`; the processed log2 ratio is the record, the files are not mirrored |
| Platform-table rows with no sample value | GPL7293 64, GPL9294 75, GPL16244 61, GPL11382 0 | annotation rows (6,320 / 6,331 / 6,317 / 6,256 rows against 6,256 measured IDs); no value is released for them; the tables are written verbatim to `preprocess/platform_<GPL>.tsv` |
| Supplemental Table S6 ("the entire data set of processed log2 ratios") and Table S7 | 2 tables | not in the mirror; S6 restates the processed ratios GEO releases (identity not checked) |
| SRA PRJNA246199 RNA-seq | 1 project | a different assay (glutamine batch, 24 h, replicate cultures) |
| 4-thiouracil pulse-chase qPCR (GAP1, DIP5) | no per-record release | values appear only in a figure |

No rule violation found: nothing is filtered, collapsed or deduplicated; no annotation or synonym table is read (values are keyed by the released `ID_REF`, probe names on 94 arrays and ORF names on 8); every non-column value is a `SourcedValue` with a verbatim quote and sha256 or a typed `ProvenanceGap` (`n_replicates`, pulse `solvent`); the tests assert exact counts and values. The branch's tests pass (214 passed without `--data`; the four `--data` tests pass against the mirror), the changed modules have 100% line coverage, strict mypy on the changed files is clean, and `check_schema_change_records.py` and `check_candidate_verdicts.py` pass. The store was built at `bbded96fb` (clean tree); the loader has not changed since, so no rebuild.
