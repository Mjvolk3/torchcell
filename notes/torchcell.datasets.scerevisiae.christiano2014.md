---
id: v812c6g5ys14yz231hcxybl
title: Christiano2014
desc: ''
updated: 1796605922620
created: 1796605922620
---

## 2026.12.06 - Dev store build and verification (L0-L4)

Build: slurm job 8616, `ProteinTurnoverChristiano2014Dataset`, 1 stored record (one wild-type BY4742 record holding all 3,772 released Table S1 rows), 0.00045 GB estimated. Verdict: PASS.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | 1 record validated |
| L1 | count | gate | observed 1, expected 1 |
| L1 | every_released_row_is_one_key | gate | 3772 released rows (pinned 3772); 0 of 8 stored maps depart from the released key set |
| L1 | wild_type_has_no_perturbation | gate | 0 perturbations over 1 record |
| L2 | value_fidelity | gate | 7544 values checked |
| L2 | stored_values_equal_table_s1 | gate | 0 of 3772 cells differ from the re-read release |
| L3 | half_life_is_ln2_over_rate | gate | max relative error 0.000899 (tolerance 0.002) |
| L3 | censored_half_lives_are_the_printed_bound | gate | 55 right-censored keys, 0 mismatches |
| L3 | record_is_its_own_reference | gate | 0 of 1 differ |
| L3 | measurement_type_is_the_stated_assay | gate | one assay type |
| L4 | gene_containment_sgd | report (finding) | 0.9799 of 3772 names are S288C systematic names (threshold 0.99); outside names such as `P0C2I7`, `P38088-2`, `YAR033W;YGL051W` are stored as released |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/protein_turnover_christiano2014/preprocess/verification_report.json`

## 2026.12.06 - Independent review recount

Recounted from the mirrored `si/si2.xlsx` (sha256 `b819e33c...`) with pandas, not the loader's reader (`/scratch/projects/torchcell-scratch/tmp/torchcell-onboarding/christiano2014/recount.py`, `storecheck.py`).

| Quantity | Release | Store |
|---|---|---|
| Table S1 data rows (Sheet1; Sheet2 and Sheet3 are empty) | 3,772 | 3,772 keys in 1 record |
| `n.d.` rate rows, all printing `>= 100` hours | 55 | 55 `right`, half-life 6,000 min, rate ln 2 / 6,000 |
| Numeric rows | 3,717 | 3,717 `uncensored`, rate and half-life equal the cells |
| Empty "ENSG" cell | 2 | keyed by UNIPROT and row (`P38088-2`, `P0C2I7`) |
| ORFs filed twice | 2 ORFs, 4 rows | 4 row-keyed keys, none preferred |
| Semicolon protein groups | 68 | 68, verbatim |
| R2 >= 0.9 | 3,676 | all 3,772 stored; R2 in the sidecar |

Every stored (key, rate, half-life, censoring) matches the released row: 0 of 3,772 differ. Held out and counted: Table S2 (S. pombe, 3,075 data rows in `si3.xlsx`) and Table S5 (50 wild-type over hrd1 fold changes, `si/si1.md`). Quotes checked verbatim in the mirror: the BY4742 strain sentence, the Kdil dilution-correction sentence and the R2 >= 0.9 filter sentence (`paper.md`, sha256 `ae0bea58...`); the full test module audits all 16 under `--data`.
