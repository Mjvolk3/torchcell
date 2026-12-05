---
id: 4tsaia061segr14euctpftg
title: Sopko2006
desc: ''
updated: 1796465781344
created: 1796465781344
---

## 2026.12.05 - Dev store build and L0-L4 verification

Build: slurm job 8505, `OverexpressionToxicitySopko2006Dataset`, 1537 records stored from 1537 released score rows (Table S6 769 + Table S9 768). Counted and not stored: Table S7 184 rows, Table S8 120 rows (release ledger). Gene set 768, references 1. Estimated store size 0.0127 GB.

Verification: family runner `verify_environment_response_entry` (job 8507), report at `$DATA_ROOT/data/torchcell/overexpression_toxicity_sopko2006/preprocess/verification_report.json`. The build CLI reported no per-dataset verifier, so the family runner was run for this entry alone.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | 1537 records validated |
| L1 | count | gate | observed 1537, expected 1537 |
| L1 | pair_uniqueness | gate | 1537 unique (study, strain, condition) |
| L1 | provenance_gaps | gate | 6148 documented gaps over 1537/1537 records |
| L2 | value_fidelity | gate | 1537 values checked |
| L2 | se_nonnegative, interval_orientation, uncertainty_sanity | gate | 0 values (no uncertainty released) |
| L3 | measurement_type_consistent | gate | single type `ordinal` |
| L3 | reference_zero | gate | all references `no_change` |
| L3 | environment_perturbed, compound_identity, media_compound_identity, media_membership | gate | pass |
| L1 | canonical_gene_names | finding | 768 systematic names; 3 common names unplaced |
| L1 | construct_placement_states | finding | 1537 composition-only with typed gap |
| L4 | gene_containment_sgd | finding | 1.000 of 768 in S288C |
| L4 | current_genome_genes | finding | all 768 current |

Genome-reference rules are findings and gate nothing.

## 2026.12.05 - Independent review

Recount from the pinned workbooks with plain `xlrd`, independent of the loader:

| Table | File | Strain rows | Stored | Reason for any difference |
|---|---|---|---|---|
| S6 (toxicity score) | `si/si2.xls` | 769 | 769 | none |
| S9 (toxicity score) | `si/si3.xls` | 768 | 768 | none |
| S7 (27 morphology descriptors, Y/H/M/L) | `si/si2.xls` | 184 | 0 | no served class holds an eye-scored categorical morphology descriptor; schema decision |
| S8 (FACS DNA-content shifts) | `si/si2.xls` | 120 | 0 | no served class holds a DNA-content shift; schema decision |
| Total | | 1841 | 1537 | 304 held out, all from S7 and S8 |

The dev LMDB holds 1537 records (769 with `screen_id` "Table S6", 768 with "Table S9"); repeats (YLR054C in S6, YGR032W and YOR029W in S9), the two S6-only strains (YLR403W, YLR006C), the six discordant scores and the 28 green plus 1 pink fill marks all match the loader's ledger and the pinned test.

Table S9 also carries, on its stored rows, columns of the same kind as S7 and S8, held out by the same rule: 'oe phenotype' on 184 rows (183 are S7 strains; YMR052C-A 'hyperpol' is not in S7, which lists YLR006C instead) and 'FACS' on 120 rows (exactly the S8 strains, 9 of which S7 does not list, although the paper's Methods say the FACS strains were "The 184 strains identified as having a discernable morphological abnormality"). 'LF/GF?' (45 rows) and 'complex based on YPD?' (25 rows) are author annotations. The loader docstring now states this; it had said the S9 columns only restate S7 and S8.

Every `SourcedValue` quote in the loader (9) is a verbatim substring of `paper.md` or `si/si1.md` at the pinned sha256; the three read in context were `_SCORING` and `_LISTING` (paper.md Methods, line 173) and `_MEDIUM` (si/si1.md line 110). No annotation or synonym table is consulted; nothing is filtered, collapsed or deduplicated.

Gates run in the worktree: dataset, adapter, raw-pin, runner and build-time projection tests pass (the `--data` pinned-release test included); strict mypy on the 11 changed Python files is clean; diff coverage of the loader 98% (only `main()` uncovered) and adapter 100%; `check_schema_change_records`, `check_candidate_verdicts`, `test_quality_check`, `check_paired_tests` pass; `served_count_drift` reports 0 decreases; `onboarding register --check` reports the registry files current.
