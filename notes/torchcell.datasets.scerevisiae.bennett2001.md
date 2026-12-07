---
id: e6valr1yx96oabws503e8hy
title: Bennett2001
desc: ''
updated: 1796607093945
created: 1796607093945
---

## 2026.12.06 - Dev store build and verification

Store: `$DATA_ROOT/data/torchcell/dna_damage_sensitivity_bennett2001` (slurm job 8628, `--retire-existing --verify`). Released: 138 rows x 6 agent columns of Web Table A. Stored: 828 `DnaDamageSensitivityBennett2001Dataset` records. Not stored: 276 G2/M checkpoint cells (counted in `preprocess/dropped_records.json`). Gene set 138, experiment references 6. Report: `preprocess/verification_report.json` (family runner `verify_environment_response_entry`; the dataset module has no own verifier).

| Level | Rule | Class | Result | Detail |
| --- | --- | --- | --- | --- |
| L0 | `structural` | gate | ok | 828 records validated |
| L1 | `count` | gate | ok | observed 828, expected 828 |
| L1 | `pair_uniqueness` | gate | ok | 828 unique (study, strain, condition) records |
| L1 | `provenance_gaps` | gate | ok | 4140 documented gaps over 828/828 records |
| L2 | `value_fidelity` | gate | ok | 820 values checked |
| L2 | `se_nonnegative`, `interval_orientation`, `uncertainty_sanity` | gate | ok | 0 uncertainties or intervals released |
| L3 | `measurement_type_consistent` | gate | ok | single type: ordinal |
| L3 | `reference_zero` | gate | ok | reference response 0 for all 828 |
| L3 | `environment_perturbed` | gate | ok | 828 experiments carry an environmental edit |
| L3 | `compound_identity` | gate | ok | 552 references identified; 138 typed gaps (1 compound) |
| L3 | `media_compound_identity`, `media_membership` | gate | ok | 1656 identified, 0 gaps; 828 on a shared medium |
| L1 | `canonical_gene_names` | report | finding | 114 systematic names not current; 112 common names resolve to another gene |
| L4 | `gene_containment_sgd` | report | finding | 0.174 of 138 measured genes are S288C reference genes |
| L4 | `current_genome_genes` | report | finding | 114 names absent from the current genome over 684 records |

## 2026.12.06 - Independent review and rebuild

Recount from the pinned OCR `si/si1.md` (sha256 `38e151f1...`, raw mirror): 164 `<tr>` rows, of which 138 strain rows (11 cells, non-blank, before `Totals, n=138`), 138 distinct labels, no duplicates. Released calls: 138 x 6 agent columns = 828 grades plus 138 x 2 G2/M columns = 276 checkpoint calls, 1,104 in all. Stored: 828. Difference: the 276 G2/M calls, held out and counted in `dropped_records.json` (a binned large-budded-cell percentage in liquid culture; no served class carries a categorical cell-cycle readout). Nothing else is dropped.

Cross-check against the article's Table 2 (`paper.md`, the 22 profiles A-V over UV, Bleo, MMS, HU, Camp; 130 genes): all 130 radiation-sensitive genes match a Web Table A row, the 8 rows not in Table 2 are the S/R strains, and 647 of the 650 binary calls agree. The three that do not are RAD9 UV, RAD17 MMS and NUP188 MMS: Table 2 places each on the sensitive side, Web Table A prints `=`, and the page image `si/images/si1/page_0_table_1.jpg` shows `=` in all three cells, so the OCR is faithful and the rows are stored as Web Table A prints them (`TABLE2_DISAGREEMENTS`). Counted as `S`, the two MMS cells give exactly the printed MMS totals (S 26, `=` 63), so the MMS totals discrepancy is an author inconsistency between the two tables. Cross-check script: `/scratch/projects/torchcell-scratch/tmp/torchcell-onboarding/bennett2001/review/xcheck_table2.py` (scratch, not committed).

Fixed in review:

- The camptothecin plates now carry the 25 mM HEPES as a `SmallMoleculePerturbation` beside the pH 7.2 (the Nichols 2011 shape). The footnote quote held the amount, and no record carried it. Changes the 138 camptothecin records.
- The YPD plate medium is now a sourced value (`_MEDIA`, Fig. 1 legend), with the footnote e-i deferral "(sensitivity defined as above)" in its note.

Rebuild: slurm job 8630 (`--retire-existing --verify`, commit `a82992409`), 828 records, gene set 138, references 6. Family runner `verify_environment_response_entry` under slurm job 8631: PASS. The table above holds, with two changes: L1 `provenance_gaps` 4,278 documented gaps over 828/828 records (the deferred HEPES InChIKey on the added buffer), and L3 `compound_identity` 552 identified, 276 typed gaps over 2 compound references (HEPES as the pH agent and as the buffer). Genome-reference rules remain findings, not gates.
