---
id: szx0rdnzv3ijkddjrnbk793
title: Sun2013
desc: ''
updated: 1796438517201
created: 1796438517201
---

## 2026.12.04 - Dev build and L0-L4 verification

Build: slurm job 8401 (`--retire-existing --verify`), `MrnaTurnoverSun2013Dataset`, 18 s. Store: `/scratch/projects/torchcell-scratch/data/torchcell/mrna_turnover_sun2013` (101 MB). Released comparisons 53, stored records 50, held out 3 (release rows 45 xrn1pm, 47 XRN1-AA, 48 xrn1). Reason: the reference of each is not the host background, and `ExperimentReference` carries a reference genome and no reference genotype. Ledger: `preprocess/held_out.json`. Owner decision needed.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 50 records validated |
| L1 | count | observed 50, expected 50 |
| L1 | one_record_per_contrast | 50 pairs, 0 repeated |
| L1 | provenance_gaps | 301 documented gaps over 100/100 records |
| L1 | released_design_accounted | 53 released, 50 stored, 3 held out |
| L2 | reference_side_carries_no_contrast | 50 references, 0 contrast fields set |
| L2 | stored_cells_are_the_released_cells | 8,930,578 cells re-read, 0 differ |
| L2 | rated_orfs_have_levels | 427,985 rates, 0 without a level |
| L3 | measurement_type_consistent | single measurement type |
| L3 | reference_shares_measurement_basis | 50 pairs, 0 differ |
| L3 | provenance_audit | every value backed by a verbatim quote in si1.md |
| L4 | table_s2_folds_match_per_orf_median_folds | mean abs diff 0.0176 / 0.0085 / 0.0127 (tolerance 0.05) |

Genome-reference findings: 0 (reported, never gated). Verdict: PASSED.
