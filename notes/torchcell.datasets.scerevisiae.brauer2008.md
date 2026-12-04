---
id: a6zf5qg4sj6o4fj196m0u12
title: Brauer2008
desc: ''
updated: 1796245316594
created: 1796245316594
---

## 2026.12.02 - Dev store build and L0-L4 verification

Build: slurm job 8296, `MicroarrayBrauer2008Dataset`, 36 records stored from 36 released GSE8825 arrays (no difference); 10807 features under 6260 released names.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | pass, 36 records validated |
| L1 | count | pass, observed 36, expected 36 |
| L1 | name_completeness | pass, 144 stored layers, 1 distinct name set |
| L2 | released_value_fidelity | pass, 36 records equal the GSE8825 release exactly |
| L3 | reference_log2_zero | pass, 0 of 225360 reference log2 ratios non-zero |
| L3 | sourced_value_audit | pass, 15 sourced values backed by verbatim quotes |
| L4 | released_name_containment_sgd | finding (reported, not gated): 6231 of 6260 released names are S288C gene ids |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/microarray_brauer2008/preprocess/verification_report.json`

## 2026.12.04 - Independent review

- Recount from `GSE8825_family.soft.gz` (sha256 `4cace10d...`): 36 `^SAMPLE` blocks, 10807 GPL884 features, 389052 sample rows, 0 null cells, 6260 distinct released names (2249 with one feature, 4007 with two, controls BrightCorner 10, NegativeControl 89, Pro25G 122, EQC 323). Every multi-feature name is one probe (one `SPOT_ID`) spotted repeatedly, so the in-record mean is over technical spots, as in Kemmeren 2014.
- Store: 36 LMDB entries for 36 released arrays. Each stored record was matched by content to one raw sample: all 6260 per-name log2 ratios equal the raw spot means, and the sample and reference processed signals equal theirs (max difference 0).
- Quotes rechecked verbatim against `paper.md` (sha256 `406316eb...`): the DBY9492/DBY9497 sentence, the outlier-exclusion clause, and the Table 1 glucose and KH2(PO4)2 rows.
- Fixed: the candidate-table genotype text wrote `leu2-3 leu2-112`; it now reads `leu2-3leu2-11`, as the paper prints it. The gate verdict was re-run: its G3 inventory now lists both raw files the loader reads (it listed only the series matrix), all gates pass.
- Not stored, counted in `preprocess/array_features.json`: `R_MEAN_SIGNAL` and `G_MEAN_SIGNAL` (778104 cells; the leaf has one linear-signal field), and 163692 per-feature values folded into a per-name spot mean.
