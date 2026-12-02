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
