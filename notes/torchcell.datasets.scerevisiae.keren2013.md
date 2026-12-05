---
id: g3y5twpybceoagbx3386082
title: Keren2013
desc: ''
updated: 1796484810145
created: 1796484810145
---

## 2026.12.05 - Dev store build and verification

Build: slurm job 8527, `PromoterReporterKeren2013Dataset`, `--retire-existing --verify`. Result: PASS. 8,413 records stored; 8,413 released; no difference. Processed store 67 MB.

| Level | Rule | Result |
|---|---|---|
| L0 | structural | 8413 records validated |
| L1 | count | observed 8413, expected 8413 |
| L1 | reading_uniqueness | 8413 records over 8413 distinct (well, read time) keys |
| L2 | value_fidelity | 8413 values checked |
| L2 | released_values | all 8413 carry the released number, largest difference 0 |
| L3 | units_declared | all 8413 name units, reporter and readout |
| L3 | reference_is_the_control_reading | all 8413 references read the same promoter at the same time |
| L3 | provenance_audit | all quotes backed in si1.md and paper.md |
| L3 | promoter_gene_is_a_locus | finding (reported, not gated): 1 of 859 promoter genes do not resolve to themselves |
| L4 | gene_containment_sgd | finding (reported, not gated): 0.999 of 859 measured genes are S288C reference genes |

Report: `/scratch/projects/torchcell-scratch/data/torchcell/promoter_reporter_keren2013/preprocess/verification_report.json`
