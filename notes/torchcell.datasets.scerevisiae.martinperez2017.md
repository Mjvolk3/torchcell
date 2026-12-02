---
id: 23w30gr83jrly7e5o0lpfvy
title: Martinperez2017
desc: ''
updated: 1796254026135
created: 1796254026135
---

## 2026.12.02 - Dev build and L0-L4 verification

Built under slurm (jobs 8299, 8302, 8303) with `--retire-existing --verify`. Verifier: `torchcell.datasets.scerevisiae.martinperez2017.verify_build`. All three PASS; 0 genome-reference findings reported.

| Level | Rule | ProteinTurnover (24 records) | ProteomeTimecourse (12 records) | Proteome (22 records) |
|---|---|---|---|---|
| L0 | structural | 24 validated | 12 validated | 22 validated |
| L1 | count | 24 of 24 released sample columns | 12 of 12 | 22 of 22 |
| L1 | one record per released sample column | 0 off column | 0 off column | 0 off column |
| L2 | value fidelity | 37988 values | 30631 values | 42809 values |
| L2 | stored cells are the released cells | 0 differ | 0 differ | 0 differ |
| L2 | reference is the released aggregate | 3160 proteins (Data S1A avg) | 3318 proteins (Data S1B avg) | 1796 proteins (Data S2 avg) |
| L3 | half-life = ln2/rate | max rel. err 1.88e-16 | n/a | n/a |
| L3 | measurement type consistent | pass | pass | pass |
| L3 | replicate_id names one replicate | 0 break | 0 break | 0 break |
| L3 | sourced quotes verbatim | 26/26 | 26/26 | 26/26 |
| L4 | genome-reference rules (report-class, never gate) | 0 findings | 0 findings | 0 findings |
