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

## 2026.12.02 - Independent review

Recount from the raw workbooks (openpyxl, independent of the loader), against the rebuilt stores (slurm jobs 8317, 8318, 8319, commit 086d1f1fd, `--retire-existing --verify`, all PASS, 27/27 quotes verbatim, 0 genome-reference findings):

| Store | Released sample columns | Released numeric cells | Stored records | Stored cells |
|---|---|---|---|---|
| ProteinTurnover (S1A, S2, S4, S5, S6 half-life columns) | 24 | 6064 + 3768 + 10389 + 9286 + 8481 = 37988 | 24 | 37988 |
| ProteomeTimecourse (S1B time-point columns) | 12 | 30631 | 12 | 30631 |
| Proteome (S2, S4, S5, S6 relative intensity columns) | 22 | 6048 + 14375 + 12138 + 10248 = 42809 | 22 | 42809 |

Released rows: S1A and S1B 3318 each (68 `;` protein groups), S2 1978, S4 2623, S5 2192, S6 1764; no Protein ID repeats in any sheet. Rows with no numeric cell anywhere in the sheet (nothing to store): S1A 158 (all 158 carry abundances in S1B), S2 54, S4 35, S5 18, S6 0. Every per-replicate `Ratio H/L` cell sits beside a stored half-life cell (0 ratios without a half-life), so the unstored ratio columns hold no protein-culture the turnover store lacks.

Fixed: the temperature note claimed the 30 C overnight culture seeds every experiment; the Methods state 30 C only for the time course's overnight culture. The Discussion's sentence "keeping the culture at constant temperature throughout the experiment" is now a sourced statement (`constant_temperature`) beside it. Stored records are unchanged.
