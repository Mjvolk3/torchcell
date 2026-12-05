---
id: kuf30re44jotzyf8kngga7t
title: Newman2006
desc: ''
updated: 1796444495438
created: 1796444495438
---

## 2026.12.04 - Dev store build and L0-L4 verification

Built under slurm (jobs 8410 and 8412, `--retire-existing --verify`). Released: Table S1 (`raw/si3.xls`, sha256 8bbda9e9...14ab) has 8318 strain-medium cells; 4978 carry a protein abundance and 4271 carry a protein noise CV. Stored: 4978 abundance records, 4271 noise records; 0 released and not stored, 0 duplicated keys.

| Level | Rule | Class | ProteinAbundance (4978) | ProteinNoise (4271) |
| --- | --- | --- | --- | --- |
| L0 | structural validation | gate | pass | pass |
| L1 | count; stored equals released cells; one record per released cell; build ledger matches release | gate | pass | pass |
| L2 | raw file on pin; values match Table S1 exactly | gate | pass | pass |
| L3 | experiment and measurement type; n_replicates is the sourced 2; reference matches record; 17 quotes verbatim | gate | pass | pass |
| L3 | cv_scale is percent | gate | n/a | pass |
| L4 | gene_containment_sgd | finding | 2755 of 2763 ORFs in R64; outside: YAR044W, YFL006W, YFR024C, YGL046W, YJL012C-A, YJL018W, YJL021C, YPR090W | 2487 of 2495 ORFs in R64; outside: YAR044W, YFL006W, YFR024C, YGL046W, YJL012C-A, YJL021C, YPR090W (and YJL018W absent from the noise set) |

Genome-reference rules are findings, reported and never gated; the eight ORFs outside R64 are stored as released.
