---
id: uevlsilp32almiuljmmmxcx
title: Mohamed2020
desc: ''
updated: 1796690913204
created: 1796690913204
---

## 2026.12.07 - Dev store verification (L0-L4)

Built under slurm (jobs 8793, 8795) with `--retire-existing --verify`.

| Level | Check | TaleGrowthRateMohamed2020Dataset | RelativeGrowthRateMohamed2020Dataset |
|---|---|---|---|
| L0 | structural | 26 records validated | 10 records validated |
| L1 | count | observed 26, expected 26 | observed 10, expected 10 |
| L1 | pair uniqueness, provenance gaps | pass (82 documented gaps) | pass |
| L2 | value fidelity, SE, interval, uncertainty sanity | pass | pass |
| L3 | measurement type, reference zero, environment, compounds, media | pass | pass |
| L4 | gene containment (finding, not a gate) | 0.855 of 173 genes in KT2440 | 0.903 of 31 genes |
| L1/L4 | canonical names, current genome genes (findings, not gates) | 25 systematic names absent over 11 records | 3 absent over 4 records |

Genome-reference rules are reported as findings and gate nothing.
