---
id: 34uau7kbmugqe7l4tjncu0z
title: Yu2021
desc: ''
updated: 1796254736024
created: 1796254736024
---

## 2026.12.02 - Dev store build and L0-L4 verification

Built under slurm (jobs 8316, 8320) with `--retire-existing --verify`. Genome-reference findings reported, not gated: 0 in both stores.

| Level | ProteomeYu2021Dataset (42 records) | AminoAcidYu2021Dataset (27 records) |
|---|---|---|
| L0 structural | 42 records validated | 27 records validated |
| L1 | count 42 of 42; one record per released culture (42) | count 27 of 27; 27 unique (strain, environment) pairs; one record per released culture (27) |
| L2 | 131334 values checked; 131334 stored cells match the release | 467 values checked; 467 stored cells match the release |
| L3 | reference finite; one measurement type; replicate id per record; environment and reference (mean of cultures 4, 5, 6) match the release; no perturbations | reference finite (449 values); one measurement type; environment and reference match the release; no perturbations |
| L4 | no genome-reference findings | 27 cultures in both stores, 0 with different environments |

Released rows equal stored records in both stores (42 and 27); no differences.
