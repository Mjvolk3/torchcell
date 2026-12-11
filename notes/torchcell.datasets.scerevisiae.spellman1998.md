---
id: g4x3m1ohn4dzhiexxscb0b9
title: Spellman1998
desc: ''
updated: 1796997099731
created: 1796997099731
---

## 2026.12.11 - Dev store build and verification (slurm job 9247)

Store: `/scratch/projects/torchcell-scratch/data/torchcell/microarray_ratio_spellman1998`, class `MicroarrayRatioSpellman1998Dataset`. 60 arrays released, 57 stored, 3 held out (DBY8725 host, see the gate commit). Estimated size 0.02 GB.

| Level | Rule | Class | Result |
|---|---|---|---|
| L0 | structural | gate | pass, 57 records validated |
| L1 | count | gate | pass, observed 57, expected 57 |
| L2 | ratio_finite | gate | pass, 418539 values |
| L2 | reference_keys_match_experiment | gate | pass, 57 of 57 |
| L2 | released_ratio_fidelity | gate | pass, 57 arrays, 418539 values stored exactly once |
| L3 | reference_ratio_zero | gate | pass, 418539 values |
| L3 | sourced_value_audit | gate | pass, 30 sourced values quoted |
| L4 | genome-reference rules | report | 0 findings, none gate |
