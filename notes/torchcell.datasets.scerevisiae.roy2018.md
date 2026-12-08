---
id: ueiorq7xoygu6coehfnnxww
title: Roy2018
desc: ''
updated: 1796689011519
created: 1796689011519
---

## 2026.12.07 - Dev store build and L0-L4 verification

Store: `/scratch/projects/torchcell-scratch/data/torchcell/sec14_growth_roy2018` (slurm job 8764, 34 MB). 7476 records stored, 7476 expected; gene set size 1, 178 references.

| Level | Rule | Result |
|---|---|---|
| L0 | record_count | pass, 7476 of 7476 |
| L1 | schema and typing | pass (store built and read back) |
| L2 | value_and_identity_fidelity_to_table_2 | pass, 7476 of 7476 equal their released cell and identity |
| L3 | provenance_audit | pass, 5 values backed by verbatim quotes in paper.md |
| L4 | genome-reference rules | 0 findings, reported not gated |
