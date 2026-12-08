---
id: imeyv65szmkyyv26wodvatl
title: Banerjee2020
desc: ''
updated: 1796691081135
created: 1796691081135
---

## 2026.12.07 - Dev store verification (L0-L4)

Build: slurm job 8797, `IndigoidineTiterBanerjee2020Dataset`, 6 records stored, 6 expected. Report: `/scratch/projects/torchcell-scratch/data/torchcell/indigoidine_titer_banerjee2020/preprocess/verification_report.json`.

| Level | Check | Result |
|---|---|---|
| L0 | structural | 6 records validated |
| L1 | count | observed 6, expected 6 |
| L2 | value_fidelity | 5 values checked |
| L2 | cross_method | 5 pairs agree within 0.0 |
| L3 | every titer in g/L | pass (900 mg/L stated as 0.9 g/L) |
| L3 | typed uncertainty gap on every titer | pass |
| L3 | productivity record carries a typed titer gap | pass |
| L3 | one M9 medium on every record | pass |
| L3 | bpsA and sfp in every genotype | pass |
| L3 | reference is the pinned KT2440 assembly | pass |
| L4 | stored values vs build ledger | 6 entities agree within 1e-09 |
| L4 | quotes verbatim in the pinned mirror | 29 quotes |
| L4 | released locus tags reported, not gated | 14 distinct targets |
| L4 | perturbed_gene_containment_assembly (finding) | 1.000 of 14 genes in KT2440 ASM756v2; reported, never gated |
