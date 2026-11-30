---
id: 9h940ju1o3my5dssiwghkbm
title: Test_dong2021
desc: ''
updated: 1796059180985
created: 1796059180985
---

## 2026.11.30 - Tests for the Dong 2021 RNA-seq loader

Pure tests for the release's shape, the accumulating genotypes, the Table S2 guides and
the SNZ3 spacer that stays None, the bAID6-SAM-VP16 background, the SAM screening
medium, and the TPM derivation. Mirror-backed: the Table S2 structural audit (the .docx
is a zip, so the audit re-parses it rather than searching bytes) and the verbatim-quote
audit of every module-level `SourcedValue`. `--data` tests build from the pinned mirror
and assert 12 records x 7,127 keys, the named released counts of WT-1 / R1-1 / R3-3, and
that each library's stored counts sum to its released "Mapped reads".
