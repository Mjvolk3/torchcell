---
id: n00t7z6beq8j3286uy0zuqh
title: Test_vanbrempt2022
desc: ''
updated: 1796786698447
created: 1796786698447
---

## 2026.12.08 - How the loader is tested

The end-to-end tests build both stores against a SYNTHETIC mirror in a tmp `DATA_ROOT`:
a `.docx` generated from `RELEASED_ROWS` with the same `mc:Choice`/`mc:Fallback`
duplication the real Additional file has, and a `paper.md` carrying every real quote
verbatim. The `--data` tests re-read the real sha256-pinned mirror and assert the pins,
the 35 released rows verbatim and the Additional file's own quotes. Expectations: 35
released strains, 34 records per store, strain 232 held out.
