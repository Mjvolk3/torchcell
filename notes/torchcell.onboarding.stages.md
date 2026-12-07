---
id: t5jhecbl3amzy1zg9rodxn7
title: Stages
desc: ''
updated: 1796670833985
created: 1796670833985
---

## 2026.12.07 - Organism-general prompts and the pushed-head check

`ORGANISM_TEXT` holds what the prompts say differently for yeast and bacteria, filled
by `organism_fields`: the gate's `--table`, its host rules (`prompts/gate_hosts_scerevisiae.md`,
`prompts/gate_hosts_bacteria.md`), where the evidence sweep looked, the raw-manifest
example loader, where the loader pins raw files (bacteria have no shared raw-pin
test), and the register stage's per-dataset entries (raw pins for yeast, `_case`
entries for bacteria). The yeast gate, raw and loader prompts render byte for byte as
before. Every organism now runs the registrar (`register_step`, `check_register`), and
the register command passes `--organism`.

`check_pr` now requires the open pull request's head to be the worktree's `HEAD`, so a
branch reworked after its pull request was opened (an owner ruling, a send-back) is
pushed before the stage passes; the pr prompt says to push with
`--force-with-lease` only when the branch was rebased, and to update an existing pull
request rather than open a second one.
