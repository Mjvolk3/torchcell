---
id: g5rh2ajce8j7p8sukj9ujao
title: __main__
desc: ''
updated: 1796670842262
created: 1796670842262
---

## 2026.12.07 - retry with an owner ruling

`retry --slug <slug> --stage <stage> (--instruction "<text>" | --instruction-file <path>)`
runs `ruling_command`: under the candidate's lock it applies
`orchestrator.owner_ruling`, writes a `ruling` ledger event (the full text as its
message, the pipeline commit, the worktree head) and comments the ruling on the
tracking issue (found by title when the run has none recorded). It prints the stages
it reset and, when an earlier stage has not passed, that the ruling runs after it. A
ruling needs exactly one `--slug`, a `--stage` and a text, and refuses `--tag`.
`register --organism` now takes `ecoli` and `pputida`. `read_batch` carries a batch
file's `organism` to the candidate, so its branch is `feat/<organism>-<slug>`.
