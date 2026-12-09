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

## 2026.12.08 - host and genome commands

- `python -m torchcell.onboarding host --slug <slug>` runs the host stage alone for one candidate, wherever it stands. For a candidate whose gate ended blocked before the stage existed, and for running the stage again after a source reaches the mirror.
- `python -m torchcell.onboarding genome --organism <organism> --strain <name>` is the by-name genome lookup alone. It prints the outcome, each candidate assembly with what was measured on it, and whether the tier already holds the one annotated assembly. It fetches no sequence.
- `status` shows `host=<status>` between `gate` and `raw`. `report` ends with the host section (`stages.host_outcomes`).
