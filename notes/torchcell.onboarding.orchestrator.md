---
id: rigxo3fd80t6rhitav4p7qo
title: Orchestrator
desc: ''
updated: 1796670825661
created: 1796670825661
---

## 2026.12.07 - Owner rulings as stage instructions

`owner_ruling(run, stage, ruling)` reopens one model stage to carry out an owner
ruling: fresh session, attempts 0, `reopened_at` stamped, and `instruction` set to
`OWNER_RULING` followed by the ruling text. `instruction_note` passes a ruling through
under its own head instead of the "a later stage sent this stage back" wording. Every
later stage is reset as if it never ran (pending, no session, no outcome, no
send-backs) while its cost, turns, transcripts and start time stay; clearing the
outcomes matters because `dataset_classes()` reads the latest stage that named any, and
a stale register or review outcome would name the classes the ruling may change. The
instruction is cleared when the stage passes (`finish`), and kept when it fails or
blocks, so a later retry carries it again.

The command is `python -m torchcell.onboarding retry --slug <slug> --stage <stage>
--instruction-file <path>` (or `--instruction "<text>"`); see
[[torchcell.onboarding.__main__]]. The ledger gets a `ruling` event with the full
text and the tracking issue a comment quoting it (`issues.post_ruling`).
