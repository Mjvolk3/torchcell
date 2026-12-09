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

## 2026.12.08 - The host stage runs after a blocked gate

`advance` runs one stage out of order. When the gate ends blocked and `stages.host_can_follow_blocked_gate` holds (the host stage is still pending and the committed verdict's G2 is one it can act on), the host stage runs once in the same pass. The candidate still stops at the gate. `--until gate` does not trigger it.

`resolve_host_locked` runs the host stage alone for one candidate under the candidate's lock, reopening a host stage that ended blocked or failed. It backs `python -m torchcell.onboarding host --slug <slug>`.

Cost accounting is unchanged: the host session is one `session` ledger event with its model, tokens and cost, the audit and the checks are `check` events, and `StageRecord.cost_usd` of `host` joins the run's total and the `host_usd` column of `costs.csv`.
