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

## 2026.12.08 - The host stage

A tenth model stage, `host`, sits between `gate` and `raw`. It runs when the verdict's host gate (G2) does not pass and ends the wait for a person in the cases code and a reading session can settle. The logic is in [[torchcell.onboarding.host]].

| Step of `run_stage` | Function | What it does |
|---|---|---|
| precondition | `host_precondition` | blocks when there is no verdict or the branch predates the stage. An open G2 is re-evaluated by code (`candidates rehost`) against the branch's current host table and a changed verdict is committed. A G2 still open with no name left to establish (`host.needs_session`: a four-parent mosaic, a set no genome class reads) blocks here with its line. |
| check first | `check_host` | passes when the committed verdict's G2 is not outstanding, so a name the table has learned since the verdict costs no session |
| session | `prompts/host.md` | returns one `StrainResolution` per open name: reference, edits, quotes |
| audit | `audit_host` | verifies each resolution, looks up and deposits genomes, writes rows, re-evaluates G2; one blocker per thing left open; an unverifiable claim goes back to the session once |
| check | `check_host` | passes when G2 passes |

The session returns `done` whatever the outcomes are. The audit's blockers are what block the stage, with `needs-owner-decision` (undetermined, several annotated assemblies), `needs-annotation` (FASTA only) or `needs-genome` (no assembly, or a deposited set no genome class reads).

How a candidate reaches the stage:

- `audit_gate` no longer blocks a verdict whose only open gates are G2 `blocked:provision` and an unmeasured G3 (`host.deferrable`). The gate prompt tells the session to return `done` for that shape. The gate passes and `host` is next.
- A gate that ends blocked on several things still has `host` run once in the same pass (`orchestrator.advance`, `host_can_follow_blocked_gate`), when the verdict's G2 is `absent_provisionable` or `absent_unnamed`. The candidate stops at the gate; the tracking issue then ends with what the host stage left open.

`host_outcomes` gives the `report` command its host section: counts of strain outcomes and genome outcomes over the saved stage records (`$DATA_ROOT/torchcell-onboarding/<slug>/host_resolution.json`).

## 2026.12.10 - The host prompt labels a derived set

`host_fields` lists a token whose set is in `gates.DERIVED_ANNOTATION_ASSEMBLY_SETS` as "assembly set `<set>` (its gene annotation is derived, lifted from S288C, not released)", so a session reading the host table sees the label too.
