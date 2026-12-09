---
id: fmdf6z536fn9bfuxicjwbtr
title: Host_table
desc: ''
updated: 1796792435423
created: 1796792435423
---


## 2026.12.08 - Resolved strain names are data rows

`HOSTS` in [[torchcell.candidates.gates]] was one Python literal. A name the onboarding pipeline's host stage resolves cannot be an edit to that literal: the stage runs on the dataset's own branch, two datasets would edit the same lines, and a diff to a regex is hard to review against its evidence.

Decision: hand-written tokens stay where they are (`gates.HAND_HOSTS`, nothing migrated). A resolved name is one JSON file, `database/host_tokens/<organism>/<name>.json`, validated as a `HostRow`. `gates.HOSTS` is `merge_host_rows(HAND_HOSTS, load_rows(), load_source_rows())`.

Why a file per name:

- The stage adds it through a commit on the dataset's branch, and the row carries its own evidence (verbatim quotes pinned by sha256, the citation key, the date, what resolved it).
- Two datasets that resolve two names never touch the same file, so their branches land in any order.
- The regex is written by code from the name (`name_pattern`: the whole name on word boundaries), never by a model.

What a row says: the written name is a reference strain, either that strain itself under another name (`same_strain`) or that strain plus edits. It carries no assembly set. The set is the reference's, read when the table is merged, so a reference that gains a genome later gives it to every name placed on it.

### One name never maps to two references

`merge_host_rows` raises `HostCollision`, naming both sides, for:

| Case | Message names |
|---|---|
| a row whose name another token matches with a different reference | the row file and the token (file or `torchcell/candidates/gates.py`) |
| two rows for one name (compared ignoring case and punctuation) | both row files |
| a deposited set for a strain another set already holds | the source row and the token |
| a deposited set for a name a token places on another reference | the source row and the token |

A row that repeats what a hand-written token already says is allowed: it is the same fact written twice. That keeps a branch that resolved `ATCC 201388` to S288C landable after #1599 puts the same name in the hand-written pattern.

A collision is raised when `torchcell.candidates.gates` is imported, so it fails the gate, the tests and CI of the branch that introduced it.

## 2026.12.09 - A row's name is a strain name, and its evidence writes it

`HostRow` now refuses two things at construction, so a faulty row can be neither written nor loaded:

- A name that is a phrase. `strain_name_problem` splits the name at whitespace and brackets and refuses any part that is a lowercase word (`strains`, `wild-type`). `FY derivative strains` (Hackett 2016) and `(no strain named in Ho 2018)` (Ho 2018) are refused; `FY4`, `ATCC 201388`, `RM11-1a`, `EthanolRed` and `yph-499` pass. A real name that breaks the rule (`BL21 star`) is a hand-written token.
- A name that no quote of its own evidence writes as a whole name.

`database/host_tokens/` held no row on this branch when the rule was added, so nothing was removed.
