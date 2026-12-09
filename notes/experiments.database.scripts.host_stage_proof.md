---
id: fdf9yyn3f0dzp0batde64xw
title: Host_stage_proof
desc: ''
updated: 1796792486167
created: 1796792486167
---


## 2026.12.08 - The host stage on seven gate-blocked rows

`experiments/database/scripts/host_stage_proof.py` runs the real host stage ([[torchcell.onboarding.host]], [[torchcell.onboarding.stages]]) for rows whose gate is blocked today, each in a throwaway detached worktree of this checkout that holds a copy of the row's committed verdict. The rows' own branches, state records and ledger are not touched: the proof's state root is `$DATA_ROOT/torchcell-onboarding-host-proof/`, which keeps its own run records, session transcripts and `events.jsonl`. A new deposit into the shared genomes tier is refused in the proof.

Result file: `experiments/database/results/host_stage_proof.json`. Every number below is read from it.

### Before and after

| Row | Kind | G2 before | G2 after | Verdict before to after | Host stage | Sessions | Cost (USD) |
|---|---|---|---|---|---|---|---|
| Lian 2017 | name resolves to an existing set | `blocked:provision`: CEN.PK2-1C no tier set | `pass`: CEN.PK to `scerevisiae_CENPK113-7D_ASM257140v2` | `blocked:provision` to `pending` | passed | 0 | 0.00 |
| Jones 2015 | name resolves to an existing set | `blocked:provision`: BL21star(DE3) has no assembly set | `pass`: BL21(DE3) to `ecoli_B_BL21-DE3_ASM2266v1`, written name reported as edits on the reference | `blocked:provision` to `admissible_with_gaps` | passed | 0 | 0.00 |
| Warringer 2011 | name resolves to an existing set | `blocked:provision`: W303 and SK1 have no assembly set | `pass`: W303 and SK1 matched by isolate name to Peter 2018 members SACE_GAV and SACE_GAL | `blocked:provision` to `admissible` | passed | 0 | 0.00 |
| Cubillos 2013 | annotated genome the tier holds (#1598) | `fail`: 4 parents; DBVPG6765 and Y12 unresolved | `fail`: 4 parents, all 4 resolved; a mosaic needs exactly two | `refused` to `refused` | blocked, one line | 0 | 0.00 |
| Skelly 2013 | FASTA only | `blocked:provision`: YPS606 has no assembly set | unchanged | `blocked:provision` to `blocked:provision` | blocked, `needs-annotation` | 1 | 0.3955 |
| Jackson 2023 | undetermined | `fail`: the row names 0 hosts | `blocked:provision`: FY4 and FY5 named, no assembly set | `refused` to `blocked:provision` | blocked, `needs-owner-decision` | 1 | 0.2647 |
| Schulte 2023 | undetermined | `blocked:provision`: YPH499 has no assembly set | unchanged | `blocked:provision` to `blocked:provision` | blocked, `needs-owner-decision` | 1 | 0.2590 |

Total: 3 sessions on `claude-sonnet-5-5`, 19 turns, 0.9192 USD as the sessions reported it (subscription account `MJVOLK`; `python -m torchcell.onboarding usage` read 10.0% of its seven-day window before and after). The result file names the pipeline commit of each row: `2e102e1c4` for Lian 2017 and Jones 2015 and `5cf620051` for the other five. Those are the ids before the branch was rebased onto the landed #1587 and #1598 later the same night; the commits are "test(onboarding): a proof driver runs the host stage on gate-blocked rows in throwaway worktrees" and "fix(onboarding): a quote names a strain only as a whole name; commit every re-evaluated verdict", and `torchcell/` is identical at both.

### What each kind showed

- **A name the table has learned (3 rows, no session).** The precondition's code re-evaluation (`candidates rehost`) cleared G2 against the host table of this branch. Why each stored verdict said otherwise was not investigated.
- **An annotated genome the tier already holds.** Cubillos 2013 was blocked on DBVPG6765 and Y12, both deposited in #1598. The re-evaluation resolves all four parents. G2 stays `fail` because a four-parent mosaic has no declared representation, which is an owner ruling and not a genome question, so the stage blocks with that one line and spends no session. Separately, the genome sub-step run by name for the two strains (`--in-tier`) returned `in_tier` for both: the lookup chose the Yue 2017 site among 4 and 6 candidates, the tier's set was verified sha256 by sha256, and the read-back counted 5,547 gene rows on 17 sequences (DBVPG6765) and 5,555 on 17 (Y12).
- **FASTA only.** For Skelly 2013 the session returned YPS606 as its own reference with two quotes from the paper, both verified in the mirror. The lookup found 2 NCBI assemblies and no gene row, so nothing was fetched. The blocker names `scerevisiae_YPS606_ASM2269569v1`, the sequence set the derived-annotation work deposited the same night.
- **Undetermined.** For Jackson 2023 and Schulte 2023 the session found no statement of background in the mirror and said so. It named the source that would settle each: Winston 1995 (doi 10.1002/yea.320110107) for FY4 and FY5, Sikorski and Hieter 1989 (doi 10.1093/genetics/122.1.19) for YPH499. For Jackson 2023 the stage also turned a refusal (no host named) into two named hosts.

### What was not observed

No row in this run reached `resolved_to_existing_set` through a session's quote. Every row that was tried states its strain's background only through a citation to a paper that is not in the mirror. That path (a verified quote, a `HostRow` written and committed, G2 re-evaluated to pass) is covered by the hermetic tests (`tests/torchcell/onboarding/test_host.py`, `test_stages.py`) and has not been run against a real row. No genome was deposited in this run, by design; the deposit path is covered by `tests/torchcell/sequence/genome/test_provision.py` and `test_host.py`.

### A finding about the blocked rows

Of the 55 gate-blocked state records, 49 name a worktree that no longer exists; the branches remain, and 32 of them hold a verdict whose G2 is outstanding (counted from the state records and `git show <branch>:database/candidates/<key>.json` on 2026-12-08). Running the stage on those rows for real needs their worktrees recreated and their branches rebased onto a `main` that carries the stage.

## 2026.12.09 - A free pass, and a separate output file

Two options were added for the re-run after the host sweep's defects were fixed ([[torchcell.onboarding.host]]).

- `--free-pass OUT.json` runs only the stage's precondition for each `--slug` (G2 re-evaluated by code, no session), under its own state root `torchcell-onboarding-host-proof-free`, and also forces one re-evaluation of each verdict so that a regression of a passing G2 shows. A branch with no committed verdict gets none in the throwaway worktree, and the entry records the stage's own blocker.
- `--out FILE` writes the proof entries to another file, so a confirmation run does not replace the seven rows this note describes.

Outputs of 2026-12-09: `experiments/database/results/host_stage_free_pass_2026-12-09_yeast.json`, `host_stage_free_pass_2026-12-09_ecoli.json` and `host_stage_confirm_2026-12-09.json`.
