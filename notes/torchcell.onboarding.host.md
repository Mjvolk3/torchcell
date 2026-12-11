---
id: lenqabrviq7ks9ykzpbxxpt
title: Host
desc: ''
updated: 1796792443881
created: 1796792443881
---


## 2026.12.08 - Host resolution as a pipeline stage

Owner, 2026-12-08: "the genome collection and strain processing needs to be part of the pipeline." And: "for genomes we should be able to fetch source by name. for strains we should be able to do the aliasing thing if needed then proof of equivalence by construction."

Before this, a candidate whose host gate (G2) did not pass stopped at the gate and a person was handed the question. `host.py` is the code of a new stage, `host`, that answers it. The stage is defined in [[torchcell.onboarding.stages]] and sits between `gate` and `raw`.

### Two sub-steps, one typed result each

| Sub-step | Function | Input | Result | Stops with |
|---|---|---|---|---|
| STRAIN | `decide` | one `StrainResolution` from the stage's session | `HostResolution` | `undetermined` and the source that would settle it |
| GENOME | `genome_step` | a reference strain with no assembly set | `GenomeResolution` | `fasta_only`, `none`, `several_annotated` |

The session only reads and quotes. Code decides:

- A quote must be in the mirror file it names. `locate` matches it up to whitespace and stores the file's own passage, so the stored quote is a substring of the bytes the `SourcedValue` pins by sha256.
- The verified quotes must between them contain the written name and the reference's name (or a spelling the reference's host token matches). A reference no quote names was reached by elimination, and that is `undetermined`.
- Every edit must sit in a verified quote.
- A name the host table already places on another reference is not placed again.
- A name in `gates.OWNER_HELD_HOSTS` is not resolved and its genome is not looked up (`SK1` on 2026-12-08; none since #1603).

A claim that fails any check is `undetermined` with one problem per defect, whatever the session called it. The stage's audit sends such a claim back to the session once (`CheckResult.ask_session`) before it stands.

### What the stage writes

`resolve` writes into the candidate's worktree and makes one commit on its branch:

| File | Record | Purpose |
|---|---|---|
| `database/host_tokens/<organism>/<name>.json` | `HostRow` | a resolved name, loaded into `gates.HOSTS` ([[torchcell.candidates.host_table]]) |
| `database/genome_sources/<assembly_set>.json` | `GenomeSourceRow` | a deposited or adopted set ([[torchcell.sequence.genome.provision]]) |
| `database/candidates/<citation_key>.json` | `CandidateVerdict` | G2 re-evaluated by `python -m torchcell.candidates rehost` |
| `database/host_resolutions/<citation_key>.json` | `HostStageRecord` | the stage's whole output, undetermined names included |

`HostStageRecord.aliases()` lists every written name beside its reference and edits as `StrainAlias(name, citation_key, reference, edits)`. That is the input of the strain-identity work: equivalence of two names is proved there by construction, from the typed edits, and never asserted here.

### What is not automatic

- A newly deposited set has no genome class, so G2 moves from `blocked:provision` to `blocked:ingest` and the stage reports that line. Binding a class to a deposited set is still written by hand ([[torchcell.sequence.genome.scerevisiae.ncbi]]).
- A quote that exists only on a web page (a catalog entry, an abstract) cannot be verified against the mirror. The session returns `undetermined` with the URL and the sentence in `settling_source`; a person adds the source to the mirror and runs `python -m torchcell.onboarding host --slug <slug>` again.
- Several annotated assemblies for one strain name are listed and none is chosen.

### Where derived annotations plug in

A `fasta_only` lookup stops with `needs-annotation`. When the tier already holds the sequence of one of the FASTA-only assemblies (recognized by its manifest's `source_url` and strain), `GenomeResolution.sequence_sets` names the set and the blocker line says so. That is the handoff to the derived-annotation work, which deposits such sets with a lifted GFF marked as not released by the source. This stage does not decide whether a derived annotation satisfies the host gate; it names the set and stops.

### Run on real rows

The stage was run on seven gate-blocked rows on 2026-12-08, in throwaway worktrees: [[experiments.database.scripts.host_stage_proof]]. Four rows needed no session, three sessions cost 0.9192 USD, and no row reached `resolved_to_existing_set` through a session's quote, because each paper states its strain's background only by citing a paper the mirror does not hold.

## 2026.12.09 - Eight defects from the host sweep, and their fixes

A sweep of 52 gate-blocked rows on 2026-12-09 (17 sessions, pipeline commit `0904e58e24`, a local merge that was never pushed) showed eight defects. Each is reproduced by a hermetic test that uses the row's own names and sentences, and each test fails on the code before the fix (25 of the new tests failed against the tree at `a361b12e75`, run from an export of that commit). The branch was first rebased onto `origin/main` after #1603: `SK1` resolves to its own Yue 2017 assembly now, so `OWNER_HELD_HOSTS` is empty and the superseded keep-the-isolate test is gone.

| # | Row | Defect observed | Cause | Fix | Test |
|---|---|---|---|---|---|
| 1 | Peeters 2021 | `candidates rehost` turned a passing G2 into `blocked:provision` | the stored host `Peter 2018 isolates` is a token's name, which that token's pattern (`1,011`) does not match | `gates.named_token`: a stated name denotes a token by the token's own name first, then by pattern | `test_g2_restating_a_passing_records_own_host_names_still_passes`, `test_every_host_tokens_own_name_denotes_that_token` |
| 2 | Jackson 2023 | G2 read pass while the stage ended blocked on `FY4` and `FY5` | the session called both undetermined, and the stage reported that although the table places them | `decide` resolves a name the table already places by the table (`placed_by`), and `blockers` is empty whenever G2 is not outstanding | `test_jackson2023_names_the_table_places_end_resolved_as_g2_reads_them`, `test_a_passing_g2_leaves_the_stage_no_blocker_whatever_a_host_reads`, `test_audit_host_ends_passed_when_g2_passes_on_names_the_table_places` |
| 3 | Ho 2018 | `(no strain named in Ho 2018)` became G2's host | every written name of the session was handed to the gate | a name goes to the gate only when it has a name's shape and a quote found in the mirror writes it whole (`HostResolution.name_verified`) | `test_ho2018_a_placeholder_is_not_a_host_and_never_reaches_the_gate`, `test_a_name_no_mirror_quote_writes_is_not_given_to_the_gate` |
| 4 | Hackett 2016 | `FY derivative strains` was written as a host token on S288C | nothing checked that a written name is a name | `host_table.strain_name_problem` refuses a phrase, in `decide` and in `HostRow` itself | `test_hackett2016_a_phrase_about_strains_is_not_written_as_a_host_token`, `test_a_phrase_or_a_placeholder_is_not_a_strain_name` |
| 5 | Eder 2020 | "4 parent(s) named (MTF2621, MTF2622, 4CAR1, T73)" | a spore and the strain it came from were counted as two parents | a mosaic's parents are distinct references (`gates._distinct_references`) | `test_g2_a_spore_and_the_strain_it_came_from_are_one_mosaic_parent` |
| 6 | Yue 2017 | five S. paradoxus strains reported "no public assembly" | the lookup used the candidate table's taxon, 4932 | `StrainResolution.species`, verified against a quote that names the strain, is passed to `lookup(species=...)` | `test_yue2017_the_genome_is_looked_up_under_the_species_the_source_states`, `test_a_strain_of_another_species_is_looked_up_under_that_species` |
| 7 | Liti 2009, Sardi 2018 | the stage did nothing for any isolate | `YS2` has no public genome, which made the whole G2 a refusal the stage did not act on | `actionable` is decided per host: any host with no set is worked | `test_liti2009_one_host_with_no_public_genome_does_not_stop_the_other_isolates`, `test_the_host_stage_works_the_other_hosts_of_a_g2_one_host_refuses` |
| 8 | Strope 2015 | no committed verdict, so no input | the blocker named a path and not what to run | the precondition names the branch and the `candidates gate ... --write` command; `host.read_verdict` raises `NoVerdict` | `test_the_host_precondition_needs_a_verdict_and_a_branch_with_the_host_table`, `test_strope2015_a_worktree_with_no_verdict_says_so_and_names_the_command` |

No validator was loosened. The one earlier check that changed meaning is the "already maps to" refusal: a name the table places whole is now resolved by the table instead of refused, because that is how the gate reads it; a name a token matches only in part is still refused.

`database/host_tokens/` holds no row on this branch, so no faulty row had to be removed.

### What a defect-6 host still needs

A strain of another species is looked up under its species and reported as `other_species` with what was found. Nothing is deposited: `HostRow.organism`, the set ids and `merge_host_rows` are all per candidate-table organism. Where an S. paradoxus genome belongs in the tier and the host table is the owner's decision.

### The free pass on real rows, before and after

`experiments/database/scripts/host_stage_proof.py --free-pass` runs the stage's precondition (no session) in throwaway worktrees, and for this run also forces one re-evaluation of each verdict. Run at `be46126ad1`; "before" is the sweep's record of the same rows. Results: `experiments/database/results/host_stage_free_pass_2026-12-09_yeast.json` and `..._ecoli.json`.

| Row | Committed G2 | Sweep: re-evaluated | Sweep: stage | Now: re-evaluated | Now: precondition |
|---|---|---|---|---|---|
| Peeters 2021 | pass | blocked:provision | passed | pass | passes, no session |
| Jackson 2023 | fail (0 hosts) | fail | blocked, G2 read pass | fail | a session follows |
| Ghaemmaghami 2003 | blocked:provision | pass | passed | pass | passes, no session |
| Huh 2003 | blocked:provision | pass | passed | pass | passes, no session |
| Kinsler 2020 | blocked:provision | pass | passed | pass | passes, no session |
| Lian 2017 | blocked:provision | pass | passed | pass | passes, no session |
| Sharon 2012 | blocked:provision | pass | passed | pass | passes, no session |
| Venkataram 2016 | blocked:provision | pass | passed | pass | passes, no session |
| Warringer 2011 | blocked:provision | pass | passed | pass | passes, no session |
| Fang 2021 | blocked:provision | pass | passed | pass | passes, no session |
| Jones 2015 | blocked:provision | pass | passed | pass | passes, no session |
| Hackett 2016 | fail (0 hosts) | fail | passed on a phrase token | fail | a session follows |
| Strope 2015 | none | not run | not run | not run | blocked, names the command |
| Liti 2009 | fail (YS2) | fail | not run | fail | a session follows, 14 hosts to resolve |

Only the Peeters 2021 row changes in the free pass; the nine rows the sweep re-evaluated to pass still pass. Jackson 2023 was not run with a session after the fix, so its end state is covered by the hermetic tests alone.

### Three rows run with sessions after the fix

Five sessions, 1.6891 USD, model `claude-sonnet-5-5`, pipeline commit `a397241359`, deposits refused by the driver, no GitHub post. Results: `experiments/database/results/host_stage_confirm_2026-12-09.json` (written with the driver's `--out`).

| Row | Sessions | Sweep outcome | Outcome after the fix |
|---|---|---|---|
| Hackett 2016 | 2 | passed on the token `FY derivative strains` | blocked. `FY` is placed by the table on S288C; the paper also names `DBY12045`, undetermined. G2 `blocked:provision`. No row written |
| Ho 2018 | 1 | G2 `blocked:provision` on `(no strain named in Ho 2018)` | blocked. The session returned no host; G2 unchanged, "the row names 0 host(s)" |
| Eder 2020 | 2 | G2 fail, "4 parent(s) named" | blocked. Two parents: `4CAR1` has no public genome, `T73` is FASTA only (GCA_019394065.1, GCA_000209305.1). Rows for `MTF2621` and `MTF2622` written in the throwaway worktree only |

### Left open

- Two stated names that resolve to one hand-written token leave one host in the record, so the second written name (`Y8205`, `ATCC 201388`) is not recorded (Sharon 2012, Ghaemmaghami 2003, Huh 2003). Recording several written names per host changes `G2Host`; see [[torchcell.candidates.gates]].
- `DBY12045` (Hackett 2016) is a new undetermined name. The paper gives "DBY12045 (MATa, HAP1+ ura3D0)" and no background.

## 2026.12.10 - A FASTA-only strain adopts the one held derived set

`genome_step`: when the lookup finds the strain FASTA only and the tier already holds exactly one of those assemblies as a set declared derived (`gates.DERIVED_ANNOTATION_ASSEMBLY_SETS`), the set is verified, its manifest's derivation record is checked (`gates.derived_annotation_of`), and it is adopted as `in_tier_derived` with its source row written, as `in_tier` does for a released set. The read-back counts released gene rows only, so the row reads `annotated: false`; G2 reports the derived annotation. Two such sets give `several_derived`, a `needs-owner-decision` blocker naming both. A held set not declared derived still stops as `fasta_only` (`needs-annotation`). Decided 2026-12-10 on the owner's delegation; see [[torchcell.candidates.gates]].

## 2026.12.11 - The genome step searches the tier's spellings

`genome_step` passes `held_spellings(reference, ...)` to the lookup, so a strain the source spells without NCBI's separators (`L1374` for `L_1374`, `EthanolRed` for `Ethanol Red`) finds the assembly of a held derived set and adopts it as `in_tier_derived`.
