---
id: qdvewttd806h3qka456jhj3
title: Schema_grounding
desc: ''
updated: 1796666170716
created: 1796666170716
---

## 2026.12.07 - Schema grounding: every schema addition is compared with the whole schema before it is accepted

Owner, 2026-12-07: "Served class changes can go through, but you need to build up more grounding for them. We need to basically go back over the entire schema to make sure we're not duplicating efforts. And if it looks like we're duplicating, we then need to drill down to be able to compute differences. Whether or not the duplication or differentiation is necessary or whether an expansion of the existing class is necessary. The growth process of the ontology is extremely sensitive, and we should use the best model for such a task."

### Where the step sits

A new stage `schema` between `loader` and `register` (`StageName.schema`). It adds to rule 3 of `prompts/rules.md` (an additive change is the session's to make, with its record); it does not put owner sign-off back. What needs the owner is unchanged: [[torchcell.datamodels.schema-change-policy]].

| Step | Who | What |
|---|---|---|
| check first | code (`stages.check_schema`) | passes with no session when the branch does not touch `schema.py`, adds no symbol, or already carries a grounding record that holds |
| prepare | code (`stages.ensure_comparison`) | computes the comparison below, saves it to `$DATA_ROOT/torchcell-onboarding/<slug>/schema_comparison.json` |
| review | one session on `SCHEMA_GROUNDING_MODEL` | reads the neighbors' full definitions and beyond, returns one `SymbolDecision` per added symbol |
| audit | code (`stages.audit_schema`) | writes and commits the grounding record, then routes the decisions |
| check | code (`stages.check_schema`) | holds the committed record to the tables |

A state record written before the stage existed gains it as `passed` when a later stage already passed (`CandidateRun.fill_missing_stages`), so a finished candidate is not rerun, and the `pr` precondition does not hold such a candidate.

### The comparison (code, `compare_texts`)

Both versions of `schema.py` are parsed with `ast`; branch code is never imported. An added symbol is a class, a vocabulary (`StrEnum` or `Literal` alias), a field on an existing class, a member of an existing vocabulary, or a module constant. The fields of a new class belong to the class. Changes that are not additions (removals, changed annotations or bases, a union or registry map that gains the new class) are listed under "Other changes" and need no decision here.

The pool is every symbol of `origin/main` as it stands now, plus what each open dataset pull request's `schema.py` adds to it (`schema_digest.open_schema_texts`, read once per batch on first need). Similarity is a weighted sum of four measured parts, each a rarity-weighted Jaccard overlap (a token every symbol has weighs little):

| Part | Weight | Measured on |
|---|---|---|
| fields | 0.35 | own field names and name:annotation pairs (member names and values for a vocabulary), and the words of the field names |
| names | 0.25 | words of the CamelCase or snake_case name, family words dropped |
| bases | 0.15 | 1 when a direct base is shared, else the shared share of the ancestors |
| doc | 0.25 | words of the docstring and the field descriptions |

Kept per added symbol: the nearest 5 of its family on main (family = topmost non-mixin ancestor), the nearest 3 of its family among open pull requests, the nearest 2 outside the family. A new member also gets the full member list of its vocabulary with itself marked, and is compared with classes, since a member and a class can state the same fact. Its own parent is never a neighbor.

Each (new symbol, neighbor) pair has a difference table whose rows carry an id, `<symbol>|<neighbor>[@#pr]|<category>|<name>`, with categories `only_new`, `only_neighbor`, `same`, `different` (same name, different annotation), `bases`, `validators`, and `member`.

### The decision and the artifact

`SymbolDecision.decision` is one of `reuse_existing`, `expand_existing`, `new_justified`, `needs_owner`. Code writes `database/schema_grounding/<name>.json` (`GroundingRecord`: the tables, the decisions, the review model and sessions, and the served impact from `torchcell.provenance.schema_change`'s loader map). `<name>` is the stem of the branch's schema-change record when it adds exactly one, else `branch-<branch>`.

The record is in its own directory because `schema_change.load_records` refuses any other JSON file in `database/schema_changes/`, and a candidate branch cut before this step runs that tooling as it was. No existing record changes meaning, and a record that predates the step needs no grounding record.

`decision_problems` fails the check when: an added symbol has no entry; its definition changed since it was grounded; it has no decision; a `new_justified` states no difference, cites no row, or cites a row that is not a difference row of that symbol's tables; a `reuse_existing` or `expand_existing` names no existing symbol, or (expansion) no change; either of those while the branch still carries the symbol; a `needs_owner` not yet answered.

Routing (`audit_schema`):

- `needs_owner`: the stage blocks with tag `needs-schema-change` and the one-sentence question. The owner answers by editing the decision in the record (`decided_by: owner`) and retrying; the check then passes with no session.
- `reuse_existing` / `expand_existing`: the loader stage is reopened and its own session resumed with the decision as its instruction (the retry-prompt path a failed check takes). Bounded by `limits.max_send_backs` (default 1); after that the stage blocks. The changed schema is grounded again by a fresh review session; a symbol the loader removed stays in the record with `present: false`.
- otherwise the check decides.

### The model pin

`config.SCHEMA_GROUNDING_MODEL = "claude-fable-5-2"`. `PipelineConfig.model_for(StageName.schema)` returns it whatever `models` holds, and a config that names another model for the stage is refused (`schema_model_is_pinned`). The session goes through the same runner, account rotation and ledger as every stage.

### Standalone command

```bash
python -m torchcell.onboarding schema-grounding --worktree <path> [--compare-only] [--no-open-prs] [--json out.json]
```

`--compare-only` prints the tables and runs no session. Without it, the review runs on the pinned model and the record is written into the worktree, uncommitted. It needs no state record, so it grounds a branch that predates the stage.

### Measured evaluation of the comparison (2026-12-07, `--compare-only`, no model session)

Run read-only on three open branches, against `origin/main` at `5c5d10251` and the 21 other open dataset pull requests that change `schema.py`. Outputs: `/scratch/projects/torchcell-scratch/torchcell-onboarding/schema_audit_2026-12-07/grounding_eval/<branch>.{tables.md,comparison.json}`. One run each; wall time 65 to 68 s per branch (measured on the first run).

| Branch | Added symbols | Nearest neighbor of the main symbol (score) | Reads right? |
|---|---|---|---|
| `feat/scerevisiae-crook2016` | `ReleasedKind.rnai_knockdown` | vocabulary table with the 10 existing members; nearest class `ExpressionModulationPerturbation` (0.046) | the sibling table is right; the class ranking is weak (see below) |
| `feat/scerevisiae-newman2006` | `CoefficientOfVariationScale`, `ProteinNoisePhenotype` and its experiment pair | `ProteinAbundancePhenotype` (0.405): 4 rows only new, 2 only neighbor, 7 same; `CoefficientOfVariationScale` against `VariantFrequencyBasis` (0.359): both members the same | yes; the abundance leaf is the one the branch's own comment argues against, and the branch's additions do not name the identical-member vocabulary |
| `feat/scerevisiae-mcmanus2014` | `RibosomeProfilingTranslationPhenotype` and its experiment pair | `RibosomeFootprintPhenotype` on open pull request #1522 (0.474): 2 rows only new (`ribosome_footprint_count`, `mrna_count`), 1 only neighbor (`footprint_rpkm`) | yes; two open branches each add a ribosome-footprint leaf, and the McManus branch's `schema.py` does not name the other |

What the evaluation shows about the ranking, as measured:

- The class ranking put the class a reviewer would name first at rank 1 in both class cases.
- `ProteinSynthesisRatePhenotype`, which the McManus branch's docstring names as its sibling, is the fifth and last main-schema neighbor kept (0.272). Before open pull requests had their own quota, three pull-request symbols pushed it out of the kept five; the quota was added for that reason.
- A member against classes is weak: the score rests on name and docstring words only, the best class scores 0.046, and ranks 5 to 10 for `rnai_knockdown` (for example `NucleosomePositionPhenotype`) are noise. The review prompt tells the session to look beyond the shortlist for this reason.
- Whether these tables lead a review session to the right decision is not measured: no session was run.

Tests: [[tests.torchcell.onboarding.test_schema_grounding]] (extraction, ranking, tables, every failure mode of the decision check, the send-back, the block, the skip, the model pin, the standalone command; fake runner, temporary git repository, no network).
