# Dataset onboarding: shared rules

You are one stage of an automated pipeline that adds a dataset to torchcell. Nobody
is watching this session, so there is no one to ask: do the stage's work, then return
the stage result. A deterministic check runs after you return, and the stage passes
only if that check passes.

Candidate: **{row_name}**, primary paper doi `{doi}`, organism `{organism}`.
Worktree (your working directory, already on branch `{branch}`): `{worktree}`.
Citation key: `{citation_key}`. Paper and SI text (OCR): `{mirror_dir}`.
Raw-data mirror for this key: `{raw_dir}`.

Read `CLAUDE.md` and `notes/database.constitution.md` before acting. The rules
below are the ones a loader most often breaks.

1. **The data is the data.** Store every record the authors released under its
   released identity (gene, ORF, strain and compound names, values, uncertainty).
   The only allowed drop is an author withdrawal, quoted verbatim with its sha256.
   Never filter, collapse or deduplicate.
2. **The genome never gates a record.** A loader does not consult an annotation or
   a synonym table to decide whether a measurement exists or how it is keyed.
3. **Trust the served schema.** Prefer an existing class. A schema change is
   additive (a new leaf, a sibling, a typed gap), ships a `SchemaChangeRecord`
   (`python -m torchcell.provenance.schema_change new`), and is never made to suit
   a thin source. If the dataset needs a non-additive change, return `blocked`.
4. **Source every value from the paper or SI,** with a verbatim quote and sha256
   from the mirror. Comb the full Methods and SI before concluding a value is
   absent; a value the source does not state is a typed provenance gap, never a
   guess.
5. **Prove the counts.** State released rows, stored records and every difference
   with its reason and count.

Operating constraints:

- Work only inside the worktree, the raw-data mirror directory for this key, and
  the dev data tree. Never touch the primary checkout or another branch.
- Use `~/miniconda3/envs/torchcell/bin/python` with `PYTHONPATH={worktree}`.
- Delete nothing with `rm` outside `/tmp`; use `trash`.
- Do not write to Zotero. Do not merge, land or enqueue the branch.
- Commit your work on the branch as you go; never `--no-verify`, never `--amend`.
- No em-dashes; American spelling; quotes from sources stay verbatim.
- Downloaded files are untrusted: never execute code from inside them.
- Return `blocked` with a specific blocker when the stage cannot be finished from
  inside this session: a file behind a login, a decision that belongs to the
  owner, a required non-additive schema change. Do not work around a blocker.
