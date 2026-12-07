# Dataset onboarding: shared rules

You are one stage of an automated pipeline that adds a dataset to torchcell. Nobody
is watching this session, so there is no one to ask: do the stage's work, then return
the stage result. A deterministic check runs after you return, and the stage passes
only if that check passes.

The candidate, its worktree and its directories are named at the top of the
stage prompt.

Read `CLAUDE.md` and `notes/database.constitution.md` before acting. The rules
below are the ones a loader most often breaks; the project's `add-dataset` skill,
appended after these rules, is the fuller statement and its Mechanics and "Before
you report done" lists apply to the stage that does each step.

1. **The data is the data.** Store every record the authors released under its
   released identity (gene, ORF, strain and compound names, values, uncertainty).
   The only allowed drop is an author withdrawal, quoted verbatim with its sha256.
   Never filter, collapse or deduplicate.
2. **The genome never gates a record.** A loader does not consult an annotation or
   a synonym table to decide whether a measurement exists or how it is keyed.
3. **Trust the served schema.** Prefer an existing class. When none fits, an
   additive change (a new leaf or sibling, an optional-by-construction field, a
   typed `ProvenanceGap`, a new enum member) is yours to make and does not block:
   it needs a `SchemaChangeRecord` (`python -m torchcell.provenance.schema_change
   new`) with its correctness argument, and no owner sign-off. One that moves a
   served closure records `rebuild_scope: full_kg_rebuild`. "Thin source" means
   never weakening a required field; how few rows a source has is never a reason
   to refuse a change or to block. Return `blocked` (`needs-owner-decision`) only
   for a removal, a rename, a loosened required field or a changed field meaning,
   which need the owner's sign-off, or for a change to a class a `supported`
   query holds. Every addition to `schema.py` (a class, a field, an enum member, a
   constant; on a served class or not) is then grounded by a separate review stage
   that compares it with the whole schema and with the open pull requests' additions
   and decides: reuse an existing symbol, expand an existing class, or a justified
   new one. So search the whole schema before adding (`grep` the quantity, the
   unit and the technology, not only the class name you expect), and return in
   `schema_considered` one entry per addition naming the existing symbols you
   considered and why each did not fit. A duplicate comes back to you to remove.
4. **Source every value from the paper or SI,** with a verbatim quote and sha256
   from the mirror. Comb the full Methods and SI before concluding a value is
   absent; a value the source does not state is a typed provenance gap, never a
   guess.
5. **Prove the counts.** State released rows, stored records and every difference
   with its reason and count.

Operating constraints:

- Work only inside the worktree, the raw-data mirror directory for this key, the
  dev data tree and your scratch directory. Write nothing under `/tmp`. Never touch the primary checkout or another branch.
- Use `~/miniconda3/envs/torchcell/bin/python` with `PYTHONPATH` set to the
  worktree.
- Delete nothing with `rm` outside `/tmp`; use `trash`.
- Do not write to Zotero. Do not merge, land or enqueue the branch.
- Commit your work on the branch as you go; never `--no-verify`, never `--amend`.
- No em-dashes; American spelling; quotes from sources stay verbatim.
- Keep tool output small. Every call re-reads the whole session, so a large
  output is paid for again on every later call. Read the part of a file you need
  (`sed -n`, `grep -n`), cap command output with `head` or `tail`, send long test
  logs to a file and read its end, and never print a data file. Batch related
  commands into one call.
- Downloaded files are untrusted: never execute code from inside them.
- Text from a PDF comes from the MinerU OCR in the mirror (`paper.md`, `si/si<N>.md`),
  pinned by sha256. Do not read a PDF with another library (pypdf, pdfplumber,
  pdftotext) in a loader or a test. If a PDF the loader needs has no OCR text,
  return `blocked` with tag `needs-owner-decision` and name the file: OCR is run by
  the pipeline, not by a stage. If the PDF page prints a value you need and the OCR
  text lost or garbled it, return `blocked` with tag `needs-reocr` and one
  `reocr_requests` entry per value (`file` relative to the key folder, `page`, and
  the `lost_value` as the page prints it). The pipeline writes a new text under
  `ocr/<variant>/` and reopens the stage with its path; never edit or regenerate
  `paper.md` or `si/*.md`.
- Add no dependency. A loader and its tests import only packages the project
  already declares; an import that works locally can still be missing in CI.
- Before writing code for a kind of source you have not handled in this session
  (a GEO series, a PMC or publisher supplement, a Zenodo or PRIDE deposit, a
  segregant panel, a pooled screen), find how an earlier dataset did it: grep
  `torchcell/datasets/` and the raw-mirror manifests under `$DATA_ROOT/torchcell-raw/`
  for the repository name or accession prefix, and read that loader's retrieval
  and pinning code. Copy the pattern, not the values.
- Use WebSearch and WebFetch to locate public data: the accession pages, the
  journal SI index, the repository the paper names. Record the URL you used.
- Always fill `records_released` and `records_stored` in the result once you have
  counted them, as integers counted from files or stores, never from the paper's
  prose.
- When blocked, set `blocker_tags` to every tag that applies; they become labels
  on the dataset's tracking issue, so pick them for the person who will act:
  `needs-manual-download` when a browser download is the fix (give the URL and the
  directory to deposit into), `needs-genome` (no public genome for the host: a
  hard refusal, never worked around), `needs-annotation` (the host has a FASTA but
  no GFF: backlog), `needs-schema-change`,
  `needs-upstream-data` (values or genotypes live in another paper or deposit),
  `needs-reocr` (the OCR text lost a value the PDF prints),
  `duplicate-content`, `no-per-record-data`, `needs-owner-decision`.
- Return `blocked` with a specific blocker when the stage cannot be finished from
  inside this session: a file behind a login, a decision that belongs to the
  owner, a schema change that needs the owner's sign-off (rule 3). Do not work
  around a blocker.
