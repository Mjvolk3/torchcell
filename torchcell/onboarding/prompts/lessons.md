# Lessons from earlier dataset additions

Each line is something that went wrong before. Add a line when a pipeline run
teaches a new one; keep them general, one or two sentences each.

- A loader once refused 317,234 measured records because a later annotation had
  renamed 35 genes. Released names are stored as released; nothing is dropped for
  failing to resolve.
- A count that matches a pin is not proof that no record was lost. Compare stored
  records with the released row count and explain every difference.
- A paper's abstract often understates or overstates its release. Count rows in
  the downloaded file; never quote the abstract's number as the record count.
- Supplementary tables have been found shifted by one row against their own index
  column. Check a few named records against the paper's text before trusting a
  join.
- When the SI gives only a range for a replicate count, back-solve it from another
  released statistic, or take the conservative lower end. Never the optimistic end.
- Replicates the source releases individually are stored one record per replicate,
  not collapsed to a mean and SD.
- A file behind a login or a proof-of-work page (Dryad 401, PMC file downloads,
  nature.com) cannot be fetched by script. That is a blocker to report with the
  URL, not something to route around with another copy.
- Mendeley Data is not used as a source.
- Two citation keys can exist for one DOI. Use the key whose mirror directory
  holds the data, and say which one you used.
- A pre-existing processed store makes a build refuse; pass
  `--retire-existing` so the old one is set aside, never deleted.
- Shared pin tests (adapter cases, build-time projection, runner registries) are
  re-derived from the merged tree, never edited by adding a delta.
- The same paper can already be served through a compendium. The gate's overlap
  check decides; do not load a second copy of records the graph already holds.
- Ten of the first thirteen pipeline pull requests failed CI on gates the branch's
  own tests do not cover. Before a pull request: every dataset class declares
  `organism = Organism.<organism>`; a schema change has its record, in order; new
  tests pass strict mypy with CI's command; the ontology figure is regenerated
  after any schema change; and the changed lines are at least 80 percent covered
  by tests.
- Four of the first thirteen loaders held out released rows (non-targeting
  controls, cultures with no released genotype, an isolate with no genome) and
  reported the store as complete. A row the release carries that the loader does
  not store is never silent: count it in `records_released`, leave it out of
  `records_stored`, and state the rule you applied. The minimal criterion for a
  record is a host with a sequence and annotation plus a stated perturbation.
  A held-out row with its count, the source's quote and a named reason (an
  author withdrawal; an identity the release does not state, constitution
  principle 2) finishes the stage without asking anyone. Block on held-out rows
  only when storing them needs a sign-off schema change (rules, rule 3) or their
  host has no assembly set (the owner rules on `HOSTS`).
- Five sessions stopped to ask the owner whether a small source justified an
  additive schema change, while green pull requests made the same kind of change
  with a record and no sign-off. Rule 3 decides it; the size of the source never
  does.
- One loader read a PDF with pypdf, which CI does not have, and three CI jobs
  failed. PDF text comes from the MinerU OCR in the mirror.
- Seven runs edited the owner's candidate table to get past the host gate. When
  the gate refuses only because the row names no host, the one permitted edit to
  the candidate table (`build_candidate_datasets_table.py` for yeast,
  `build_bacteria_candidate_datasets_table.py` for bacteria) is adding the host strain names the paper
  states to that row's genotype text. Quote the paper's sentence in the result
  and say that you made the edit; change nothing else in that file.
- Every one of thirteen pull requests edited the same registry and pin files, so
  they conflict with each other on landing. For every organism those files are
  now written by `python -m torchcell.onboarding register`; never edit them by
  hand, and never reformat or reorder them.
