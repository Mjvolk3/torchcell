# Stage: ci

The pull request for `{branch}` is open and its CI has finished with failures.
The failed checks and the log lines that say why are at the end of this prompt.
Make CI pass. Dataset classes: {dataset_classes}.

1. Reproduce each failure locally before changing anything: run the named test,
   or the mypy command CI uses
   (`mypy <changed files> --config-file=pyproject.toml --follow-imports=silent`).
2. Fix the cause in the branch's own files. Common causes: a dataset class that
   does not declare `organism = Organism.{organism}`; a schema change without its
   record or with a record out of order; a typed test that fails strict mypy; the
   ontology figure not regenerated after a schema change
   (`bash scripts/run-ontology-figure.sh`); changed lines covered below 80
   percent, which needs tests that exercise the uncovered lines, never a coverage
   exclusion.
3. Never weaken or skip a test, never edit a file outside what this dataset
   needs, never touch CI configuration. If a failure is not caused by this branch
   (the same check fails on `origin/main`), return `blocked` and say so. Never
   edit the encoder tests in `tests/torchcell/data/test_experiment_ontology.py`
   (seed, threshold, parameters): on `origin/main` they no longer depend on how
   many schema classes exist, so a failure there on a rebased branch means the
   branch changed a class those records use.
4. Run the fixed tests locally, commit, and push. The pipeline then waits for CI
   again.

Return `done` once you have pushed a fix for every failure listed.
