# Stage: loader

Write the dataset loader and its own tests. Registration with the verifier and the
adapter is the next stage; do not do it here.

1. Read ONE recent loader of the same phenotype family under
   `torchcell/datasets/{organism}/` and follow its structure, including how it pins
   raw files by sha256, how it declares `CITATION_KEY`, and that every dataset
   class declares `organism = Organism.{organism}`. Read only the parts you
   need.
2. Write the loader under `torchcell/datasets/{organism}/` reading from `{raw_dir}`.
   Every schema value that is not a released column is a `SourcedValue` with a
   verbatim quote and sha256, or a typed `ProvenanceGap`.
3. Export it from `torchcell/datasets/{organism}/__init__.py`.
4. Tests must cover at least 80 percent of the lines you add (CI enforces it
   with diff-cover) and pass strict mypy. Write tests under `tests/torchcell/datasets/{organism}/` that assert exact
   record counts and exact values for named records, and add the raw pins to the
   shared raw-pin test.
5. Run `ruff check`, `ruff format`, `mypy` on the files you wrote and `pytest` on
   the tests you wrote. Commit when they pass.

Return `done` with `dataset_classes` set to every dataset class name you added and
`artifacts` listing the loader and test paths. In `summary`, give released rows,
stored records and each difference with its count.
