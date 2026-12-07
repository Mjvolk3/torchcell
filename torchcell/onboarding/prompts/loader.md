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
   verbatim quote and sha256, or a typed `ProvenanceGap`. A quote from a re-OCR'd
   text sets `source_uri` to its path under the key folder
   (`ocr/<variant>/paper.md`) and `sha256` to that file's hash.
   Schema symbols other open dataset pull requests already add (symbol, kinds,
   pull request), read when this batch started:

{open_schema_changes}

   If one of them is what this dataset needs, do not add a second one: build on
   that branch's symbol and state the dependency as `depends on #N`, in the
   blocker if you return `blocked` until #N lands, else in the PR body.
   Before adding anything to `torchcell/datamodels/schema.py`, search the schema
   itself for the released quantity, its unit and the technology (the families
   under `Phenotype`, `Experiment`, the perturbation and environment classes, the
   vocabularies), and read the closest classes in full. The next stage grounds
   every addition against the whole schema and this list with code-computed
   difference tables, on a separate review session; an addition it finds to be a
   duplicate or an expansion of an existing class is sent back here to be replaced.
3. Do not edit `torchcell/datasets/{organism}/__init__.py`; the register stage
   writes the export. Tests import the classes from the loader module.
4. Tests must cover at least 80 percent of the lines you add (CI enforces it
   with diff-cover) and pass strict mypy. Write tests under `tests/torchcell/datasets/{organism}/` that assert exact
   record counts and exact values for named records, and add the raw pins to the
   shared raw-pin test.
5. Run `ruff check`, `ruff format`, `mypy` on the files you wrote and `pytest` on
   the tests you wrote. Commit when they pass.
6. Estimate each class's dev store size before anything builds it: build a small
   store from a slice of the release (a test fixture store will do), take the
   bytes on disk of its whole processed directory (`du -sb`: the LMDB and every
   index written beside it) divided by the records it holds, and multiply by the
   class's released record count. A store estimated above {max_store_gb} GB is not
   built without an owner decision, so say in `summary` how the estimate was made.

Return `done` with `dataset_classes` set to every dataset class name you added,
`store_size_gb` giving the estimate in GB for each of them, and `artifacts`
listing the loader and test paths. In `summary`, give released rows,
stored records and each difference with its count. When the branch changes
`schema.py`, set `schema_considered`: one entry per added class, field, enum member
or constant, naming the existing symbols you considered and why each did not fit.
