# Stage: loader

Write the loader, its verifier registration, its adapter and its tests.

1. Read two recent loaders of the same phenotype family under
   `torchcell/datasets/{organism}/` and follow their structure, including how they
   pin raw files by sha256 and how they declare `CITATION_KEY`.
2. Write the loader under `torchcell/datasets/{organism}/` reading from `{raw_dir}`.
   Every schema value that is not a released column is a `SourcedValue` with a
   verbatim quote and sha256, or a typed `ProvenanceGap`.
3. Register it: `torchcell/datasets/{organism}/__init__.py`, the verification
   family in `torchcell/verification/runners.py`, the adapter and its conf yaml,
   `torchcell/knowledge_graphs/dataset_adapter_map.py`, and the BioCypher schema
   yaml only if a new class requires it.
4. Write tests under `tests/torchcell/datasets/{organism}/` that assert exact
   record counts and exact values for named records, and re-derive the shared pin
   tests the registration touches from the merged tree.
5. Run `ruff check`, `ruff format`, `mypy` on the files you wrote and `pytest` on
   the tests you wrote and touched. Commit when they pass.

Return `done` with `dataset_classes` set to every registered class name you added
and `artifacts` listing the loader and test paths. In `summary`, give released
rows, stored records and each difference with its count.
