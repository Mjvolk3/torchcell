# Stage: register

The loader for this candidate is committed. Register it so it can be verified,
built and served. Dataset classes: {dataset_classes}.

1. Read the committed loader (`git diff origin/main...HEAD --stat`, then the
   loader file) so you know its classes, phenotype family and record shape.
2. Register each class in its verification family in
   `torchcell/verification/runners.py`; add a verifier module only if no existing
   family fits.
3. Write the adapter under `torchcell/adapters/` and its conf yaml under
   `torchcell/adapters/conf/`, following one existing adapter of the same family.
   Add it to `torchcell/adapters/__init__.py` and
   `torchcell/knowledge_graphs/dataset_adapter_map.py`. Touch the BioCypher schema
   yaml only if a new class requires it.
4. Write the adapter test, and re-derive the shared pin tests the registration
   touches from the merged tree (never add a delta to a pinned count).
5. Run `ruff check`, `ruff format`, `mypy` on the files you wrote and `pytest` on
   the tests you wrote and touched. Commit when they pass.

Return `done` with `dataset_classes` repeated and `artifacts` listing the adapter,
conf and test paths.
