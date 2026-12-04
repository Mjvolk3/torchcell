# Stage: register

The loader for this candidate is committed. Register it so it can be verified,
built and served. Dataset classes: {dataset_classes}.

The shared registry files are written by code, not by you: every open dataset
pull request touches them, and code places each entry where it does not depend
on the order pull requests land. Your part is what code cannot write.

1. Read the committed loader (`git diff origin/main...HEAD --stat`, then the
   loader file) so you know its classes, phenotype family and record shape.
2. Verification. Add one entry per class to the existing family dict that fits in
   `torchcell/verification/runners.py` (anywhere in the dict; the registrar moves
   it), with a literal `expected_count`. Add a verifier module or a new family only
   if no existing family fits. Add the raw pins to `_pins_from_constants` in
   `tests/torchcell/datasets/scerevisiae/test_raw_pins.py` the same way.
3. Write the adapter class `<Name>Adapter` for each `<Name>Dataset`, in a new
   module under `torchcell/adapters/`, its conf yaml under
   `torchcell/adapters/conf/`, and its test, following one existing adapter of the
   same family. Touch the BioCypher schema yaml only if a new class requires it.
4. {register_step}
5. Run `ruff check`, `ruff format`, `mypy` on the files you wrote and `pytest` on
   the tests you wrote and touched. Commit when they pass.

Return `done` with `dataset_classes` repeated and `artifacts` listing the adapter,
conf and test paths.
