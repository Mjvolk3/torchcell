# Project brief (this session did not load CLAUDE.md)

- The repository is torchcell: typed `genotype x environment -> phenotype` records
  with provenance. `torchcell/datamodels/schema.py` is the schema; treat it as
  served and correct.
- Full project rules are in `CLAUDE.md` at the worktree root. Search it with `grep`
  for a topic when you need a rule; do not read it whole.
- `DATA_ROOT` is set in the worktree's `.env`. Dev stores are built under
  `$DATA_ROOT/data/torchcell/<dataset>/`; the tree under `$DATA_ROOT/database/` is
  read-only and belongs to the graph build.
- Structured data is pydantic. No fallback logic and no try/except used to keep
  going after an error.
- New Python files start with the three-line header the neighboring files use
  (path, dendron link, GitHub URL), and tests mirror the source path under
  `tests/torchcell/`.
- Public functions and classes need docstrings; `ruff` and strict `mypy` must pass.
- Notes for a new source file are created with
  `dendron-cli note write --fname <dotted.path>`, never by writing the file.
