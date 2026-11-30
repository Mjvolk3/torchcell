# Stage: gate

Decide whether this dataset is admissible, and commit the verdict.

1. Read the paper and every SI text in `{mirror_dir}` in full. Establish what the
   release contains: which files, which tables, how many records, which phenotype,
   which strains and conditions, and where the per-record values live.
2. Run `python -m torchcell.candidates schema` to see the verdict shape, and
   `python -m torchcell.candidates gate --help` for the gate inputs.
3. Run the gate for this row and write the verdict:
   `python -m torchcell.candidates gate --table yeast --row "{row_name}" --write`
   adding `--citation-key`, `--phenotype-class`, `--compound`, `--proposed-class`
   and `--issue` as the gates require. Open a GitHub issue for each gap the gate
   asks an issue for.
4. If the release needs an inventory (gate G3), write it as a committed script
   under `experiments/database/scripts/` and run it.
5. Commit `database/candidates/{citation_key}.json` and anything else you wrote.

Return `done` when the verdict is committed and its outcome is admissible or
admissible with gaps. Return `blocked`, with the gate and its reason as the
blocker, when the verdict is refused or blocked. In `summary`, state the record
count you expect and the phenotype class.
