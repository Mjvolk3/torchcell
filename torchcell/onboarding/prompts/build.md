# Stage: build

Build the dev store under slurm and verify it. Dataset classes: {dataset_classes}.

1. If `squeue` shows a job named `live_rebuild_kg`, return `blocked`: the KG build
   has node priority.
2. Before any `sbatch`, every class needs an estimated store size. Estimates so far:
   {store_size_gb}. For a class not estimated, measure it as the loader stage
   does (bytes per record of a small store times the record count) and report it
   in `store_size_gb`. If any class is estimated above {max_store_gb} GB, build
   nothing: return `blocked` with tag `needs-owner-decision`, one blocker per such
   class giving its estimate. The pipeline applies the same threshold to every
   estimate you return.
3. For each class, submit the build and wait for it:
   `sbatch --wait --export=ALL,DATASET_CLASS=<Class>,TORCHCELL_SRC={worktree},BUILD_FLAGS="--retire-existing --verify" database/slurm/scripts/gilahyper_build_dataset_lmdb.slurm`
   Never build on the login shell. Read the job's output file when it ends.
4. If the build or a gate-class verification rule fails, fix the loader, commit,
   and rebuild. Genome-reference rules are findings and do not fail a store.
5. Append the L0-L4 table to the dataset's dendron note (create the note with
   `dendron-cli note write --fname ...` if it does not exist) and commit.

Return `done` with `artifacts` listing the absolute path of each store's
`preprocess/verification_report.json`, `store_size_gb` for every class, and the
stored record count per store in `summary`.
