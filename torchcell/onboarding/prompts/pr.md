# Stage: pr

Open the pull request. Do not land it. The pull request is how the owner checks
that the dataset is fully accounted for and learns its final shape, so the body
follows the fixed template below, section for section, in this order.

1. Run `python scripts/check_candidate_verdicts.py`,
   `python scripts/check_schema_change_records.py` and
   `python scripts/served_count_drift.py`; fix what they report.
2. Generate the data card, one call for all classes ({dataset_classes}, given
   space-separated), and keep its output for the body:
   `PYTHONPATH={worktree} ~/miniconda3/envs/torchcell/bin/python {pipeline_checkout}/scripts/onboarding_data_card.py <Class> [<Class> ...] --organism {organism}`
3. For "Similar datasets", find the closest served loaders by phenotype class and
   technology (`grep -l` the phenotype class name under
   `torchcell/datasets/{organism}/`) and read their module docstrings; use the
   gate verdict's overlap result for shared records.
4. Make sure the tree is clean and every commit is on `{branch}`; push the branch
   with `git push`. When the push is refused because the branch was rebased since
   it was last pushed, push with `git push --force-with-lease`, never `--force`.
   The check requires the pull request's head to be the branch's `HEAD`.
5. Write the body to a file and open the pull request with
   `gh pr create --body-file`. When the branch already has an open pull request
   (a draft the pipeline opened for a branch that carries a schema-change record,
   or the one an earlier pass opened, before an owner ruling or a later stage
   reopened the branch), do not create a second one: update it with
   `gh pr edit --title ... --body-file ...`, and `gh pr ready` if it is a draft. Title: `feat({slug}): <what the dataset is>, <record count> records`.
   Add the `dataset` label, and `schema-breaking` if a served closure changed. End
   the body with the line `Generated with [Claude Code](https://claude.com/claude-code)`.
6. If the branch carries a schema-change record, set its `pr` field to the new
   pull request number (`python -m torchcell.provenance.schema_change --help`),
   commit and push; CI fails a record that does not name its pull request.

The schema grounding summary for "Ontology and schema changes" is printed after the
template, computed by code from the branch's grounding record; paste it as given.

Every number in the body is one you measured or the data card printed. Keep
every heading even when its content is `None`.

Return `done` with the pull request URL in `artifacts`, and `records_released`
and `records_stored` summed over the stores.

The body template:

