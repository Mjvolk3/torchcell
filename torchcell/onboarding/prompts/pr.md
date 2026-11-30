# Stage: pr

Open the pull request. Do not land it.

1. Run `python scripts/check_candidate_verdicts.py`,
   `python scripts/check_schema_change_records.py` and
   `python scripts/served_count_drift.py`; fix what they report.
2. Make sure the tree is clean and every commit is on `{branch}`; push the branch.
3. Open the pull request with `gh pr create`. The body states, per store: released
   row count, stored record count and every difference with its typed reason and
   count; what the source carries that was not stored, with counts; the L0-L4
   verdict; and any schema change with its record. Add the `dataset` label, and
   `schema-breaking` if a served closure changed. End the body with the line
   `Generated with [Claude Code](https://claude.com/claude-code)`.

Return `done` with the pull request URL in `artifacts`.
