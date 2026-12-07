# Stage: review

You did not write this loader. Audit the branch as an independent reviewer and fix
what you find. Dataset classes: {dataset_classes}.

1. Read the diff against `origin/main` in full (`git diff origin/main...HEAD`), the
   gate verdict in `database/candidates/{citation_key}.json`, and the raw manifest
   in `{raw_dir}`.
2. Check each of the five rules against the code, not against the commit
   messages. In particular: is any released record dropped, filtered, collapsed or
   deduplicated; does the loader consult an annotation to decide what exists; is
   every non-column schema value a sourced quote or a typed gap; do the tests
   assert exact counts and exact values, or only shapes.
3. Recount independently: open the raw files yourself, count released rows, and
   compare with the stored record count the build reported. Explain every
   difference or fix the loader.
4. Open three quoted values in the mirror text and confirm each quote is verbatim.
   A value the PDF page prints that the text lost is a `needs-reocr` block (see
   the shared rules), not a deferred gap.
5. Fix every violation you find, rerun the affected tests, rebuild the store under
   slurm if the loader changed, and commit.

Return `done` when no violation remains, listing in `summary` what you checked,
what you fixed, and the released and stored counts you measured. Return `blocked`
when a violation needs an owner decision. An additive schema change with its record,
or held-out rows with their count, quote and named reason, are not violations and
not owner decisions (rules, rule 3; lessons).
