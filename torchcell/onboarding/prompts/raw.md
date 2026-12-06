# Stage: raw

Fetch the raw files the loader will consume and record where each came from.

1. From the paper, the SI and the gate verdict, list exactly the files the loader
   needs. Fetch only those, from the source the paper names (journal SI, GEO,
   PRIDE, Dryad, figshare, GitHub). Do not use Mendeley Data.
   Before downloading, find the size of each file (the repository listing or an
   HTTP HEAD request). If the files the loader needs total more than 5 GB, do not
   download: return `blocked` with tag `needs-owner-decision`, listing each file
   with its size, because the data disk is shared with running training jobs.
2. Put them in `{raw_dir}` and write `{raw_dir}/manifest.json` with one record per
   file: source URL, retrieval method, the exact retrieval command, sha256 and
   retrieval time. Follow an existing loader's `deposit_raw_mirror` for the record
   shape (for example `torchcell/datasets/scerevisiae/hu2007.py`), using the
   retrievers in `torchcell/literature/retrieve.py`.
3. Check each file opens and that its row counts match what the gate stage
   expected. Record any difference.

   When the gate left G3 (the deposit inventory) unmeasured because the files
   were not in the mirror yet, re-run the gate now that they are, with the same
   arguments the gate stage used and `--write`, and commit the updated
   `database/candidates/{citation_key}.json`: the verdict must not stay `pending`.
4. If the per-record values the loader needs are in a PDF supplement, list that
   PDF in the result so the pipeline can OCR it; do not parse it yourself.

Return `done` when the manifest exists and every file's sha256 is recorded. Return
`blocked` when a needed file cannot be fetched by a script (login, proof-of-work
page, author request), naming the file and its URL so it can be deposited by hand.
