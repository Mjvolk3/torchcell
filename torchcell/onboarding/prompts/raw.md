# Stage: raw

Fetch the raw files the loader will consume and record where each came from.

1. From the paper, the SI and the gate verdict, list exactly the files the loader
   needs. Fetch only those, from the source the paper names (journal SI, GEO,
   PRIDE, Dryad, figshare, GitHub). Do not use Mendeley Data.
   Before downloading, find the size of each file (the repository listing or an
   HTTP HEAD request). If the files the loader needs total more than 5 GB, do not
   download: return `blocked` with tag `needs-owner-decision`, listing each file
   with its size, because the data disk is shared with running training jobs.

   - **A needed file inside a large archive.** When the file the loader needs is
     one member of a tar archive (`.tar`, `.tar.gz`) larger than the limit, do not
     block and do not download the archive: stream the member out of it with
     `torchcell.literature.retrieve.tar_member_pin(url, member, container_md5)`
     (pass the md5 the repository lists, e.g. Zenodo's `checksum`). It streams the
     container once, keeps only the member, and returns the member's bytes with
     the container's sha256. Only the member's size counts against the 5 GB limit.
     Record the container's URL, the member path, the container sha256 and the
     member's own sha256, with retriever `torchcell.literature.retrieve.tar_member`
     and params `url`, `member`, `container_sha256`, so a rebuild re-streams and
     checks the same container. To find the member path, list the archive's
     members from the stream (`tarfile` in `r|*` mode over the HTTP stream) without
     writing it to disk.
   - **A Dryad deposit.** Dryad file downloads answer HTTP 401 without an API
     token. Before calling a Dryad file a manual download, look for the Zenodo
     record that carries the same DOI:
     `python -m torchcell.literature.dryad list <dryad doi>` pairs every Dryad
     file (all pages of the listing) with its Zenodo copy, and
     `python -m torchcell.literature.dryad fetch <dryad doi> <file name> --out <dir>`
     writes one file after checking it against Zenodo's md5 and Dryad's listed
     digest, and prints the record (method `zenodo`, retriever
     `torchcell.literature.retrieve.dryad_zenodo`). A file Zenodo does not hold is
     still a manual download.
   - **A URL the paper names that no longer resolves.** When a lab web page or a
     data file the paper (or its SI) names answers 404 or no longer resolves in
     DNS, read it from the Internet Archive:
     `python -m torchcell.literature.wayback lookup <url>` lists the captures that
     answered HTTP 200, and
     `python -m torchcell.literature.wayback fetch <url> --out <dir> [--timestamp <YYYYMMDDhhmmss>]`
     writes the unmodified bytes of one capture (`--html` for a web page) and
     prints the record (method `internet_archive`, the capture timestamp, the
     `web.archive.org/web/<timestamp>id_/<url>` URL, retriever
     `torchcell.literature.retrieve.internet_archive`). The archived URL must be
     the one the paper or its SI names: quote the sentence that names it, with its
     file and line, in the manifest record. Never use the archive to look for files
     the paper does not name. A capture that is an HTML error or redirect page in
     place of the file is refused by the tool; never store one by other means.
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
