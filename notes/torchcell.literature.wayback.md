---
id: rsu5hgospevqelj20hqlflv
title: Wayback
desc: ''
updated: 1796663534796
created: 1796663534796
---

## 2026.12.07 - Internet Archive retrieval route

Why: of 17 onboarding candidates blocked on a manual download, four (Deutschbauer 2005, Sharifpoor 2012, and part of Lee 2014 and Denervaud 2013) are released by reading the Wayback capture of a URL the paper or the publisher names (`torchcell-onboarding/investigation_2026-12-07/manual_findings.md`); Handfield 2013's lab page is the fifth (`nodata_findings.md`).

- `find_snapshot` asks the CDX index for HTTP 200 captures (`filter=statuscode:200`, JSON rows) and picks the wanted timestamp (which must be in the index), else the earliest capture, or the newest for a listing page.
- `fetch_snapshot` / `read_capture` GET `https://web.archive.org/web/<timestamp>id_/<original>` without following redirects: the archive answers a timestamp it has no capture at with a 302 to the nearest capture, which would be a different capture. The response must carry `Memento-Datetime` equal to the timestamp.
- `validate_payload` rejects an empty body, HTML where a file was expected (content type or leading `<!doctype html` / `<html`), and binary or spreadsheet bytes without their type's signature (`%PDF`, `PK\x03\x04`, the OLE header of `.xls`, gzip, MAT-file, ...).
- `ArchivedFile` is the provenance record (original URL, capture timestamp, `id_` URL, method `internet_archive`, exact `curl` command, sha256, size, content type, the CDX digest beside the base-32 SHA-1 of the bytes, `retrieved_at`); `retrieval_record()` gives the manifest `RetrievalRecord` with retriever `torchcell.literature.retrieve.internet_archive` and params `url`, `timestamp`.
- `ArchivePacing` spaces requests one second apart and retries only HTTP 503, 504 and the archive's own "Temporarily Offline" page (HTML, no `Memento-Datetime`), 4 retries with waits of 10, 20, 40, 80 s, then `ArchiveUnavailableError`. The status code the offline page arrives with was not observed here; both forms are covered.
- CLI for raw-stage sessions: `python -m torchcell.literature.wayback lookup <url>` and `fetch <url> --out <dir> [--timestamp ...] [--html]`; it refuses to overwrite a file.

Live checks, 2026-12-07 (written under `/scratch/projects/torchcell-scratch/tmp/archive-route-check/`):

| file | capture | bytes | sha256 | matches probe | CDX digest = SHA-1 of bytes |
|---|---|---|---|---|---|
| Denervaud 2013 `README.txt` | 20150930134338 | 3,125 | `080bd858...f722` | yes | yes |
| Sharifpoor 2012 supplementary tables `.xlsx` (earliest capture chosen) | 20231123121452 | 4,326,182 | `c80d9f8a...a327` | yes | yes |

The registered retriever re-read the Denervaud capture without the index and gave the same sha256.

## 2026.12.07 - Prefix listing for supplement folders

`list_prefix(client, prefix, contains)` asks the CDX index for every URL under `prefix` whose original contains `contains` (`matchType=prefix`, `filter=statuscode:200`, `collapse=urlkey`: the earliest HTTP 200 capture of each URL). `contains` is matched ignoring case through letter classes (`caseless_pattern`), since the index answers an inline `(?i)` with HTTP 500. Used by the `archive_index` route of [[torchcell.literature.capture_si]] to find a HighWire supplement folder from the DOI.
