---
id: 8aka9vbgl9nh132lawkhzs1
title: Capture_si
desc: ''
updated: 1791364441588
created: 1791364441588
---

## 2026.10.07 - Publisher supplementary files into mirrored keys

The nightly sync ([[torchcell.literature.sync]]) mirrors what Zotero holds, which for most papers is the article PDF alone. The 50 bacterial papers filed on 2026-10-07 under `database/Escherichia-coli` and `database/Pseudomonas-putida` have no SI attachment in Zotero, and their data tables live in the publisher's supplementary files. This module fetches those files into keys the sync has already captured. Command line: [[scripts.lit_capture_si]]. Tests: [[tests.torchcell.literature.test_capture_si]].

### What a capture writes

For each resolved file not already recorded:

- the bytes at `<key>/si/si<N>.<ext>`, with `N` continuing after the largest `si<N>` index on disk or in the manifest, so OCR (`ocr_artifact` globs `si/si*.pdf`) and the manifest role rules (`si_pdf` for a PDF, `si_data` for anything else under `si/`) apply unchanged;
- an `ArtifactRecord` appended to `manifest.json` with the sha256, `source` (the URL), `original_filename` (the publisher's name; a new optional `FileRecord` field, omitted from the JSON when unset so older manifests serialize byte-identically), and a `RetrievalRecord` naming the retriever's dotted path and params, so `provenance.check_source` can re-run it;
- the source URL appended to `si_data_sources`.

The file is written under a hidden `.part` name and renamed into place, and the manifest is rewritten after every file, so an interrupted run never leaves an unrecorded `si<N>` file. The manifest is appended to, never rebuilt: a forced `backfill_key` rebuild (also step 5 of [[torchcell.literature.reocr_si]]) would drop every `retrieval` record and `original_filename`, because `build_manifest` scans files and knows nothing of how they were fetched.

### Routes, in order

The first route that yields files is used; every route tried is listed in the report as `<route>:<status>`.

| route | how files are listed | how a file is fetched | measured 2026-10-07 |
|---|---|---|---|
| `pmc_cloud` | PMCID from the NCBI ID converter; newest `PMC<id>.<v>/` prefix of the `pmc-oa-opendata` bucket; `<supplementary-material>` media in its JATS XML | `retrieve.pmc_cloud_object(key)` | 37 of the 50 bacterial papers, all listed files hosted |
| `springer` (Crossref member 297: Nature, BMC, EMBO) | ESM links on `link.springer.com/article/<doi>` | `retrieve.springer_esm(url)` on `static-content.springer.com` | 2 of 50 (nmeth.1239, s41586-018-0124-0) |
| `plos` (340) | supplementary objects in the article XML; file name from the 302 `Location` | `retrieve.plos_supplementary(journal, object_doi)` | all 5 PLOS papers went through PMC first; route verified on pbio.2005130 (30 files) |
| `elsevier` (78) | PII from Crossref `alternative-id`; HEAD probe of `ars.els-cdn.com/.../1-s2.0-<PII>-mmc<N>.<ext>` over 43 extensions until two consecutive numbers miss | `retrieve.elsevier_mmc(pii, filename)` | 7 of 50 (two of them author manuscripts whose PMC copy lists the files but hosts none) |
| `elife` (4374) | `additionalFiles` and figure `sourceData` from `api.elifesciences.org` | `retrieve.direct_url(url)` | route verified on eLife 05224 (8 files); none of the 50 |
| `asm`, `acs`, `aaas` (235, 316, 221) | `suppl_file` links on the Atypon `/doi/suppl/<doi>` page | `retrieve.direct_url(url)` | HTTP 403 for every page tried |
| `wiley` (311) | `downloadSupplement` links on the article page | `retrieve.direct_url(url)` | HTTP 403 |
| OUP (286), bioRxiv (246), anything else | none | none | manual by design |

Findings that shaped the routes:

- The PMC OA web service (`oa.fcgi`, behind the old `retrieve.pmc_oa_api`) answers HTTP 404 for every id tried; the PMC Article Datasets bucket on AWS replaces it. The bucket holds OA and author-manuscript articles; an author manuscript's XML lists its supplements but the bucket holds none of them, so those fall through to the publisher.
- A PMC JATS that lists no supplementary material does not prove the paper has none: `sameithHighresolutionGeneExpression2015` (PMC4690272) lists none in PMC and four ESM files on Springer. A PMC `none_listed` therefore always goes on to the publisher.
- `link.springer.com` serves a JavaScript challenge page with HTTP 200 to a browser-like User-Agent from this client and the article to `torchcell-literature (+https://github.com/Mjvolk3/torchcell)`, so discovery identifies itself as a script. A page that never names the DOI is treated as a block.
- The Elsevier CDN serves files directly while ScienceDirect and cell.com answer 403. The probe cannot tell "no SI" from an SI with an unprobed extension, so an empty probe is `manual`, never `none_listed`; a number with no file between two found numbers is reported in `unretrieved`.
- Where both exist, the PMC bucket bytes and the publisher bytes agree: Caudal 2024 `MOESM3_ESM.xlsx` from the bucket has the sha256 already recorded for the Springer ESM copy (`753e17d6...`), and the PMC and publisher file counts matched for three yeast keys (17, 30, 4).

### Outcomes

| outcome | meaning |
|---|---|
| `captured` | every file the route listed was fetched and recorded |
| `would_capture` | dry run: the planned `si/si<N>` paths and source URLs, nothing written |
| `partial` | some listed files could not be fetched (a 401/403/429 on download, an Elsevier numbering hole); `unretrieved` names them and `manual_url` says where to get them |
| `present` | every resolved file is already recorded, or the key holds SI from another path (a Zotero SI attachment, Dryad, a hand retrieval: any `si_pdf`/`si_data` record without `original_filename`), which is left alone so the publisher copy is not duplicated |
| `none_listed` | an enumerating route (Springer page, PLOS XML, eLife API, an Atypon page that loads) lists no supplementary file |
| `manual` | blocked or no scripted route; `manual_url` is the page a person opens |
| `no_mirror_dir` | the key has no `manifest.json` yet (the paper sync has not captured it) |
| `failed` | anything else raised; `error` says what, and the batch continues |

Idempotency is per file: a candidate whose retriever and params match a recorded `retrieval` is never downloaded again, so a rerun after a full capture is `present` with no object request, and a rerun after a `partial` or `failed` run fetches only what is missing.

### The manual path

A `manual` key is the "manual-once, deposit, reproducible via the mirror" case of the provenance rules: open `manual_url` in a browser, download the supplementary files, and deposit them into `<key>/si/` with a `RetrievalRecord` of method `manual_browser` whose command is the recipe (URL plus the click path). This module has no deposit command yet; until it does, a deposit is a hand step recorded the same way the raw-data mirror records its manual files. The 2026-10-07 dry run leaves four of the 50 bacterial papers manual, all blocked by HTTP 403:

- `ishiiMultipleHighThroughputAnalyses2007` (Science, no PMCID): `https://www.science.org/doi/suppl/10.1126/science.1132067`
- `tianRedirectingMetabolicFlux2019` (ACS Synth Biol, no PMCID): `https://pubs.acs.org/doi/suppl/10.1021/acssynbio.8b00429`
- `thompsonFattyAcidAlcohol2020` (AEM, PMC7580535 not in the bucket): `https://journals.asm.org/doi/suppl/10.1128/AEM.01665-20`
- `schmidtNitrogenMetabolismPseudomonas2022` (AEM, PMC9004399 not in the bucket): `https://journals.asm.org/doi/suppl/10.1128/aem.02430-21`

### Validation on 2026-10-07

- Dry run over the two collections against the real mirror: 50 `no_mirror_dir` at 09:06 UTC (the paper sync had not captured any of them yet), then 7 `would_capture` and 43 `no_mirror_dir` at 09:18 UTC once the bacterial sync had mirrored its first keys; the 7 resolved exactly as on the stub keys (pmc_cloud 6, elsevier 1, 84 files).
- Dry run over stub keys for the same 50 DOIs (scratch mirror holding only a manifest per key): 46 `would_capture` (pmc_cloud 37, elsevier 7, springer 2; 377 files, about 726 MB through the PMC route alone), 4 `manual`.
- Dry run on mirrored yeast keys: `kemmerenLargeScaleGeneticPerturbations2014` elsevier 5, `ohnukiHighdimensionalSinglecellPhenotyping2018` pmc_cloud 30, `sameithHighresolutionGeneExpression2015` springer 4, `oduibhirCellCyclePopulation2014` pmc_cloud 17, `mullederFunctionalMetabolomicsDescribes2016` pmc_cloud 4, `caudalPantranscriptomeRevealsLarge2024` present (SI from the issue #598 script).
- One real capture into a scratch copy of `sameithHighresolutionGeneExpression2015`: four files written as `si/si1.xlsx` to `si/si4.xlsx`, each record verified by `verify_artifact` and re-fetched to a matching sha256 by `check_source`; a second run was `present` with no download. The real mirror's manifest was unchanged (same sha256 before and after).

## 2026.10.08 - OCR of already-recorded SI PDFs (issue #709)

`--ocr` OCRs only the SI PDFs captured in the same invocation, so SI recorded without OCR (the 109 bacterial SI PDFs captured on 2026-10-07, manual deposits under #699) needed a scratch driver. `--ocr-recorded` makes that a first-class mode with no publisher resolution:

```bash
python scripts/lit_capture_si.py --collection Escherichia-coli --ocr-recorded --dry-run  # list only
python scripts/lit_capture_si.py --collection Escherichia-coli --ocr-recorded
```

- **Selection** (`recorded_si_pdfs`): every recorded `si/si<N>.pdf` whose `si/si<N>.md` is not recorded, in `N` order. A markdown on disk that the manifest does not record (an OCR killed before its record was written) leaves its PDF pending, and the re-OCR overwrites it.
- **Per PDF** (`ocr_recorded_key`): the PDF's bytes are checked against its recorded sha256 (a mismatch is the key's error and stops that key), then `ocr_stored_pdfs` from PR #765 runs `ocr_pdf` + `_record_ocr_outputs` + `write_manifest`, the same recording path a same-run capture uses. One PDF per call, so a run that dies mid-batch (the issue's removed-worktree `_run_mineru.py` failure) keeps every finished PDF recorded and a rerun OCRs only the rest. A PDF with recorded markdown is never re-OCR'd, so a rerun is a no-op.
- **Report**: per key `pending`, `ocr` (markdown written), `skipped` (PDFs whose markdown was already recorded) and `error`, printed and written as `si_ocr_[dryrun_]<stamp>.json` under `_sync_reports/`. Exit 1 when any key errored; other keys still run.
- **Environment**: the device follows `$MINERU_DEVICE_MODE`; `ocr_pdf` needs `HF_HOME` or `DATA_ROOT`, which `scripts/lit_capture_si.py` loads from `.env`.
- Unlike `reocr_si`, it never re-OCRs a recorded markdown and never retires figures.

Also fixed: `_record_ocr_outputs` matched a stem as a bare prefix, so OCR'ing `si1` would have recorded an unrecorded `si/si10.md`; a stem now matches only up to a `.` or `_` boundary.

### Validation on 2026.10.08

- `pytest tests/torchcell/literature -q`: 411 passed, 3 skipped. New tests stub `ocr_pdf`: a key with `si1` (markdown recorded), `si2` and `si10` (none) OCRs `si2` then `si10`, records each markdown with source `mineru-ocr` and its processing record, skips `si1`, and a second run leaves `manifest.json` byte-identical with no OCR call; a swapped `si10.pdf` is refused after `si2` is recorded; the CLI dry run writes nothing.
- Real MinerU on CPU, on a one-line generated PDF in a scratch mirror (no real mirror key): `pending=1 ocr=1`, the manifest gained `si/si1.md` (`si_ocr`, `mineru-ocr`, with processing), `si1_content_list.json`, `si1_middle.json` and `si1_ocr_provenance.json`; the rerun reported `skipped=['si/si1.pdf']` in 0.44 s and the manifest sha256 was unchanged.

## 2026.12.04 - Pacing the PMC ID converter (HTTP 429)

A 15-paper run (`_sync_reports/si_20261204T222938Z.json`, slurm job 8375) ended with 4 keys `failed` on `BlockedError: HTTP 429` from the NCBI ID converter, after ten lookups answered 200; the same 4 keys captured on a rerun (job 8377). `pmcid_for_doi` now goes through `IDCONV`, a `PacedHost`:

- lookups go out one at a time (a lock, so the onboarding pipeline's worker threads queue) and at least `PMC_IDCONV_INTERVAL_S = 1.0` s apart;
- a 429 is retried after the server's `Retry-After` (seconds or an HTTP date), or without it after 15, 30, 60, 120 s, at most `PMC_IDCONV_RETRIES = 4` times;
- a wait over `PMC_IDCONV_MAX_WAIT_S = 300` s, or a fifth 429, raises `BlockedError` with the reason, as before.

It retries the same request; it never turns to another source. Whether NCBI sends `Retry-After` on these 429s was not observed (the run's log does not record headers). The onboarding mirror stage (`torchcell.onboarding.supplements`) now runs `capture_key` without OCR and sends `--ocr-recorded` to a slurm job with one GPU.

## 2026.12.07 - Springer fixes, author manuscripts, and the Internet Archive

From the 2026-12-07 investigation of manual-download blockers (`torchcell-onboarding/investigation_2026-12-07/manual_findings.md`):

- **SI from another path no longer ends the pass.** A key holding a Zotero SI attachment returned `present` with no request, so Breslow 2008's six ESM files (HTTP 200) were never fetched; its `si/si1.pdf` is the author manuscript. The publisher list is now resolved and what the key lacks is fetched into the next `si<N>`. Bytes the key already holds under any record are not stored twice (`duplicates: ["<name> = <path>"]`); a key whose every listed file is held ends `present`. `foreign_si` now counts only files directly under `si/` (older manifests record OCR figures under `si/images/` as `si_data`).
- **Springer by DOI prefix.** `10.1007`, `10.1038` and `10.1186` take the Springer route whatever member Crossref names (Pereira 2014: JIMB moved to OUP, member 286, and its ESM files still answer 200).
- **Author manuscripts.** A PMC answer whose JATS carries `article-id pub-id-type="manuscript-id"` no longer ends the search; the publisher route runs and its files win (Kitzman 2015: the NIHMS supplements in PMC, `MOESM306_ESM.xlsx` on the Springer page only).
- **Dead URLs.** A listed file answering 404/410 or with no connection (DNS failure) is read from its earliest HTTP 200 Wayback capture ([[torchcell.literature.wayback]]), recorded with method `internet_archive`; `SiFile.archive_snapshot` and the result's `detail` name the capture. A capture that is an HTML stub is rejected and the file is named in `unretrieved` with the reason. A rerun counts the archived record as the file (matched on the URL without scheme and `www.`).
- **Manual routes.** When the publisher route ends `manual` on a page that lists the files (Springer, Atypon ASM/ACS/AAAS, Wiley) and PMC has none, the `archive` route reads the page's newest capture, which must name the DOI, parses it with the live parser (`springer_esm_files`, `atypon_files`, `wiley_files`, now separate from the fetching), and reads each file's earliest capture. A route with no listing page (OUP, `doi.org`) is not sent to the archive. An archive outage after the bounded retries raises, so the key is `failed` and retried on the next cycle.

Dry run on scratch copies of three mirror manifests (no download, `--mirror-root` and `--report-dir` under `/scratch/projects/torchcell-scratch/tmp/archive-route-check/mirror-copy/`): Breslow 2008 would capture MOESM296 to MOESM301 as `si2` to `si7`; Kitzman 2015 routes `pmc_cloud:files`, `springer:files` and would capture MOESM305 and MOESM306; Pereira 2014 would capture MOESM1 to MOESM3 through the Springer route.

## 2026.12.07 - Archive index by DOI suffix (HighWire supplement folders)

Sharifpoor 2012 (`10.1101/gr.129213.111`, Genome Research) still ended `manual` ("no scripted route for Cold Spring Harbor Laboratory"): Cold Spring Harbor has no listing page the `archive` route can read. Its files are archived, and HighWire-style journals put them in a dated folder named by the DOI suffix, `<host>/content/suppl/<yyyy>/<mm>/<dd>/gr.129213.111.DC1/<file>`, so the archive index finds them from the DOI alone.

- **Route `archive_index`** (`route_archive_index`), tried after `archive` when the publisher route is `manual` and PMC has no files, for a DOI whose prefix is in `ARCHIVE_INDEX_HOSTS`. One CDX query (`wayback.list_prefix`): `url=<host><suppl_root>`, `matchType=prefix`, the token in a `filter=original:` regex, `statuscode:200`, `collapse=urlkey` (the earliest HTTP 200 capture of each URL). Each kept file is an `internet_archive` candidate read through the existing fetcher, so byte validation, the capture timestamp in the record, and never overwriting a file all apply.
- **Safety.** A URL is kept only when its host is the entry's, it has no query, and its path fullmatches `<suppl_root><date>/<folder>/<file>` with the folder matching the entry's pattern (`{token}\.DC\d+`, PNAS `{token}\.DCSupplemental`, MBoC `{token}(?:v\d+)?\.DC\d+`). A token inside another paper's folder or file name, a longer token (`gr.129213.1112`), the folder page and anything nested deeper are skipped; so is any HTML (by extension or archived type).
- **Case.** DOIs are case-insensitive and the CDX filter is not; it refuses an inline `(?i)` with HTTP 500, so the token goes in as letter classes (`[gG][rR]\.129213\.111`, `wayback.caseless_pattern`). Measured: the class form returns the same four Sharifpoor rows, and `[mM][bB][cC]\.[eE]13\-05\-0264` the two Grant 2013 rows.
- **Detail.** The route says how many files the index listed and how many other captures it skipped; after a capture the result adds `stored S of the N listed`.
- **A rejected capture no longer fails the key.** An `internet_archive` candidate whose capture is an HTML stub or a redirect (`ArchivedStubError`) is named in `unretrieved` with the reason, like the dead-URL path, instead of making the whole key `failed`. This also applies to the `archive` route.
- The manual branch of `capture_key` now collects `unretrieved` from every route tried (it took every second route, which assumed at most one archive route).

### Host table, each entry tested live on 2026-12-07

| journal | DOI prefix | host + root | tested DOI | index returned |
|---|---|---|---|---|
| Genome Research | `10.1101/gr.` | `genome.cshlp.org/content/suppl/` | Sharifpoor 2012 `gr.129213.111` | folder page + 2 PDFs + tables xlsx |
| Genes & Development | `10.1101/gad.` | `genesdev.cshlp.org/content/suppl/` | Hieronymus 2004 `gad.1241204` | folder page + 3 xls + 1 PDF |
| RNA | `10.1261/rna.` | `rnajournal.cshlp.org/content/suppl/` | Furic 2007 `rna.720308` | folder page + 7 PDFs |
| PNAS | `10.1073/pnas.` | `pnas.org/content/pnas/suppl/` | Gibney 2013 `pnas.1318100110` | `sapp.pdf`, `sd01.txt`, `sd02.txt`, `sd03.xlsx` |
| GENETICS | `10.1534/genetics.` | `genetics.org/content/suppl/` | Cubillos 2013 `genetics.113.155515` | 19 PDFs |
| G3 | `10.1534/g3.` | `g3journal.org/content/suppl/` | Kofoed 2015 `g3.115.019174` | folder page + 2 PDFs |
| Molecular Biology of the Cell | `10.1091/mbc.` | `molbiolcell.org/content/suppl/` | Grant 2013 `mbc.E13-05-0264` | 2 xlsx (folder `mbc.E13-05-0264v1.DC1`) |

### Per-DOI probes (misses included)

| paper | DOI | query | result |
|---|---|---|---|
| Melamed 2013 | `10.1261/rna.040709.113` | `rnajournal.cshlp.org/content/suppl/`, token and `040709` | 0 rows, twice (miss; RNA entry tested on Furic 2007 instead) |
| Gibney 2013 | `10.1073/pnas.1318100110` | `pnas.org/content/suppl/` | folder page only |
| Gibney 2013 | same | `pnas.org/content/pnas/suppl/` | 4 files (hit) |
| Denervaud 2013 | `10.1073/pnas.1308265110` | `pnas.org/content/pnas/suppl/` | `pnas.201308265SI.pdf`, `sapp.pdf`, `sm01.mp4`, `sm02.mov` to `sm04.mov` (hit); `/content/suppl/` folder page only |
| Giaever 2004 | `10.1073/pnas.0307490100` | both PNAS roots | `/content/suppl/`: only `07490SuppInfo.html`; `/content/pnas/suppl/`: 0 rows (miss) |
| Causton 2001 | `10.1091/mbc.12.2.323` | `molbiolcell.org/content/suppl/`; `molbiolcell.org/cgi/content/full/12/2/323` | no folder; the cgi prefix holds the article page and two figure pages (miss) |
| Li 2016 | `10.1126/science.aae0568` | `science.sciencemag.org` and `sciencemag.org`, `/content/suppl/` and `/content/sci/suppl/` | 0 rows (miss) |
| Puchta 2016 | `10.1126/science.aaf0965` | same | folder page `science.aaf0965.DC1` only (miss) |
| Braberg 2020 | `10.1126/science.aaz4910` | same | 0 rows (miss) |

Science is not in the table: no tested paper's files were listed. Every probe went through the 1 s spacing with retries on 503/504 (several queries needed one to three retries); none ended on an outage, so the misses above are index answers, not archive failures.

### Validation

- Unit tests over a scripted transport: the CDX prefix query and its parsing, the host table and token, every entry against a URL its live index listed, folder-page and decoy exclusion (another paper's folder or file name holding the token, a longer token, a prefixed token, another journal's host, nested paths, a query string, MBoC neighboring folders), a capture plus an idempotent rerun with the manifest unchanged, an unrecorded `si/si1.xlsx` left untouched (the capture goes to `si2`), a stub capture named in `unretrieved`, and a miss leaving the key `manual` with no capture read.
- Live, into a scratch mirror (`/scratch/projects/torchcell-scratch/tmp/archive-index-check/mirror/`, a stub key with only a manifest; no real mirror touched): `scripts/lit_capture_si.py --doi 10.1101/gr.129213.111 --mirror-root ... --report-dir ...` routed `pmc_cloud:not_found`, `publisher:manual`, `archive_index:files` and captured 3 of the 3 listed. `si3.xlsx` (`Supplementary_Tables_Sharifpoor_et_al_GR_Oct_2011.xlsx`, capture 20231123121452, 4,326,182 bytes) has sha256 `c80d9f8a82e6fdf0db1440da7a78dcf03890d7f26d57f89791b834a0c58ea327`, the value measured earlier. A second run was `present` and left `manifest.json` byte-identical.
