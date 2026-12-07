---
id: yguljxozeafhzsmcmrrhsw3
title: Retrieve
desc: ''
updated: 1783563749063
created: 1783563749063
---

## 2026.07.08 - Retrieval as versioned source code, not a shell string

This module exists so that HOW an artifact was fetched is versioned, testable source code rather than an unreproducible one-off command. Each retriever is a named function registered by dotted path; a `RetrievalRecord` in [[torchcell.literature.manifest]] stores that path plus its params, and [[torchcell.literature.provenance]] resolves and re-runs it. This is what turns "we downloaded it from a URL once" into a recipe that a future rebuild can execute and sha256-verify.

- Encodes the verified retrieval reality: Springer ESM (`static-content.springer.com`) and the PMC OA API are directly scriptable and get real retrievers; nature.com (auth redirect) and PMC file downloads (JS proof-of-work) are NOT, so they route through Zotero (or the future Radiant VM endpoint).
- No silent partials: non-2xx raises, and `pmc_oa_api` raises when an id is outside the redistributable OA subset so the caller falls back to the mirror instead of capturing an interstitial page.
- The `RETRIEVERS` registry is the single source of truth mapping a record's key to the callable.

## 2026.10.07 - Supplementary-file retrievers; the OA web service is gone

`oa.fcgi` (behind `pmc_oa_api`) answers HTTP 404 for every id tried on 2026-10-07; `pmc_oa_api` stays registered so old records still name a function, but it retrieves nothing now. Added for [[torchcell.literature.capture_si]]: `pmc_cloud_object(key)` (one object of the PMC Article Datasets bucket `pmc-oa-opendata`, the OA service's successor), `plos_supplementary(journal, object_doi)` (the stable article-file URL; it redirects to a signed storage URL that changes per request) and `elsevier_mmc(pii, filename)` (`ars.els-cdn.com`, which serves files although ScienceDirect answers 403). Each is one GET of a URL built from its params; the `*_url` helpers build the same URL for the discovery side.

## 2026.12.07 - Archive and Dryad retrievers; `pmc_oa_api` removed; `tar_member_pin`

- `internet_archive(url, timestamp)`: one Wayback capture's unmodified bytes, via [[torchcell.literature.wayback]].
- `dryad_zenodo(dryad_doi, record_id, path)`: one Dryad file from the Zenodo record with the same DOI, checked against both listed digests, via [[torchcell.literature.dryad]].
- `pmc_oa_api` removed with its three tests. One request on 2026-12-07 (`oa.fcgi?id=PMC3404734`) answered HTTP 404, as on 2026-10-07. No caller in the repository used it, and no stored record names the retriever (grep of every `manifest.json` under `torchcell-raw/` and `torchcell-library/`, and of the repository); the earlier reason for keeping it registered did not hold. The `RetrievalMethod.pmc_oa_api` value stays, since Smith 2006's and Uchida 2011's raw records carry it as their method.
- `tar_member_pin(url, member, container_md5)`: the first retrieval of a member of a large tar. It streams the container once (as `tar_member` does), checks the md5 the repository lists, and returns the member with the container sha256 to pin; the record then names `tar_member` with that sha256. The streaming core is shared (`_stream_tar_member`), and the container hash is still checked before the member's presence. For Jakobson 2025 (Zenodo 14933903 `pqtl_mapping_dependencies.tar.gz`, 7.8 GB) only the member counts against the raw stage's 5 GB limit; that archive was not downloaded here.
