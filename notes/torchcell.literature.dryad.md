---
id: u5xa4sumqd9atzv7i0pfwpw
title: Dryad
desc: ''
updated: 1796663543090
created: 1796663543090
---

## 2026.12.07 - Dryad deposits through their Zenodo copy

Why: Dryad file downloads answer HTTP 401 without an API token, while Zenodo carries many Dryad deposits under the same DOI (Nguyen Ba 2022, `10.5061/dryad.1rn8pk0vd`, is Zenodo record 6565864). The investigation of 2026-12-07 also found the "15 of 18 traits" gap of an earlier session came from reading only the first page (20 entries) of the Dryad file listing.

- `dryad_listing` reads the dataset, its current version, and every page of `/api/v2/versions/<id>/files` through `_links.next`; the count read must equal the reported `total`.
- `zenodo_record_for_doi` searches `doi:"<doi>"` and keeps only a hit whose `doi` equals the Dryad DOI; none is `None`, two raise.
- `plan` pairs each Dryad file with the Zenodo file of the same name and names what Zenodo lacks.
- `fetch_planned` / `fetch_file` check the bytes against Zenodo's `md5:` checksum and against Dryad's digest (`sha-256`, `sha-1` or `md5` by `digestType`); either mismatch raises `DigestMismatchError`. A Dryad entry without a digest is checked against Zenodo only and the record says so (`dryad_digest_checked: false`).
- The record (`DryadZenodoFile`) has method `zenodo` and retriever `torchcell.literature.retrieve.dryad_zenodo` (params `dryad_doi`, `record_id`, `path`), which repeats both checks on a rebuild and refuses a Zenodo record that no longer carries the Dryad DOI.
- CLI: `python -m torchcell.literature.dryad list <doi>` and `fetch <doi> <file> --out <dir>`.

Live check, 2026-12-07: `list 10.5061/dryad.1rn8pk0vd` read 26 files over two Dryad pages (18 `pheno_data_*` files, including `sds`, `suloc`, `ynb`) and paired all 26 with Zenodo 6565864 (5 requests). `fetch ... pheno_data_23C.txt.gz` wrote 2,409,113 bytes, sha256 `de15ec39...472b`, equal to the investigation's probe copy and to Dryad's listed sha-256.
