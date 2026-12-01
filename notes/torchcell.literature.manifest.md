---
id: s0siejlx1mf64fc6astuypo
title: Manifest
desc: ''
updated: 1783563727901
created: 1783563727901
---

## 2026.07.08 - The pydantic ground truth: per-file sha256 + provenance for one paper's mirror

This module exists to give every captured paper a single, serializable record of what it contains and where each byte came from -- written as `manifest.json` at the root of its artifact directory. It is the bottom of the import graph on purpose: the record types (`RetrievalMethod`, `RetrievalRecord`, `ProcessingRecord`, `ArtifactRecord`, `Manifest`) are pure pydantic data with no I/O, so [[torchcell.literature.provenance]] can layer verify/re-run BEHAVIOR on top without a circular import. The per-file sha256 is what lets any later run prove the mirror is intact, and the DOI is the join key back to Zotero and to the TorchCell dataset object.

- `build_manifest` scans an artifact directory, hashes and sizes every file, and tags each with a role (paper PDF, SI PDF, OCR markdown, SI data, MinerU byproducts) so the manifest is a complete inventory, not a curated subset.
- `ArtifactRecord` carries optional retrieval + processing sub-records so provenance survives serialize/reload -- one general per-file record serving papers, supplements, and dataset raw files alike.
- `si_expected` vs captured `si_data` gives a completeness check (what the paper says should exist vs what we actually mirrored); `si_data_sources` records the external repos so reproduction never needs the publisher.

## 2026.09.30 - mineru-ocr source by location

Issue #525. Previously `build_manifest` gave every `paper_ocr` or `si_ocr` file `source="mineru-ocr"`, so a top-level born-digital `thesis.txt` recorded an OCR step that never ran. Now `_is_mineru_output` decides by location: only `paper.md` and `.md` files directly under `si/` (where `ocr.ocr_artifact` has MinerU write its markdown beside each PDF) get the default source; roles are unchanged. Evidence: `test_mineru_source_is_given_by_location_not_by_role` in [[tests.torchcell.literature.test_backfill]]. Existing on-disk manifests change only when rebuilt with `--force`.

## 2026.09.30 - MinerU sidecars under si/ are OCR roles

Issue #564. `_role_for` tested the loose-`si/` rule before the MinerU rules, so the sidecars `_run_mineru.py` copies next to each SI PDF (`si/si1_content_list.json`, `si/si1_middle.json`, `si/images/*.jpg`) were roled `si_data`. The `images/` and `_content_list.json` / `_middle.json` rules now run after `si/si_data/` and before the `si/` rules, so those files are `ocr_layout` / `ocr_image` like their paper counterparts; `si/si_data/` and loose SI tables keep `si_data`. Evidence: `test_role_for_mineru_sidecars_under_si_are_ocr_roles` and `test_captured_key_full_role_table` in [[tests.torchcell.literature.test_backfill]]. Read-only count on the live mirror (605 manifests): a `--force` backfill would re-role 882 recorded entries in 38 keys (778 `si_data` to `ocr_image`, 104 `si_data` to `ocr_layout`); existing manifests are untouched until then.

## 2026.09.30 - MinerU rules anchored; corrected mirror count

Review of PR #573. The moved rules were substring matches (`"images/" in rel_path`, `endswith("_middle.json")`), so `si/Figure_S1_images/a.png` would be `ocr_image` and `si/Table_middle.json` `ocr_layout`. They are now full matches on what `_run_mineru.py` writes: `(si/)?images/<file>.(jpg|jpeg|png)` and `(paper|si/si*)_(content_list|middle).json`. Recount (read-only): the mirror holds 606 `manifest.json` files, 605 citation-key manifests plus `_bib/manifest.json`. A `--force` backfill re-roles 882 recorded entries in 36 keys (778 to `ocr_image`, 104 to `ocr_layout`); the 38 keys stated above wrongly included two keys whose only difference is an unrelated `raw_data` role. Old versus new code differs on 956 paths in 38 keys (848 images, 108 layout), of which 74 are already recorded with OCR roles; no path outside these sidecars changes.

## 2026.10.01 - Per-PDF SI figures and the OCR processing record (issues #579, #546)

`_MINERU_IMAGE` now fullmatches `(images|si/images|si/images/si*)/<file>.(jpg|jpeg|png)`: the new per-PDF `si/images/<si stem>/<file>` layout is `ocr_image`, and the flat `si/images/<file>` written before the fix stays `ocr_image`, so keys with one SI PDF (and keys like `zhangBiosensorBranchedchainAmino2022` where only one SI PDF has figures) remain valid without a re-OCR. A new role `ocr_provenance` covers `(paper|si/si*)_ocr_provenance.json`, and `build_manifest` attaches that file, parsed as a `ProcessingRecord`, to the `processing` of the MinerU markdown beside it; markdown OCR'd before the record existed keeps `processing` None (absent, not fabricated). Evidence: `test_role_for_per_pdf_si_figures_and_ocr_provenance` and `test_per_pdf_si_figures_and_attached_ocr_provenance` in [[tests.torchcell.literature.test_backfill]].

## 2026.10.01 - Root PDF figure directories

PR #585 review. A non-paper PDF at the key root (`SOM.pdf`, `References_Cited_SOM.pdf`, `thesis.pdf`) writes `images/<stem>/<file>`; that path is now `ocr_image` (was `other`). A read-only scan of the live mirror found 0 files at that depth today, so no recorded role changes.

## 2026.10.07 - `original_filename` and `RetrievalMethod.pmc_cloud`

`FileRecord.original_filename` keeps the publisher's file name when the bytes are stored under another name ([[torchcell.literature.capture_si]] writes `si/si<N>.<ext>`). It is declared with `exclude_if=lambda v: v is None`, so a record without it serializes exactly as before and the full-dump manifest tests stay byte-identical. `capture_si` also reads it as its own marker: an SI record without it came from another path. `RetrievalMethod.pmc_cloud` names a fetch from the PMC Article Datasets bucket.

## 2026.10.11 - `scan_mirror` and the `validate` command (#923)

`scan_mirror(root)` validates every `<root>/<key>/manifest.json` (skipping `_`-prefixed service stores) and returns a `MirrorScan`: the valid manifests by key, and a `ManifestFailure` per manifest that does not validate, carrying the verbatim pydantic error. `python -m torchcell.literature.manifest validate --data-root $DATA_ROOT` runs it over both mirrors and exits 1 naming each failing key, the command-line counterpart of `tc-lit`'s HTTP 500 on a corrupt manifest. The `--data` test `test_every_real_mirror_manifest_validates` asserts it finds none. The one failing manifest it found (Zhang 2020 raw) was regenerated, see [[scripts.lit_migrate_legacy_raw_manifest]].

## 2026.12.07 - `RetrievalMethod.internet_archive`

New member for a file read from a Wayback capture ([[torchcell.literature.wayback]]): the record's `source_url` is the `id_` URL, and its params name the original URL and the capture timestamp.

## 2026.11.30 - Versioned OCR tree ocr/<variant>/ and file_record

- New role `ocr_versioned` for the markdown of a versioned re-OCR at `ocr/<variant>/paper.md` or `ocr/<variant>/si/<x>.md`; its figures, layout JSON, `<stem>_ocr_provenance.json` and the backfill ledger `versioned_ocr.json` take `ocr_image`, `ocr_layout`, `ocr_provenance`. Every file under `ocr/<variant>/` gets an `ocr_` role, so tc-data withholds it. No existing key has an `ocr/` directory, so no current manifest changes on a rebuild.
- `file_record(artifact_dir, path)`: the one-file record `build_manifest` writes, factored out so [[torchcell.literature.ocr_backfill]] can register a variant without hashing the whole key. A versioned markdown gets source `mineru-ocr` and its processing record, like `paper.md`.
