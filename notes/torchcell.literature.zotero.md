---
id: 693wv83p8a8vbiu4g2c16xz
title: Zotero
desc: ''
updated: 1783563777251
created: 1783563777251
---

## 2026.07.08 - DOI-keyed access to the canonical-PDF library as a mirror backstop

This module exists to make the Zotero group library (canonical PDFs only) programmatically usable as a provenance backstop: given a paper's DOI, find its item, enumerate its PDF attachments, and lay them down in the deterministic on-disk artifact layout (`<data_root>/torchcell-library/<citation_key>/paper.pdf` + `si/si*.pdf`). It is the fallback path for the un-scriptable sources (nature.com, PMC file downloads) that [[torchcell.literature.retrieve]] cannot fetch directly, and the source of the citation_key that keys every artifact directory.

- DOI lookup is a full `everything(items())` scan matched on each item's `data["DOI"]`, because Zotero's quick search does not index the DOI field -- reliability over cleverness for a curated library.
- Distinguishes main article vs SI attachments so `paper.pdf` and `si/` are populated correctly; citation key is taken from Zotero's own field/`extra` so the directory stays byte-identical to what the user sees (deferring to [[torchcell.literature.citation_keys]] only as a last resort).
- Retry-hardened against the flaky Zotero web API: transient 5xx / transport errors back off and retry; a 404 is terminal, never silently degraded.
- Feeds [[torchcell.literature.capture]] and, via per-file sources/md5, [[torchcell.literature.manifest]].

## 2026.10.01 - Every collection listing is paged (issue #563)

Previous behavior: `list_collections` called `zot.collections()` without `everything(...)`, and pyzotero returns at most `limit=100` rows per request, so `collection_key` searched only the first 100 collections. `collection_tree` paged its own listing but resolved its root through that unpaged lookup. When the personal `torchcell` root left the first page on 2026-09-21, the nightly `scripts/lit_bib_store.py` failed with `Zotero collection 'torchcell' not found` (`/tmp/torchcell-lit-bib-store.log` lists exactly 100 names with `torchcell-topics` present and `torchcell` absent), and the same lookup failed the `lit_sync.py` personal roots and the annotations job. With `create_if_missing=True` a name past page one would have been created a second time (no caller passed it).

Fix: `list_collections` reads `everything(collections())`; `collection_key` and `collection_tree` resolve names through one helper, `_resolve_name`, over that full listing (`collection_tree` now makes one paged listing, not two). Two collections sharing a name are now refused with a `ValueError` naming each candidate's key and parent path ("Address it by collection key"), replacing first-match-wins. Every nightly name lookup (group `database`, `paper`, `microbe-perturb-seq`; personal `torchcell`) resolves to exactly one collection in the live check, so the refusal does not change the nightly.

Live read-only check (2026-10-01, paged listings only): group library 4 collections, personal library 122 collections, personal `torchcell` = `ICDCVSL6`; personal `thesis` is not in the library at all (a missing collection, not a paging miss).

Tests: `test_list_collections_reads_every_page`, `test_collection_key_finds_name_past_first_page`, `test_collection_key_create_if_missing_finds_page_two_and_creates_nothing`, `test_collection_key_refuses_ambiguous_name`, `test_collection_tree_root_and_children_past_first_page` in [[tests.torchcell.literature.test_zotero]]; each fails on the previous code.

## 2026.12.09 - Science supplement names and the "Full Text PDF" article slot

Previous behavior: `_is_si_attachment` knew "supplement", "supporting", "moesm", "esm" and a delimited `si`, so Science's supplement files (`lee.sm.pdf`, `lee.sm.v2.pdf`, `aaf0965_puchta_sm.pdf`, `aaz4910_braberg_sm.pdf`, `1158441-nagalakshmi-som.pdf`) read as not SI and therefore as main articles. `pdf_attachments` sorted on `_is_main_article` alone, so such a supplement tied with the attachment titled "Full Text PDF" and the first in Zotero's child order took `paper.pdf`. Observed on item `6BWAYPY5` (`leeMappingCellularResponse2014`): child order `lee.sm.v2`, `lee.sm`, `Full Text PDF`, and the mirror's `paper.pdf` was `lee.sm.v2.pdf`.

Fix, two parts:

- `_SM_TOKEN_RE` counts `sm` and `som` (with an optional number) as supplement tokens only between filename punctuation (`.`, `_`, `-`) or at an end. A space does not delimit them, so "Sm proteins", "some", "small", "plasma" and "smith" do not match. Title and filename are now tested one field at a time.
- `_article_rank` orders the PDFs: 0 for a title containing "full text", 1 for any other PDF that is not SI, 2 for SI. `pdf_attachments` sorts on it, so a "Full Text PDF" takes the article slot whenever the item has one.

Tests in [[tests.torchcell.literature.test_zotero]]: the five real filenames and five negatives in `test_si_and_main_article_classification`, `test_pdf_attachments_full_text_outranks_unrecognized_pdf`, and `test_pdf_attachments_lee2014_article_first` with the item's real titles and child order.

Mirror audit and the Lee repair: [[experiments.database.scripts.mirror_article_slot_audit]] (2 keys flagged of 1,020) and [[experiments.database.scripts.lee2014_article_slot_repair]].

Not changed: supplements are still numbered in Zotero child order, which is not a stable order (hypothesis, untested: the API's default sort is `dateModified` descending, which matches the three Lee attachments).
