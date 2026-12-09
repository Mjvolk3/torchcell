---
id: g77eafrazl205uv6bafvycg
title: Lee2014_article_slot_repair
desc: ''
updated: 1796797915822
created: 1796797915822
---

## 2026.12.09 - The Lee 2014 article moved into the article slot

Script: `experiments/database/scripts/lee2014_article_slot_repair.py` (`--apply` ran once, 2026-12-09). Record: `experiments/database/results/lee2014_article_slot_repair.json`.

Fault, measured: `paper.pdf` of `leeMappingCellularResponse2014` was the corrected Supplementary Materials PDF (Zotero attachment `BHWSNAU4`, `lee.sm.v2.pdf`), and the article (`8RWWPSFH`, "Full Text PDF") sat at `si/si2.pdf`. Cause and code fix: [[torchcell.literature.zotero]].

The repair is a swap of the article slot and the `si2` slot, in the primary tree and in `ocr/mineru-4.2.3-standard/`. 415 files were renamed (17 PDF, markdown, layout and provenance files, and 398 figures); no byte of any of them changed, and each sha256 after the move was checked against its manifest record from before.

| file | before | after | sha256 |
|---|---|---|---|
| article PDF (5 pages) | `si/si2.pdf` | `paper.pdf` | `01e3cc7bfb44` |
| article OCR (MinerU 2.7.6) | `si/si2.md` | `paper.md` | `f26c71c19520` |
| corrected supplement PDF (87 pages) | `paper.pdf` | `si/si2.pdf` | `d0c1a4f7b2c5` |
| corrected supplement OCR | `paper.md` | `si/si2.md` | `08b07462d8cd` |
| first supplement PDF (73 pages) | `si/si1.pdf` | `si/si1.pdf` | `3ebc5cd1c4c1` |
| first supplement OCR | `si/si1.md` | `si/si1.md` | `9b89f75cbd37` |

Figures moved so that no markdown needed an edit: the article's markdown references `images/si2/<file>`, so those figures now sit at `images/si2/` under the key root; the corrected supplement's markdown references flat `images/<file>`, so those figures now sit flat in `si/images/` (the layout `manifest._MINERU_IMAGE` still accepts).

Rewritten, with the previous bytes sent through `trash` (entries `003009-manifest.json`, `003009-versioned_ocr.json`, `003009-SHA256SUMS`, 30 days): `manifest.json` (564 records re-keyed through `manifest.file_record`, sources, Zotero md5 and retrieval records carried over; the `si_expected` note on the swapped slots replaced), the variant ledger `versioned_ocr.json` (the `pdf` and `markdown` of two entries re-pointed) and the root `SHA256SUMS`.

Not moved: `si/si1.*`, `si/si3.xlsx` to `si/si13.xlsx`, `si/DEPOSIT.md`, `si/SHA256SUMS.txt` (`sha256sum -c` there: 11 OK after the repair).

Checks after the move: every manifest record matches its file (564, none bad); `ocr_backfill.is_done` is true for all three PDFs; `reocr_si.unresolved_si_figure_refs` is empty; `python -m torchcell.candidates audit` reads 100 ok, 0 drift.

References that pointed into the old `paper.md` (sha256 `08b07462...`, the corrected supplement): three G3 evidence quotes in `database/candidates/leeMappingCellularResponse2014.json` and their source in `experiments/database/scripts/yeast_zotero_collection_audit.py`. Their `source_uri` now reads `si/si2.md`; quote and sha256 are unchanged. No loader and no note carried a line reference into these files.

For PR #1605 (`experiments/database/scripts/manual_deposits_2026_12_08.py`, not on `main`): the `Held` entry for `lee.sm.v2 (1).pdf` pins `held_at` `.../paper.pdf`, which is now `.../si/si2.pdf`; and the third `si_expected` string of `LEE` ("paper.pdf of this key is the corrected Supplementary Materials PDF ...") is stale and would overwrite the corrected note if the script reran `extend_manifest`. No `si/si3.xlsx` to `si/si13.xlsx` declaration moves.

Zotero was not written. Open point: `capture._pdf_sources_and_md5` numbers the supplements in Zotero child order, which today lists `lee.sm.v2` before `lee.sm`, so a forced enriched backfill of this key would label `si/si1.pdf` with the `BHWSNAU4` source and md5 (the files would not move; the recorded md5 would disagree with the bytes).
