---
id: 0f52qk7nr4vnmln6dq8v2z5
title: Ocr_backfill
desc: ''
updated: 1796099768976
created: 1796099768976
---

## 2026.11.30 - Version-tracked MinerU 4.2.3 backfill, side by side

Re-OCRs every mirror `paper.pdf` and `si/si*.pdf` with the installed MinerU (4.2.3, tier `standard` by default) without touching what loaders pin. Loaders pin quotes by the sha256 of `paper.md`, so the new OCR goes to a version-named tree inside the key:

```
<key>/ocr/mineru-4.2.3-standard/paper.md (+ _content_list, _middle, _ocr_provenance.json, images/)
<key>/ocr/mineru-4.2.3-standard/si/si1.md (+ si/images/si1/)
<key>/ocr/mineru-4.2.3-standard/versioned_ocr.json   (VersionedOcrLedger)
```

- **Why inside the key, not a `_ocr/` service tree:** the key's manifest can register the files (tc-lit then lists and streams them with `X-Artifact-SHA256`), and `manifest._role_for` gives every file under `ocr/<variant>/` an `ocr_` role, so tc-data withholds them as paper content.
- **Ledger:** one `VersionedOcrEntry` per PDF: PDF and markdown sha256, MinerU version, tier, the full `ProcessingRecord` (arguments, models, command). A PDF is done when the PDF and the markdown still hash to the recorded values, which makes a run resumable.
- **Manifest registration** (`register_variant`): the variant's files are appended (records from `manifest.file_record`, the same a full `build_manifest` scan writes). Written only when the manifest round-trips byte for byte through `Manifest`; otherwise (and with no manifest) it is left untouched and reported. On the real mirror 12 keys with OCR due do not round-trip (11 lack `provenance_complete`, `ohyaHighdimensionalLargescalePhenotyping2005a` carries extra top-level fields) and 106 have no manifest.
- **Census** (`census`, `--versions`): each existing markdown is attributed by its `<stem>_ocr_provenance.json`, else by the `_version_name` / `_backend` MinerU 2.x wrote into the same run's `<stem>_middle.json` (arguments unknown), else `unrecorded`. A version is never inferred.
- **Comparison** (`compare_markdown`, `--compare KEY`): difflib's ratio counted in non-whitespace characters, aligned token by token (word runs and single punctuation characters). On lenstra2011 it agrees with a flat character alignment to 0.003 (0.9166 vs 0.9194) in 1.2 s instead of 62 s. Also counts the old non-blank lines kept verbatim.

Measured on the mirror 2026.11.30 (`--versions`, 873 keys, 1119 PDFs):

| PDFs | attribution | MinerU | mode | count |
|---|---|---|---|---|
| paper.pdf | provenance record (args recorded, input sha matches) | 2.7.6 | pipeline | 162 |
| paper.pdf | middle-JSON stamp only (args unknown) | 2.7.6 | pipeline | 603 |
| paper.pdf | no OCR | - | - | 106 |
| si/si*.pdf | provenance record | 2.7.6 | pipeline | 155 |
| si/si*.pdf | middle-JSON stamp only | 2.7.6 | pipeline | 38 |
| si/si*.pdf | no OCR | - | - | 55 |

`--dry-run`: 1119 PDFs (871 paper, 248 SI) in 871 keys, 0 done, 24,174 pages. Estimate (not a measurement): 7.2 GPU-hours at 1.07 s/page, the standard-tier rate of the 4-paper port comparison (118.2 s, 110 pages, one model load).

Evidence: [[tests.torchcell.literature.test_ocr_backfill]]. Command: [[scripts.lit_ocr_backfill]].

## 2026.12.07 - One-PDF re-OCR in a named mode and DPI

`reocr_pdf(root, key, pdf_rel, method=, dpi=)` OCRs one PDF of a key into `ocr/<reocr_variant_name>/`, where `reocr_variant_name` is `mineru-<version>-<tier>-<method>-dpi<N>` (the backfill's `mineru-<version>-<tier>` ran `auto` at the default DPI). The DPI must be positive, so the runner forces it and the name cannot misstate it. A variant markdown that exists raises `VariantExistsError` before MinerU starts, since a loader may pin it; a failed PDF raises `OcrFailedError`. The ledger entry and manifest registration are the backfill's. Used by [[torchcell.onboarding.reocr]] for the Boer 2010 and Mulleder 2012 re-OCRs (slurm jobs 8662, 8663).
