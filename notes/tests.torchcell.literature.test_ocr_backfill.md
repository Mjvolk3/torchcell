---
id: xhml5kuchb7qaaevbpj5sc3
title: Test_ocr_backfill
desc: ''
updated: 1796099785572
created: 1796099785572
---

## 2026.11.30 - Backfill tests with the MinerU process faked

A three-key mirror (a key with a 2.7.6 provenance record and a middle-JSON-stamped SI, a key with no OCR and no manifest, a key with an unrecorded markdown and a manifest that does not round-trip). Asserts that a run changes no existing byte except the one registrable `manifest.json`, whose old entries serialize exactly as before; the ledger's sha256 values, version and tier; resumability (a rerun starts no runner; an edited markdown or replaced PDF is redone); per-batch runner processes; failure and version-mismatch handling; the census attributions; and exact similarity numbers for the comparison.

## 2026.12.07 - One-PDF re-OCR tests

`reocr_pdf` on `si/si1.pdf` in `ocr` mode at DPI 300: the exact runner command, the ledger entry (mode and DPI in the processing record, both sha256), the manifest append, and no other byte changed. A variant text is never written twice; bad arguments and a runner failure leave nothing recorded. The fake runner now reports the command's method and DPI.
