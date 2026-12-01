---
id: xhml5kuchb7qaaevbpj5sc3
title: Test_ocr_backfill
desc: ''
updated: 1796099785572
created: 1796099785572
---

## 2026.11.30 - Backfill tests with the MinerU process faked

A three-key mirror (a key with a 2.7.6 provenance record and a middle-JSON-stamped SI, a key with no OCR and no manifest, a key with an unrecorded markdown and a manifest that does not round-trip). Asserts that a run changes no existing byte except the one registrable `manifest.json`, whose old entries serialize exactly as before; the ledger's sha256 values, version and tier; resumability (a rerun starts no runner; an edited markdown or replaced PDF is redone); per-batch runner processes; failure and version-mismatch handling; the census attributions; and exact similarity numbers for the comparison.
