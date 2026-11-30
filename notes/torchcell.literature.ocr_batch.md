---
id: k32qntwvvx0mjjliv56bqcj
title: Ocr_batch
desc: ''
updated: 1796056965887
created: 1796056965887
---

## 2026.11.30 - Batch OCR over one MinerU process

`main` collects PDFs from the command line (a PDF, or an artifact directory meaning its `paper.pdf` and `si/si*.pdf` in natural order) and, with `--missing`, every mirror PDF of that shape with no `<stem>.md` beside it, then calls `ocr.ocr_pdfs` once, so MinerU loads its models once for the whole batch. A failed PDF is printed and the batch continues; exit 1 when any failed. `--missing` never re-OCRs (a PDF with markdown is skipped), so quote-pinned markdown keeps its bytes. Manifests are not touched. `--fetch-models` downloads the tier's weights and exits; `--dry-run` lists.

Wrapper: [[scripts.lit_ocr_batch]]. Tests: [[tests.torchcell.literature.test_ocr_batch]].
