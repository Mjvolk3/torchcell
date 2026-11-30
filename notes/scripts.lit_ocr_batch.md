---
id: qr36mgqzrt0mrk91ga03rg6
title: Lit_ocr_batch
desc: ''
updated: 1796056974256
created: 1796056974256
---

## 2026.11.30 - Thin wrapper

Loads `.env` and calls [[torchcell.literature.ocr_batch]]'s `main`. Fetch weights once with `--fetch-models`, then OCR offline with `CUDA_VISIBLE_DEVICES=<card>` (the first visible card is used).
