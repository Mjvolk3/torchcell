---
id: zkzc540impd8b9v4izn2di1
title: Lit_ocr_backfill
desc: ''
updated: 1796099777227
created: 1796099777227
---

## 2026.11.30 - Command line for the versioned MinerU backfill

Thin wrapper around [[torchcell.literature.ocr_backfill]]; loads the repo `.env` for `DATA_ROOT`. Run from the repo root:

```bash
PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python scripts/lit_ocr_backfill.py --dry-run
PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python scripts/lit_ocr_backfill.py --gpu 2
PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python scripts/lit_ocr_backfill.py --versions
PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python scripts/lit_ocr_backfill.py --compare <key>
```

- `--gpu N` sets `CUDA_VISIBLE_DEVICES=N` for the runner, runs `--keys-per-batch` (default 25) keys per MinerU process, and records after each batch, so an interrupted run resumes where it stopped. Positional keys limit any mode to those keys.
- OCR is offline: the runner switches telemetry off and refuses every non-loopback connection.
