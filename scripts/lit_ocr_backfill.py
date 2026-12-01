#!/usr/bin/env python
# scripts/lit_ocr_backfill.py
# [[scripts.lit_ocr_backfill]]
# https://github.com/Mjvolk3/torchcell/tree/main/scripts/lit_ocr_backfill.py

r"""Version-tracked MinerU re-OCR of every mirror PDF, side by side (non-destructive).

Command-line wrapper for :mod:`torchcell.literature.ocr_backfill`, which holds the
tested logic. Loads the repo ``.env`` (``DATA_ROOT``). Each PDF's new OCR goes to
``<key>/ocr/mineru-<version>-<tier>/``; ``paper.md`` and the existing manifest entries
keep their bytes. Run from the repo root::

    PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python \
      scripts/lit_ocr_backfill.py --dry-run          # counts, pages, GPU estimate
    PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python \
      scripts/lit_ocr_backfill.py --gpu 2            # OCR on card 2, resumable
    ... scripts/lit_ocr_backfill.py --versions       # per-key MinerU version table
    ... scripts/lit_ocr_backfill.py --compare <key>  # old vs new markdown similarity
"""

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

from torchcell.literature.ocr_backfill import main  # noqa: E402

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    sys.exit(main())
