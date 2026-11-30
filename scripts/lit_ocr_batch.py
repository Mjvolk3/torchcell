#!/usr/bin/env python
# scripts/lit_ocr_batch.py
# [[scripts.lit_ocr_batch]]
# https://github.com/Mjvolk3/torchcell/tree/main/scripts/lit_ocr_batch.py

r"""OCR many PDFs with MinerU 4.x in one process (one model load).

Command-line wrapper for :mod:`torchcell.literature.ocr_batch`, which holds the
tested logic. Loads the repo ``.env`` (``DATA_ROOT``: the mirror is
``$DATA_ROOT/torchcell-library``, MinerU's weights ``$DATA_ROOT/models/mineru/v4``).

Once per machine, fetch the weights (the only networked step)::

    PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python scripts/lit_ocr_batch.py \
      --fetch-models

Then OCR, offline, on the GPU CUDA_VISIBLE_DEVICES names (the first visible card is
used), from the repo root::

    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python \
      scripts/lit_ocr_batch.py --missing --dry-run      # list mirror PDFs with no .md
    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$PWD ~/miniconda3/envs/torchcell/bin/python \
      scripts/lit_ocr_batch.py --missing                # OCR them
    ... scripts/lit_ocr_batch.py path/to/key_dir path/to/other.pdf
"""

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

from torchcell.literature.ocr_batch import main  # noqa: E402

logging.basicConfig(level=logging.INFO)

if __name__ == "__main__":
    sys.exit(main())
