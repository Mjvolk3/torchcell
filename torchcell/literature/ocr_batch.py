# torchcell/literature/ocr_batch.py
# [[torchcell.literature.ocr_batch]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/literature/ocr_batch.py
# Test file: tests/torchcell/literature/test_ocr_batch.py

"""Batch OCR: many PDFs through one MinerU process, one model load.

Collects PDFs from the command line (a PDF, or an artifact directory meaning its
``paper.pdf`` and ``si/si*.pdf``) and, with ``--missing``, every mirror PDF of that
shape that has no markdown beside it, then hands them all to
:func:`torchcell.literature.ocr.ocr_pdfs`. A PDF that fails is reported and the batch
continues; the exit code is 1 when any failed.

``--missing`` never re-OCRs: a PDF with a ``<stem>.md`` is skipped, so markdown that
loaders pin quotes against keeps its bytes. The batch writes the OCR outputs and
their processing records only; a key's ``manifest.json`` is refreshed by the capture
or backfill path that owns it.

``--fetch-models`` downloads the tier's model weights (the only networked step) and
exits.
"""

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from torchcell.literature.backfill import is_citation_key_dir
from torchcell.literature.ocr import (
    DEFAULT_TIER,
    Method,
    Tier,
    fetch_models,
    natural_key,
    ocr_pdfs,
)

log = logging.getLogger(__name__)


class NoPdfInDirectoryError(FileNotFoundError):
    """A directory given on the command line holds no ``paper.pdf`` or ``si/si*.pdf``."""


def artifact_pdfs(directory: Path) -> list[Path]:
    """``paper.pdf`` then ``si/si*.pdf`` in natural order, the PDFs ``ocr_artifact`` OCRs."""
    pdfs = [directory / "paper.pdf"] if (directory / "paper.pdf").is_file() else []
    si_dir = directory / "si"
    if si_dir.is_dir():
        pdfs += sorted(si_dir.glob("si*.pdf"), key=natural_key)
    return pdfs


def missing_pdfs(root: Path) -> list[Path]:
    """Mirror PDFs (``paper.pdf``, ``si/si*.pdf``) with no ``<stem>.md`` beside them.

    Walks the citation-key directories of ``root`` in name order; underscore service
    directories (``_bib``, ``_mineru_home``) are not keys.
    """
    return [
        pdf
        for key_dir in sorted(p for p in root.iterdir() if is_citation_key_dir(p))
        for pdf in artifact_pdfs(key_dir)
        if not pdf.with_suffix(".md").exists()
    ]


def collect_pdfs(paths: Sequence[Path], missing_root: Path | None) -> list[Path]:
    """The PDFs to OCR, in order, each once.

    A path that is a directory contributes :func:`artifact_pdfs` and must hold at
    least one (:class:`NoPdfInDirectoryError`); any other path is taken as a PDF and
    checked by ``ocr_pdfs``.
    """
    pdfs: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = artifact_pdfs(path)
            if not found:
                raise NoPdfInDirectoryError(
                    f"no paper.pdf or si/si*.pdf in directory {path}"
                )
            pdfs += found
        else:
            pdfs.append(path)
    if missing_root is not None:
        pdfs += missing_pdfs(missing_root)
    return list(dict.fromkeys(pdfs))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("paths", nargs="*", type=Path, help="PDFs or artifact directories")
    p.add_argument(
        "--missing",
        action="store_true",
        help="add every mirror PDF with no markdown beside it",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="mirror root for --missing (default $DATA_ROOT/torchcell-library)",
    )
    p.add_argument("--tier", default=DEFAULT_TIER, choices=get_args(Tier))
    p.add_argument("--method", default="auto", choices=get_args(Method))
    p.add_argument("--device-mode", default=None)
    p.add_argument("--dpi", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="list the PDFs and exit")
    p.add_argument(
        "--fetch-models",
        action="store_true",
        help="download the tier's model weights and exit",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; the caller loads ``.env`` (``DATA_ROOT``) first."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.fetch_models:
        fetch_models(args.tier)
        return 0
    if not args.paths and not args.missing:
        parser.error("give PDFs or directories, or --missing")
    root = None
    if args.missing:
        root = args.root or Path(os.environ["DATA_ROOT"]) / "torchcell-library"
    pdfs = collect_pdfs(args.paths, root)
    for pdf in pdfs:
        print(pdf)
    print(f"{len(pdfs)} PDF(s)")
    if args.dry_run or not pdfs:
        return 0
    result = ocr_pdfs(
        pdfs,
        tier=args.tier,
        method=args.method,
        device_mode=args.device_mode,
        dpi=args.dpi,
    )
    for failure in result.failed:
        print(f"FAILED {failure.pdf}\n{failure.error[-2000:]}")
    print(f"{len(result.markdown)} OCR'd, {len(result.failed)} failed")
    return 1 if result.failed else 0
