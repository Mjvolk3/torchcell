# tests/torchcell/datasets/scerevisiae/_gasch2017_release.py
# [[tests.torchcell.datasets.scerevisiae._gasch2017_release]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/_gasch2017_release.py
"""A five-row, three-cell stand-in for the Gasch 2017 release (not a test module).

Beside the matrix it writes a three-row S1 Table whose genes-detected column gives
each cell its ``n_genes_detected``.

The real matrix is 6,789 rows by 163 cells; the loader pins those counts, so the
stand-in also swaps the module's count constants for its own. Values are chosen so
the decimal sums are exact where a float sum would not be (0.1 + 0.2).
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import openpyxl
import pytest

from torchcell.datasets.scerevisiae import gasch2017 as g

CELLS = (
    "BY4741_Stressed_1784042160_C50_BY1",
    "BY4741_Unstressed_1784042189_BY1",
    "BY4741_Unstressed_1784042189_BY2",
)
#: feature id -> the released strings of the three cells, in column order.
ROWS: dict[str, tuple[str, str, str]] = {
    "ERCC-00002": ("2808.85", "3671.03", "10"),
    "ERCC-00003": ("0", "0", "0"),
    "Q0045": ("0", "0.1", "0.2"),
    "YAL001C": ("0", "0", "74.23"),
    "YFL014W": ("1545.08", "0", "0.21"),
}
#: S1 Table's "# genes covered by at least 5 de-duplicated reads" per cell.
GENES_DETECTED: dict[str, int] = {CELLS[0]: 2380, CELLS[1]: 1479, CELLS[2]: 2}
N_RECORDS = 3
N_VALUES = 15
N_ZEROS = 7
PAPER_CELLS = {g.UNSTRESSED: 2, g.STRESSED: 1}


def matrix_bytes(
    cells: tuple[str, ...] = CELLS, rows: dict[str, tuple[str, ...]] | None = None
) -> bytes:
    """The gzipped matrix text of the stand-in (or of an edited copy of it)."""
    body = ROWS if rows is None else rows
    lines = ["\t".join([g.FEATURE_COLUMN, *cells])]
    lines += ["\t".join([feature, *values]) for feature, values in body.items()]
    return gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0)


def write_matrix(
    path: Path,
    cells: tuple[str, ...] = CELLS,
    rows: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """Write the stand-in matrix to ``path`` and return its sha256."""
    data = matrix_bytes(cells, rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_s1(
    path: Path,
    counts: dict[str, int] | None = None,
    header: tuple[str | None, ...] = g.S1_HEADER,
) -> str:
    """Write a stand-in S1 Table to ``path`` and return its sha256."""
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append(list(header))
    for cell, n in (GENES_DETECTED if counts is None else counts).items():
        sheet.append([cell, 1000, 900, 0.1, 0.99, 2.5, n, 1])
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin_constants(
    monkeypatch: pytest.MonkeyPatch, sha: str, s1_sha: str | None = None
) -> None:
    """Point the loader's pins and count constants at the stand-in."""
    monkeypatch.setattr(g, "MATRIX_SHA256", sha)
    monkeypatch.setattr(g, "S1_SHA256", s1_sha or g.S1_SHA256)
    monkeypatch.setattr(
        g, "RAW_FILES", {g.MATRIX_NAME: sha, g.S1_NAME: s1_sha or g.S1_SHA256}
    )
    monkeypatch.setattr(g, "N_RELEASED_ROWS", 5)
    monkeypatch.setattr(g, "N_GENE_FEATURES", 3)
    monkeypatch.setattr(g, "N_SPIKE_IN_FEATURES", 2)
    monkeypatch.setattr(g, "N_CELLS", 3)
    monkeypatch.setattr(g, "N_MATRIX_VALUES", N_VALUES)
    monkeypatch.setattr(g, "N_ZERO_VALUES", N_ZEROS)
    monkeypatch.setattr(g, "PAPER_CELLS", dict(PAPER_CELLS))


def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A dataset root whose ``raw/`` holds the stand-in, with the pins pointed at it."""
    root = tmp_path / "store"
    sha = write_matrix(root / "raw" / g.MATRIX_NAME)
    pin_constants(monkeypatch, sha, write_s1(root / "raw" / g.S1_NAME))
    return root
