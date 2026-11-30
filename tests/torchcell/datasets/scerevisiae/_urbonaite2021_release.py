# tests/torchcell/datasets/scerevisiae/_urbonaite2021_release.py
"""A miniature Urbonaite 2021 release, written to disk, for the hermetic tests.

Five features (a gene symbol, three ORF names and a tRNA name, in an order that is not
sorted) and six cells over the four samples, in the layout of the four GEO files.
``install`` writes them into ``<root>/raw`` and pins the module constants the real
release would otherwise impose (cell, entry and UMI totals, the universe digest, the
per-sample counts and means, the file sha256s). Every expected number in the tests is
countable by hand from ``CELLS``.
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from torchcell.datasets.scerevisiae import urbonaite2021 as u

FEATURES = ["LSR1", "YAL001C", "YGR192C", "tP(UGG)H", "YLR110C"]

#: (barcode, sample, sc3_8 label, {feature: count}); release column order.
CELLS: list[tuple[str, str, str, dict[str, int]]] = [
    ("AAAAGATTATGA", "DMSO", "DMSO.1", {"LSR1": 1, "YGR192C": 5, "YLR110C": 2}),
    ("AAACAAAGAGGA", "DMSO", "DMSO.2", {"YAL001C": 3, "YGR192C": 1, "tP(UGG)H": 1}),
    ("AAACGCCGCCGG", "Guanine", "Guanine.1", {"YGR192C": 2}),
    ("CCCCGATTATGA", "MPA", "MPA.1", {"YAL001C": 1, "tP(UGG)H": 4}),
    (
        "GGGGGATTATGA",
        "Guanine_MPA",
        "MG.1",
        {"LSR1": 2, "YAL001C": 2, "YGR192C": 2, "YLR110C": 1},
    ),
    ("TTGTTCCCCGGT", "Guanine_MPA", "MG.3", {"YGR192C": 3, "tP(UGG)H": 1}),
]
BARCODES = [cell[0] for cell in CELLS]
SAMPLES = [cell[1] for cell in CELLS]
TOTALS = [8, 5, 2, 5, 7, 4]
N_ENTRIES = 15
N_UMIS = 31
CELLS_PER_SAMPLE = {"DMSO": 2, "Guanine": 1, "MPA": 1, "Guanine_MPA": 2}
MEAN_UMIS = {"Guanine": 2.0, "DMSO": 6.5}
MEAN_FEATURES = {"Guanine": 1, "MPA": 2, "Guanine_MPA": 3, "DMSO": 3}
UNIVERSE_SHA256 = hashlib.sha256("\n".join(sorted(FEATURES)).encode()).hexdigest()
#: The two DMSO cells summed: the reference phenotype's counts.
REFERENCE_COUNTS = {"LSR1": 1, "YAL001C": 3, "YGR192C": 6, "YLR110C": 2, "tP(UGG)H": 1}


def _gz(path: Path, lines: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(lines) + "\n")


def indexed_lines(values: list[str]) -> list[str]:
    """An R-written one-column table: a tab-then-x header, then index, tab, value."""
    return ["\tx", *(f"{i}\t{value}" for i, value in enumerate(values, start=1))]


def metadata_lines(
    cells: list[tuple[str, str, str, dict[str, int]]] = CELLS,
) -> list[str]:
    """The metadata table: the pinned header and one row per cell."""
    rows = [
        "\t".join([barcode, sample, label, str(i % 4 + 1), f"{i}.5", "-1.25", "0.1", "2.0", "-3.0"])
        for i, (barcode, sample, label, _) in enumerate(cells)
    ]  # fmt: skip
    return ["\t".join(u.METADATA_COLUMNS), *rows]


def matrix_lines(
    cells: list[tuple[str, str, str, dict[str, int]]] = CELLS,
    features: list[str] = FEATURES,
) -> list[str]:
    """The MatrixMarket file: banner, size line, one ``row column value`` per entry."""
    entries = [
        f"{features.index(feature) + 1} {column} {count}"
        for column, (_, _, _, counts) in enumerate(cells, start=1)
        for feature, count in counts.items()
    ]
    return [
        "%%MatrixMarket matrix coordinate integer general",
        f"{len(features)} {len(cells)} {len(entries)}",
        *entries,
    ]


def write_raw(raw: Path) -> dict[str, str]:
    """The four raw files under ``raw``; returns their sha256 pins."""
    raw.mkdir(parents=True, exist_ok=True)
    _gz(raw / u.FEATURES_NAME, indexed_lines(FEATURES))
    _gz(raw / u.BARCODES_NAME, indexed_lines(BARCODES))
    _gz(raw / u.METADATA_NAME, metadata_lines())
    _gz(raw / u.MATRIX_NAME, matrix_lines())
    return {
        name: hashlib.sha256((raw / name).read_bytes()).hexdigest()
        for name in u.RAW_FILES
    }


def pin_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the loader's release constants at the miniature."""
    monkeypatch.setattr(u, "PAPER_CELLS", len(CELLS))
    monkeypatch.setattr(u, "N_RELEASED_FEATURES", len(FEATURES))
    monkeypatch.setattr(u, "N_NONZERO_ENTRIES", N_ENTRIES)
    monkeypatch.setattr(u, "N_RELEASED_UMIS", N_UMIS)
    monkeypatch.setattr(u, "FEATURE_UNIVERSE_SHA256", UNIVERSE_SHA256)
    monkeypatch.setattr(u, "PAPER_CELLS_PER_SAMPLE", dict(CELLS_PER_SAMPLE))
    monkeypatch.setattr(u, "PAPER_MEAN_UMIS_PER_CELL", dict(MEAN_UMIS))
    monkeypatch.setattr(u, "PAPER_MEAN_FEATURES_PER_CELL", dict(MEAN_FEATURES))


def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the miniature into ``<tmp_path>/store/raw`` and pin the loader to it."""
    root = tmp_path / "store"
    pins = write_raw(root / "raw")
    for name, sha in pins.items():
        monkeypatch.setitem(u.RAW_FILES, name, sha)
    pin_constants(monkeypatch)
    return root


def install_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A library mirror whose ``paper.md`` holds every quote the loader states."""
    library = tmp_path / "torchcell-library"
    paper = library / u.CITATION_KEY / u.PAPER_MD
    paper.parent.mkdir(parents=True, exist_ok=True)
    paper.write_text("\n\n".join(u.PAPER_QUOTES) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        u, "PAPER_MD_SHA256", hashlib.sha256(paper.read_bytes()).hexdigest()
    )
    return library
