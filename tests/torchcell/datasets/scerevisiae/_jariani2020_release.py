# tests/torchcell/datasets/scerevisiae/_jariani2020_release.py
# [[tests.torchcell.datasets.scerevisiae._jariani2020_release]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/_jariani2020_release.py
"""A miniature Jariani 2020 release (not a test module).

Five ``processed_counts`` tables in the real layout (features as rows, cell barcodes as
columns, a quoted empty first header cell), six features in the real spellings and
eleven cells, so every number a test asserts is countable by hand from ``COUNTS``.
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from torchcell.datasets.scerevisiae import jariani2020 as j

FEATURES = ["COS7", "YDL247W-A", "TDH3", "MAL63", "tA(AGC)F", "15S_rRNA"]

#: ``{sample label: {barcode: counts in FEATURES order}}``, barcodes in column order.
COUNTS: dict[str, dict[str, list[int]]] = {
    "glucose-6h": {
        "AAAC-2": [0, 0, 80, 0, 0, 1],
        "AAAG-2": [1, 0, 64, 0, 0, 0],
        "AAAT-2": [0, 2, 30, 1, 0, 0],
    },
    "glucose-12h": {"AAAC-1": [0, 0, 40, 0, 1, 0], "CCCA-1": [0, 0, 22, 0, 0, 3]},
    "lag-1h": {"AAAC-3": [2, 0, 5, 4, 0, 0], "GGGA-3": [0, 0, 7, 0, 0, 0]},
    "lag-3h": {"AAAC-4": [0, 1, 9, 6, 0, 0], "TTTA-4": [0, 0, 3, 2, 0, 1]},
    "mix-glucose-maltose": {
        "AAAC-5": [0, 0, 50, 0, 0, 0],
        "ACGT-5": [0, 0, 11, 8, 0, 2],
    },
}
N_CELLS = sum(len(cells) for cells in COUNTS.values())
N_UMIS = sum(sum(counts) for cells in COUNTS.values() for counts in cells.values())
UNIVERSE_SHA256 = hashlib.sha256("\n".join(sorted(FEATURES)).encode()).hexdigest()


def table_text(label: str, counts: dict[str, list[int]] | None = None) -> str:
    """One table as GEO releases it: ``"",<barcodes>`` then one row per feature."""
    cells = COUNTS[label] if counts is None else counts
    lines = [",".join(['""', *(f'"{barcode}"' for barcode in cells)])]
    for row, feature in enumerate(FEATURES):
        values = ",".join(str(column[row]) for column in cells.values())
        lines.append(f'"{feature}",{values}')
    return "\n".join(lines) + "\n"


def write_table(path: Path, text: str) -> str:
    """Write one gzipped table and return its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as handle:
        handle.write(text)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_raw(raw_dir: Path) -> dict[str, str]:
    """Write the five miniature tables into ``raw_dir``; ``{file name: sha256}``."""
    return {
        sample.file_name: write_table(
            raw_dir / sample.file_name, table_text(sample.label)
        )
        for sample in j.SAMPLES
    }


def pin_constants(monkeypatch: pytest.MonkeyPatch, pins: dict[str, str]) -> None:
    """Point the loader's pins at the miniature release."""
    samples = tuple(
        sample.model_copy(
            update={
                "sha256": pins[sample.file_name],
                "paper_cells": len(COUNTS[sample.label]),
                "released_umis": sum(sum(c) for c in COUNTS[sample.label].values()),
            }
        )
        for sample in j.SAMPLES
    )
    monkeypatch.setattr(j, "SAMPLES", samples)
    monkeypatch.setattr(j, "SAMPLE_BY_LABEL", {s.label: s for s in samples})
    monkeypatch.setattr(j, "RAW_FILES", pins)
    monkeypatch.setattr(j, "N_RELEASED_FEATURES", len(FEATURES))
    monkeypatch.setattr(j, "N_RELEASED_CELLS", N_CELLS)
    monkeypatch.setattr(j, "N_RELEASED_UMIS", N_UMIS)
    monkeypatch.setattr(j, "FEATURE_UNIVERSE_SHA256", UNIVERSE_SHA256)


def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A store root whose ``raw/`` holds the miniature release, pins patched to it."""
    root = tmp_path / "store"
    pin_constants(monkeypatch, write_raw(root / "raw"))
    return root
