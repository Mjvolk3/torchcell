# tests/torchcell/datasets/scerevisiae/_nadal_ribelles2019_release.py
# [[tests.torchcell.datasets.scerevisiae._nadal_ribelles2019_release]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/_nadal_ribelles2019_release.py
"""A miniature Nadal-Ribelles 2019 release, shared by the loader and verifier tests.

Five feature rows (one name on two rows, one multi-ORF row, one SUT), two BY4741 cells
and one YJM789 cell, in the released files' own layout: two gzipped tab tables and a
gzipped GEO series matrix. Every number a test expects is countable from the constants
below.
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from torchcell.datasets.scerevisiae import nadal_ribelles2019 as n

FEATURES = [
    ("YAL001C", "TFC3"),
    ("YAL002W", "VPS8"),
    ("YAL002W", "VPS8"),
    ("SUT001", "SUT001"),
    ("YAL003W, snR18", "EFB1, snR18"),
]
#: ``{cell: its column}``; each column is integer multiples of one unit (0.5, 0.25, 2).
BY4741_CELLS = {
    "iA1": ["1", "0", "0.5", "2.5", "0"],
    "iA2": ["0.25", "0.5", "0", "0", "1"],
}
YJM789_CELLS = {"iB1": ["0", "4", "2", "0", "0"]}
GEO_LINES = [
    '!Series_geo_accession\t"GSE122392"',
    '!Sample_title\t"iA1"\t"iA2"\t"iB1"',
    '!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"',
    '!Sample_characteristics_ch1\t"strain: BY4741"\t"strain: BY4741"\t"strain: YJM789"',
    '!Sample_characteristics_ch1\t"growth media: YPD"\t"growth media: YPD"'
    '\t"growth media: YPD"',
    '!Sample_characteristics_ch1\t"external control: ERCC"\t"external control: ERCC"'
    '\t"external control: ERCC"',
    '!Sample_description\t"FACS sorted"\t"FACS sorted"\t"FACS sorted"',
    '!Sample_description\t"normExpression_YPD_NatMicro.tab.gz"'
    '\t"normExpression_YPD_NatMicro.tab.gz"\t"normExpression_YJM_NatMicro.tab.gz"',
    f'!Sample_data_processing\t"{n.GEO_GENOME_BUILD_QUOTE}"',
    f'!Sample_data_processing\t"{n.GEO_CONTENT_QUOTE}"',
    '"ID_REF"\t"GSM1"\t"GSM2"\t"GSM3"',
]


def table_text(
    cells: dict[str, list[str]], features: list[tuple[str, str]] | None = None
) -> str:
    rows = features or FEATURES
    lines = ["\t".join(["geneName", "comGeneName", *cells])]
    for index, (name, common) in enumerate(rows):
        lines.append("\t".join([name, common, *(col[index] for col in cells.values())]))
    return "\n".join(lines) + "\n"


def write_gz(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_raw(raw: Path, **overrides: str) -> dict[str, str]:
    """Write the three miniature files into ``raw``; return ``{name: sha256}``."""
    texts = {
        n.BY4741_TABLE_NAME: table_text(BY4741_CELLS),
        n.YJM789_TABLE_NAME: table_text(YJM789_CELLS),
        n.SERIES_MATRIX_NAME: "\n".join(GEO_LINES) + "\n",
    }
    texts.update(overrides)
    return {name: write_gz(raw / name, text) for name, text in texts.items()}


def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Path:
    """Write the miniature raw dir under ``<tmp>/store/raw`` and pin its hashes."""
    root = tmp_path / "store"
    for name, sha in write_raw(root / "raw", **overrides).items():
        monkeypatch.setitem(n.RAW_FILES, name, sha)
    return root
