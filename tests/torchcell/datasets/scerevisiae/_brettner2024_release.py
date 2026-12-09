# tests/torchcell/datasets/scerevisiae/_brettner2024_release
# [[tests.torchcell.datasets.scerevisiae._brettner2024_release]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/_brettner2024_release
"""A miniature Brettner 2024 release in the real files' formats.

Four files: the GEO tar (seven sublibraries, three gzipped members each), Supporting
Information Table 2 (the 96 round-1 primers), the round-1 whitelist and the analysis
script (two ``#exp3`` blocks). Sublibrary ``exp3s1`` holds seven barcode columns and
``exp3s2`` two; six of the nine are stored, two are held out and one has no count.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import itertools
import tarfile
from pathlib import Path

import pytest
from openpyxl import Workbook

from torchcell.datasets.scerevisiae import brettner2024 as b

WELLS = b.plate_wells()
#: 96 distinct 8-mers, one per plate position, in sheet order.
ROUND1 = ["".join(p) + "ACGT" for p in itertools.product("ACGT", repeat=4)][:96]
BARCODE_OF_WELL = dict(zip(WELLS, ROUND1, strict=True))


def sequence(well: str) -> str:
    """The primer sequence Table 2 prints for ``well``."""
    tail = "T" * 15 + "VN" if well[0] in "ABCD" else "T" + "N" * 6
    return f"\\5Phos\\ACTGTGG{BARCODE_OF_WELL[well]}{tail}"


def primer_type(well: str) -> str:
    """The primer kind Table 2 prints for ``well``."""
    return b.PRIMER_DT if well[0] in "ABCD" else b.PRIMER_HEXAMER


def table_2_rows() -> list[list[str | None]]:
    """The round-1 sheet: header, 96 primers, a blank row and the mix note."""
    rows: list[list[str | None]] = [[*b.ROUND1_HEADER, "*ordered prediluted to 100 uM"]]
    for i, well in enumerate(WELLS, start=1):
        rows.append([well, primer_type(well), f"Round1_{i:02d}", sequence(well), None])
    rows.append([None] * 5)
    rows.append([b.PRIMER_MIX_QUOTE, None, None, None, None])
    return rows


def write_table_2(
    path: Path, rows: list[list[str | None]] | None = None, sheet: str = b.ROUND1_SHEET
) -> Path:
    """Write the workbook; ``rows`` replaces the round-1 sheet's rows."""
    workbook = Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = sheet
    for row in rows if rows is not None else table_2_rows():
        worksheet.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path


def combo(well: str, n: int = 0) -> str:
    """A released ``round3_round2_round1`` barcode whose round-1 primer sits in ``well``."""
    return f"AAAAAAA{'ACGT'[n]}_CCCCCCCC_{BARCODE_OF_WELL[well]}"


FEATURES_EXP3 = ["YAL001C", "YBR002W", "RDN25-1", "RDN25-2", "tK(CUU)C"]
FEATURES_MIXED = ["YAL001C", "YBR002W", "W5Q_00580", "W5Q_00581"]

#: Sublibrary -> (features, barcode columns). A column is (barcode, {feature: value}).
Column = tuple[str, dict[str, float]]
LIBRARIES: dict[str, tuple[list[str], list[Column]]] = {
    "exp1s1": (FEATURES_MIXED, [(combo("A1"), {"YAL001C": 1.0, "W5Q_00580": 2.0})]),
    "exp1s2": (FEATURES_MIXED, [(combo("H12"), {"W5Q_00581": 0.5})]),
    "exp1s3": (FEATURES_MIXED, [(combo("B2"), {"YBR002W": 3.0}), (combo("B3"), {})]),
    "exp2s1": (
        FEATURES_MIXED,
        [(combo("A7"), {"YAL001C": 1.0}), (combo("G7"), {"YBR002W": 1.0})],
    ),
    "exp2s2": (FEATURES_MIXED, [(combo("F1"), {"W5Q_00580": 4.0})]),
    "exp3s1": (
        FEATURES_EXP3,
        [
            (combo("A1"), {"YAL001C": 2.0, "RDN25-1": 0.5, "RDN25-2": 0.5}),
            (combo("E1"), {"RDN25-1": 0.25, "RDN25-2": 0.25, "tK(CUU)C": 1.0}),
            (combo("A3"), {"YBR002W": 4.0}),
            (combo("A5"), {"YAL001C": 1.0, "YBR002W": 0.0285714}),
            (combo("C9"), {"YAL001C": 7.0}),
            (combo("D12"), {"YBR002W": 1.0}),
            (combo("A2"), {}),
        ],
    ),
    "exp3s2": (
        FEATURES_EXP3,
        [
            (combo("E3"), {"YBR002W": 1.0, "tK(CUU)C": 2.0}),
            (combo("A6", 1), {"YAL001C": 3.0}),
        ],
    ),
}
UNIVERSE_SHA256 = hashlib.sha256("\n".join(sorted(FEATURES_EXP3)).encode()).hexdigest()

#: The six stored records, in store order: library, column, sample, strain, hours.
STORED: list[tuple[str, int, str, str, float]] = [
    ("exp3s1", 0, "s1", "S288C", 17.0),
    ("exp3s1", 1, "s1", "S288C", 17.0),
    ("exp3s1", 2, "s2", "BY4741", 17.0),
    ("exp3s1", 3, "s3", "S288C", 19.0),
    ("exp3s2", 0, "s2", "BY4741", 17.0),
    ("exp3s2", 1, "s4", "BY4741", 23.0),
]
HELD_OUT = {
    "exp1_two_species_per_well": 3,
    "exp2_two_species_per_well": 2,
    "exp2_two_strains_per_well": 1,
    "exp3_strain_not_described": 1,
    "exp3_well_without_sample": 1,
}

_SAMPLE_LINES = [
    "#exp3",
    "#growth curve",
    "# s1 sc288 9AM rep 1",
    "#s17 wtYFP, 1PM",
    "raw.genefull <- merge(exp3s1_wr, y = exp3s2_wr)",
    "s1 <- merge(subset(raw.genefull, subset = well == 'A1'), "
    "y = c(subset(raw.genefull, subset = well == 'A2')))",
    "s1$cond <- 's1'",
    "s1$hour <- '17 hours'",
    "s1$celltype <- 's288c'",
    "s2 <- merge(subset(raw.genefull, subset = well == 'A3'), "
    "y = c(subset(raw.genefull, subset = well == 'A4')))",
    "s2$cond <- 's2'",
    "s2$hour <- '17 hours'",
    "s2$celltype <- 'by4741'",
    "s3 <- merge(subset(raw.genefull, subset = well == 'A5'))",
    "s3$hour <- '19 hours'",
    "s3$celltype <- 's288c'",
    "s4 <- merge(subset(raw.genefull, subset = well == 'A6'))",
    "s4$hour <- '23 hours'",
    "s4$celltype <- 'by4741'",
    "s17 <- merge(subset(raw.genefull, subset = well == 'C9'), "
    "y = c(subset(raw.genefull, subset = well == 'C10')))",
    "s17$hour <- '21 hours'",
    "s17$celltype <- 'WT'",
    "",
    "growth_wr <- merge(s1,y = c(s2,s3,s4))",
]


def script_text(second_block: list[str] | None = None) -> str:
    """The analysis script: two ``#exp3`` blocks (the second replaceable)."""
    first = ["  " + line for line in _SAMPLE_LINES]
    second = ["  " + line for line in (second_block or _SAMPLE_LINES)]
    return "\n".join(["# Analysis", *first, "#figure 3a", "p <- 1", *second, ""])


def sample_lines() -> list[str]:
    """One ``#exp3`` block's lines, to edit in a test."""
    return list(_SAMPLE_LINES)


def matrix_text(
    features: list[str], columns: list[Column], banner: str = b.MATRIX_HEADERS[0]
) -> str:
    """A MatrixMarket coordinate file of ``columns`` (1-based, zeros absent)."""
    entries = [
        f"{features.index(feature) + 1} {j} {value:g}"
        for j, (_, counts) in enumerate(columns, start=1)
        for feature, value in counts.items()
    ]
    header = f"{len(features)} {len(columns)} {len(entries)}"
    return "\n".join([banner, "%", header, *entries, ""])


def member_bytes(library: str) -> dict[str, bytes]:
    """The three gzipped GEO members of ``library``."""
    features, columns = LIBRARIES[library]
    stem = b.LIBRARY_STEMS[library]
    return {
        stem + b.FEATURES_SUFFIX: gzip.compress(
            "".join(f"{f}\t{f}\tGene Expression\n" for f in features).encode()
        ),
        stem + b.BARCODES_SUFFIX: gzip.compress(
            "".join(f"{barcode}\n" for barcode, _ in columns).encode()
        ),
        stem + b.MATRIX_SUFFIX: gzip.compress(matrix_text(features, columns).encode()),
    }


def write_tar(path: Path, overrides: dict[str, bytes] | None = None) -> Path:
    """Write the GEO tar; ``overrides`` replaces members by name."""
    members: dict[str, bytes] = {}
    for library in b.LIBRARY_STEMS:
        members.update(member_bytes(library))
    members.update(overrides or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def write_raw(raw: Path) -> dict[str, str]:
    """Write the four raw files into ``raw`` and return their sha256 by name."""
    raw.mkdir(parents=True, exist_ok=True)
    write_tar(raw / b.TAR_NAME)
    write_table_2(raw / b.TABLE_2_NAME)
    (raw / b.WHITELIST_NAME).write_text("\n".join(ROUND1))
    (raw / b.SCRIPT_NAME).write_text(script_text())
    return {
        name: hashlib.sha256((raw / name).read_bytes()).hexdigest()
        for name in b.RAW_FILES
    }


def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write the miniature into ``<tmp_path>/store/raw`` and pin the loader to it."""
    root = tmp_path / "store"
    pins = write_raw(root / "raw")
    for name, sha in pins.items():
        monkeypatch.setitem(b.RAW_FILES, name, sha)
    return root
