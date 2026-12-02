# tests/torchcell/datasets/scerevisiae/test_wang2022
# [[tests.torchcell.datasets.scerevisiae.test_wang2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_wang2022
"""Wang 2022 loader: the readers, the cross-file check, the build and its accounting.

The build tests run on a miniature release written here (six sequenced cells, one of
them filtered, four genes of which the GEO file carries three); the ``data`` tests at
the end read the real raw mirror and the paper's OCR text when they are on disk.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import os.path as osp
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from openpyxl import Workbook

from torchcell.datamodels.schema import (
    EukaryoticStrainBackground,
    MatingType,
    SingleCellReadCountExperiment,
    SingleCellReadCountExperimentReference,
)
from torchcell.datasets.scerevisiae import wang2022 as w
from torchcell.literature import retrieve
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason

# --------------------------------------------------------------------------- #
# The miniature release
# --------------------------------------------------------------------------- #
#: cell, group, ERCC reads, cell reads, genes detected, generation
SUMMARY: list[tuple[str, str, int, int, int, int]] = [
    ("A1", "2hr", 40, 60, 3, 1),
    ("A2", "2hr", 10, 90, 2, 1),
    ("A3", "Filtered", 90, 10, 1, 1),
    ("B1", "16hr/F", 20, 80, 3, 9),
    ("B2", "16hr/S", 30, 70, 2, 6),
    ("C1", "36hr/S", 50, 50, 4, 12),
]
CELLS = ["A1", "A2", "B1", "B2", "C1"]
GENES = ["YAL001C", "YAL002W", "YAL003W", "Q0045"]
#: counts[gene][cell], the cells in ``CELLS`` order
COUNTS = [[0, 4, 8, 0, 3], [5, 0, 2, 6, 0], [12, 7, 9, 1, 20], [1, 0, 0, 2, 4]]
GEO_GENES = ["YAL001C", "YAL002W", "YAL003W"]
FACTORS = [0.5, 2.0, 1.25, 0.8, 1.6]
GEO_HOURS = {"A1": "2", "A2": "2", "A3": "2", "B1": "16", "B2": "16", "C1": "36"}


def _normalized() -> list[list[float]]:
    return [
        [
            round(math.log2(COUNTS[GENES.index(gene)][j] / FACTORS[j] + 1.0), 9)
            for j in range(len(CELLS))
        ]
        for gene in GEO_GENES
    ]


def write_table_s1(
    path: Path,
    *,
    summary: list[tuple[Any, ...]] | None = None,
    summary_header: tuple[str, ...] = w.SUMMARY_HEADER,
    cells: list[str] | None = None,
    genes: list[str] | None = None,
    counts: list[list[Any]] | None = None,
    corner: str = "Geneid",
) -> None:
    """Table S1 with its three sheets; ``summary`` rows are full eight-cell rows."""
    workbook = Workbook()
    legend = workbook.active
    assert legend is not None
    legend.title = "Legend"
    legend.append(["Sheet1", w.SUMMARY_LEGEND])
    legend.append(["Sheet2", w.COUNTS_LEGEND])
    sheet1 = workbook.create_sheet(w.SUMMARY_SHEET)
    sheet1.append(list(summary_header))
    rows = summary
    if rows is None:
        rows = [
            (cell, group, ercc + own, ercc, own, ercc / (ercc + own), detected, gen)
            for cell, group, ercc, own, detected, gen in SUMMARY
        ]
    for summary_row in rows:
        sheet1.append(list(summary_row))
    sheet2 = workbook.create_sheet(w.COUNTS_SHEET)
    sheet2.append([corner, *(cells or CELLS)])
    for gene, row in zip(genes or GENES, counts or COUNTS, strict=True):
        sheet2.append([gene, *row])
    workbook.save(path)


def write_geo(
    path: Path,
    *,
    cells: list[str] | None = None,
    genes: list[str] | None = None,
    values: list[list[Any]] | None = None,
    corner: str = "Geneid",
) -> None:
    """The GEO log2 normalized matrix as a gzipped CSV."""
    lines = [",".join([corner, *(cells or CELLS)])]
    for gene, row in zip(genes or GEO_GENES, values or _normalized(), strict=True):
        lines.append(",".join([gene, *(repr(v) for v in row)]))
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode()))


def _quoted(prefix: str, values: list[str]) -> str:
    return "\t".join([prefix, *(f'"{v}"' for v in values)])


def write_series(
    path: Path,
    *,
    hours: dict[str, str] | None = None,
    titles: list[str] | None = None,
    strain: str = "BY4742",
    extra: list[str] | None = None,
    drop: str | None = None,
) -> None:
    """The series matrix: titles, accessions and the strain and time characteristics."""
    hours = hours or GEO_HOURS
    cells = list(hours)
    lines = [
        '!Series_geo_accession\t"GSE210032"',
        _quoted(
            "!Sample_title",
            titles or [f"sc_{c}: BY4741, WT, {hours[c]}-hour" for c in cells],
        ),
        _quoted("!Sample_geo_accession", [f"GSM{i}" for i in range(len(cells))]),
        _quoted("!Sample_characteristics_ch1", [f"strain: {strain}"] * len(cells)),
        _quoted("!Sample_characteristics_ch1", ["genotype: WT"] * len(cells)),
        _quoted(
            "!Sample_characteristics_ch1", [f"time: {hours[c]} hour" for c in cells]
        ),
        *(extra or []),
    ]
    lines = [line for line in lines if drop is None or not line.startswith(drop)]
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode()))


def write_raw(raw: Path) -> dict[str, str]:
    """The three miniature files under ``raw``; returns ``{name: sha256}``."""
    raw.mkdir(parents=True, exist_ok=True)
    write_table_s1(raw / w.TABLE_S1_NAME)
    write_geo(raw / w.GEO_NAME)
    write_series(raw / w.SERIES_NAME)
    return {
        name: hashlib.sha256((raw / name).read_bytes()).hexdigest()
        for name in w.RAW_FILES
    }


def install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The miniature raw dir under ``<tmp>/store/raw``, the module pinned to it."""
    root = tmp_path / "store"
    monkeypatch.setattr(w, "RAW_FILES", write_raw(root / "raw"))
    return root


def _build(root: Path) -> w.AgingSingleCellWang2022Dataset:
    return w.AgingSingleCellWang2022Dataset(root=str(root))


# --------------------------------------------------------------------------- #
# Table S1 Sheet1
# --------------------------------------------------------------------------- #
def test_read_cell_summary_keeps_every_sequenced_cell(tmp_path: Path) -> None:
    path = tmp_path / "s1.xlsx"
    write_table_s1(path)
    cells = w.read_cell_summary(path)
    assert [c.cell for c in cells] == ["A1", "A2", "A3", "B1", "B2", "C1"]
    assert cells[0].model_dump() == {
        "cell": "A1",
        "group": "2hr",
        "total_reads": 100,
        "spike_in_reads": 40,
        "n_genes_detected": 3,
        "generation": 1,
    }
    assert [c.is_filtered for c in cells] == [False, False, True, False, False, False]
    assert [c.hours for c in cells if not c.is_filtered] == [2.0, 2.0, 16.0, 16.0, 36.0]
    assert cells[5].generation == 12


def _summary_row(**update: Any) -> tuple[Any, ...]:
    row: dict[str, Any] = {
        "cell": "A1",
        "group": "2hr",
        "total": 100,
        "ercc": 40,
        "own": 60,
        "ratio": 0.4,
        "detected": 3,
        "generation": 1,
    }
    row.update(update)
    return tuple(row.values())


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_summary_row(group="48hr")], "unknown group '48hr'"),
        ([_summary_row(detected=3.5)], "a count is not an integer"),
        ([_summary_row(generation=True)], "a count is not an integer"),
        ([_summary_row(total=101)], "101 is not ERCC 40 \\+ cell 60"),
        ([_summary_row(ratio=0.41)], "ERCC_Ratio 0.41 is not 40/100"),
        ([_summary_row(), _summary_row()], "repeats a Sample_ID"),
    ],
)
def test_read_cell_summary_refuses_a_bad_row(
    tmp_path: Path, rows: list[tuple[Any, ...]], message: str
) -> None:
    path = tmp_path / "s1.xlsx"
    write_table_s1(path, summary=rows)
    with pytest.raises(w.ReleaseShapeError, match=message):
        w.read_cell_summary(path)


def test_read_cell_summary_refuses_another_header_or_a_missing_sheet(
    tmp_path: Path,
) -> None:
    path = tmp_path / "s1.xlsx"
    write_table_s1(path, summary_header=("Sample", *w.SUMMARY_HEADER[1:]))
    with pytest.raises(w.ReleaseShapeError, match="Sheet1 header is"):
        w.read_cell_summary(path)
    workbook = Workbook()
    workbook.save(path)
    with pytest.raises(w.ReleaseShapeError, match="no sheet 'Sheet1'"):
        w.read_cell_summary(path)


# --------------------------------------------------------------------------- #
# Table S1 Sheet2
# --------------------------------------------------------------------------- #
def test_read_count_matrix_is_genes_by_cells(tmp_path: Path) -> None:
    path = tmp_path / "s1.xlsx"
    write_table_s1(path)
    cells, genes, counts = w.read_count_matrix(path)
    assert cells == CELLS
    assert genes == GENES
    assert counts.dtype == np.int64
    assert counts.tolist() == COUNTS


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"corner": "gene"}, "first header cell is 'gene'"),
        (
            {"counts": [[0, 4, 8, 0, 3.5], *COUNTS[1:]]},
            "Sheet2 row YAL001C: not 5 integers",
        ),
        (
            {"counts": [[0, 4, 8, 0, -3], *COUNTS[1:]]},
            "Sheet2 row YAL001C: a negative count",
        ),
        ({"genes": ["YAL001C", "YAL001C", "YAL003W", "Q0045"]}, "repeats a gene"),
        ({"cells": ["A1", "A1", "B1", "B2", "C1"]}, "repeats a gene or a cell"),
    ],
)
def test_read_count_matrix_refuses_a_bad_sheet(
    tmp_path: Path, update: dict[str, Any], message: str
) -> None:
    path = tmp_path / "s1.xlsx"
    write_table_s1(path, **update)
    with pytest.raises(w.ReleaseShapeError, match=message):
        w.read_count_matrix(path)


# --------------------------------------------------------------------------- #
# The GEO matrix
# --------------------------------------------------------------------------- #
def test_read_normalized_matrix_is_genes_by_cells(tmp_path: Path) -> None:
    path = tmp_path / "geo.csv.gz"
    write_geo(path)
    cells, genes, values = w.read_normalized_matrix(path)
    assert cells == CELLS
    assert genes == GEO_GENES
    assert values.shape == (3, 5)
    assert values[0, 0] == 0.0
    assert values[2, 0] == round(math.log2(12 / 0.5 + 1.0), 9) == 4.64385619
    assert values.tolist() == _normalized()


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"corner": "ID"}, "first header cell is 'ID'"),
        ({"genes": ["YAL001C", "YAL001C", "YAL003W"]}, "repeats a gene or a cell"),
        ({"cells": ["A1", "A2", "B1", "B2", "B2"]}, "repeats a gene or a cell"),
        (
            {"values": [[0.0, 1.0, 2.0, 0.0, float("inf")], [1.0] * 5, [1.0] * 5]},
            "non-finite value",
        ),
        ({"values": [[0.0, 1.0], [1.0] * 5, [1.0] * 5]}, "ragged row"),
    ],
)
def test_read_normalized_matrix_refuses_a_bad_file(
    tmp_path: Path, update: dict[str, Any], message: str
) -> None:
    path = tmp_path / "geo.csv.gz"
    write_geo(path, **update)
    with pytest.raises(w.ReleaseShapeError, match=message):
        w.read_normalized_matrix(path)


# --------------------------------------------------------------------------- #
# The series matrix
# --------------------------------------------------------------------------- #
def test_read_series_matrix_keeps_accession_strain_and_time(tmp_path: Path) -> None:
    path = tmp_path / "series.txt.gz"
    write_series(path)
    samples = w.read_series_matrix(path)
    assert [s.cell for s in samples] == ["A1", "A2", "A3", "B1", "B2", "C1"]
    assert samples[3].model_dump() == {
        "cell": "B1",
        "accession": "GSM3",
        "title": "sc_B1: BY4741, WT, 16-hour",
        "strain": "BY4742",
        "hours": 16.0,
    }
    assert {s.strain for s in samples} == {"BY4742"}


_TWO = {"A1": "2", "B1": "16"}


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"drop": "!Sample_title"}, "has 0 !Sample_title lines"),
        (
            {"extra": ['!Sample_geo_accession\t"GSM9"\t"GSM8"']},
            "has 2 !Sample_geo_accession lines",
        ),
        (
            {
                "hours": _TWO,
                "extra": ['!Sample_characteristics_ch1\t"batch: 1"\t"lane: 2"'],
            },
            "mixes keys \\['batch', 'lane'\\]",
        ),
        (
            {"hours": _TWO, "titles": ["A1, 2-hour", "sc_B1: BY4741, WT, 16-hour"]},
            "is not the sc_<cell> form",
        ),
        ({"hours": {"A1": "4"}}, "unknown time '4 hour'"),
        (
            {"hours": _TWO, "titles": ["sc_A1: BY4741, WT, 16-hour"] * 2},
            "title 'sc_A1: BY4741, WT, 16-hour' and time '2 hour'",
        ),
        (
            {
                "hours": {"A1": "2", "A2": "2"},
                "titles": ["sc_A1: BY4741, WT, 2-hour"] * 2,
            },
            "repeats a cell",
        ),
    ],
)
def test_read_series_matrix_refuses_a_bad_file(
    tmp_path: Path, update: dict[str, Any], message: str
) -> None:
    path = tmp_path / "series.txt.gz"
    write_series(path, **update)
    with pytest.raises(w.ReleaseShapeError, match=message):
        w.read_series_matrix(path)


def test_read_series_matrix_needs_the_strain_and_time_characteristics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "series.txt.gz"
    path.write_bytes(
        gzip.compress(
            b'!Sample_title\t"sc_A1: BY4741, WT, 2-hour"\n'
            b'!Sample_geo_accession\t"GSM1"\n'
            b'!Sample_characteristics_ch1\t"genotype: WT"\n'
        )
    )
    with pytest.raises(w.ReleaseShapeError, match="strain and time are needed"):
        w.read_series_matrix(path)


# --------------------------------------------------------------------------- #
# The two files are one measurement
# --------------------------------------------------------------------------- #
def _geo_arrays() -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    counts = np.array([COUNTS[GENES.index(g)] for g in GEO_GENES], dtype=np.int64)
    return counts, np.array(_normalized())


def test_size_factors_recovers_each_cells_factor() -> None:
    counts, values = _geo_arrays()
    assert w.size_factors(counts, values) == pytest.approx(FACTORS, abs=1e-6)


def test_size_factors_refuses_a_shifted_file() -> None:
    counts, values = _geo_arrays()
    with pytest.raises(w.ReleaseShapeError, match="a positive normalized value on a"):
        w.size_factors(counts, np.roll(values, 1, axis=0))
    swapped = counts.copy()
    swapped[[1, 2], 0] = swapped[[2, 1], 0]
    with pytest.raises(
        w.ReleaseShapeError, match="cell column 0: the GEO values are not log2"
    ):
        w.size_factors(swapped, values)
    with pytest.raises(w.ReleaseShapeError, match="cell column 0: a positive"):
        w.size_factors(counts, np.zeros_like(values))


# --------------------------------------------------------------------------- #
# Strain, medium, environment, phenotypes
# --------------------------------------------------------------------------- #
def test_reference_genome_is_haploid_by4742_with_pending_alleles() -> None:
    genome = w.reference_genome()
    assert genome.strain == "BY4742"
    assert genome.ploidy == "haploid"
    background = genome.background
    assert isinstance(background, EukaryoticStrainBackground)
    assert background.name == "BY4742"
    assert background.mating_type is MatingType.alpha
    assert sorted(a.allele_name for a in background.alleles) == [
        "his3Δ1",
        "leu2Δ0",
        "lys2Δ0",
        "ura3Δ0",
    ]
    assert [g.reason for g in background.provenance_gaps] == [
        ProvenanceGapReason.deferred_pending_source_review
    ]
    assert w.STRAIN_QUOTE in (background.provenance_gaps[0].note or "")


def test_cell_environment_states_age_and_generation_and_gaps_the_rest() -> None:
    environment = w.cell_environment(16.0, 9)
    assert environment.media.name == "SD solid agar"
    assert environment.media.state == "solid"
    assert environment.media.components == []
    assert [s.quote for s in environment.media.provenance] == [
        w.MEDIA_QUOTE,
        w.PLATE_QUOTE,
    ]
    assert environment.duration_hours == 16.0
    assert environment.duration_generations == 9.0
    assert environment.temperature is None
    assert environment.aerobicity is None
    assert environment.gapped_fields() == {"temperature", "aerobicity"}
    assert environment.perturbations == []
    assert w.publication().doi == "10.1111/acel.13712"


def test_cell_phenotype_and_group_phenotype_store_the_released_numbers() -> None:
    counts = np.array(COUNTS, dtype=np.int64)
    values = np.array(_normalized())
    summary = w.CellSummary(
        cell="B1",
        group="16hr/F",
        total_reads=100,
        spike_in_reads=20,
        n_genes_detected=3,
        generation=9,
    )
    cell = w.cell_phenotype(summary, GENES, counts[:, 2], GEO_GENES, values[:, 2])
    assert dict(cell.read_count) == {
        "Q0045": 0,
        "YAL001C": 8,
        "YAL002W": 2,
        "YAL003W": 9,
    }
    assert cell.log2_normalized_count is not None
    assert dict(cell.log2_normalized_count) == {
        "YAL001C": round(math.log2(8 / 1.25 + 1.0), 9),
        "YAL002W": round(math.log2(2 / 1.25 + 1.0), 9),
        "YAL003W": round(math.log2(9 / 1.25 + 1.0), 9),
    }
    assert (cell.n_cells, cell.replicate_id) == (1, "B1")
    assert (cell.total_reads, cell.spike_in_reads, cell.n_genes_detected) == (
        100,
        20,
        3,
    )
    assert cell.provenance_gaps == []

    young = [summary.model_copy(update={"cell": c, "group": "2hr"}) for c in "ab"]
    group = w.group_phenotype(young, GENES, counts[:, :2])
    assert dict(group.read_count) == {
        "Q0045": 1,
        "YAL001C": 4,
        "YAL002W": 5,
        "YAL003W": 19,
    }
    assert (group.n_cells, group.replicate_id) == (2, None)
    assert (group.total_reads, group.spike_in_reads) == (200, 40)
    assert group.log2_normalized_count is None
    assert group.n_genes_detected is None
    assert group.gapped_fields() == {"log2_normalized_count", "n_genes_detected"}
    assert {g.reason for g in group.provenance_gaps} == {
        ProvenanceGapReason.not_released_by_primary
    }


# --------------------------------------------------------------------------- #
# Accounting
# --------------------------------------------------------------------------- #
def _ledger(**update: Any) -> dict[str, Any]:
    ledger: dict[str, Any] = {
        "table_s1_sha256": "a",
        "geo_matrix_sha256": "b",
        "series_matrix_sha256": "c",
        "n_summary_rows": 6,
        "n_filtered_cells": 1,
        "filtered_cells": ["A3"],
        "n_cells_released": 5,
        "n_records": 5,
        "n_references": 1,
        "n_features": 4,
        "n_normalized_features": 3,
        "n_features_without_normalized_value": 1,
        "n_read_count_values": 20,
        "n_normalized_values": 15,
        "n_reads_stored": 84,
        "cells_per_group": {"2hr": 2, "16hr/F": 1, "16hr/S": 1, "36hr/S": 1},
        "records_per_hours": {"2": 2, "16": 2, "36": 1},
        "generations_per_group": {"2hr": [1]},
        "n_geo_samples": 6,
        "n_geo_titles_naming_another_strain": 6,
        "size_factor_min": 0.5,
        "size_factor_max": 2.0,
    }
    ledger.update(update)
    return ledger


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"n_summary_rows": 7, "n_geo_samples": 7}, "released cells plus filtered"),
        ({"filtered_cells": []}, "does not list n_filtered_cells"),
        ({"n_records": 4}, "a released cell has no record"),
        ({"cells_per_group": {"2hr": 4}}, "cells_per_group does not sum"),
        ({"records_per_hours": {"2": 4}}, "records_per_hours does not sum"),
        ({"n_read_count_values": 19}, "not features times records"),
        ({"n_normalized_values": 14}, "normalized values are not features"),
        ({"n_features_without_normalized_value": 0}, "do not partition"),
        ({"n_geo_samples": 5}, "GEO samples are not the sequenced cells"),
    ],
)
def test_release_ledger_refuses_an_unbalanced_account(
    update: dict[str, Any], message: str
) -> None:
    assert w.ReleaseLedger(**_ledger()).n_records == 5
    with pytest.raises(ValueError, match=message):
        w.ReleaseLedger(**_ledger(**update))


# --------------------------------------------------------------------------- #
# The build
# --------------------------------------------------------------------------- #
def test_process_builds_one_record_per_released_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install(tmp_path, monkeypatch)
    dataset = _build(root)
    assert len(dataset) == 5
    assert dataset.experiment_class is SingleCellReadCountExperiment
    assert dataset.reference_class is SingleCellReadCountExperimentReference
    assert dataset.raw_file_names == [w.TABLE_S1_NAME, w.GEO_NAME, w.SERIES_NAME]
    assert w.AgingSingleCellWang2022Dataset.organism.value == "scerevisiae"

    rows = pd.read_csv(root / "preprocess" / "data.csv")
    assert rows["cell"].tolist() == CELLS
    assert rows["group"].tolist() == ["2hr", "2hr", "16hr/F", "16hr/S", "36hr/S"]
    assert rows["generation"].tolist() == [1, 1, 9, 6, 12]
    assert rows["geo_accession"].tolist() == ["GSM0", "GSM1", "GSM3", "GSM4", "GSM5"]
    assert rows["size_factor"].tolist() == pytest.approx(FACTORS, abs=1e-6)

    last = dataset[4]
    experiment = SingleCellReadCountExperiment.model_validate(last["experiment"])
    reference = SingleCellReadCountExperimentReference.model_validate(last["reference"])
    assert experiment.genotype.perturbations == []
    assert experiment.environment.duration_hours == 36.0
    assert experiment.environment.duration_generations == 12.0
    phenotype = experiment.phenotype
    assert phenotype.replicate_id == "C1"
    assert dict(phenotype.read_count) == {
        "Q0045": 4,
        "YAL001C": 3,
        "YAL002W": 0,
        "YAL003W": 20,
    }
    assert phenotype.log2_normalized_count is not None
    assert phenotype.log2_normalized_count["YAL003W"] == round(
        math.log2(20 / 1.6 + 1.0), 9
    )
    assert "Q0045" not in phenotype.log2_normalized_count
    assert (phenotype.total_reads, phenotype.spike_in_reads) == (100, 50)
    assert phenotype.n_genes_detected == 4

    assert reference.genome_reference.strain == "BY4742"
    assert reference.environment_reference.duration_hours == 2.0
    assert reference.environment_reference.duration_generations == 1.0
    summed = reference.phenotype_reference
    assert summed.n_cells == 2
    assert dict(summed.read_count) == {
        "Q0045": 1,
        "YAL001C": 4,
        "YAL002W": 5,
        "YAL003W": 19,
    }
    assert (summed.total_reads, summed.spike_in_reads) == (200, 50)

    first = SingleCellReadCountExperiment.model_validate(dataset[0]["experiment"])
    assert first.phenotype.replicate_id == "A1"
    assert first.environment == reference.environment_reference

    ledger = json.loads((root / "preprocess" / "release_ledger.json").read_text())
    assert ledger["n_summary_rows"] == 6
    assert ledger["n_filtered_cells"] == 1
    assert ledger["filtered_cells"] == ["A3"]
    assert ledger["n_cells_released"] == ledger["n_records"] == 5
    assert ledger["n_references"] == 1
    assert (ledger["n_features"], ledger["n_normalized_features"]) == (4, 3)
    assert ledger["n_features_without_normalized_value"] == 1
    assert ledger["n_read_count_values"] == 20
    assert ledger["n_normalized_values"] == 15
    assert ledger["n_reads_stored"] == 84
    assert ledger["cells_per_group"] == {
        "2hr": 2,
        "16hr/F": 1,
        "16hr/S": 1,
        "36hr/S": 1,
    }
    assert ledger["records_per_hours"] == {"2": 2, "16": 2, "36": 1}
    assert ledger["generations_per_group"] == {
        "2hr": [1],
        "16hr/F": [9],
        "16hr/S": [6],
        "36hr/S": [12],
    }
    assert ledger["n_geo_samples"] == 6
    assert ledger["n_geo_titles_naming_another_strain"] == 6
    assert ledger["size_factor_min"] == pytest.approx(0.5, abs=1e-6)
    assert ledger["size_factor_max"] == pytest.approx(2.0, abs=1e-6)

    with pytest.raises(NotImplementedError, match="builds its records in process"):
        dataset.create_experiment()
    assert dataset.preprocess_raw(rows) is rows


def test_verify_build_hands_the_store_to_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.verification import runners

    calls: list[tuple[str, str, str | None]] = []

    def fake(name: str, data_root: str, abs_root: str | None = None) -> str:
        calls.append((name, data_root, abs_root))
        return "report"

    monkeypatch.setattr(runners, "verify_single_cell_read_count_dataset", fake)
    assert w.verify_build("/store", data_root="/data") == "report"
    assert calls == [("aging_single_cell_wang2022", "/data", "/store")]


def _refused(root: Path, message: str) -> None:
    with pytest.raises(w.ReleaseShapeError, match=message):
        _build(root)


def test_process_refuses_files_that_disagree_on_the_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install(tmp_path, monkeypatch)
    raw = root / "raw"
    write_table_s1(raw / w.TABLE_S1_NAME, cells=["A1", "A2", "A3", "B2", "C1"])
    _refused(root, "Sheet2's cells are not Sheet1's unfiltered cells: \\['A3', 'B1'\\]")
    write_table_s1(raw / w.TABLE_S1_NAME)
    write_geo(raw / w.GEO_NAME, cells=["A2", "A1", "B1", "B2", "C1"])
    _refused(root, "order cells differently")
    write_geo(raw / w.GEO_NAME)
    write_series(raw / w.SERIES_NAME, hours={c: GEO_HOURS[c] for c in CELLS})
    _refused(root, "not Sheet1's sequenced cells: \\['A3'\\]")


def test_process_refuses_files_that_disagree_on_strain_gene_or_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install(tmp_path, monkeypatch)
    raw = root / "raw"
    write_series(raw / w.SERIES_NAME, strain="BY4741")
    _refused(root, "strain characteristic is \\['BY4741'\\], not BY4742")
    write_series(raw / w.SERIES_NAME)
    write_geo(raw / w.GEO_NAME, genes=["YAL001C", "YAL002W", "YZZ999W"])
    _refused(root, "1 GEO genes are not in Sheet2, e.g. \\['YZZ999W'\\]")
    write_geo(raw / w.GEO_NAME)
    write_series(raw / w.SERIES_NAME, hours={**GEO_HOURS, "B1": "36"})
    _refused(root, "B1: GEO time 36.0 h, Table S1 group 16hr/F")


def test_process_refuses_a_reference_group_of_mixed_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = install(tmp_path, monkeypatch)
    rows = [
        (cell, group, ercc + own, ercc, own, ercc / (ercc + own), detected, gen)
        for cell, group, ercc, own, detected, gen in SUMMARY
    ]
    rows[1] = (*rows[1][:7], 2)
    write_table_s1(root / "raw" / w.TABLE_S1_NAME, summary=rows)
    _refused(root, "the 2hr cells span generations \\[1, 2\\]")


# --------------------------------------------------------------------------- #
# The raw mirror
# --------------------------------------------------------------------------- #
def _mirror(tmp_path: Path, names: list[str]) -> tuple[Path, dict[str, str]]:
    data_root = tmp_path / "data"
    mirror = data_root / w.RAW_DIR_REL
    pins = write_raw(tmp_path / "staged")
    records = []
    for name in names:
        relpath = w.RAW_RELPATHS[name]
        (mirror / relpath).parent.mkdir(parents=True, exist_ok=True)
        (mirror / relpath).write_bytes((tmp_path / "staged" / name).read_bytes())
        records.append(
            ArtifactRecord(path=relpath, role="raw_data", bytes=1, sha256=pins[name])
        )
    (mirror / "manifest.json").write_text(
        Manifest(citation_key=w.CITATION_KEY, files=records).model_dump_json()
    )
    return data_root, pins


def test_download_links_the_mirror_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, pins = _mirror(tmp_path, list(w.RAW_FILES))
    monkeypatch.setattr(w, "RAW_FILES", pins)
    monkeypatch.setattr(w, "_data_root", lambda: str(data_root))
    dataset = _build(tmp_path / "store")
    assert len(dataset) == 5
    linked = tmp_path / "store" / "raw" / w.GEO_NAME
    assert linked.is_symlink()
    assert os.readlink(linked) == str(data_root / w.RAW_DIR_REL / w.GEO_REL)
    manifest = w.load_manifest(str(data_root))
    assert w.manifest_sha256(manifest, w.GEO_REL) == pins[w.GEO_NAME]
    with pytest.raises(KeyError, match="data/absent.csv is not in the raw-mirror"):
        w.manifest_sha256(manifest, "data/absent.csv")
    assert w.raw_mirror_dir(str(data_root)) == data_root / w.RAW_DIR_REL


def test_deposit_table_s1_adds_the_file_and_its_retrieval_record_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root, pins = _mirror(tmp_path, [w.GEO_NAME, w.SERIES_NAME])
    payload = (tmp_path / "staged" / w.TABLE_S1_NAME).read_bytes()
    asked: list[str] = []

    def fetch(key: str) -> bytes:
        asked.append(key)
        return payload

    monkeypatch.setattr(retrieve, "pmc_cloud_object", fetch)
    monkeypatch.setattr(w, "TABLE_S1_SHA256", pins[w.TABLE_S1_NAME])
    dest = w.deposit_table_s1(retrieved_at="2026-12-02", data_root=str(data_root))
    assert dest == data_root / w.RAW_DIR_REL / w.TABLE_S1_REL
    assert dest.read_bytes() == payload
    assert asked == ["PMC9649600.1/ACEL-21-e13712-s003.xlsx"]
    manifest = w.load_manifest(str(data_root))
    assert [r.path for r in manifest.files] == [w.GEO_REL, w.SERIES_REL, w.TABLE_S1_REL]
    record = manifest.files[-1]
    assert record.sha256 == pins[w.TABLE_S1_NAME]
    assert record.bytes == len(payload)
    assert record.retrieval is not None
    assert record.retrieval.method.value == "pmc_cloud"
    assert record.retrieval.params == {"key": w.PMC_KEY}
    assert record.retrieval.retrieved_at == "2026-12-02"
    assert record.source == (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC9649600.1/ACEL-21-e13712-s003.xlsx"
    )
    assert manifest.si_data_sources == [record.source]

    again = w.deposit_table_s1(retrieved_at="2026-12-03", data_root=str(data_root))
    assert again == dest
    assert asked == ["PMC9649600.1/ACEL-21-e13712-s003.xlsx"]
    assert len(w.load_manifest(str(data_root)).files) == 3


# --------------------------------------------------------------------------- #
# The real mirror and the paper text (``--data``)
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_MIRROR = osp.join(_data_root(), w.RAW_DIR_REL)
_PAPER = osp.join(_data_root(), "torchcell-library", w.CITATION_KEY, w.PAPER_MD)


@pytest.mark.data
@pytest.mark.skipif(not osp.isfile(_PAPER), reason="Wang 2022 paper.md not on disk")
def test_every_quote_is_verbatim_in_the_pinned_paper_text() -> None:
    data = Path(_PAPER).read_bytes()
    assert hashlib.sha256(data).hexdigest() == w.PAPER_MD_SHA256
    text = data.decode()
    assert [q for q in w.PAPER_QUOTES if q not in text] == []


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_MIRROR, w.TABLE_S1_REL)),
    reason="Wang 2022 raw mirror not on disk",
)
def test_the_raw_mirror_holds_the_pinned_release() -> None:
    manifest = w.load_manifest(_data_root())
    mirror = Path(_MIRROR)
    for name, relpath in w.RAW_RELPATHS.items():
        assert w.manifest_sha256(manifest, relpath) == w.RAW_FILES[name]
        digest = hashlib.sha256((mirror / relpath).read_bytes()).hexdigest()
        assert digest == w.RAW_FILES[name]

    summaries = w.read_cell_summary(mirror / w.TABLE_S1_REL)
    assert len(summaries) == 136
    assert [s.cell for s in summaries if s.is_filtered] == [
        "A24",
        "B26",
        "B36",
        "B41",
        "B44",
        "B46",
        "B49",
        "C2",
        "C4",
        "C10",
        "C31",
    ]
    by_cell = {s.cell: s for s in summaries}
    assert by_cell["A1"].model_dump() == {
        "cell": "A1",
        "group": "2hr",
        "total_reads": 456915,
        "spike_in_reads": 199134,
        "n_genes_detected": 2089,
        "generation": 1,
    }
    assert (by_cell["C49"].group, by_cell["C49"].generation) == ("36hr/S", 9)

    cells, genes, counts = w.read_count_matrix(mirror / w.TABLE_S1_REL)
    assert (len(cells), len(genes)) == (125, 6592)
    assert int(counts.sum()) == 35916147
    assert int(counts[genes.index("YAL003W"), cells.index("A1")]) == 124
    assert int(counts[genes.index("YAL001C"), cells.index("A12")]) == 344

    geo_cells, geo_genes, values = w.read_normalized_matrix(mirror / w.GEO_REL)
    assert geo_cells == cells
    assert (len(geo_genes), values.size) == (5997, 749625)
    assert set(geo_genes) <= set(genes)
    assert values[geo_genes.index("YAL003W"), 0] == 6.658364636
    assert values[geo_genes.index("YAL001C"), cells.index("A12")] == 7.655283542
    rows = np.array([genes.index(g) for g in geo_genes])
    factors = w.size_factors(counts[rows], values)
    assert factors[0] == pytest.approx(1.2398670552, abs=1e-8)
    assert (min(factors), max(factors)) == pytest.approx(
        (0.0847799044, 3.4664067795), abs=1e-8
    )

    samples = w.read_series_matrix(mirror / w.SERIES_REL)
    assert len(samples) == 136
    assert {s.cell for s in samples} == set(by_cell)
    assert {s.strain for s in samples} == {"BY4742"}
    assert samples[0].accession == "GSM6415477"
    assert samples[0].title == "sc_A1: BY4741, WT, 2-hour"
