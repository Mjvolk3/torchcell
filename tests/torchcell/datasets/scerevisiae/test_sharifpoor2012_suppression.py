# tests/torchcell/datasets/scerevisiae/test_sharifpoor2012_suppression.py
# [[tests.torchcell.datasets.scerevisiae.test_sharifpoor2012_suppression]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_sharifpoor2012_suppression.py
"""Sharifpoor 2012 Table S9: every yes/no suppression call is a synthetic rescue record.

The synthetic workbook carries the release's layout: a title row, the stressor header
over the kinase header (whose motif columns already hold a motif row), the gene rows,
a blank row, the two legend rows and a summary row. ``process()`` runs for real; the
shared conftest stands in for the workbook pin. The ``data`` tests read the pinned
workbook and the mirrored texts.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.datamodels.schema import (
    DoseBasis,
    SyntheticRescueExperiment,
    SyntheticRescueExperimentReference,
)
from torchcell.datasets.scerevisiae import sharifpoor2012_suppression as s

_MOTIF = ["m_2A", "BCK1", "SLT2", "SNF7", "A<->B KS; A->C SDL; B->C SDL"]
_GRID: list[list[Any]] = [
    ["Cho2", "Yes", "Yes", "No", "No", *_MOTIF],
    ["Sbe22", "No", "Yes", "No", "No", *_MOTIF],
    ["Snf7", "Yes", "Yes", "Yes", "Yes"],
]


def _write(path: Path, grid: list[list[Any]] = _GRID, kinases: Any = None) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = s.SHEET_SUPPRESSION
    sheet.append(["TABLE S9- List of motifs tested for suppression"])
    sheet.append([*s.SUPPRESSION_HEADER, "Motif Type"])
    sheet.append([*(kinases or s.SUPPRESSION_KINASES), *_MOTIF])
    for row in grid:
        sheet.append(row)
    sheet.append([None] * 5)
    sheet.append([s.YES_LEGEND])
    sheet.append([s.NO_LEGEND])
    sheet.append(["Summary", "# of genes", "Gene names"])
    workbook.save(path)


def _root(tmp_path: Path, **kwargs: Any) -> Path:
    root = tmp_path / "synth_rescue_sharifpoor2012"
    (root / "raw").mkdir(parents=True)
    _write(root / "raw" / s.XLSX_NAME, **kwargs)
    return root


def _key(record: dict[str, Any]) -> tuple[tuple[str, ...], str]:
    experiment = record["experiment"]
    genes = tuple(
        sorted(
            p["systematic_gene_name"] for p in experiment["genotype"]["perturbations"]
        )
    )
    return genes, experiment["environment"]["perturbations"][0]["compound"]["name"]


def test_every_grid_cell_is_a_record(tmp_path: Path) -> None:
    root = _root(tmp_path)
    dataset = s.SynthRescueSharifpoor2012Dataset(root=str(root))
    assert len(dataset) == 12
    records = {_key(dataset[i]): dataset[i] for i in range(len(dataset))}
    assert len(records) == 12
    cho2_caffeine = records[(("Bck1", "Cho2"), "caffeine")]
    experiment = cho2_caffeine["experiment"]
    SyntheticRescueExperiment.model_validate(experiment)
    SyntheticRescueExperimentReference.model_validate(cho2_caffeine["reference"])
    assert experiment["phenotype"]["is_synthetic_rescue"] is True
    assert experiment["phenotype"]["synthetic_rescue_statistic_score"] is None
    sides = {
        p["systematic_gene_name"]: p for p in experiment["genotype"]["perturbations"]
    }
    assert sides["Bck1"]["cassette"] == "NAT^R"
    assert sides["Cho2"]["cassette"] == "KAN^R"
    assert sides["Cho2"]["collection"] == (
        "yeast deletion collection (Giaever et al., 2002)"
    )
    assert {p["released_kind"] for p in sides.values()} == {"deletion"}
    assert {p["perturbation_type"] for p in sides.values()} == {"released_identifier"}
    environment = experiment["environment"]
    assert environment["duration_hours"] == 96.0
    assert environment["temperature"] is None
    assert [g["field"] for g in environment["provenance_gaps"]] == ["temperature"]
    caffeine = environment["perturbations"][0]
    assert caffeine["concentration"]["value"] == 10.0
    assert caffeine["concentration"]["unit"] == "mM"
    names = [c["compound"]["name"] for c in environment["media"]["components"]]
    assert {"L-tryptophan", "adenine", "agar"} <= set(names)
    reference = cho2_caffeine["reference"]
    assert reference["phenotype_reference"]["is_synthetic_rescue"] is False
    assert reference["environment_reference"] == environment
    assert (
        records[(("Bck1", "Cho2"), "calcofluor white")]["experiment"]["phenotype"][
            "is_synthetic_rescue"
        ]
        is False
    )
    assert (
        records[(("Sbe22", "Slt2"), "caffeine")]["experiment"]["phenotype"][
            "is_synthetic_rescue"
        ]
        is False
    )
    cfw = records[(("Slt2", "Snf7"), "calcofluor white")]["experiment"]
    assert cfw["phenotype"]["is_synthetic_rescue"] is True
    dose = cfw["environment"]["perturbations"][0]["concentration"]
    assert (dose["value"], dose["unit"], dose["basis"]) == (
        None,
        None,
        DoseBasis.fixed.value,
    )


def test_ledgers(tmp_path: Path) -> None:
    root = _root(tmp_path)
    s.SynthRescueSharifpoor2012Dataset(root=str(root))
    accounting = json.loads(
        (root / "preprocess" / "release_accounting.json").read_text()
    )
    assert accounting["sheet"] == s.SHEET_SUPPRESSION
    assert (accounting["n_released_rows"], accounting["n_stored"]) == (12, 12)
    assert accounting["n_held_out"] == 0
    assert accounting["n_pairs_on_more_than_one_row"] == 0
    assert accounting["n_related_rows_not_stored"] == 3
    assert accounting["related_rows"][0] == {"row_index": 3, "cells": _MOTIF}
    lines = (root / "preprocess" / "data.csv").read_text().splitlines()
    assert lines[0] == "row_index,gene,kinase,stressor,call"
    assert lines[1:5] == [
        "4,Cho2,Slt2,Caffiene,Yes",
        "4,Cho2,Bck1,Caffiene,Yes",
        "4,Cho2,Slt2,CFW,No",
        "4,Cho2,Bck1,CFW,No",
    ]
    sourced = json.loads((root / "preprocess" / "sourced_values.json").read_text())
    assert sorted(sourced) == sorted(s.SOURCED_VALUES)


def test_reader_refuses_a_cell_that_is_not_a_call(tmp_path: Path) -> None:
    path = tmp_path / "s9.xlsx"
    _write(path, grid=[["Cho2", "Yes", "maybe", "No", "No"]])
    with pytest.raises(ValueError, match="row 4: call is not Yes or No: 'maybe'"):
        s.read_suppression(path)


def test_reader_refuses_a_call_row_with_no_gene(tmp_path: Path) -> None:
    path = tmp_path / "s9.xlsx"
    _write(path, grid=[[None, "Yes", "Yes", "No", "No"]])
    with pytest.raises(ValueError, match="row 4: XXX gene is not text"):
        s.read_suppression(path)


def test_reader_refuses_another_kinase_header(tmp_path: Path) -> None:
    path = tmp_path / "s9.xlsx"
    _write(path, kinases=(None, "Bck1", "Slt2", "Slt2", "Bck1"))
    with pytest.raises(ValueError, match="row 3: expected kinases"):
        s.read_suppression(path)


def test_reader_refuses_a_missing_header_or_legend(tmp_path: Path) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = s.SHEET_SUPPRESSION
    sheet.append(["no header here"])
    workbook.save(tmp_path / "a.xlsx")
    with pytest.raises(ValueError, match="expected one header row"):
        s.read_suppression(tmp_path / "a.xlsx")
    sheet.append(list(s.SUPPRESSION_HEADER))
    sheet.append(list(s.SUPPRESSION_KINASES))
    workbook.save(tmp_path / "b.xlsx")
    with pytest.raises(ValueError, match="expected one legend row"):
        s.read_suppression(tmp_path / "b.xlsx")


def test_verify_records_names_a_changed_call(tmp_path: Path) -> None:
    from torchcell.verification.runners import load_records

    root = _root(tmp_path)
    s.SynthRescueSharifpoor2012Dataset(root=str(root))
    records = load_records(str(root))
    calls = s.read_suppression(root / "raw" / s.XLSX_NAME)
    results = {r.name: r for r in s.verify_records(records, calls)}
    assert [results[n].passed for n in results] == [True, True, True, True]
    assert results["count"].message == "12 records, 12 released grid cells"
    # interned sub-objects are shared between loaded records; tamper with copies
    records = [copy.deepcopy(record) for record in records]
    flipped = records[0]["experiment"]["phenotype"]["is_synthetic_rescue"]
    records[0]["experiment"]["phenotype"]["is_synthetic_rescue"] = not flipped
    records[1]["reference"]["phenotype_reference"]["is_synthetic_rescue"] = True
    records[2]["experiment"]["phenotype"]["is_synthetic_rescue"] = None
    results = {r.name: r for r in s.verify_records(records, calls)}
    assert results["structural"].passed is False
    assert results["structural"].details["failures"] == [2]
    assert results["released_cells"].passed is False
    assert results["released_cells"].details["n_stored_not_released"] == 2
    assert results["reference_negative"].details["n_true"] == 1
    assert results["count"].passed is True


def test_verify_build_refuses_another_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not the Table S9 store"):
        s.verify_build(str(tmp_path / "dmi_sharifpoor2012"), data_root=str(tmp_path))


def _data_root() -> Path:
    return Path(os.environ.get("DATA_ROOT", "/nonexistent"))


@pytest.mark.data
def test_the_pinned_grid_and_its_summary() -> None:
    path = _data_root() / "torchcell-raw" / s.CITATION_KEY / "si" / s.XLSX_NAME
    if not path.exists():
        pytest.skip("raw mirror absent")
    calls = s.read_suppression(path)
    assert len(calls) == 40
    assert sum(c.call == "Yes" for c in calls) == 27
    by_gene: dict[str, list[str]] = {}
    for call in calls:
        by_gene.setdefault(call.gene, []).append(call.call)
    assert sorted(by_gene) == [
        "Cho2",
        "Coq1",
        "Ede1",
        "Kre6",
        "Pep7",
        "Pex19",
        "Sbe22",
        "Smy1",
        "Snf7",
        "Ymr074c",
    ]
    # The sheet's own summary: "Suppress both on 2 conditions" Smy1, Snf7;
    # "Suppress only one" Sbe22.
    assert sorted(g for g, c in by_gene.items() if c == ["Yes"] * 4) == ["Smy1", "Snf7"]
    assert [g for g, c in by_gene.items() if c.count("Yes") == 1] == ["Sbe22"]
    assert by_gene["Cho2"] == ["Yes", "Yes", "No", "No"]
    assert len(s.read_motif_rows(path)) == 11


@pytest.mark.data
def test_build_and_verify_on_the_pinned_workbook(tmp_path: Path) -> None:
    data_root = _data_root()
    source = data_root / "torchcell-raw" / s.CITATION_KEY / "si" / s.XLSX_NAME
    library = data_root / "torchcell-library" / s.CITATION_KEY / "paper.md"
    if not source.exists() or not library.exists():
        pytest.skip("raw or library mirror absent")
    root = tmp_path / "synth_rescue_sharifpoor2012"
    (root / "raw").mkdir(parents=True)
    shutil.copyfile(source, root / "raw" / s.XLSX_NAME)
    dataset = s.SynthRescueSharifpoor2012Dataset(root=str(root))
    assert len(dataset) == 40
    report = s.verify_build(str(root), data_root=str(data_root))
    assert report.passed
    assert [r.name for r in report.results] == [
        "structural",
        "count",
        "released_cells",
        "reference_negative",
        *["provenance_audit"] * 4,
    ]
