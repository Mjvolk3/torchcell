# tests/torchcell/datasets/scerevisiae/test_chong2015.py
# [[tests.torchcell.datasets.scerevisiae.test_chong2015]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_chong2015.py
"""Chong 2015 (CYCLoPs) loader: four stores built from a hand-written release.

Fixture: three workbooks written with openpyxl under the release's file names (pandas
sniffs the zip container, so the ``.xls`` names read). They copy the layout of Table
S1A-D, Table S2A-R and Table S4 (legend rows, header row, sheet names) with four ORFs:
``YAL001C`` (TFC3, real WT1 values), ``YKL134C`` (its name cell is a date, as in the
release), ``YNL330C`` (RPD3) and ``YAL002W`` (blank name). Blank cells stand for the
release's "NA". Every expected count below is counted from those rows by hand.

The tests marked ``data`` read the real pinned tables from ``$DATA_ROOT`` and are
skipped where the mirror is absent.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
from typing import Any, cast

import lmdb
import openpyxl
import pytest
from pydantic import ValidationError

import torchcell.datasets.scerevisiae.chong2015 as m
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    SubcellularLocalizationExperiment,
    SubcellularLocalizationExperimentReference,
    SubcellularLocalizationPhenotype,
)
from torchcell.verification.sourced import audit_sourced_value

Row = list[object]

ORFS: list[tuple[str, object]] = [
    ("YAL001C", "TFC3"),
    ("YKL134C", datetime.datetime(2010, 10, 1)),
    ("YNL330C", "RPD3"),
    ("YAL002W", None),
]
N_SCREENS = len(m.SCREEN_LABELS)


def _s1_values(key: str) -> list[Row]:
    """Table S1 body values: row 0 full, row 1 blank in WT2, rows 2 and 3 full.

    Sheet D is also blank for YAL002W in every screen (below the detection limit).
    """
    base = {"A": 0.000499, "B": 0.000082, "C": 362, "D": 42}[key]
    rows: list[Row] = []
    for i in range(len(ORFS)):
        row: Row = [base if key != "C" else 362 + i for _ in range(N_SCREENS)]
        if i == 1:
            row[1] = None
        if key == "D" and i == 3:
            row = [None] * N_SCREENS
        rows.append(row)
    return rows


def _write(path: Path, sheets: dict[str, list[Row]]) -> None:
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets.items():
        sheet = workbook.create_sheet(name)
        for row in rows:
            sheet.append(row)
    workbook.save(path)


def _s1_sheets() -> dict[str, list[Row]]:
    header: Row = ["ORF", "Gene name", *m.SCREEN_LABELS]
    sheets: dict[str, list[Row]] = {}
    for key, name in m.S1_SHEETS.items():
        body = [
            [orf, gene, *values]
            for (orf, gene), values in zip(ORFS, _s1_values(key), strict=True)
        ]
        sheets[name] = [[f"Table S1{key}."], [], ["legend"], [], header, *body]
    return sheets


def _s2_sheets() -> dict[str, list[Row]]:
    sheets: dict[str, list[Row]] = {}
    for label in m.S2_SHEETS:
        classes = [
            name
            for name in m.LOCALIZATION_CLASSES
            if not (label.startswith("rpd3D") and name == "Mitochondria")
        ]
        nucleus = classes.index("Nucleus")
        tfc3: Row = [0] * len(classes)
        tfc3[nucleus] = 0.842
        other: Row = [0] * len(classes)
        other[0] = 0.39
        other[nucleus] = 0.638
        sheets[label] = [
            [f"Table S2. Filtered LOC-scores for {label}"],
            [],
            [],
            ["ORF", "Gene name", *classes],
            ["YAL001C", "TFC3", *tfc3],
            ["YAL002W", None, *other],
        ]
    return sheets


def _s4_sheets() -> dict[str, list[Row]]:
    first: Row = [0.712 for _ in m.S4_LABELS]
    second: Row = [0 for _ in m.S4_LABELS]
    second[0] = None
    return {
        m.S4_SHEET: [
            ["Table S4."],
            [],
            [m.S4_LEGEND],
            ["highlight legend"],
            [],
            ["ORF", "Gene name", *m.S4_LABELS],
            ["YAL001C", "TFC3", *first],
            ["YAL002W", None, *second],
        ]
    }


def _raw(root: Path) -> Path:
    raw = root / "raw"
    raw.mkdir(parents=True)
    _write(raw / m.S1_NAME, _s1_sheets())
    _write(raw / m.S2_NAME, _s2_sheets())
    _write(raw / m.S4_NAME, _s4_sheets())
    return raw


def _records(root: Path) -> list[dict[str, Any]]:
    env = lmdb.open(str(root / "processed" / "lmdb"), readonly=True, lock=False)
    with env.begin() as txn:
        n = txn.stat()["entries"]
        out = [pickle.loads(cast(bytes, txn.get(f"{i}".encode()))) for i in range(n)]
    env.close()
    return out


def _build(
    cls: type[m._Chong2015Base],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expected: int,
) -> tuple[m._Chong2015Base, list[dict[str, Any]]]:
    root = tmp_path / cls.__name__
    _raw(root)
    monkeypatch.setattr(cls, "expected_records", expected)
    dataset = cls(root=str(root))
    return dataset, _records(root)


# 4 ORFs x 18 screens, minus the one blank WT2 cell.
N_ABUNDANCE = 4 * N_SCREENS - 1
# YAL002W is blank in every Table S1D screen: 3 ORFs x 18, minus the blank WT2 cell.
N_MOLECULES = 3 * N_SCREENS - 1
# 2 ORFs x 15 screens, minus one blank cell.
N_FOLD_CHANGE = 2 * len(m.S4_LABELS) - 1
# 2 rows on each of the 18 sheets.
N_LOCALIZATION = 2 * N_SCREENS


def test_screens_are_the_release_columns() -> None:
    assert m.SCREEN_LABELS == (
        "WT1",
        "WT2",
        "WT3",
        "HU80",
        "HU120",
        "HU160",
        "RAP60",
        "RAP140",
        "RAP220",
        "RAP300",
        "RAP380",
        "RAP460",
        "RAP540",
        "RAP620",
        "RAP700",
        "rpd3D_1",
        "rpd3D_2",
        "rpd3D_3",
    )
    assert m.S2_SHEETS[3] == "RAP60" and m.S2_SHEETS[12] == "HU80"
    assert sorted(m.S2_SHEETS) == sorted(m.SCREEN_LABELS)
    assert [s.strain for s in m.SCREENS[:4]] == ["BY4872", "BY4873", "BY4873", "BY4873"]
    assert m.SCREEN_BY_LABEL["rpd3D_2"].strain == "BY4859"
    assert m.SCREEN_BY_LABEL["RAP700"].minutes == 700


def test_abundance_store_holds_every_non_blank_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, records = _build(
        m.ProteinAbundanceChong2015Dataset, tmp_path, monkeypatch, N_ABUNDANCE
    )
    assert len(dataset) == len(records) == N_ABUNDANCE == 71
    assert dataset.raw_file_names == [m.S1_NAME]
    assert dataset.organism.value == "scerevisiae"

    first = records[0]
    experiment = first["experiment"]
    assert experiment["experiment_type"] == "protein_abundance"
    phenotype = experiment["phenotype"]
    assert phenotype["protein_abundance"] == {"YAL001C": 0.000499}
    assert phenotype["protein_abundance_se"] == {"YAL001C": 0.000082 / math.sqrt(362)}
    assert phenotype["n_replicates"] == {"YAL001C": 362}
    assert phenotype["measurement_type"] == m.ABUNDANCE_MEASUREMENT_TYPE
    assert phenotype["replicate_id"] == "WT1"
    (tag,) = experiment["genotype"]["perturbations"]
    assert tag["perturbation_type"] == "marked_allele"
    assert tag["systematic_gene_name"] == "YAL001C"
    assert tag["perturbed_gene_name"] == "TFC3"
    assert tag["tag"] == "GFP" and tag["terminus"] is None
    assert tag["allele_effect"] == "not_stated"
    assert tag["collection"] == "yeast GFP collection (Huh et al., 2003)"

    environment = experiment["environment"]
    assert environment["media"]["name"] == "low fluorescence synthetic medium"
    assert [
        (c["compound"]["name"], c["role"], c["concentration"])
        for c in environment["media"]["components"]
    ] == [
        (
            "D-glucose",
            "carbon_source",
            {"value": 2.0, "unit": "percent", "basis": None},
        ),
        ("L-methionine", "amino_acid", {"value": 1.0, "unit": "mM", "basis": None}),
        ("NAT", "selection_agent", None),
    ]
    assert environment["temperature"] is None
    assert [g["field"] for g in environment["provenance_gaps"]] == ["temperature"]
    assert environment["perturbations"] == []
    assert environment["duration_hours"] is None
    assert environment["growth_phase"] == "exponential"

    # the reference is the record's own measurement in its own environment
    reference = first["reference"]
    assert reference["phenotype_reference"] == phenotype
    assert reference["environment_reference"] == environment
    assert reference["genome_reference"]["strain"] == "S288C"
    assert first["publication"]["doi"] == "10.1016/j.cell.2015.04.051"

    # screen-major order: WT1 holds 4 records, WT2 3 (YKL134C is blank there)
    labels = [r["experiment"]["phenotype"]["replicate_id"] for r in records]
    assert labels[:8] == ["WT1"] * 4 + ["WT2"] * 3 + ["WT3"]
    wt2 = [
        next(iter(r["experiment"]["phenotype"]["protein_abundance"]))
        for r in records[4:7]
    ]
    assert wt2 == ["YAL001C", "YNL330C", "YAL002W"]

    # the date cell and the blank name cell both fall back to the ORF
    names = {
        r["experiment"]["genotype"]["perturbations"][0]["systematic_gene_name"]: r[
            "experiment"
        ]["genotype"]["perturbations"][0]["perturbed_gene_name"]
        for r in records[:4]
    }
    assert names == {
        "YAL001C": "TFC3",
        "YKL134C": "YKL134C",
        "YNL330C": "RPD3",
        "YAL002W": "YAL002W",
    }
    assert records[3]["experiment"]["phenotype"]["n_replicates"] == {"YAL002W": 365}

    accounting = json.loads(
        (Path(dataset.preprocess_dir) / "dropped_records.json").read_text()
    )
    assert accounting["source_records"] == accounting["kept_records"] == 71
    assert accounting["dropped_records"] == 0


def test_treated_and_mutant_screens_carry_their_drug_and_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, records = _build(
        m.ProteinAbundanceChong2015Dataset, tmp_path, monkeypatch, N_ABUNDANCE
    )
    by_label: dict[str, dict[str, Any]] = {}
    for record in records:
        label = record["experiment"]["phenotype"]["replicate_id"]
        by_label.setdefault(label, record["experiment"])

    hu = by_label["HU120"]["environment"]
    (drug,) = hu["perturbations"]
    assert drug["compound"]["name"] == "hydroxyurea"
    assert drug["concentration"] == {"value": 0.2, "unit": "M", "basis": None}
    assert hu["duration_hours"] == 2.0

    rap = by_label["RAP140"]["environment"]
    (drug,) = rap["perturbations"]
    assert drug["compound"]["name"] == "rapamycin"
    assert drug["concentration"] == {"value": 0.2, "unit": "ug/mL", "basis": None}
    assert rap["duration_hours"] == 140 / 60

    tag, deletion = by_label["rpd3D_1"]["genotype"]["perturbations"]
    assert tag["perturbation_type"] == "marked_allele"
    assert deletion["perturbation_type"] == "natmx_deletion"
    assert deletion["systematic_gene_name"] == "YNL330C"
    assert deletion["perturbed_gene_name"] == "RPD3"
    assert by_label["rpd3D_1"]["environment"]["perturbations"] == []
    assert len(by_label["WT3"]["genotype"]["perturbations"]) == 1


def test_molecules_store_holds_every_non_blank_table_s1d_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, records = _build(
        m.ProteinMoleculesChong2015Dataset, tmp_path, monkeypatch, N_MOLECULES
    )
    assert len(dataset) == len(records) == 53
    phenotype = records[0]["experiment"]["phenotype"]
    assert phenotype["protein_abundance"] == {"YAL001C": 42.0}
    assert phenotype["protein_abundance_se"] is None
    assert phenotype["n_replicates"] == {"YAL001C": 362}
    assert phenotype["measurement_type"] == m.MOLECULES_MEASUREMENT_TYPE
    (gap,) = phenotype["provenance_gaps"]
    assert gap["field"] == "protein_abundance_se"
    assert gap["reason"] == "not_reported_by_primary"
    orfs = {
        next(iter(r["experiment"]["phenotype"]["protein_abundance"])) for r in records
    }
    assert orfs == {"YAL001C", "YKL134C", "YNL330C"}
    assert records[0]["reference"]["phenotype_reference"] == phenotype


def test_fold_change_store_references_the_untreated_medium(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, records = _build(
        m.ProteinFoldChangeChong2015Dataset, tmp_path, monkeypatch, N_FOLD_CHANGE
    )
    assert len(dataset) == len(records) == 29
    assert dataset.raw_file_names == [m.S4_NAME]
    first = records[0]
    experiment = first["experiment"]
    assert experiment["experiment_type"] == "protein_fold_change"
    phenotype = experiment["phenotype"]
    assert phenotype["protein_fold_change"] == {"YAL001C": 0.712}
    assert phenotype["fold_change_scale"] == "log2"
    assert phenotype["reference_basis"] == (
        "Log 2 ratios of abundance in treated over untreated conditions at each time "
        "point are shown."
    )
    assert phenotype["n_replicates"] == {"YAL001C": 1}
    assert phenotype["replicate_id"] == "HU80"
    assert experiment["environment"]["duration_hours"] == 80 / 60

    reference = first["reference"]
    assert reference["phenotype_reference"]["protein_fold_change"] == {"YAL001C": 0.0}
    assert reference["phenotype_reference"]["replicate_id"] is None
    assert reference["environment_reference"]["perturbations"] == []
    assert reference["environment_reference"]["duration_hours"] is None

    # YAL002W is blank in HU80, so HU80 holds one record and HU120 two; a released 0
    # is a record
    labels = [r["experiment"]["phenotype"]["replicate_id"] for r in records]
    assert labels[:3] == ["HU80", "HU120", "HU120"]
    assert records[2]["experiment"]["phenotype"]["protein_fold_change"] == {
        "YAL002W": 0.0
    }


def test_localization_store_holds_every_row_with_the_classes_its_sheet_carries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, records = _build(
        m.LocalizationChong2015Dataset, tmp_path, monkeypatch, N_LOCALIZATION
    )
    assert len(dataset) == len(records) == 36
    assert dataset.raw_file_names == [m.S2_NAME]
    first = records[0]["experiment"]
    assert first["experiment_type"] == "subcellular_localization"
    phenotype = first["phenotype"]
    assert phenotype["protein"] == "YAL001C"
    assert phenotype["replicate_id"] == "WT1"
    assert phenotype["score_type"] == "fraction_of_cells_assigned_to_class"
    assert list(phenotype["localization_score"]) == list(m.LOCALIZATION_CLASSES)
    assert phenotype["localization_score"]["Nucleus"] == 0.842
    assert sum(phenotype["localization_score"].values()) == 0.842
    assert phenotype["n_cells"] is None
    (gap,) = phenotype["provenance_gaps"]
    assert (gap["field"], gap["reason"]) == ("n_cells", "not_released_by_primary")
    assert records[0]["reference"]["phenotype_reference"] == phenotype

    second = records[1]["experiment"]["phenotype"]
    assert second["protein"] == "YAL002W"
    assert second["localization_score"]["Bud"] == 0.39
    assert second["localization_score"]["Nucleus"] == 0.638

    # sheet order, not Table S1 column order: RAP60 is the fourth sheet
    labels = [r["experiment"]["phenotype"]["replicate_id"] for r in records]
    assert labels[::2] == list(m.S2_SHEETS)
    rpd3 = records[-1]["experiment"]
    assert rpd3["phenotype"]["replicate_id"] == "rpd3D_3"
    assert len(rpd3["phenotype"]["localization_score"]) == 15
    assert "Mitochondria" not in rpd3["phenotype"]["localization_score"]
    assert [p["perturbation_type"] for p in rpd3["genotype"]["perturbations"]] == [
        "marked_allele",
        "natmx_deletion",
    ]


def test_the_count_oracle_raises_after_the_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "oracle"
    _raw(root)
    monkeypatch.setattr(m.LocalizationChong2015Dataset, "expected_records", 35)
    with pytest.raises(RuntimeError, match="wrote 36 records, the release carries 35"):
        m.LocalizationChong2015Dataset(root=str(root))
    accounting = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert accounting["dropped_records"] == -1


def test_download_copies_the_pinned_tables_from_the_raw_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = tmp_path / "data_root" / m.RAW_DIR_REL / "si"
    mirror.mkdir(parents=True)
    _write(mirror / m.S4_NAME, _s4_sheets())
    sha256 = hashlib.sha256((mirror / m.S4_NAME).read_bytes()).hexdigest()
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data_root"))
    monkeypatch.setattr(
        m.ProteinFoldChangeChong2015Dataset, "raw_pins", {m.S4_NAME: sha256}
    )
    monkeypatch.setattr(
        m.ProteinFoldChangeChong2015Dataset, "expected_records", N_FOLD_CHANGE
    )
    root = tmp_path / "store"
    dataset = m.ProteinFoldChangeChong2015Dataset(root=str(root))
    assert (root / "raw" / m.S4_NAME).read_bytes() == (mirror / m.S4_NAME).read_bytes()
    assert len(dataset) == 29


def test_released_gene_name_falls_back_to_the_orf() -> None:
    assert m.released_gene_name("YAL001C", " TFC3 ") == "TFC3"
    assert m.released_gene_name("YAL002W", None) == "YAL002W"
    assert m.released_gene_name("YAL002W", float("nan")) == "YAL002W"
    assert m.released_gene_name("YAL002W", "  ") == "YAL002W"
    assert m.released_gene_name("YKL134C", datetime.datetime(2010, 10, 1)) == "YKL134C"


def test_a_changed_layout_is_refused(tmp_path: Path) -> None:
    # a renamed screen column
    sheets = _s1_sheets()
    sheets[m.S1_SHEETS["A"]][4][2] = "WT0"
    _write(tmp_path / "header.xls", sheets)
    with pytest.raises(m.ReleaseFormatError, match="Table S1A: header"):
        m.read_table_s1(tmp_path / "header.xls")

    # a repeated ORF
    sheets = _s1_sheets()
    sheets[m.S1_SHEETS["A"]][6][0] = "YAL001C"
    _write(tmp_path / "repeat.xls", sheets)
    with pytest.raises(m.ReleaseFormatError, match="a blank or repeated ORF"):
        m.read_table_s1(tmp_path / "repeat.xls")

    # sheet C lists another ORF than sheet A
    sheets = _s1_sheets()
    sheets[m.S1_SHEETS["C"]][6][0] = "YAL003W"
    _write(tmp_path / "order.xls", sheets)
    with pytest.raises(m.ReleaseFormatError, match="Table S1C lists other ORFs"):
        m.read_table_s1(tmp_path / "order.xls")

    # a missing Table S2 sheet
    s2 = _s2_sheets()
    del s2["HU80"]
    _write(tmp_path / "sheets.xlsx", s2)
    with pytest.raises(m.ReleaseFormatError, match="are not the screens"):
        m.read_table_s2(tmp_path / "sheets.xlsx")

    # a moved Table S4 legend
    s4 = _s4_sheets()
    s4[m.S4_SHEET][2] = ["something else"]
    _write(tmp_path / "legend.xls", s4)
    with pytest.raises(m.ReleaseFormatError, match="legend line moved"):
        m.read_table_s4(tmp_path / "legend.xls")


def test_inconsistent_cells_are_refused(tmp_path: Path) -> None:
    # RPD3 is not the name of YNL330C
    sheets = _s1_sheets()
    sheets[m.S1_SHEETS["A"]][7][1] = "XYZ1"
    _write(tmp_path / "rpd3.xls", sheets)
    with pytest.raises(m.ReleaseFormatError, match="YNL330C is named"):
        list(m.abundance_cells(m.read_table_s1(tmp_path / "rpd3.xls")))

    # a mean with no SD
    sheets = _s1_sheets()
    sheets[m.S1_SHEETS["B"]][5][2] = None
    _write(tmp_path / "partial.xls", sheets)
    with pytest.raises(m.ReleaseFormatError, match="YAL001C WT1: mean, SD and cell"):
        list(m.abundance_cells(m.read_table_s1(tmp_path / "partial.xls")))

    # molecules with no cell count
    sheets = _s1_sheets()
    sheets[m.S1_SHEETS["C"]][5][2] = None
    _write(tmp_path / "count.xls", sheets)
    with pytest.raises(m.ReleaseFormatError, match="Table S1D YAL001C WT1"):
        list(m.molecules_cells(m.read_table_s1(tmp_path / "count.xls")))


def test_base_class_hooks() -> None:
    dataset = m.LocalizationChong2015Dataset.__new__(m.LocalizationChong2015Dataset)
    with pytest.raises(NotImplementedError):
        m._Chong2015Base.released_cells(dataset)
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert dataset.preprocess_raw("frame") == "frame"
    assert m._Chong2015Base.raw_pins == {}


def test_raw_pins_are_the_mirror_manifest_digests() -> None:
    assert m.ProteinAbundanceChong2015Dataset.raw_pins == {
        "si2.xls": "3547d6ccad23694772f5c0a4b4bc88b952bf8f367d818ea8bf8b200d0bcf820d"
    }
    assert m.ProteinMoleculesChong2015Dataset.raw_pins == {
        "si2.xls": "3547d6ccad23694772f5c0a4b4bc88b952bf8f367d818ea8bf8b200d0bcf820d"
    }
    assert m.LocalizationChong2015Dataset.raw_pins == {
        "si3.xlsx": "14d75350f7faf913607bcb7346909a0aa0bc8aba3d5fc383ea5ac3053c30cf41"
    }
    assert m.ProteinFoldChangeChong2015Dataset.raw_pins == {
        "si4.xls": "cfd3e107c8ec986ce5efe126ab3b48893708910a6090f1345c90974b785debc4"
    }
    assert (
        m.ProteinAbundanceChong2015Dataset.expected_records,
        m.ProteinMoleculesChong2015Dataset.expected_records,
        m.ProteinFoldChangeChong2015Dataset.expected_records,
        m.LocalizationChong2015Dataset.expected_records,
    ) == (70086, 52608, 56061, 50983)


def test_main_builds_the_four_stores_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    roots: list[str] = []

    class Fake:
        def __init__(self, root: str) -> None:
            roots.append(root)

        def __len__(self) -> int:
            return 2

    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    for name in (
        "ProteinAbundanceChong2015Dataset",
        "ProteinMoleculesChong2015Dataset",
        "ProteinFoldChangeChong2015Dataset",
        "LocalizationChong2015Dataset",
    ):
        monkeypatch.setattr(m, name, Fake)
    m.main()
    assert roots == [
        os.path.join(str(tmp_path), "data/torchcell", slug)
        for slug in (
            "protein_abundance_chong2015",
            "protein_molecules_chong2015",
            "protein_fold_change_chong2015",
            "localization_chong2015",
        )
    ]
    assert capsys.readouterr().out.splitlines() == [
        "protein_abundance_chong2015: 2 records",
        "protein_molecules_chong2015: 2 records",
        "protein_fold_change_chong2015: 2 records",
        "localization_chong2015: 2 records",
    ]


# --------------------------------------------------------------------------- #
# The schema leaf (#1459)
# --------------------------------------------------------------------------- #
def _leaf(**changes: Any) -> SubcellularLocalizationPhenotype:
    fields: dict[str, Any] = {
        "protein": "YAL001C",
        "localization_score": {"Nucleus": 0.842, "Cytoplasm": 0.0},
        "score_type": "fraction_of_cells_assigned_to_class",
        "n_cells": 362,
    }
    fields.update(changes)
    return SubcellularLocalizationPhenotype(**fields)


def test_localization_leaf_states_its_label_and_registers_its_types() -> None:
    leaf = _leaf(replicate_id="WT1")
    assert leaf.label_name == "localization_score"
    assert leaf.label_statistic_name is None
    assert leaf.graph_level == "node"
    assert leaf["localization_score"] == {"Nucleus": 0.842, "Cytoplasm": 0.0}
    assert (
        EXPERIMENT_TYPE_MAP["subcellular_localization"]
        is SubcellularLocalizationExperiment
    )
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["subcellular_localization"]
        is SubcellularLocalizationExperimentReference
    )
    gapped = _leaf(n_cells=None, provenance_gaps=[m.LOC_N_CELLS_GAP])
    assert gapped.n_cells is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"protein": " "}, "protein cannot be empty"),
        ({"score_type": ""}, "score_type cannot be empty"),
        ({"localization_score": {}}, "localization_score cannot be empty"),
        ({"localization_score": {" ": 0.1}}, "class name cannot be empty"),
        (
            {"localization_score": {"Nucleus": float("nan")}},
            "localization_score for Nucleus must be finite",
        ),
        ({"n_cells": None}, "n_cells is unset and carries no ProvenanceGap"),
        ({"n_cells": 0}, "n_cells must be >= 1"),
    ],
)
def test_localization_leaf_refuses(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _leaf(**changes)


# --------------------------------------------------------------------------- #
# The real release (skipped where the mirrors are absent)
# --------------------------------------------------------------------------- #
def _data_root() -> Path | None:
    root = os.environ.get("DATA_ROOT")
    if root and (Path(root) / m.RAW_DIR_REL / "si" / m.S1_NAME).exists():
        return Path(root)
    return None


@pytest.mark.data
def test_real_release_counts_and_named_records() -> None:
    data_root = _data_root()
    if data_root is None:
        pytest.skip("raw mirror not mounted")
    si = data_root / m.RAW_DIR_REL / "si"
    s1 = m.read_table_s1(si / m.S1_NAME)
    assert len(s1["A"]) == 4144
    abundance = list(m.abundance_cells(s1))
    assert len(abundance) == m.RELEASED_ABUNDANCE
    assert abundance[0].phenotype.model_dump()["protein_abundance"] == {
        "YAL001C": 0.000499
    }
    assert abundance[0].phenotype.model_dump()["n_replicates"] == {"YAL001C": 362}
    assert sum(1 for _ in m.molecules_cells(s1)) == m.RELEASED_MOLECULES
    s4 = m.read_table_s4(si / m.S4_NAME)
    assert len(s4) == 4108
    assert sum(1 for _ in m.fold_change_cells(s4)) == m.RELEASED_FOLD_CHANGE
    s2 = m.read_table_s2(si / m.S2_NAME)
    assert {label: len(table) for label, table in s2.items()} == {
        "WT1": 2834,
        "WT2": 2978,
        "WT3": 2857,
        "RAP60": 2916,
        "RAP140": 3095,
        "RAP220": 2491,
        "RAP300": 2265,
        "RAP380": 2109,
        "RAP460": 2028,
        "RAP540": 2160,
        "RAP620": 2121,
        "RAP700": 2195,
        "HU80": 3364,
        "HU120": 3484,
        "HU160": 3437,
        "rpd3D_1": 3507,
        "rpd3D_2": 3579,
        "rpd3D_3": 3563,
    }
    first = next(m.localization_cells(s2))
    assert first.orf == "YAL001C" and first.label == "WT1"
    assert first.phenotype.model_dump()["localization_score"]["Nucleus"] == 0.842


@pytest.mark.data
def test_every_sourced_quote_is_verbatim_in_the_pinned_ocr() -> None:
    data_root = _data_root()
    library = None if data_root is None else data_root / "torchcell-library"
    if library is None or not (library / m.CITATION_KEY / m.SI_MD).exists():
        pytest.skip("library mirror not mounted")
    assert len(m.SOURCED_VALUES) == 11
    for sourced in m.SOURCED_VALUES:
        assert audit_sourced_value(sourced, library).passed, sourced.quote


# --------------------------------------------------------------------------- #
# verify_build: the L0-L4 gate of a built store
# --------------------------------------------------------------------------- #
_STORE_COUNTS = {
    "protein_abundance_chong2015": N_ABUNDANCE,
    "protein_molecules_chong2015": N_MOLECULES,
    "protein_fold_change_chong2015": N_FOLD_CHANGE,
    "localization_chong2015": N_LOCALIZATION,
}


def _built_store(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[dict[str, Any]]]:
    """Build one store under its real root name, with the toy release's count."""
    cls = m.STORES[name].dataset_class
    root = tmp_path / "data" / "torchcell" / name
    _raw(root)
    monkeypatch.setattr(cls, "expected_records", _STORE_COUNTS[name])
    cls(root=str(root))
    return root, _records(root)


def _offline(monkeypatch: pytest.MonkeyPatch, genes: set[str]) -> None:
    """No library mirror and no genome on disk: the quote audit and the SGD set."""
    from torchcell.verification import runners
    from torchcell.verification.report import Level, LevelResult

    monkeypatch.setattr(
        m,
        "check_sourced",
        lambda library_root: LevelResult(
            level=Level.L3, name="sourced_quotes_verbatim", passed=True, message="stub"
        ),
    )
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: set(genes))


def _rewrite(root: Path, records: list[dict[str, Any]]) -> None:
    env = lmdb.open(str(root / "processed" / "lmdb"), map_size=int(1e9))
    with env.begin(write=True) as txn:
        for key, _ in list(txn.cursor()):
            txn.delete(key)
        for i, record in enumerate(records):
            txn.put(f"{i}".encode(), pickle.dumps(record))
    env.close()


@pytest.mark.parametrize("name", sorted(_STORE_COUNTS))
def test_verify_build_passes_each_store_and_names_its_rules(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, records = _built_store(name, tmp_path, monkeypatch)
    _offline(monkeypatch, {orf for orf, _ in ORFS})
    report = m.verify_build(str(root), data_root=str(tmp_path))
    assert report.passed, report.summary()
    assert report.dataset_name == name
    assert report.provenance.sha256 == m.STORES[name].raw_sha256
    names = [result.name for result in report.results]
    expected = [
        "structural",
        "count",
        "strain_screen_census",
        "provenance_gaps",
        "stored_values_are_the_released_cells",
        "value_fidelity",
        "genotype_and_environment_are_the_screens",
        "reference_follows_the_store_convention",
        "sourced_quotes_verbatim",
        "gene_containment_sgd",
    ]
    if name == "protein_abundance_chong2015":
        expected.insert(6, "se_nonnegative")
    assert names[2:] == expected[2:]
    by_name = {result.name: result for result in report.results}
    assert by_name["count"].details == {
        "observed": _STORE_COUNTS[name],
        "expected": _STORE_COUNTS[name],
    }
    assert by_name["stored_values_are_the_released_cells"].details == {
        "n_stored": len(records),
        "n_released": len(records),
        "mismatched": [],
    }
    assert by_name["strain_screen_census"].details["n_repeated"] == 0


def test_verify_build_reports_an_unannotated_orf_without_failing_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The genome never gates: a released ORF outside the annotation is a finding."""
    from torchcell.verification.report import FindingClass

    root, _ = _built_store("localization_chong2015", tmp_path, monkeypatch)
    _offline(monkeypatch, {"YAL001C"})
    report = m.verify_build(str(root), data_root=str(tmp_path))
    containment = {r.name: r for r in report.results}["gene_containment_sgd"]
    assert containment.passed is False
    assert containment.finding_class is FindingClass.report
    assert containment.details["outside"] != []
    assert "YAL001C" not in containment.details["outside"]
    assert report.passed


def test_verify_build_refuses_a_root_that_is_none_of_its_stores(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a Chong 2015 store"):
        m.verify_build(str(tmp_path / "proteome_messner2021"), data_root=str(tmp_path))


def test_verify_build_fails_an_altered_dropped_or_misdesigned_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed value, a missing record, a wrong screen design and a wrong reference
    each fail the rule that owns them.
    """
    name = "protein_fold_change_chong2015"
    root, records = _built_store(name, tmp_path, monkeypatch)
    _offline(monkeypatch, {orf for orf, _ in ORFS})

    def failed(changed: list[dict[str, Any]]) -> set[str]:
        _rewrite(root, changed)
        report = m.verify_build(str(root), data_root=str(tmp_path))
        assert not report.passed
        return {r.name for r in report.results if not r.passed}

    altered = pickle.loads(pickle.dumps(records))
    (orf,) = altered[0]["experiment"]["phenotype"]["protein_fold_change"]
    altered[0]["experiment"]["phenotype"]["protein_fold_change"][orf] += 1.0
    assert failed(altered) == {"stored_values_are_the_released_cells"}

    assert failed(records[:-1]) == {"count", "stored_values_are_the_released_cells"}

    misdesigned = pickle.loads(pickle.dumps(records))
    misdesigned[0]["experiment"]["environment"]["duration_hours"] = 99.0
    assert failed(misdesigned) == {"genotype_and_environment_are_the_screens"}

    wrong_reference = pickle.loads(pickle.dumps(records))
    reference = wrong_reference[0]["reference"]["phenotype_reference"]
    reference["protein_fold_change"][orf] = 1.0
    assert failed(wrong_reference) == {"reference_follows_the_store_convention"}

    _rewrite(root, records)
    assert m.verify_build(str(root), data_root=str(tmp_path)).passed


def test_read_store_refuses_a_gap_in_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, records = _built_store("localization_chong2015", tmp_path, monkeypatch)
    env = lmdb.open(str(root / "processed" / "lmdb"), map_size=int(1e9))
    with env.begin(write=True) as txn:
        txn.delete(b"0")
        txn.put(b"extra", pickle.dumps(records[0]))
    env.close()
    with pytest.raises(KeyError, match="record 0 of"):
        m.read_store(str(root))


def test_check_sourced_counts_the_quotes_that_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.verification import sourced
    from torchcell.verification.report import Level, LevelResult

    first = m.SOURCED_VALUES[0]
    monkeypatch.setattr(
        sourced,
        "audit_sourced_value",
        lambda sv, library_root: LevelResult(
            level=Level.L3,
            name="sourced",
            passed=sv is not first,
            message="",
            details={"quote": sv.quote},
        ),
    )
    result = m.check_sourced("/nowhere")
    assert result.passed is False
    assert result.message == "10/11 quotes verbatim in the mirror"
    assert result.details == {"failed": [{"quote": first.quote}]}


def test_the_tagged_allele_is_found_behind_a_sorted_rpd3_deletion() -> None:
    """A genotype sorts its perturbations: for an ORF after YNL330C in an rpd3 screen
    the deletion comes first, and the gate still reads the tagged ORF and the design.
    """
    screen = m.SCREEN_BY_LABEL["rpd3D_1"]
    experiment = {
        "genotype": m.genotype("YPR001W", "CIT3", screen).model_dump(),
        "environment": m.environment(screen).model_dump(),
        "phenotype": m.localization_phenotype(
            "YPR001W", {"Nucleus": 1.0}, "rpd3D_1"
        ).model_dump(),
    }
    names = [p["systematic_gene_name"] for p in experiment["genotype"]["perturbations"]]
    assert names == ["YNL330C", "YPR001W"]
    record = {"experiment": experiment}
    assert m._tagged_orf(record) == "YPR001W"
    assert m.check_screen_design([record]).passed
    # the same strain filed under a wild-type screen carries a deletion it should not
    experiment["phenotype"]["replicate_id"] = "WT1"
    result = m.check_screen_design([record])
    assert result.passed is False
    assert result.details == {"n_bad": 1, "bad": [0]}
