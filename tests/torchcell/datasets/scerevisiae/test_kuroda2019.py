# tests/torchcell/datasets/scerevisiae/test_kuroda2019.py
# [[tests.torchcell.datasets.scerevisiae.test_kuroda2019]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_kuroda2019.py
"""Kuroda 2019 isobutanol tolerance loader: readers, records, references, ledger.

The build tests run the REAL readers on a synthetic Table S2 workbook (written with
openpyxl in the deposited five-block layout) and a synthetic OCR markdown carrying
Tables S1, S3 and S4 under the headers the pinned OCR writes; only the pins and the
deposit-size checks are stood in. The ``data`` tests read the deposited files and pin
the released counts (4,451 rows; 4,833 tolerance factors; 8,902 OD600 cells) and
named records.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    AssayType,
    BarcodedKanMxDeletionPerturbation,
    ConcentrationUnit,
    EukaryoticStrainBackground,
    Genotype,
    MeasurementType,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    StrainEnvironmentResponseExperiment,
    StrainEnvironmentResponseExperimentReference,
)
from torchcell.datasets.scerevisiae import kuroda2019 as k
from torchcell.verification.sourced import ProvenanceGapReason

# --------------------------------------------------------------------------- #
# Synthetic release
# --------------------------------------------------------------------------- #
#: (ORF cell, OD600 at 0%, OD600 at 1.4%) per block; ``YAL001C`` is released twice and
#: ``YMROB4W`` is a name cell that is not a systematic name, as in the deposit.
SENSITIVE = [("YAL001C", 5.0, 0.5), ("YMROB4W", 4.0, 0.4), ("YAL001C", 2.0, 0.0)]
NORMAL = [("YAL002W", 4.0, 2.0)]
TOLERANT = [("YFL034C-A", 2.0, 3.0)]
WILD_TYPE = (6.0, 3.0)
NOT_DETERMINED = [("YAR044W", 0.25, 0.05)]
COUNTS: dict[k.GroupKey, int] = {
    "sensitive": 3,
    "normal": 1,
    "tolerant": 1,
    "wild_type": 1,
    "not_determined": 1,
}


def _sheet_cells() -> dict[tuple[int, int], Any]:
    """The synthetic Table S2 as ``{(row, column): value}``, both 0-based."""
    cells: dict[tuple[int, int], Any] = {(0, 0): "Table S2. synthetic"}
    for block in k.BLOCKS:
        cells[(k.GROUP_ROW, block.label_col)] = block.label
        if block.threshold is not None:
            cells[(k.THRESHOLD_ROW, block.label_col)] = block.threshold
        for offset, header in enumerate(block.headers):
            cells[(k.COLUMN_ROW, block.value_col + offset)] = header
    for key, rows in (
        ("sensitive", SENSITIVE),
        ("normal", NORMAL),
        ("tolerant", TOLERANT),
        ("not_determined", NOT_DETERMINED),
    ):
        block = k.BLOCK_BY_KEY[key]  # type: ignore[index]
        assert block.name_col is not None
        for index, (orf, od_0, od_14) in enumerate(rows):
            row = k.FIRST_DATA_ROW + index
            cells[(row, block.name_col)] = orf
            cells[(row, block.value_col)] = od_0
            cells[(row, block.value_col + 1)] = od_14
            if block.has_factor:
                cells[(row, block.value_col + 2)] = od_14 / od_0
    wild = k.BLOCK_BY_KEY["wild_type"]
    cells[(k.FIRST_DATA_ROW, wild.value_col)] = WILD_TYPE[0]
    cells[(k.FIRST_DATA_ROW, wild.value_col + 1)] = WILD_TYPE[1]
    cells[(k.FIRST_DATA_ROW, wild.value_col + 2)] = WILD_TYPE[1] / WILD_TYPE[0]
    legend_row = k.FIRST_DATA_ROW + len(NOT_DETERMINED) + 1
    cells[(legend_row, k.BLOCK_BY_KEY["not_determined"].label_col)] = k.ND_LEGEND
    return cells


def _write_workbook(
    path: Path,
    edits: dict[tuple[int, int], Any] | None = None,
    sheet: str = k.SHEET_NAME,
) -> Path:
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = sheet
    for (row, column), value in {**_sheet_cells(), **(edits or {})}.items():
        worksheet.cell(row=row + 1, column=column + 1, value=value)
    workbook.save(path)
    return path


S3_ROWS = [
    "| YHR183W | GND1 | 0.040 | 0.057 | 0.309 |",
    "| YDR417C | - | 0.564 | 0.465 | 0.217 |",
]
S4_ROWS = [
    "| YER040W | GLN3 | 0.809 | 0.557 | 0.267 |",
    "| YDR391C | - | 0.402 | 0.317 | 0.408 |",
]
S1_ROWS = [
    "| 0.6 | 0.92 |",
    "| 1.2 | 0.72 |",
    "| 1.4 | 0.38 |",
    "| 1.5 | 0.19 |",
    "| 1.6 | 0.11 |",
    "| Ethanol (%) | Tolerance factors of the wild type BY4741 |",
    "| 8.0 | 0.31 |",
]


def _table(header: str, rows: list[str]) -> list[str]:
    return [header, "| --- |", *rows, ""]


def _markdown(
    s1: list[str] | None = None,
    s3: list[str] | None = None,
    s4: list[str] | None = None,
) -> str:
    lines = [
        "caption of Table S1",
        "",
        *_table(k.S1_HEADER, S1_ROWS if s1 is None else s1),
        "caption of Table S3",
        "",
        *_table(k.S3_HEADER, S3_ROWS if s3 is None else s3),
        "caption of Table S4",
        "",
        *_table(k.S4_HEADER, S4_ROWS if s4 is None else s4),
        "caption of Table S5",
    ]
    return "\n".join(lines)


def _raw(tmp_path: Path, name: str) -> Path:
    """A dataset root whose ``raw/`` holds the synthetic workbook and markdown."""
    raw = tmp_path / name / "raw"
    raw.mkdir(parents=True)
    _write_workbook(raw / k.TABLE_S2.filename)
    (raw / k.SI1_OCR.filename).write_text(_markdown(), encoding="utf-8")
    return tmp_path / name


def _stand_in_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every release rule, with the synthetic block sizes; skip the pins and the
    paper's table sizes (164 and 36 strains), which a synthetic deposit cannot have.
    """
    monkeypatch.setattr(k, "RELEASED_COUNTS", COUNTS)
    monkeypatch.setattr(k, "check_supplement", lambda tables: None)
    monkeypatch.setattr(k, "verify_raw_files", lambda raw_dir, pins: None)


@pytest.fixture
def tolerance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    _stand_in_checks(monkeypatch)
    dataset = k.ToleranceFactorKuroda2019Dataset(root=str(_raw(tmp_path, "tolerance")))
    yield dataset
    dataset.close_lmdb()


@pytest.fixture
def optical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    _stand_in_checks(monkeypatch)
    dataset = k.OpticalDensityKuroda2019Dataset(root=str(_raw(tmp_path, "optical")))
    yield dataset
    dataset.close_lmdb()


def _exp(dataset: Any, idx: int) -> StrainEnvironmentResponseExperiment:
    return StrainEnvironmentResponseExperiment.model_validate(
        dataset[idx]["experiment"]
    )


def _ref(dataset: Any, idx: int) -> StrainEnvironmentResponseExperimentReference:
    return StrainEnvironmentResponseExperimentReference.model_validate(
        dict(dataset[idx]["reference"])
    )


def _perturbations(experiment: StrainEnvironmentResponseExperiment) -> list[Any]:
    assert isinstance(experiment.genotype, Genotype)
    return list(experiment.genotype.perturbations)


def _ledger(dataset: Any) -> dict[str, Any]:
    path = Path(dataset.preprocess_dir) / "dropped_records.json"
    loaded: dict[str, Any] = json.loads(path.read_text())
    return loaded


# --------------------------------------------------------------------------- #
# The tolerance-factor build
# --------------------------------------------------------------------------- #
def test_tolerance_build_stores_one_record_per_released_factor(tolerance: Any) -> None:
    # 6 Table S2 factors (the N.D. row releases none) + 6 of Table S1 + 2 x 3 of
    # Table S3 + 2 x 3 of Table S4.
    assert len(tolerance) == 24
    cells = [k.stored_cell(tolerance[i]) for i in range(len(tolerance))]
    assert cells[0] == (
        "YAL001C",
        "isobutanol_1.4",
        k.SCREEN_INITIAL,
        "Sensitive!6",
        0.1,
    )
    assert cells[2] == (
        "YAL001C",
        "isobutanol_1.4",
        k.SCREEN_INITIAL,
        "Sensitive!8",
        0.0,
    )
    assert cells[5] == (None, "isobutanol_1.4", k.SCREEN_INITIAL, None, 0.5)
    assert cells[6] == (None, "isobutanol_0.6", k.SCREEN_WILD_TYPE, None, 0.92)
    assert cells[11] == (None, "ethanol_8", k.SCREEN_WILD_TYPE, None, 0.31)
    assert cells[12:15] == [
        ("YHR183W", "isobutanol_0.6", k.SCREEN_SENSITIVE, None, 0.040),
        ("YHR183W", "isobutanol_1.2", k.SCREEN_SENSITIVE, None, 0.057),
        ("YHR183W", "ethanol_8", k.SCREEN_SENSITIVE, None, 0.309),
    ]
    assert cells[23] == ("YDR391C", "ethanol_9", k.SCREEN_TOLERANT, None, 0.408)
    assert len(set(cells)) == 24
    assert Counter(cell[2] for cell in cells) == {
        k.SCREEN_INITIAL: 6,
        k.SCREEN_WILD_TYPE: 6,
        k.SCREEN_SENSITIVE: 6,
        k.SCREEN_TOLERANT: 6,
    }
    assert _ledger(tolerance) == {
        "dataset": tolerance.name,
        "source_records": 24,
        "kept_records": 24,
        "dropped_records": 0,
        "unperturbed_records": 0,
        "wild_type_records": 7,
        "held_out": [k.HELD_OUT_NOTE],
    }


def test_tolerance_phenotypes_carry_the_call_and_the_stated_replication(
    tolerance: Any,
) -> None:
    first = _exp(tolerance, 0).phenotype
    assert first.measurement_type == MeasurementType.condition_growth_ratio
    assert first.assay_type == AssayType.liquid_od_growth
    assert (first.category, first.category_label) == (
        ResponseCategory.sensitive,
        "Sensitive",
    )
    assert (first.n_samples, first.sample_unit) == (1, SampleUnit.biological_replicate)
    assert {gap.reason for gap in first.provenance_gaps} == {
        ProvenanceGapReason.not_applicable_single_measurement
    }
    assert first.units == k.TOLERANCE_UNITS
    calls = [_exp(tolerance, i).phenotype.category for i in range(3, 6)]
    assert calls == [ResponseCategory.no_change, ResponseCategory.resistant, None]

    table_s1 = _exp(tolerance, 8).phenotype
    assert table_s1.environment_response == 0.38
    assert (table_s1.n_samples, table_s1.sample_unit) == (None, None)
    assert sorted(table_s1.gapped_fields()) == [
        "environment_response_se",
        "environment_response_uncertainty",
        "n_samples",
    ]
    second = _exp(tolerance, 18).phenotype
    assert second.environment_response == 0.809
    assert (second.n_samples, second.category) == (3, None)
    assert {gap.reason for gap in second.provenance_gaps} == {
        ProvenanceGapReason.not_reported_by_primary
    }


@pytest.mark.parametrize(
    ("screen", "bound", "other"),
    [
        (k.SCREEN_SENSITIVE, "SECOND_SENSITIVE_N", "SECOND_TOLERANT_N"),
        (k.SCREEN_TOLERANT, "SECOND_TOLERANT_N", "SECOND_SENSITIVE_N"),
    ],
)
def test_second_screen_n_samples_comes_from_its_own_tables_sentence(
    screen: str, bound: str, other: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both sentences say n = 3; distinct stand-in values show which one a table reads.
    monkeypatch.setattr(k, bound, getattr(k, bound).model_copy(update={"value": 5}))
    monkeypatch.setattr(k, other, getattr(k, other).model_copy(update={"value": 7}))
    measurement = k.Measurement(
        orf="YER040W",
        common_name="GLN3",
        condition="isobutanol_1.5",
        screen_id=screen,
        replicate_id=None,
        value=0.809,
        group=None,
    )
    assert k.tolerance_phenotype(measurement).n_samples == 5


def test_strains_are_stored_under_the_released_names(tolerance: Any) -> None:
    (placed,) = _perturbations(_exp(tolerance, 0))
    assert isinstance(placed, BarcodedKanMxDeletionPerturbation)
    assert (placed.systematic_gene_name, placed.perturbed_gene_name) == (
        "YAL001C",
        "YAL001C",
    )
    assert (placed.collection, placed.cassette) == ("Euroscarf", "kanMX4")
    assert sorted(placed.gapped_fields()) == ["barcode", "downtag_barcode"]

    (released,) = _perturbations(_exp(tolerance, 1))
    assert isinstance(released, ReleasedIdentifierPerturbation)
    assert released.systematic_gene_name == "YMROB4W"
    assert released.released_kind == ReleasedKind.deletion
    assert (released.cassette, released.strain_id) == ("kanMX4", "BY4741")

    assert _perturbations(_exp(tolerance, 5)) == []  # the BY4741/WT row
    assert _perturbations(_exp(tolerance, 6)) == []  # a Table S1 row

    (named,) = _perturbations(_exp(tolerance, 12))
    assert (named.systematic_gene_name, named.perturbed_gene_name) == (
        "YHR183W",
        "GND1",
    )
    (unnamed,) = _perturbations(_exp(tolerance, 15))
    assert (unnamed.systematic_gene_name, unnamed.perturbed_gene_name) == (
        "YDR417C",
        "YDR417C",
    )


def test_tolerance_reference_is_the_same_strain_without_the_alcohol(
    tolerance: Any,
) -> None:
    references = [_ref(tolerance, i) for i in (0, 6, 23)]
    for reference in references:
        assert reference.phenotype_reference.environment_response == 1.0
        assert (
            reference.phenotype_reference.measurement_type
            == MeasurementType.condition_growth_ratio
        )
        assert reference.environment_reference.perturbations == []
        assert reference.genome_reference.strain == "BY4741"
    background = references[0].genome_reference.background
    assert isinstance(background, EukaryoticStrainBackground)
    assert background.mating_type == "a"
    assert sorted(allele.allele_name for allele in background.alleles) == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]


# --------------------------------------------------------------------------- #
# The OD600 build
# --------------------------------------------------------------------------- #
def test_od_build_stores_both_readings_of_every_row(optical: Any) -> None:
    assert len(optical) == 14  # 7 rows x 2 readings, the N.D. row included
    cells = [k.stored_cell(optical[i]) for i in range(len(optical))]
    assert cells[0] == ("YAL001C", "none", k.SCREEN_INITIAL, "Sensitive!6", 5.0)
    assert cells[1] == (
        "YAL001C",
        "isobutanol_1.4",
        k.SCREEN_INITIAL,
        "Sensitive!6",
        0.5,
    )
    assert cells[10:12] == [
        (None, "none", k.SCREEN_INITIAL, None, 6.0),
        (None, "isobutanol_1.4", k.SCREEN_INITIAL, None, 3.0),
    ]
    assert cells[12:] == [
        ("YAR044W", "none", k.SCREEN_INITIAL, "N.D.!6", 0.25),
        ("YAR044W", "isobutanol_1.4", k.SCREEN_INITIAL, "N.D.!6", 0.05),
    ]
    assert len(set(cells)) == 14
    ledger = _ledger(optical)
    assert (ledger["kept_records"], ledger["dropped_records"]) == (14, 0)
    assert (ledger["unperturbed_records"], ledger["wild_type_records"]) == (1, 2)


def test_od_phenotypes_and_wild_type_references(optical: Any) -> None:
    untreated, treated = _exp(optical, 0).phenotype, _exp(optical, 1).phenotype
    assert untreated.measurement_type == MeasurementType.optical_density
    assert (untreated.category, untreated.category_label) == (None, None)
    assert (treated.category, treated.category_label) == (
        ResponseCategory.sensitive,
        "Sensitive",
    )
    assert (treated.n_samples, treated.units) == (1, k.OD_UNITS)
    not_determined = _exp(optical, 13).phenotype
    assert (not_determined.category, not_determined.category_label) == (
        ResponseCategory.not_determined,
        "N.D.",
    )
    assert _exp(optical, 11).phenotype.category is None  # the wild type has no block

    without, with_alcohol = _ref(optical, 0), _ref(optical, 1)
    assert without.phenotype_reference.environment_response == 6.0
    assert without.environment_reference.perturbations == []
    assert with_alcohol.phenotype_reference.environment_response == 3.0
    (edit,) = with_alcohol.environment_reference.perturbations
    assert isinstance(edit, SmallMoleculePerturbation)
    assert edit.compound.name == resolved_compound("isobutanol").name
    assert with_alcohol.phenotype_reference.units == k.OD_REFERENCE_UNITS


def test_release_fidelity_matches_the_build_and_names_a_changed_cell(
    optical: Any,
) -> None:
    records = [optical[i] for i in range(len(optical))]
    rows = k.read_screen(Path(optical.raw_dir) / k.TABLE_S2.filename)
    released = k.od_measurements(rows)
    result = k.release_fidelity(records, released)
    assert result.passed
    assert result.details == {
        "n_records": 14,
        "n_released": 14,
        "n_missing": 0,
        "n_extra": 0,
    }
    changed = [released[0].model_copy(update={"value": 9.0}), *released[1:]]
    failed = k.release_fidelity(records, changed)
    assert not failed.passed
    assert (failed.details["n_missing"], failed.details["n_extra"]) == (1, 1)
    assert "1 released cells have no record" in failed.message


def test_inline_construction_hooks_are_inert(tolerance: Any, optical: Any) -> None:
    for dataset in (tolerance, optical):
        assert dataset.preprocess_raw("frame") == "frame"
        with pytest.raises(NotImplementedError):
            dataset.create_experiment()
        assert dataset.experiment_class is StrainEnvironmentResponseExperiment
        assert dataset.reference_class is StrainEnvironmentResponseExperimentReference
    assert tolerance.raw_file_names == ["si2.xlsx", "si1.md"]
    assert optical.raw_file_names == ["si2.xlsx"]


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def test_environment_states_the_culture_and_the_one_alcohol() -> None:
    base = k.environment(k.CONDITION_BY_KEY["none"])
    assert base.perturbations == []
    assert base.media.components == SC.components
    assert [value.value for value in base.media.provenance[-2:]] == [
        "SC",
        "Table S8, in-house column",
    ]
    assert base.temperature is not None and base.temperature.value == 30.0
    assert (base.duration_hours, base.aerobicity) == (24.0, None)
    assert base.gapped_fields() == {"aerobicity"}
    assert base.culture_format is not None
    assert (
        base.culture_format.vessel,
        base.culture_format.working_volume_ul,
        base.culture_format.shaking_rpm,
    ) == ("96-well microplates (Falcon 353072)", 200.0, 0.0)
    assert base.pre_culture is not None and base.pre_culture.duration_hours == 24.0

    doses = {}
    for spec in k.CONDITIONS[1:]:
        (edit,) = k.environment(spec).perturbations
        assert isinstance(edit, SmallMoleculePerturbation)
        doses[spec.key] = (
            edit.compound.name,
            edit.concentration.value,
            edit.concentration.unit,
        )
    v_v, bare = ConcentrationUnit.percent_v_v, ConcentrationUnit.percent
    assert doses == {
        "isobutanol_0.6": ("isobutanol", 0.6, v_v),
        "isobutanol_1.2": ("isobutanol", 1.2, v_v),
        "isobutanol_1.4": ("isobutanol", 1.4, v_v),
        "isobutanol_1.5": ("isobutanol", 1.5, v_v),
        "isobutanol_1.6": ("isobutanol", 1.6, v_v),
        "ethanol_8": ("ethanol", 8.0, bare),
        "ethanol_9": ("ethanol", 9.0, bare),
    }
    assert set(k.CONDITION_OF_EDIT.values()) == {spec.key for spec in k.CONDITIONS}


# --------------------------------------------------------------------------- #
# The Table S2 reader
# --------------------------------------------------------------------------- #
def test_reader_parses_every_block_in_order(tmp_path: Path) -> None:
    rows = k.read_screen(_write_workbook(tmp_path / "s2.xlsx"))
    k.check_screen(rows, COUNTS)
    assert [(row.group, row.excel_row, row.orf) for row in rows] == [
        ("sensitive", 6, "YAL001C"),
        ("sensitive", 7, "YMROB4W"),
        ("sensitive", 8, "YAL001C"),
        ("normal", 6, "YAL002W"),
        ("tolerant", 6, "YFL034C-A"),
        ("wild_type", 6, None),
        ("not_determined", 6, "YAR044W"),
    ]
    assert (rows[4].od_0, rows[4].od_14, rows[4].tolerance_factor) == (2.0, 3.0, 1.5)
    assert rows[6].tolerance_factor is None
    assert [row.replicate_id for row in rows[4:]] == ["Tolerant!6", None, "N.D.!6"]
    assert k.wild_type_row(rows) == rows[5]
    with pytest.raises(RuntimeError, match="0 BY4741/WT rows"):
        k.wild_type_row(rows[:5])


@pytest.mark.parametrize(
    ("edits", "sheet", "message"),
    [
        ({}, "Sheet1", "sheets are"),
        ({(k.GROUP_ROW, 0): "Sensitve"}, k.SHEET_NAME, "Sensitive header"),
        ({(k.COLUMN_ROW, 21): "1.5% Isobutanol"}, k.SHEET_NAME, "N.D. header"),
        ({(k.FIRST_DATA_ROW, 1): "n/a"}, k.SHEET_NAME, "is not a number"),
        ({(k.FIRST_DATA_ROW, 2): True}, k.SHEET_NAME, "is not a number"),
        ({(k.FIRST_DATA_ROW + 4, 6): 1.0}, k.SHEET_NAME, "a reading with no name"),
        ({(k.FIRST_DATA_ROW, 5): 17}, k.SHEET_NAME, "is not text"),
    ],
)
def test_reader_refuses_what_the_release_does_not_write(
    tmp_path: Path, edits: dict[tuple[int, int], Any], sheet: str, message: str
) -> None:
    path = _write_workbook(tmp_path / "s2.xlsx", edits, sheet)
    with pytest.raises(RuntimeError, match=message):
        k.read_screen(path)


def _screen_row(**changes: Any) -> k.ScreenRow:
    base = {
        "group": "normal",
        "excel_row": 6,
        "orf": "YAL002W",
        "od_0": 4.0,
        "od_14": 2.0,
        "tolerance_factor": 0.5,
    }
    return k.ScreenRow.model_validate({**base, **changes})


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (_screen_row(group="sensitive"), "outside its block"),
        (_screen_row(group="tolerant"), "outside its block"),
        (_screen_row(od_14=0.4, tolerance_factor=0.1), "outside its block"),
        (_screen_row(tolerance_factor=0.6), "factor is not"),
        (_screen_row(group="not_determined", tolerance_factor=None), "N.D. with OD600"),
    ],
)
def test_check_screen_holds_each_block_to_its_rule(
    row: k.ScreenRow, message: str
) -> None:
    counts: dict[k.GroupKey, int] = {row.group: 1}
    with pytest.raises(RuntimeError, match=message):
        k.check_screen([row], counts)
    with pytest.raises(RuntimeError, match="block sizes"):
        k.check_screen([row])


# --------------------------------------------------------------------------- #
# The supplemental-table reader (OCR markdown)
# --------------------------------------------------------------------------- #
def test_supplement_reader_parses_the_three_tables(tmp_path: Path) -> None:
    path = tmp_path / "si1.md"
    path.write_text(_markdown(), encoding="utf-8")
    tables = k.read_supplement(path)
    assert [(w.compound, w.percent, w.tolerance_factor) for w in tables.wild_type] == [
        ("isobutanol", 0.6, 0.92),
        ("isobutanol", 1.2, 0.72),
        ("isobutanol", 1.4, 0.38),
        ("isobutanol", 1.5, 0.19),
        ("isobutanol", 1.6, 0.11),
        ("ethanol", 8.0, 0.31),
    ]
    assert tables.sensitive[1] == k.SecondScreenRow(
        systematic_name="YDR417C", common_name="-", factors=(0.564, 0.465, 0.217)
    )
    assert tables.tolerant[0].factors == (0.809, 0.557, 0.267)
    assert (
        k.n_hypersensitive(tables.sensitive),
        k.n_hypertolerant(tables.tolerant),
    ) == (1, 2)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_markdown().replace(k.S3_HEADER, "| Systematic name |"), "0 tables"),
        (_markdown(s4=["| YER040W | GLN3 | 0.809 | 0.557 |"]), "a row of 4 cells"),
        (
            _markdown(s3=["| YHR183W | GND1 | 0.040 | O.057 | 0.309 |"]),
            "printed decimal",
        ),
        (_markdown(s1=["| 0.6 | 0.92 | 1 |"]), "a row of 3 cells"),
    ],
)
def test_supplement_reader_refuses_a_table_the_ocr_did_not_write(
    tmp_path: Path, text: str, message: str
) -> None:
    path = tmp_path / "si1.md"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RuntimeError, match=message):
        k.read_supplement(path)


def _paper_sized_tables() -> k.SupplementTables:
    """Tables with the paper's shape: 164 ascending rows of which 46 are hypersensitive,
    36 descending rows of which 6 are hypertolerant, and Table S1 as printed.
    """
    sensitive = [
        k.SecondScreenRow(
            systematic_name=f"YAL{i:03d}W",
            common_name="-",
            factors=(0.1 if i < 46 else 0.6 + i / 1000, 0.5, 0.2),
        )
        for i in range(164)
    ]
    tolerant = [
        k.SecondScreenRow(
            systematic_name=f"YBR{i:03d}W",
            common_name="-",
            factors=(0.9 - i / 100 if i < 6 else 0.4 - i / 1000, 0.3, 0.2),
        )
        for i in range(36)
    ]
    wild_type = [
        k.WildTypeRow(compound="isobutanol", percent=0.6, tolerance_factor=0.92),
        k.WildTypeRow(compound="isobutanol", percent=1.2, tolerance_factor=0.72),
        k.WildTypeRow(compound="isobutanol", percent=1.4, tolerance_factor=0.38),
        k.WildTypeRow(compound="isobutanol", percent=1.5, tolerance_factor=0.19),
        k.WildTypeRow(compound="isobutanol", percent=1.6, tolerance_factor=0.11),
        k.WildTypeRow(compound="ethanol", percent=8.0, tolerance_factor=0.31),
    ]
    return k.SupplementTables(
        wild_type=wild_type, sensitive=sensitive, tolerant=tolerant
    )


def test_check_supplement_holds_the_ocr_to_the_papers_counts() -> None:
    tables = _paper_sized_tables()
    k.check_supplement(tables)

    short = tables.model_copy(update={"sensitive": tables.sensitive[:-1]})
    with pytest.raises(RuntimeError, match=r"Table S3 rows': \(163, 164\)"):
        k.check_supplement(short)
    unsorted = tables.model_copy(update={"tolerant": tables.tolerant[::-1]})
    with pytest.raises(RuntimeError, match="Table S4 descending"):
        k.check_supplement(unsorted)
    misread = tables.model_copy(
        update={
            "wild_type": [
                row.model_copy(update={"tolerance_factor": 0.88})
                if row.percent == 1.4
                else row
                for row in tables.wild_type
            ]
        }
    )
    with pytest.raises(RuntimeError, match="OCR 0.88, the Methods say 0.38"):
        k.check_supplement(misread)
    with pytest.raises(RuntimeError, match="Table S1 doses"):
        k.check_supplement(
            tables.model_copy(update={"wild_type": tables.wild_type[:5]})
        )


# --------------------------------------------------------------------------- #
# Linking the pinned sources
# --------------------------------------------------------------------------- #
def _deposit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic ``DATA_ROOT`` with both mirrors, their pins and the raw manifest."""
    data_root = tmp_path / "data_root"
    workbook = _write_workbook(tmp_path / "s2.xlsx").read_bytes()
    markdown = _markdown().encode("utf-8")
    pins = {}
    for raw, payload in ((k.TABLE_S2, workbook), (k.SI1_OCR, markdown)):
        path = data_root / raw.mirror_rel
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
        pins[raw.filename] = raw.model_copy(
            update={
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
            }
        )
    monkeypatch.setattr(k, "TABLE_S2", pins[k.TABLE_S2.filename])
    monkeypatch.setattr(k, "SI1_OCR", pins[k.SI1_OCR.filename])
    manifest = {
        "files": [
            {"path": "si/si1.pdf", "sha256": "0" * 64},
            {"path": "si/si2.xlsx", "sha256": pins["si2.xlsx"].sha256},
        ]
    }
    (data_root / k.RAW_DIR_REL / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    return data_root


def test_download_links_both_sources_and_builds_from_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = _deposit(tmp_path, monkeypatch)
    monkeypatch.setattr(k, "RELEASED_COUNTS", COUNTS)
    monkeypatch.setattr(k, "check_supplement", lambda tables: None)
    dataset = k.ToleranceFactorKuroda2019Dataset(root=str(tmp_path / "built"))
    try:
        assert len(dataset) == 24
        raw = Path(dataset.raw_dir)
        assert (raw / "si2.xlsx").resolve() == data_root / k.TABLE_S2.mirror_rel
        assert (raw / "si1.md").resolve() == data_root / k.SI1_OCR.mirror_rel
    finally:
        dataset.close_lmdb()
    optical = k.OpticalDensityKuroda2019Dataset(root=str(tmp_path / "built_od"))
    try:
        assert len(optical) == 14
        assert sorted(p.name for p in Path(optical.raw_dir).iterdir()) == ["si2.xlsx"]
    finally:
        optical.close_lmdb()


def test_link_sources_refuses_a_bad_manifest_and_a_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = _deposit(tmp_path, monkeypatch)
    raw_dir = str(tmp_path / "raw")
    with pytest.raises(KeyError, match="si/si9.xlsx is not in the raw-mirror manifest"):
        k.manifest_sha256(str(data_root), "si/si9.xlsx")

    (data_root / k.SI1_OCR.mirror_rel).unlink()
    with pytest.raises(RuntimeError, match="required source missing"):
        k.link_sources(raw_dir, (k.SI1_OCR,))

    manifest = data_root / k.RAW_DIR_REL / "manifest.json"
    manifest.write_text(
        json.dumps({"files": [{"path": "si/si2.xlsx", "sha256": "1" * 64}]})
    )
    with pytest.raises(ManifestPinMismatchError):
        k.link_sources(raw_dir, (k.TABLE_S2,))


# --------------------------------------------------------------------------- #
# Sourcing audits (``--data``; skip when the mirrors are absent)
# --------------------------------------------------------------------------- #
def _data_root() -> Path | None:
    root = os.environ.get("DATA_ROOT")
    return None if root is None else Path(root)


def _mirrors_present() -> bool:
    root = _data_root()
    return root is not None and all(
        (root / raw.mirror_rel).exists() for raw in (k.TABLE_S2, k.SI1_OCR)
    )


@pytest.mark.data
@pytest.mark.skipif(not _mirrors_present(), reason="mirrors not present")
def test_every_sourced_value_is_a_verbatim_quote_in_its_pinned_mirror() -> None:
    root = _data_root()
    assert root is not None
    assert len(k.SOURCED_VALUES) == 27
    for value in k.SOURCED_VALUES:
        payload = value.source_path(root / "torchcell-library").read_bytes()
        assert hashlib.sha256(payload).hexdigest() == value.provenance.sha256
        assert value.quote in payload.decode("utf-8"), value.value


@pytest.mark.data
@pytest.mark.skipif(not _mirrors_present(), reason="mirrors not present")
def test_the_deposited_release_reads_and_reproduces_the_papers_counts() -> None:
    root = _data_root()
    assert root is not None
    for raw in (k.TABLE_S2, k.SI1_OCR):
        payload = (root / raw.mirror_rel).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == raw.sha256
        assert len(payload) == raw.bytes
    assert k.manifest_sha256(str(root), "si/si2.xlsx") == k.TABLE_S2.sha256

    rows = k.read_screen(root / k.TABLE_S2.mirror_rel)
    k.check_screen(rows)
    assert len(rows) == 4451
    assert Counter(row.group for row in rows) == k.RELEASED_COUNTS
    wild = k.wild_type_row(rows)
    assert (wild.od_0, wild.od_14, wild.tolerance_factor) == (
        6.2629,
        2.3555,
        0.3761037219179613,
    )
    assert rows[0] == k.ScreenRow(
        group="sensitive",
        excel_row=6,
        orf="YBR010W",
        od_0=5.1462754323,
        od_14=1.0275796847999998,
        tolerance_factor=0.19967444384156263,
    )
    strains = [row.orf for row in rows if row.orf is not None]
    assert len(strains) == 4450
    assert sum(not k.SYSTEMATIC_RE.match(orf) for orf in strains) == 26
    assert sum(n == 2 for n in Counter(strains).values()) == 45
    assert len(set(strains)) == 4405

    tables = k.read_supplement(root / k.SI1_OCR.mirror_rel)
    k.check_supplement(tables)
    assert tables.sensitive[0] == k.SecondScreenRow(
        systematic_name="YHR183W", common_name="GND1", factors=(0.040, 0.057, 0.309)
    )
    assert tables.tolerant[0] == k.SecondScreenRow(
        systematic_name="YER040W", common_name="GLN3", factors=(0.809, 0.557, 0.267)
    )
    factors = k.tolerance_measurements(rows, tables)
    readings = k.od_measurements(rows)
    assert (len(factors), len(readings)) == (4833, 8902)
    assert Counter(m.screen_id for m in factors) == {
        k.SCREEN_INITIAL: 4227,
        k.SCREEN_WILD_TYPE: 6,
        k.SCREEN_SENSITIVE: 492,
        k.SCREEN_TOLERANT: 108,
    }
    for released in (factors, readings):
        keys = {(m.orf, m.condition, m.screen_id, m.replicate_id) for m in released}
        assert len(keys) == len(released)


_TABLE_S6 = f"{k.LIBRARY_DIR_REL}/si/si3.xlsx"


def _table_s6_present() -> bool:
    root = _data_root()
    return root is not None and (root / _TABLE_S6).exists()


@pytest.mark.data
@pytest.mark.skipif(not _table_s6_present(), reason="Table S6 not present")
def test_held_out_table_s6_is_counted_from_the_deposit() -> None:
    # HELD_OUT_NOTE states 8 replicate samples x 6,532 genes: two FPKM replicate
    # columns per strain and condition, one row per gene.
    root = _data_root()
    assert root is not None
    workbook = openpyxl.load_workbook(root / _TABLE_S6, read_only=True, data_only=True)
    rows = list(workbook.worksheets[0].iter_rows(values_only=True))
    workbook.close()
    assert rows[4][4:20] == ("Rep1", "Rep2", "mean", None) * 4
    genes = [row for row in rows[5:] if row[0] is not None]
    replicate_columns = (4, 5, 8, 9, 12, 13, 16, 17)
    assert len({row[0] for row in genes}) == len(genes) == 6532
    assert all(
        isinstance(row[i], int | float) for row in genes for i in replicate_columns
    )
    assert len(replicate_columns) == k.HELD_OUT_RNASEQ_SAMPLES
    assert "8 samples" in k.HELD_OUT_NOTE and "x 6,532 genes" in k.HELD_OUT_NOTE


# --------------------------------------------------------------------------- #
# The registered verification entries, run on the synthetic stores
# --------------------------------------------------------------------------- #
def _verify_entry(
    name: str, root: Path, count: int, monkeypatch: pytest.MonkeyPatch, **changes: Any
) -> Any:
    """Run the registered entry ``name`` over the synthetic store at ``root``.

    The entry keeps every declaration it registers (the baseline branch, the
    unperturbed count); only the store location and the synthetic record count stand
    in, plus ``changes``. The host is a stand-in universe with no resolver: the genome
    rules are findings and are not what this checks.
    """
    from torchcell.verification import runners

    spec = {
        **runners.ENVIRONMENT_RESPONSE_DATASETS[name],
        "root": root.name,
        "expected_count": count,
        **changes,
    }
    monkeypatch.setitem(runners.ENVIRONMENT_RESPONSE_DATASETS, name, spec)
    monkeypatch.setattr(
        runners,
        "_host_for_dataset",
        lambda *args: runners._Host(
            universe={"YAL001C", "YAL002W"}, resolve_gene_name=None, label="stand-in"
        ),
    )
    report = runners.verify_environment_response_entry(name, str(root.parent))
    return {result.name: result for result in report.results}


def test_registered_tolerance_entry_runs_the_ratio_reference_branch(
    tolerance: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tolerance factor is 1.0 at its control, so the entry declares
    ``reference_unit_scaled`` and the runner has to pass it through: without it the
    zero-reference rule runs and refuses all 24 references.
    """
    name = "tolerance_factor_kuroda2019"
    tolerance.close_lmdb()
    root = tmp_path / "tolerance"
    by_name = _verify_entry(name, root, 24, monkeypatch)
    assert by_name["reference_zero"].details["rule"] == "ratio_reference"
    assert by_name["reference_zero"].passed
    assert by_name["environment_perturbed"].passed
    assert by_name["pair_uniqueness"].passed
    assert by_name["count"].passed
    centered = _verify_entry(name, root, 24, monkeypatch, reference_unit_scaled=False)
    assert centered["reference_zero"].details["rule"] == "numeric_zero"
    assert not centered["reference_zero"].passed


def test_registered_od_entry_runs_the_absolute_reference_branch(
    optical: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OD600 is an absolute readout whose 0% isobutanol cell is a measured base
    condition: 7 of the 14 synthetic records carry no environmental edit.
    """
    name = "optical_density_kuroda2019"
    optical.close_lmdb()
    root = tmp_path / "optical"
    by_name = _verify_entry(name, root, 14, monkeypatch, expected_unperturbed=7)
    assert by_name["reference_zero"].details["rule"] == "absolute_reference"
    assert by_name["reference_zero"].passed
    assert by_name["environment_perturbed"].details["expected_unperturbed"] == 7
    assert by_name["environment_perturbed"].passed
    assert by_name["pair_uniqueness"].passed
    # the registered count is the release's, which the synthetic store does not have
    registered = _verify_entry(name, root, 14, monkeypatch, expected_unperturbed=4451)
    assert not registered["environment_perturbed"].passed
