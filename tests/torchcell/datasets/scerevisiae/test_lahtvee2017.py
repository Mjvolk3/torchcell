# tests/torchcell/datasets/scerevisiae/test_lahtvee2017.py
# [[tests.torchcell.datasets.scerevisiae.test_lahtvee2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_lahtvee2017.py
"""Lahtvee 2017: the Table S3 proteome store and the Table S5 turnover store.

Fixtures: two synthetic workbooks written with openpyxl in the released layout (title
row, blank row, header, the Table S3 unit row, data). Table S3 has five data rows over
four gene ids: a fully quantified gene, a gene with ``NA`` cells, a gene released on two
identical rows, and a gene that is ``NA`` in all ten conditions. Table S5 has three
proteins, one with the release's ``XXX`` gene id. The stores are real scratch builds
through ``process()``; only the pinned-count checks are stubbed, since the synthetic
sheets are not the release. The ``data`` tests read the pinned mirror files.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openpyxl
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    DeletionPerturbation,
    Genotype,
    MediaComponentRole,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinTurnoverExperiment,
    ProteinTurnoverExperimentReference,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import lahtvee2017 as m
from torchcell.literature.manifest import ArtifactRecord, Manifest

NA = m.RELEASE_MISSING
CONTRASTS = [f"contrast {i}" for i in range(m.S3_N_CONTRASTS)]


def _s3_row(gene: str, abundance: list[Any], n_tests: int = 9) -> list[Any]:
    """One Table S3 row: ten abundance cells, nine fold changes, ``n_tests`` p-values."""
    fold_change = [0.01 * (i + 1) for i in range(9)]
    p_value = [0.5 if i < n_tests else NA for i in range(9)]
    return [gene, *abundance, *fold_change, *p_value]


FULL = [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0]
PARTIAL = [NA, 11.0, NA, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, NA]
REPEATED = [5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5, 14.5]
S3_DATA: list[list[Any]] = [
    _s3_row("YAL003W", FULL),
    _s3_row("YBR010W", PARTIAL, n_tests=4),
    _s3_row("YKR059W", REPEATED),
    _s3_row("YKR059W", REPEATED),
    ["YDR001C", *[NA] * 10, *[NA] * 9, *[NA] * 9],
]


def _write_s3(path: Path, data: list[list[Any]], **changes: Any) -> Path:
    """A workbook in Table S3's layout; ``changes`` overwrite one layout element."""
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = changes.get("sheet", m.S3_SHEET)
    sheet.append([changes.get("title", m.S3_TITLE_PREFIX + " under ten conditions.")])
    sheet.append([])
    sheet.append(
        changes.get("header", [m.S3_ID_HEADER, *m.CONDITION_COLUMNS, *CONTRASTS * 2])
    )
    units: list[Any] = [None] * m.S3_N_COLUMNS
    units[1] = changes.get("unit", m.S3_UNIT)
    units[m.S3_FOLD_CHANGE_START] = m.S3_FOLD_CHANGE_LABEL
    units[m.S3_P_VALUE_START] = m.S3_P_VALUE_LABEL
    sheet.append(units)
    for row in data:
        sheet.append(row)
    book.save(path)
    return path


S5_DATA: list[list[Any]] = [
    ["P37303", 2.25, 0.008, "GLY1", "Bios", "YEL046C", 1.125, 9.5],
    ["Q03533", 1.5, 0.002, "XXX", "NC", "XXX", 0.75, 2.75],
    ["P00447", 0.0125, 0.0025, "SOD2", "Bios", "YHR008C", 0.005, 0.02],
]


def _write_s5(path: Path, data: list[list[Any]], **changes: Any) -> Path:
    """A workbook in Table S5's layout."""
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = m.S5_SHEET
    sheet.append([changes.get("title", m.S5_TITLE_PREFIX + " based on 18 time-points")])
    sheet.append([])
    sheet.append(changes.get("header", [*m.S5_HEADER, None, None]))
    for row in data:
        sheet.append([*row, None, None])
    book.save(path)
    return path


def _build_proteome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: list[list[Any]]
) -> Any:
    root = tmp_path / "proteome"
    (root / "raw").mkdir(parents=True)
    _write_s3(root / "raw" / m.TABLE_S3.filename, data)
    monkeypatch.setattr(m, "check_table_s3", lambda ledger: None)
    monkeypatch.setattr(m, "verify_raw_files", lambda raw_dir, pins: None)
    return m.ProteomeLahtvee2017Dataset(root=str(root))


@pytest.fixture
def proteome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    dataset = _build_proteome(tmp_path, monkeypatch, S3_DATA)
    yield dataset
    dataset.close_lmdb()


@pytest.fixture
def turnover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    root = tmp_path / "turnover"
    (root / "raw").mkdir(parents=True)
    _write_s5(root / "raw" / m.TABLE_S5.filename, S5_DATA)
    monkeypatch.setattr(m, "check_table_s5", lambda rows: None)
    monkeypatch.setattr(m, "verify_raw_files", lambda raw_dir, pins: None)
    dataset = m.ProteinTurnoverLahtvee2017Dataset(root=str(root))
    yield dataset
    dataset.close_lmdb()


def _abundance(dataset: Any, idx: int) -> ProteinAbundanceExperiment:
    return ProteinAbundanceExperiment.model_validate(dataset[idx]["experiment"])


# --------------------------------------------------------------------------- #
# The proteome store
# --------------------------------------------------------------------------- #
def test_one_record_per_condition_with_the_released_values(proteome: Any) -> None:
    assert len(proteome) == 10
    assert proteome.organism.value == "scerevisiae"
    profiles = [_abundance(proteome, i).phenotype.protein_abundance for i in range(10)]
    assert profiles[0] == {"YAL003W": 100.0, "YKR059W": 5.5}
    assert profiles[1] == {"YAL003W": 110.0, "YBR010W": 11.0, "YKR059W": 6.5}
    assert profiles[9] == {"YAL003W": 190.0, "YKR059W": 14.5}
    assert [len(p) for p in profiles] == [2, 3, 2, 3, 3, 3, 3, 3, 3, 2]
    assert all("YDR001C" not in p for p in profiles)
    phenotype = _abundance(proteome, 1).phenotype
    assert phenotype.n_replicates == {"YAL003W": 3, "YBR010W": 3, "YKR059W": 3}
    assert phenotype.protein_abundance_se is None
    assert phenotype.measurement_type == m.PROTEOME_MEASUREMENT_TYPE
    (gap,) = phenotype.provenance_gaps
    assert gap.field == "protein_abundance_se"
    assert gap.looked_in is not None and gap.looked_in.sha256 == m.TABLE_S3.sha256


def test_every_record_is_the_wild_type_in_its_chemostat(proteome: Any) -> None:
    stressors: list[tuple[str, float | None, ConcentrationUnit | None] | None] = []
    temperatures: list[float] = []
    for idx in range(10):
        experiment = _abundance(proteome, idx)
        assert isinstance(experiment.genotype, Genotype)
        assert experiment.genotype.perturbations == []
        env = experiment.environment
        assert env.dilution_rate_per_hour == 0.1
        assert env.aerobicity == "aerobic"
        assert env.media.name == m.LAHTVEE_MINERAL.name
        assert env.temperature is not None
        temperatures.append(env.temperature.value)
        if not env.perturbations:
            stressors.append(None)
            continue
        (added,) = env.perturbations
        assert isinstance(added, SmallMoleculePerturbation)
        dose = added.concentration
        stressors.append((added.compound.name, dose.value, dose.unit))
    assert temperatures == [30.0] * 7 + [33.0, 36.0, 38.0]
    assert stressors == [
        None,
        ("ethanol", 20.0, ConcentrationUnit.g_per_l),
        ("ethanol", 40.0, ConcentrationUnit.g_per_l),
        ("ethanol", 60.0, ConcentrationUnit.g_per_l),
        ("sodium chloride", 0.2, ConcentrationUnit.molar),
        ("sodium chloride", 0.4, ConcentrationUnit.molar),
        ("sodium chloride", 0.6, ConcentrationUnit.molar),
        None,
        None,
        None,
    ]


def test_the_reference_is_the_ref_column_on_the_cenpk_assembly(proteome: Any) -> None:
    for idx in (0, 4, 9):
        reference = ProteinAbundanceExperimentReference.model_validate(
            dict(proteome[idx]["reference"])
        )
        assert reference.phenotype_reference.protein_abundance == {
            "YAL003W": 100.0,
            "YKR059W": 5.5,
        }
        genome = reference.genome_reference
        assert genome.strain == "CEN.PK113-7D"
        assert genome.assembly_set == "scerevisiae_CENPK113-7D_ASM257140v2"
        assert genome.assembly_accession == "GCA_002571405.2"
        assert reference.environment_reference.perturbations == []
        assert reference.environment_reference.temperature is not None
        assert reference.environment_reference.temperature.value == 30.0
    publication = proteome[0]["publication"]
    assert publication["pubmed_id"] == "28365149"
    assert publication["doi"] == "10.1016/j.cels.2017.03.003"


def test_the_ledger_counts_every_released_cell(proteome: Any) -> None:
    path = Path(proteome.preprocess_dir) / "lahtvee2017_proteome_ledger.json"
    ledger = m.ProteomeLedger.model_validate_json(path.read_text())
    assert ledger.n_release_rows == 5
    assert ledger.n_gene_ids == 4
    assert ledger.repeated_rows == [m.RepeatedRow(gene_id="YKR059W", sheet_rows=[7, 8])]
    assert ledger.n_rows_without_abundance == 1
    assert ledger.n_numeric_abundance_cells == 37
    assert ledger.n_missing_abundance_cells == 13
    assert ledger.n_stored_values == 27
    assert ledger.n_values_per_condition["REF"] == 2
    assert ledger.n_values_per_condition["Temp 36C"] == 3
    assert ledger.n_records == 10
    fold_change, p_value = ledger.columns_not_stored
    assert (fold_change.block, fold_change.n_numeric_cells) == ("log2 Fold Change", 36)
    assert (p_value.block, p_value.n_numeric_cells) == ("adjusted p-value", 31)
    assert "-log10(condition / REF)" in fold_change.reason


def test_a_repeated_gene_id_with_different_cells_stops_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = [*REPEATED[:9], 99.0]
    data = [*S3_DATA[:3], _s3_row("YKR059W", changed)]
    with pytest.raises(RuntimeError, match="'YKR059W' on rows 7 and 8"):
        _build_proteome(tmp_path, monkeypatch, data)


def test_the_pinned_table_s3_counts_are_held(tmp_path: Path) -> None:
    rows = m.read_table_s3(_write_s3(tmp_path / "s3.xlsx", S3_DATA))
    ledger = m.proteome_ledger(rows)
    with pytest.raises(RuntimeError, match=r"Table S3 counts \(5, 4, 37, 27, 36, 31\)"):
        m.check_table_s3(ledger)
    released = ledger.model_copy(
        update={
            "n_release_rows": 2141,
            "n_gene_ids": 2139,
            "n_numeric_abundance_cells": 17802,
            "n_stored_values": 17782,
            "columns_not_stored": [
                ledger.columns_not_stored[0].model_copy(
                    update={"n_numeric_cells": 15693}
                ),
                ledger.columns_not_stored[1].model_copy(
                    update={"n_numeric_cells": 14376}
                ),
            ],
        }
    )
    m.check_table_s3(released)


def test_two_columns_with_one_environment_are_refused() -> None:
    reference = m.environment(m.CONDITIONS[0])
    with pytest.raises(RuntimeError, match="'b' and 'a' serialize to one environment"):
        m.check_environments_distinct({"a": reference, "b": reference})
    environments = {spec.column: m.environment(spec) for spec in m.CONDITIONS}
    m.check_environments_distinct(environments)
    assert len(environments) == 10


# --------------------------------------------------------------------------- #
# Reading Table S3
# --------------------------------------------------------------------------- #
def test_table_s3_reader_keeps_na_as_absent_and_counts_the_other_blocks(
    tmp_path: Path,
) -> None:
    rows = m.read_table_s3(_write_s3(tmp_path / "s3.xlsx", S3_DATA))
    assert [row.sheet_row for row in rows] == [5, 6, 7, 8, 9]
    assert rows[1].gene_id == "YBR010W"
    assert rows[1].abundance["REF"] is None
    assert rows[1].abundance["EtOH  20g/L"] == 11.0
    assert rows[1].abundance["Temp 38C"] is None
    assert (rows[1].n_fold_change_cells, rows[1].n_p_value_cells) == (9, 4)
    assert (rows[4].n_fold_change_cells, rows[4].n_p_value_cells) == (0, 0)
    assert set(rows[4].abundance.values()) == {None}


@pytest.mark.parametrize(
    ("changes", "data", "message"),
    [
        ({"sheet": "Sheet1"}, S3_DATA, "has no sheet 'SI_Table3'"),
        ({"title": "Table S2. Transcripts"}, S3_DATA, "Table S3 title reads"),
        (
            {"header": ["Gene", *m.CONDITION_COLUMNS, *CONTRASTS * 2]},
            S3_DATA,
            "Table S3 header reads",
        ),
        ({"unit": "copies per cell"}, S3_DATA, "Table S3 block labels read"),
        (
            {},
            [_s3_row("YAL003W", ["n.d.", *FULL[1:]])],
            "row 5: unexpected cell 'n.d.'",
        ),
        ({}, [_s3_row("YAL003W", [None, *FULL[1:]])], "row 5: unexpected cell None"),
        ({}, [_s3_row("YAL003W", [True, *FULL[1:]])], "row 5: unexpected cell True"),
        ({}, [[7, *FULL, *[0.1] * 18]], "Table S3 row 5"),
        ({}, [["YAL003W", *FULL, *[0.1] * 17]], "Table S3 row 5"),
    ],
)
def test_table_s3_reader_refuses_another_layout(
    tmp_path: Path, changes: dict[str, Any], data: list[list[Any]], message: str
) -> None:
    path = _write_s3(tmp_path / "s3.xlsx", data, **changes)
    with pytest.raises(m.SheetLayoutError, match=message):
        m.read_table_s3(path)


# --------------------------------------------------------------------------- #
# The turnover store
# --------------------------------------------------------------------------- #
def test_the_turnover_record_holds_every_rate_with_its_bounds(turnover: Any) -> None:
    assert len(turnover) == 1
    experiment = ProteinTurnoverExperiment.model_validate(turnover[0]["experiment"])
    phenotype = experiment.phenotype
    assert phenotype.degradation_rate == {
        "P37303": 2.25,
        "Q03533": 1.5,
        "P00447": 0.0125,
    }
    assert phenotype.degradation_rate_lower == {
        "P37303": 1.125,
        "Q03533": 0.75,
        "P00447": 0.005,
    }
    assert phenotype.degradation_rate_upper == {
        "P37303": 9.5,
        "Q03533": 2.75,
        "P00447": 0.02,
    }
    assert phenotype.confidence_level == 0.95
    assert phenotype.interval_method == m.TURNOVER_INTERVAL_METHOD
    assert phenotype.n_replicates == {"P37303": 2, "Q03533": 2, "P00447": 2}
    assert phenotype.measurement_type == m.TURNOVER_MEASUREMENT_TYPE
    assert phenotype.half_life is None


def test_the_turnover_strain_is_the_lys1_deletion_on_heavy_lysine(
    turnover: Any,
) -> None:
    experiment = ProteinTurnoverExperiment.model_validate(turnover[0]["experiment"])
    assert isinstance(experiment.genotype, Genotype)
    (deletion,) = experiment.genotype.perturbations
    assert isinstance(deletion, DeletionPerturbation)
    assert deletion.systematic_gene_name == "YIR034C"
    assert deletion.perturbed_gene_name == "LYS1"
    assert deletion.identifier_mapping is not None
    assert deletion.identifier_mapping.source_identifier == "LYS1"
    assert deletion.identifier_mapping.route == "gene_symbol"
    env = experiment.environment
    assert env.dilution_rate_per_hour == 0.1
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.perturbations == []
    lysine = env.media.components[-1]
    assert lysine.compound.name == "L-lysine-13C6,15N2"
    assert [value.quote for value in lysine.provenance][-1] == (
        "| L-LYSINE:2HCL (13C6, 99%; 15N2, 99%) | Cambridge Isotope Laboratories | "
        "CNLM-291-H-PK |"
    )
    assert lysine.role is MediaComponentRole.amino_acid
    assert lysine.concentration is not None
    assert (lysine.concentration.value, lysine.concentration.unit) == (
        0.22,
        ConcentrationUnit.g_per_l,
    )
    assert len(env.media.components) == 22
    reference = ProteinTurnoverExperimentReference.model_validate(
        dict(turnover[0]["reference"])
    )
    assert reference.genome_reference.strain == "CEN.PK113-7D"
    assert reference.phenotype_reference.degradation_rate == (
        experiment.phenotype.degradation_rate
    )
    assert reference.environment_reference.media.name == env.media.name


def test_the_turnover_ledger_and_the_unstored_columns_are_written(
    turnover: Any,
) -> None:
    preprocess = Path(turnover.preprocess_dir)
    ledger = m.TurnoverLedger.model_validate_json(
        (preprocess / "lahtvee2017_turnover_ledger.json").read_text()
    )
    assert ledger.n_release_rows == 3
    assert ledger.n_protein_ids == 3
    assert ledger.n_rows_without_gene_id == 1
    assert ledger.n_stored_values == 3
    assert ledger.n_records == 1
    assert ledger.columns_not_in_record == [
        "adjusted p-value",
        "Associated Gene Name",
        "Category",
        "Associated Gene ID",
    ]
    annotations = json.loads(
        (preprocess / "lahtvee2017_table_s5_annotations.json").read_text()
    )
    assert annotations["P00447"] == {
        "adjusted p-value": 0.0025,
        "Associated Gene Name": "SOD2",
        "Category": "Bios",
        "Associated Gene ID": "YHR008C",
    }
    assert annotations["Q03533"]["Associated Gene ID"] == "XXX"
    assert list(annotations) == ["P37303", "Q03533", "P00447"]


@pytest.mark.parametrize(
    ("changes", "data", "message"),
    [
        ({"title": "Table S6. Translation"}, S5_DATA, "Table S5 title reads"),
        ({"header": ["Protein", *m.S5_HEADER[1:]]}, S5_DATA, "Table S5 header reads"),
        ({}, [["P1", "fast", 0.1, "A", "B", "C", 0.1, 0.2]], "expected a number"),
        ({}, [["P1", True, 0.1, "A", "B", "C", 0.1, 0.2]], "expected a number"),
        ({}, [["P1", 0.1, 0.1, "A", None, "C", 0.1, 0.2]], "Table S5 row 4"),
        ({}, [[12, 0.1, 0.1, "A", "B", "C", 0.1, 0.2]], "Table S5 row 4"),
    ],
)
def test_table_s5_reader_refuses_another_layout(
    tmp_path: Path, changes: dict[str, Any], data: list[list[Any]], message: str
) -> None:
    path = _write_s5(tmp_path / "s5.xlsx", data, **changes)
    with pytest.raises(m.SheetLayoutError, match=message):
        m.read_table_s5(path)


def test_a_non_finite_rate_is_refused() -> None:
    assert m._number(3, "cell") == 3.0
    with pytest.raises(m.SheetLayoutError, match="cell: expected a finite number"):
        m._number(float("inf"), "cell")


def test_table_s5_checks_hold_the_count_the_ids_and_the_bounds(tmp_path: Path) -> None:
    rows = m.read_table_s5(_write_s5(tmp_path / "s5.xlsx", S5_DATA))
    m.check_turnover_rows(rows)
    with pytest.raises(
        RuntimeError, match="Table S5 has 3 rows, the module states 1384"
    ):
        m.check_table_s5(rows)
    m.check_table_s5(rows * 461 + rows[:1])
    with pytest.raises(RuntimeError, match=r"repeats Protein ID\(s\) \['P37303'\]"):
        m.check_turnover_rows([*rows, rows[0]])
    outside = rows[0].model_copy(update={"kd_per_hour": 10.0})
    with pytest.raises(RuntimeError, match="row 4: Kd 10.0 is outside its bounds"):
        m.check_turnover_rows([outside])


# --------------------------------------------------------------------------- #
# Medium and sourcing
# --------------------------------------------------------------------------- #
def test_the_medium_states_every_ingredient_at_its_medium_concentration() -> None:
    components = {c.compound.name: c for c in m.LAHTVEE_MINERAL.components}
    assert len(m.LAHTVEE_MINERAL.components) == len(components) == 21
    amounts = {
        name: (c.concentration.value, c.concentration.unit, c.role)
        for name, c in components.items()
        if c.concentration is not None
    }
    carbon, salt = MediaComponentRole.carbon_source, MediaComponentRole.bulk_salt
    trace, vitamin = MediaComponentRole.trace_element, MediaComponentRole.vitamin
    g_per_l, ug_per_ml = ConcentrationUnit.g_per_l, ConcentrationUnit.ug_per_ml
    assert amounts["D-glucose"] == (10.0, g_per_l, carbon)
    assert amounts["ammonium sulfate"] == (
        5.0,
        g_per_l,
        MediaComponentRole.nitrogen_source,
    )
    assert amounts["potassium dihydrogen phosphate"] == (3.0, g_per_l, salt)
    assert amounts["magnesium sulfate"] == (0.5, g_per_l, salt)
    assert amounts["EDTA (sodium salt)"] == (15.0, ug_per_ml, trace)
    assert amounts["manganese(II) chloride dihydrate"] == (0.84, ug_per_ml, trace)
    assert amounts["potassium iodide"] == (0.1, ug_per_ml, trace)
    assert amounts["biotin"] == (0.05, ug_per_ml, vitamin)
    assert amounts["myo-inositol"] == (25.0, ug_per_ml, vitamin)
    assert len(amounts) == 21
    assert components["biotin"].note == (
        "the stock holds 0.05 g per litre and 1 mL of stock goes into 1 L of medium, "
        "so the medium holds 0.05 mg/L, written here as ug/mL"
    )
    assert m.LAHTVEE_MINERAL.is_synthetic is True
    assert m.LAHTVEE_MINERAL.state == "liquid"


def test_every_sourced_value_is_pinned_to_the_paper_ocr() -> None:
    assert len(m.SOURCED_VALUES) == 19
    for value in m.SOURCED_VALUES:
        assert value.provenance.sha256 == m.PAPER_MD_SHA256
        assert value.provenance.citation_key == m.CITATION_KEY
        assert value.provenance.source_uri == "paper.md"
        assert value.quote
    assert m.DILUTION_RATE_PER_HOUR.value == 0.1
    assert m.TRIPLICATE.value == 3
    assert m.TURNOVER_SAMPLING.value == 2
    assert m.TURNOVER_INTERVAL.value == 0.95
    assert m.LYSINE_LIMITATION.value == 0.22
    assert m.TABLE_S3.raw_rel == "si/si3.xlsx"
    assert m.TABLE_S5.publisher_name == "mmc5.xlsx"


# --------------------------------------------------------------------------- #
# Raw mirror, download and the entry points
# --------------------------------------------------------------------------- #
def _deposit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> m.RawFile:
    """A synthetic raw mirror holding one workbook, with ``TABLE_S3`` pinned to it."""
    payload = b"synthetic table s3 bytes"
    raw = m.TABLE_S3.model_copy(
        update={"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
    )
    target = tmp_path / m.RAW_DIR_REL / raw.raw_rel
    target.parent.mkdir(parents=True)
    target.write_bytes(payload)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(m.ProteomeLahtvee2017Dataset, "raw_file", raw)
    return raw


def _write_manifest(tmp_path: Path, raw: m.RawFile, sha256: str) -> None:
    manifest = Manifest(
        citation_key=m.CITATION_KEY,
        files=[
            ArtifactRecord(
                path=raw.raw_rel, role="si_data", bytes=raw.bytes, sha256=sha256
            )
        ],
    )
    (tmp_path / m.RAW_DIR_REL / "manifest.json").write_text(manifest.model_dump_json())


def test_download_links_the_pinned_workbook_and_refuses_a_bad_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _deposit(tmp_path, monkeypatch)
    cls = m.ProteomeLahtvee2017Dataset
    dataset = cls.__new__(cls)
    raw_dir = tmp_path / "store" / "raw"
    monkeypatch.setattr(cls, "raw_dir", property(lambda self: str(raw_dir)))
    assert dataset.raw_file_names == ["si3.xlsx"]
    with pytest.raises(RuntimeError, match="raw mirror manifest missing"):
        dataset.download()
    _write_manifest(tmp_path, raw, raw.sha256)
    assert m.raw_mirror_dir() == tmp_path / m.RAW_DIR_REL
    with pytest.raises(KeyError, match="si/si5.xlsx is not in the raw-mirror manifest"):
        m.manifest_sha256(m.load_manifest(), "si/si5.xlsx")
    dataset.download()
    assert (raw_dir / "si3.xlsx").read_bytes() == b"synthetic table s3 bytes"
    _write_manifest(tmp_path, raw, "f" * 64)
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()
    _write_manifest(tmp_path, raw, raw.sha256)
    (tmp_path / m.RAW_DIR_REL / raw.raw_rel).unlink()
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        dataset.download()


def test_class_level_declarations(proteome: Any) -> None:
    turnover_cls = m.ProteinTurnoverLahtvee2017Dataset
    assert proteome.experiment_class is ProteinAbundanceExperiment
    assert proteome.reference_class is ProteinAbundanceExperimentReference
    assert turnover_cls.experiment_class.fget(None) is ProteinTurnoverExperiment  # type: ignore[attr-defined]
    assert (
        turnover_cls.reference_class.fget(None)  # type: ignore[attr-defined]
        is ProteinTurnoverExperimentReference
    )
    assert m.ProteomeLahtvee2017Dataset.has_gene_perturbations is False
    assert turnover_cls.has_gene_perturbations is True
    assert turnover_cls.raw_file is m.TABLE_S5
    assert turnover_cls.organism.value == "scerevisiae"
    assert proteome.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        proteome.create_experiment()


def test_main_builds_both_stores_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import dotenv

    built: list[str] = []

    class _Fake:
        def __init__(self, root: str) -> None:
            built.append(root)

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> SimpleNamespace:
            return SimpleNamespace(idx=idx)

    monkeypatch.setattr(dotenv, "load_dotenv", lambda: None)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(m, "ProteomeLahtvee2017Dataset", _Fake)
    monkeypatch.setattr(m, "ProteinTurnoverLahtvee2017Dataset", _Fake)
    m.main()
    assert built == [
        str(tmp_path / "data/torchcell/proteome_lahtvee2017"),
        str(tmp_path / "data/torchcell/protein_turnover_lahtvee2017"),
    ]
    assert capsys.readouterr().out == (
        "len = 2\nnamespace(idx=0)\nlen = 2\nnamespace(idx=0)\n"
    )


# --------------------------------------------------------------------------- #
# The L0-L4 gate (``verify_build``)
# --------------------------------------------------------------------------- #
S3_STORED_VALUES = 27  # FULL 10 + PARTIAL 7 + the repeated row once, 10
SGD = {"YAL003W", "YBR010W"}


def _rules(report: Any) -> dict[str, bool]:
    return {f"L{int(r.level)} {r.name}": r.passed for r in report.results}


def _proteome_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / m.PROTEOME_STORE
    (root / "raw").mkdir(parents=True)
    _write_s3(root / "raw" / m.TABLE_S3.filename, S3_DATA)
    monkeypatch.setattr(m, "check_table_s3", lambda ledger: None)
    monkeypatch.setattr(m, "verify_raw_files", lambda raw_dir, pins: None)
    monkeypatch.setattr(m, "EXPECTED_S3_STORED_VALUES", S3_STORED_VALUES)
    m.ProteomeLahtvee2017Dataset(root=str(root)).close_lmdb()
    return root


def _turnover_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / m.TURNOVER_STORE
    (root / "raw").mkdir(parents=True)
    _write_s5(root / "raw" / m.TABLE_S5.filename, S5_DATA)
    monkeypatch.setattr(m, "check_table_s5", lambda rows: None)
    monkeypatch.setattr(m, "verify_raw_files", lambda raw_dir, pins: None)
    monkeypatch.setattr(m, "EXPECTED_S5_ROWS", len(S5_DATA))
    m.ProteinTurnoverLahtvee2017Dataset(root=str(root)).close_lmdb()
    return root


def test_verify_build_passes_the_proteome_store_and_reports_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification import runners

    root = _proteome_store(tmp_path, monkeypatch)
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: SGD)
    report = m.verify_build(str(root), data_root=str(tmp_path))
    assert report.dataset_name == "proteome_lahtvee2017"
    assert report.provenance.sha256 == m.TABLE_S3.sha256
    assert report.provenance.source_uri.endswith("-mmc3.xlsx")
    assert report.passed
    assert _rules(report) == {
        "L0 structural": True,
        "L1 count": True,
        "L1 one_record_per_condition": True,
        "L2 value_fidelity": True,
        "L2 stored_values_are_the_released_cells": True,
        "L3 measurement_type_consistent": True,
        "L3 absent_se_is_a_typed_gap": True,
        "L3 genotype_is_the_unperturbed_host": True,
        "L3 reference_is_the_ref_column": True,
        "L4 gene_containment_sgd": True,
    }
    containment = report.results[-1]
    assert containment.details == {"n_keys": 3, "outside": ["YKR059W"]}
    assert containment.message.startswith("2 of 3 released gene ids")


def test_verify_proteome_fails_a_store_that_departs_from_the_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification.runners import load_records

    root = _proteome_store(tmp_path, monkeypatch)
    rows = m.read_table_s3(root / "raw" / m.TABLE_S3.filename)
    records = load_records(str(root))
    # one value moved, one condition dropped, a deletion added, the reference altered
    records[1]["experiment"]["phenotype"]["protein_abundance"]["YAL003W"] = 1.0
    records[2]["experiment"]["genotype"]["perturbations"] = [
        m.lys1_deletion().model_dump()
    ]
    records[3]["experiment"]["phenotype"]["protein_abundance_se"] = {"YAL003W": 0.1}
    records[4]["experiment"]["phenotype"]["measurement_type"] = "other"
    records[5]["reference"]["phenotype_reference"]["protein_abundance"] = {}
    records[6]["experiment"]["environment"] = records[7]["experiment"]["environment"]
    report = m.verify_proteome(records[:9], rows, SGD)
    assert not report.passed
    assert _rules(report) == {
        "L0 structural": False,
        "L1 count": False,
        "L1 one_record_per_condition": False,
        "L2 value_fidelity": True,
        "L2 stored_values_are_the_released_cells": False,
        "L3 measurement_type_consistent": False,
        "L3 absent_se_is_a_typed_gap": False,
        "L3 genotype_is_the_unperturbed_host": False,
        "L3 reference_is_the_ref_column": False,
        "L4 gene_containment_sgd": True,
    }


def test_verify_build_passes_the_turnover_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _turnover_store(tmp_path, monkeypatch)
    report = m.verify_build(str(root), data_root=str(tmp_path))
    assert report.dataset_name == "protein_turnover_lahtvee2017"
    assert report.provenance.sha256 == m.TABLE_S5.sha256
    assert report.provenance.source_uri.endswith("-mmc5.xlsx")
    assert report.passed
    assert _rules(report) == {
        "L0 structural": True,
        "L1 count": True,
        "L2 value_fidelity": True,
        "L2 stored_values_are_the_released_cells": True,
        "L3 genotype_is_the_lys1_deletion": True,
        "L3 reference_restates_the_measured_profile": True,
    }
    assert report.results[3].details == {"n_proteins": 3}


def test_verify_turnover_fails_a_store_that_departs_from_the_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification.runners import load_records

    root = _turnover_store(tmp_path, monkeypatch)
    rows = m.read_table_s5(root / "raw" / m.TABLE_S5.filename)
    records = load_records(str(root))
    records[0]["experiment"]["phenotype"]["degradation_rate"]["P37303"] = 3.0
    records[0]["experiment"]["genotype"]["perturbations"] = []
    report = m.verify_turnover(records * 2, rows)
    assert not report.passed
    assert _rules(report) == {
        "L0 structural": True,
        "L1 count": False,
        "L2 value_fidelity": True,
        "L2 stored_values_are_the_released_cells": False,
        "L3 genotype_is_the_lys1_deletion": False,
        "L3 reference_restates_the_measured_profile": False,
    }


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is neither proteome_lahtvee2017 nor"):
        m.verify_build(str(tmp_path / "proteome_other"), data_root=str(tmp_path))


def test_both_stores_are_registered_with_the_module_gate() -> None:
    from torchcell.verification import runners

    for store, count in (
        (m.PROTEOME_STORE, m.EXPECTED_PROTEOME_RECORDS),
        (m.TURNOVER_STORE, m.EXPECTED_TURNOVER_RECORDS),
    ):
        spec = runners.PROTEIN_DATASETS[store]
        assert spec["root"] == f"data/torchcell/{store}"
        assert spec["expected_count"] == count
        assert spec["verify_build_module"] == m.__name__
        raw = m.TABLE_S3 if store == m.PROTEOME_STORE else m.TABLE_S5
        assert spec["provenance"].sha256 == raw.sha256
        assert spec["provenance"].citation_key == m.CITATION_KEY
        assert spec["provenance"].source_uri == m.PUBLISHER_URL.format(
            name=raw.publisher_name
        )


# --------------------------------------------------------------------------- #
# The pinned release (``--data``; skip when the mirrors are absent)
# --------------------------------------------------------------------------- #
def _data_root() -> Path | None:
    root = os.environ.get("DATA_ROOT")
    return None if root is None else Path(root)


def _mirror_file(*parts: str) -> Path | None:
    root = _data_root()
    if root is None:
        return None
    path = root.joinpath(*parts)
    return path if path.exists() else None


PAPER = _mirror_file("torchcell-library", m.CITATION_KEY, m.PAPER_MD)
S3_FILE = _mirror_file(m.RAW_DIR_REL, m.TABLE_S3.raw_rel)
S5_FILE = _mirror_file(m.RAW_DIR_REL, m.TABLE_S5.raw_rel)


@pytest.mark.data
@pytest.mark.skipif(PAPER is None, reason="literature mirror not present")
def test_every_sourced_value_is_a_verbatim_quote_in_the_pinned_paper() -> None:
    assert PAPER is not None
    payload = PAPER.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == m.PAPER_MD_SHA256
    text = payload.decode("utf-8")
    for value in m.SOURCED_VALUES:
        assert value.quote in text, value.value


@pytest.mark.data
@pytest.mark.skipif(S3_FILE is None, reason="raw mirror not present")
def test_the_pinned_table_s3_reads_to_the_stated_counts() -> None:
    assert S3_FILE is not None
    assert hashlib.sha256(S3_FILE.read_bytes()).hexdigest() == m.TABLE_S3.sha256
    rows = m.read_table_s3(S3_FILE)
    ledger = m.proteome_ledger(rows)
    m.check_table_s3(ledger)
    assert ledger.n_rows_without_abundance == 292
    assert ledger.n_missing_abundance_cells == 3608
    assert ledger.repeated_rows == [
        m.RepeatedRow(gene_id="YKR059W", sheet_rows=[1262, 1263]),
        m.RepeatedRow(gene_id="YPR080W", sheet_rows=[2101, 2102]),
    ]
    assert ledger.n_values_per_condition == {
        "REF": 1786,
        "EtOH  20g/L": 1755,
        "EtOH  40g/L": 1796,
        "EtOH  60g/L": 1792,
        "Osmo 0.2 M (NaCl)": 1757,
        "Osmo 0.4 M (NaCl)": 1748,
        "Osmo 0.6 M (NaCl)": 1761,
        "Temp 33C": 1763,
        "Temp 36C": 1777,
        "Temp 38C": 1847,
    }
    kept, _ = m.unique_rows(rows)
    reference = m.abundance_phenotype(kept, "REF").protein_abundance
    assert reference["YAL003W"] == 45339.22573
    assert reference["YPR191W"] == 46417.76576
    assert m.abundance_phenotype(kept, "Temp 38C").protein_abundance["YPR191W"] == (
        27087.06331
    )


@pytest.mark.data
@pytest.mark.skipif(S5_FILE is None, reason="raw mirror not present")
def test_the_pinned_table_s5_reads_to_the_stated_counts() -> None:
    assert S5_FILE is not None
    assert hashlib.sha256(S5_FILE.read_bytes()).hexdigest() == m.TABLE_S5.sha256
    rows = m.read_table_s5(S5_FILE)
    m.check_table_s5(rows)
    m.check_turnover_rows(rows)
    assert sum(row.gene_id == m.MISSING_GENE_ID for row in rows) == 210
    phenotype = m.turnover_phenotype(rows)
    assert len(phenotype.degradation_rate) == 1384
    assert phenotype.degradation_rate["P37303"] == 2.241206273
    assert phenotype.degradation_rate["P00447"] == 0.012912893
    assert phenotype.degradation_rate_lower is not None
    assert phenotype.degradation_rate_upper is not None
    assert phenotype.degradation_rate_lower["P00447"] == 0.005386217
    assert phenotype.degradation_rate_upper["P37303"] == 9.657813279
