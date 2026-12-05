# tests/torchcell/datasets/scerevisiae/test_douglas2012.py
# [[tests.torchcell.datasets.scerevisiae.test_douglas2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_douglas2012.py
"""Douglas 2012 barFLEX loader: hermetic builds from synthetic workbooks, real-mirror counts.

The hermetic tests write small workbooks under ``<root>/raw/`` in the released layout
(title row, header row, data rows; Table S10's toxic rows filled, ``Toxic set in
liquid`` in F3) holding rows copied from the release, shrink the pinned row counts to
match, and build each class end to end. The ``data`` tests build from the real raw
mirror and assert the released counts: 5,256 pooled log2-ratio cells, 422 colony-size
rows, and 51 growth-curve plus 33 spot-dilution records.
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from openpyxl import Workbook
from openpyxl.styles import PatternFill

from torchcell.data import ManifestPinMismatchError, Organism
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    GeneAdditionPerturbation,
    Localization,
    MeasurementType,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    ResponseCategory,
    SampleUnit,
    SmallMoleculePerturbation,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import douglas2012 as d
from torchcell.literature.manifest import ROLE_SI_DATA, ArtifactRecord, Manifest
from torchcell.verification.sourced import ProvenanceGapReason, audit_sourced_value

# Rows copied from the release (the first two of Table S10 are in its filled block).
S10_ROWS: list[tuple[Any, ...]] = [
    ("YPL137C::BFLEX", -6.156, "GIP3"),
    ("YML050W::BFLEX2", -2.33, "YML050W"),
    ("YDR524W-A::BFLEX3", -0.475, None),
    ("YLR130C::BFLEX", 2.767, "ZRT2"),
]
S10_FILLED = 2
S11_ROWS: list[tuple[Any, ...]] = [
    ("YAL031C", "GIP4", 1, 0.546411, "4;4"),
    ("YAR018C", "KIN3", 0.618304, 0.394773, "4;3"),
    ("YML047C", "PRM6", 0, 0.275471, "12;12"),
]
S14_ROWS: list[tuple[Any, ...]] = [
    (
        "YPR018W",
        "RLF2",
        6.495,
        1.816,
        4.679,
        "yes",
        "yes",
        0.4838930310892621,
        0.5161069689107378,
        0.03519865275744023,
    ),
    (
        "YER032W",
        "FIR1",
        5.555,
        3.616,
        1.9389999999999996,
        "not tested",
        "yes",
        0.8005611193976846,
        0.1994388806023154,
        0.09915951162460396,
    ),
    (
        "YMR273C",
        "ZDS1",
        5.304,
        2.602,
        2.7020000000000004,
        "no",
        "no",
        0.7651859011911736,
        0.23481409880882642,
        0.3773222584063777,
    ),
    (
        "YHR087W",
        "YHR087W",
        2.223,
        -0.106,
        2.3289999999999997,
        "no",
        "not tested",
        "#N/A",
        "#N/A",
        "#N/A",
    ),
]
S15_ROWS: list[tuple[Any, ...]] = [
    ("YIR002C::BFLEX", -2.153, 0.901, 3.054, "MPH1"),
    ("YDL175C::BFLEX", 0.012, 1.012, 1, "AIR2"),
]
S16_ROWS: list[tuple[Any, ...]] = [("YIR002C::BFLEX", -2.009, 0.901, 2.91, "MPH1")]
S17_ROWS: list[tuple[Any, ...]] = [
    ("YNL186W::BFLEX", -5.246, -0.594, -4.652, "YNL186w"),
    ("YLR018C::BFLEX", None, 1.737, -1.737, "POM34"),
]
S18_ROWS: list[tuple[Any, ...]] = [("YDL044C::BFLEX", -2.778, 0.244, -3.022, "MTF2")]

SYNTHETIC: dict[str, list[tuple[Any, ...]]] = {
    "Table S10": S10_ROWS,
    "Table S11": S11_ROWS,
    "Table S14": S14_ROWS,
    "Table S15": S15_ROWS,
    "Table S16": S16_ROWS,
    "Table S17": S17_ROWS,
    "Table S18": S18_ROWS,
}
#: 4 + (4 + 4) + (2 + 2) + (1 + 1) + (1 + 2) + (1 + 1) = 23: one Table S17 cell is empty.
SYNTHETIC_POOLED = 23
SYNTHETIC_GROWTH = 3
SYNTHETIC_SPOT = 3


def _write_workbook(
    path: Path,
    table: d.RawTable,
    rows: list[tuple[Any, ...]],
    *,
    title: str | None = None,
    header: tuple[str, ...] | None = None,
    label: str | None = d.TOXIC_LABEL,
) -> None:
    book = Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append([table.title if title is None else title])
    sheet.append(list(table.header if header is None else header))
    for row in rows:
        sheet.append(list(row))
    if table is d.S10:
        sheet.cell(row=3, column=6).value = label
        fill = PatternFill(fill_type="solid", fgColor="FF92D050")
        for index in range(3, 3 + S10_FILLED):
            sheet.cell(row=index, column=1).fill = fill
    book.save(path)


def _write_raw(raw: Path, tables: tuple[d.RawTable, ...] = d.RAW_TABLES) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for table in tables:
        _write_workbook(raw / table.filename, table, SYNTHETIC[table.table])


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the pinned row counts and record totals to the synthetic workbooks."""
    for table in d.RAW_TABLES:
        monkeypatch.setattr(table, "n_rows", len(SYNTHETIC[table.table]))
    monkeypatch.setattr(d, "POOLED_RECORDS", SYNTHETIC_POOLED)
    monkeypatch.setattr(d, "COLONY_RECORDS", len(S11_ROWS))
    monkeypatch.setattr(d, "GROWTH_CURVE_RECORDS", SYNTHETIC_GROWTH)
    monkeypatch.setattr(d, "SPOT_RECORDS", SYNTHETIC_SPOT)
    monkeypatch.setattr(d, "CONFIRMATION_RECORDS", SYNTHETIC_GROWTH + SYNTHETIC_SPOT)


def _experiments(dataset: Any) -> list[EnvironmentResponseExperiment]:
    return [
        EnvironmentResponseExperiment.model_validate(dataset[i]["experiment"])
        for i in range(len(dataset))
    ]


def _references(dataset: Any) -> list[EnvironmentResponseExperimentReference]:
    return [
        EnvironmentResponseExperimentReference.model_validate(dataset[i]["reference"])
        for i in range(len(dataset))
    ]


def _plasmid(genotype: Any) -> GeneAdditionPerturbation:
    (plasmid,) = [
        p for p in genotype.perturbations if isinstance(p, GeneAdditionPerturbation)
    ]
    return plasmid


def _released(genotype: Any) -> dict[str, ReleasedIdentifierPerturbation]:
    """The Barcoder cassette (``ho``) and the query allele, by released name."""
    return {
        p.systematic_gene_name: p
        for p in genotype.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    }


# --------------------------------------------------------------------------- #
# Constants and pure functions
# --------------------------------------------------------------------------- #
def test_the_pins_cover_the_seven_tables_and_the_counts_add_up() -> None:
    assert [t.table for t in d.RAW_TABLES] == [
        "Table S10",
        "Table S11",
        "Table S14",
        "Table S15",
        "Table S16",
        "Table S17",
        "Table S18",
    ]
    assert d.S10.relpath == "si/si15.xlsx"
    assert d.POOLED_PINS == {
        "si15.xlsx": d.S10.sha256,
        "si19.xlsx": d.S14.sha256,
        "si20.xlsx": d.S15.sha256,
        "si21.xlsx": d.S16.sha256,
        "si22.xlsx": d.S17.sha256,
        "si23.xlsx": d.S18.sha256,
    }
    assert d.COLONY_PINS == {"si16.xlsx": d.S11.sha256}
    assert d.CONFIRMATION_PINS == {"si19.xlsx": d.S14.sha256}
    assert d.POOLED_CELLS == (4246, 52, 52, 197, 197, 135, 135, 75, 77, 45, 45)
    assert d.POOLED_RECORDS == 5256
    assert d.COLONY_RECORDS == 422
    assert d.CONFIRMATION_RECORDS == 84
    # Every released cell of a measured column is a record or an empty cell.
    released = sum(column.table.n_rows for column in d.POOLED_COLUMNS)
    assert released == d.POOLED_RECORDS + d.POOLED_EMPTY_CELLS


def test_every_class_declares_the_organism() -> None:
    for cls in (
        d.Douglas2012BarflexOverexpressionDataset,
        d.Douglas2012BarflexColonySizeDataset,
        d.Douglas2012Dun1SdlConfirmationDataset,
    ):
        assert cls.organism is Organism.scerevisiae


def test_screen_ids_are_the_released_table_and_header() -> None:
    assert [c.screen_id for c in d.POOLED_COLUMNS] == [
        "Table S10: Log2 Ratio (20Gen)",
        "Table S14: Dun1 (log2 ratio)",
        "Table S14: WT (log2 ratio)",
        "Table S15: WT+0.001% MMS (Log 2 Ratio)",
        "Table S15: WT standard (Log2 Ratio)",
        "Table S16: WT+0.0001% MMS (Log 2 Ratio)",
        "Table S16: WT standard (Log2 Ratio)",
        "Table S17: Dun1 (0.001 MS)-Log2 Ratio",
        "Table S17: Dun1 (Standard)- Log2 Ratio",
        "Table S18: Dun1 (0.0001 MMS)-Log2 Ratio",
        "Table S18: Dun1 (Standard)- Log2 Ratio",
    ]


def test_orf_of_strips_the_probe_suffix_only() -> None:
    assert d.orf_of("YPL137C::BFLEX") == "YPL137C"
    assert d.orf_of("YDR524W-A::BFLEX3") == "YDR524W-A"
    assert d.orf_of("YAL031C") == "YAL031C"


def test_valid_spots_takes_the_smaller_count() -> None:
    assert d.valid_spots("4;4") == 4
    assert d.valid_spots("4;3") == 3
    assert d.valid_spots("12;12") == 12


def test_genotype_stores_the_released_names_and_the_query() -> None:
    genotype = d.genotype("YDR524W-A::BFLEX3", None, "dun1")
    assert len(genotype.perturbations) == 3
    plasmid = _plasmid(genotype)
    assert plasmid.systematic_gene_name == "YDR524W-A"
    assert plasmid.perturbed_gene_name == "YDR524W-A"
    assert plasmid.is_heterologous is False
    assert plasmid.localization is Localization.episomal_replicon
    assert plasmid.replicon_statement == "URA3-based CEN plasmid pBY011"
    assert plasmid.construct_name == "FLEX pBY011 GAL1/10pr-YDR524W-A"
    assert plasmid.placement is None
    assert [g.field for g in plasmid.provenance_gaps] == ["placement"]
    assert (
        plasmid.provenance_gaps[0].reason is ProvenanceGapReason.not_released_by_primary
    )
    released = _released(genotype)
    assert set(released) == {"ho", "dun1"}
    barcoder, query = released["ho"], released["dun1"]
    assert barcoder.strain_label == "YDR524W-A::BFLEX3"
    assert barcoder.cassette == "kanMX"
    assert barcoder.collection == "Barcoders v2"
    assert barcoder.systematic_gene_name == d.HO_LOCUS.value == "ho"
    assert barcoder.strain_id == "BY4741"
    assert barcoder.released_kind is ReleasedKind.deletion
    assert query.cassette == "natMX"
    assert query.strain_id == "BY4924"
    assert query.strain_label is None

    bare = d.genotype("YNL186W", "YNL186w", "ura3")
    assert _plasmid(bare).perturbed_gene_name == "YNL186w"
    bare_released = _released(bare)
    assert bare_released["ho"].strain_label is None
    assert bare_released["ura3"].strain_id == "BY4923"
    assert bare_released["ura3"].cassette == "natMX"
    assert len(d.genotype("YAL031C", "GIP4", None).perturbations) == 2


def test_pool_environment_states_the_medium_the_dose_and_the_gaps() -> None:
    plain = d.pool_environment("galactose", None)
    assert plain.media.name == (
        "SG-URA-LEU (synthetic, 2% galactose, minus uracil and leucine), liquid"
    )
    assert plain.media.state == "liquid"
    assert plain.media.is_synthetic is True
    assert [c.name for c in plain.media.dropouts] == ["uracil", "L-leucine"]
    carbon = plain.media.components[1]
    assert carbon.compound.name == "galactose"
    assert carbon.concentration is not None
    assert carbon.concentration.value == 2.0
    assert carbon.concentration.unit is ConcentrationUnit.percent
    assert plain.perturbations == []
    assert plain.duration_generations == 20.0
    assert plain.temperature is None
    assert [g.field for g in plain.provenance_gaps] == ["temperature"]

    dosed = d.pool_environment("galactose", 0.0001)
    (mms,) = dosed.perturbations
    assert isinstance(mms, SmallMoleculePerturbation)
    assert mms.compound.name == "methyl methanesulfonate"
    assert mms.compound.inchikey == "MBABOKRGFJTBAE-UHFFFAOYSA-N"
    assert mms.concentration.value == 0.0001
    assert mms.concentration.unit is ConcentrationUnit.percent

    glucose = d.pool_environment("D-glucose", None)
    assert glucose.media.name == (
        "SD-URA-LEU (synthetic, 2% D-glucose, minus uracil and leucine), liquid"
    )
    with pytest.raises(ValueError, match="0.01 is not a dose the paper states"):
        d.pool_environment("galactose", 0.01)


def test_plate_and_growth_curve_environments() -> None:
    colony = d.colony_environment("galactose")
    assert colony.media.name == "galactose-containing plates (recipe not stated)"
    assert colony.media.state == "solid"
    assert colony.media.is_synthetic is None
    assert [g.field for g in colony.media.provenance_gaps] == ["is_synthetic"]
    assert colony.media.components[0].concentration is None
    assert colony.temperature is None

    spot = d.spot_environment()
    assert spot.temperature is not None and spot.temperature.value == 30.0
    assert spot.duration_hours == 72.0
    assert spot.media.state == "solid"

    growth = d.growth_curve_environment()
    assert growth.media.name == "minimal galactose media (recipe not stated), liquid"
    assert growth.temperature is not None and growth.temperature.value == 30.0
    assert growth.duration_hours == 48.0


def test_read_table_refuses_a_changed_title_header_or_row_count(
    tmp_path: Path, small: None
) -> None:
    good = tmp_path / "good.xlsx"
    _write_workbook(good, d.S15, S15_ROWS)
    assert d.read_table(good, d.S15) == S15_ROWS

    retitled = tmp_path / "retitled.xlsx"
    _write_workbook(retitled, d.S15, S15_ROWS, title="Table S15")
    with pytest.raises(ValueError, match="Table S15: title is 'Table S15'"):
        d.read_table(retitled, d.S15)

    reheaded = tmp_path / "reheaded.xlsx"
    _write_workbook(reheaded, d.S15, S15_ROWS, header=d.S16.header)
    with pytest.raises(ValueError, match="Table S15: header is"):
        d.read_table(reheaded, d.S15)

    short = tmp_path / "short.xlsx"
    _write_workbook(short, d.S15, S15_ROWS[:1])
    with pytest.raises(ValueError, match="Table S15: 1 data rows, not 2"):
        d.read_table(short, d.S15)


def test_read_toxic_fill_reads_the_fill_and_needs_the_label(
    tmp_path: Path, small: None
) -> None:
    good = tmp_path / "s10.xlsx"
    _write_workbook(good, d.S10, S10_ROWS)
    assert d.read_toxic_fill(good) == [True, True, False, False]

    unlabeled = tmp_path / "unlabeled.xlsx"
    _write_workbook(unlabeled, d.S10, S10_ROWS, label=None)
    with pytest.raises(ValueError, match="toxic-set label is not in cell F3"):
        d.read_toxic_fill(unlabeled)


# --------------------------------------------------------------------------- #
# Hermetic builds
# --------------------------------------------------------------------------- #
def test_pooled_build_stores_one_record_per_released_cell(
    tmp_path: Path, small: None
) -> None:
    root = tmp_path / "pooled"
    _write_raw(root / "raw", d.POOLED_TABLES)
    dataset = d.Douglas2012BarflexOverexpressionDataset(root=str(root))
    assert dataset.raw_file_names == list(d.POOLED_PINS)
    assert dataset.experiment_class is EnvironmentResponseExperiment
    assert dataset.reference_class is EnvironmentResponseExperimentReference
    assert len(dataset) == SYNTHETIC_POOLED
    experiments = _experiments(dataset)
    assert Counter(e.phenotype.screen_id for e in experiments) == {
        "Table S10: Log2 Ratio (20Gen)": 4,
        "Table S14: Dun1 (log2 ratio)": 4,
        "Table S14: WT (log2 ratio)": 4,
        "Table S15: WT+0.001% MMS (Log 2 Ratio)": 2,
        "Table S15: WT standard (Log2 Ratio)": 2,
        "Table S16: WT+0.0001% MMS (Log 2 Ratio)": 1,
        "Table S16: WT standard (Log2 Ratio)": 1,
        "Table S17: Dun1 (0.001 MS)-Log2 Ratio": 1,
        "Table S17: Dun1 (Standard)- Log2 Ratio": 2,
        "Table S18: Dun1 (0.0001 MMS)-Log2 Ratio": 1,
        "Table S18: Dun1 (Standard)- Log2 Ratio": 1,
    }

    gip3 = experiments[0]
    assert gip3.dataset_name == "Douglas2012BarflexOverexpressionDataset"
    assert gip3.phenotype.environment_response == -6.156
    assert gip3.phenotype.measurement_type is MeasurementType.log2_ratio
    assert gip3.phenotype.assay_type is AssayType.pooled_competitive_growth_barcode
    assert gip3.phenotype.category is ResponseCategory.sensitive
    assert gip3.phenotype.category_label == "Toxic set in liquid"
    assert gip3.phenotype.n_samples is None
    assert [g.field for g in gip3.phenotype.provenance_gaps] == ["n_samples"]
    assert gip3.phenotype.units == (
        "log2 ratio of barcode signal intensity (TAG4 microarray), galactose versus "
        "glucose; value as released in 'Table S10: Log2 Ratio (20Gen)' of 'Table "
        "S10- Log2 ratio (Gal versus Glu) of all genes on the b-FLEX at "
        "20generations of growth.'"
    )
    assert gip3.genotype == d.genotype("YPL137C::BFLEX", "GIP3", None)
    assert gip3.environment == d.pool_environment("galactose", None)

    # The unfilled rows carry no call; the gene-less row is named by its ORF.
    unnamed = experiments[2]
    assert unnamed.phenotype.environment_response == -0.475
    assert unnamed.phenotype.category is None
    assert unnamed.genotype == d.genotype("YDR524W-A::BFLEX3", None, None)
    assert experiments[3].phenotype.environment_response == 2.767
    assert experiments[3].phenotype.category is None

    # Table S14: the dun1 pool then the ura3 control, values and sign as released.
    rlf2_dun1, rlf2_wt = experiments[4], experiments[8]
    assert rlf2_dun1.phenotype.environment_response == 6.495
    assert rlf2_dun1.genotype == d.genotype("YPR018W", "RLF2", "dun1")
    assert rlf2_dun1.phenotype.category is None
    assert rlf2_wt.phenotype.environment_response == 1.816
    assert rlf2_wt.genotype == d.genotype("YPR018W", "RLF2", "ura3")

    # Table S15: MMS cell, then its released comparator; the integer cell is a float.
    mph1_mms, mph1_std = experiments[12], experiments[14]
    assert mph1_mms.phenotype.environment_response == -2.153
    assert mph1_mms.environment == d.pool_environment("galactose", 0.001)
    assert mph1_std.phenotype.environment_response == 0.901
    assert mph1_std.environment == d.pool_environment("galactose", None)
    # Table S16 repeats the comparator value: both cells are stored.
    assert experiments[17].phenotype.environment_response == 0.901
    assert experiments[17].phenotype.screen_id == "Table S16: WT standard (Log2 Ratio)"

    # Table S17: the empty MMS cell of YLR018C is no record; its comparator is.
    s17 = [
        e for e in experiments if (e.phenotype.screen_id or "").startswith("Table S17")
    ]
    assert [e.phenotype.environment_response for e in s17] == [-5.246, -0.594, 1.737]
    assert s17[0].genotype == d.genotype("YNL186W::BFLEX", "YNL186w", "dun1")
    assert s17[0].environment == d.pool_environment("galactose", 0.001)
    assert experiments[22].phenotype.environment_response == 0.244
    assert experiments[21].environment == d.pool_environment("galactose", 0.0001)

    references = _references(dataset)
    assert all(r == d.pooled_reference(dataset.name) for r in references)
    assert references[0].phenotype_reference.environment_response == 0.0
    assert references[0].genome_reference.strain == "BY4741"
    assert references[0].environment_reference == d.pool_environment("D-glucose", None)

    accounting = json.loads(
        (root / "preprocess" / "release_accounting.json").read_text()
    )
    assert accounting["released_measurements"] == SYNTHETIC_POOLED
    assert accounting["stored_records"] == SYNTHETIC_POOLED
    assert accounting["not_a_measurement"] == {
        "empty cells of Table S17 'Dun1 (0.001 MS)-Log2 Ratio'": 2
    }
    assert len(accounting["notes"]) == 2
    assert "minus their stored standard value (-1.737, -1.7)" in accounting["notes"][1]
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


def test_a_wrong_record_total_stops_the_build(
    tmp_path: Path, small: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(d, "COLONY_RECORDS", len(S11_ROWS) + 1)
    root = tmp_path / "colony"
    _write_raw(root / "raw", (d.S11,))
    with pytest.raises(RuntimeError, match="wrote 3 records, expected 4"):
        d.Douglas2012BarflexColonySizeDataset(root=str(root))


def test_colony_build_stores_every_table_s11_row(tmp_path: Path, small: None) -> None:
    root = tmp_path / "colony"
    _write_raw(root / "raw", (d.S11,))
    dataset = d.Douglas2012BarflexColonySizeDataset(root=str(root))
    assert dataset.raw_file_names == ["si16.xlsx"]
    assert dataset.experiment_class is EnvironmentResponseExperiment
    assert dataset.reference_class is EnvironmentResponseExperimentReference
    assert len(dataset) == 3
    gip4, kin3, prm6 = _experiments(dataset)
    assert gip4.phenotype.environment_response == 0.546411
    assert gip4.phenotype.measurement_type is MeasurementType.colony_size
    assert gip4.phenotype.assay_type is AssayType.colony_size_array
    assert gip4.phenotype.n_samples == 4
    assert gip4.phenotype.sample_unit is SampleUnit.colony
    assert gip4.phenotype.screen_id == "Table S11: Difference in mean colony size"
    assert gip4.phenotype.units == d.COLONY_UNITS
    assert gip4.genotype == d.genotype("YAL031C", "GIP4", None)
    assert gip4.environment == d.colony_environment("galactose")
    assert (kin3.phenotype.environment_response, kin3.phenotype.n_samples) == (
        0.394773,
        3,
    )
    assert (prm6.phenotype.environment_response, prm6.phenotype.n_samples) == (
        0.275471,
        12,
    )
    reference = _references(dataset)[0]
    assert reference == d.colony_reference(dataset.name)
    assert reference.environment_reference == d.colony_environment("D-glucose")
    assert reference.phenotype_reference.environment_response == 0.0
    accounting = json.loads(
        (root / "preprocess" / "release_accounting.json").read_text()
    )
    assert accounting["stored_records"] == 3
    assert "Calibrated P (Believability)" in accounting["notes"][0]
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


def test_confirmation_build_stores_growth_curves_then_spot_calls(
    tmp_path: Path, small: None
) -> None:
    root = tmp_path / "confirm"
    _write_raw(root / "raw", (d.S14,))
    dataset = d.Douglas2012Dun1SdlConfirmationDataset(root=str(root))
    assert dataset.raw_file_names == ["si19.xlsx"]
    assert dataset.experiment_class is EnvironmentResponseExperiment
    assert dataset.reference_class is EnvironmentResponseExperimentReference
    assert len(dataset) == SYNTHETIC_GROWTH + SYNTHETIC_SPOT
    experiments = _experiments(dataset)
    growth, spot = experiments[:3], experiments[3:]

    rlf2 = growth[0].phenotype
    assert rlf2.environment_response == 0.4838930310892621
    assert rlf2.environment_response_uncertainty == 0.03519865275744023
    assert rlf2.environment_response_uncertainty_type is UncertaintyType.sample_sd
    assert rlf2.environment_response_se == pytest.approx(0.03519865275744023 / 3**0.5)
    assert rlf2.n_samples == 3
    assert rlf2.sample_unit is SampleUnit.technical_replicate
    assert rlf2.measurement_type is MeasurementType.relative_growth_rate
    assert rlf2.assay_type is AssayType.liquid_od_growth
    assert (rlf2.category, rlf2.category_label) == (ResponseCategory.sensitive, "yes")
    assert growth[0].genotype == d.genotype("YPR018W", "RLF2", "dun1")
    assert growth[0].environment == d.growth_curve_environment()
    assert [_plasmid(e.genotype).perturbed_gene_name for e in growth] == [
        "RLF2",
        "FIR1",
        "ZDS1",
    ]
    assert (growth[2].phenotype.category, growth[2].phenotype.category_label) == (
        ResponseCategory.no_change,
        "no",
    )

    # FIR1 was not spot tested; YHR087W has a spot call and no growth curve.
    assert [_plasmid(e.genotype).perturbed_gene_name for e in spot] == [
        "RLF2",
        "ZDS1",
        "YHR087W",
    ]
    assert [e.phenotype.category_label for e in spot] == ["yes", "no", "no"]
    assert spot[0].phenotype.category is ResponseCategory.sensitive
    assert spot[0].phenotype.measurement_type is MeasurementType.categorical
    assert spot[0].phenotype.assay_type is AssayType.spot_dilution
    assert spot[0].phenotype.environment_response is None
    assert spot[0].environment == d.spot_environment()

    references = _references(dataset)
    by_assay = d.confirmation_references(dataset.name)
    assert references[0] == by_assay[AssayType.liquid_od_growth]
    assert references[0].phenotype_reference.environment_response == 1.0
    assert references[3] == by_assay[AssayType.spot_dilution]
    assert references[3].phenotype_reference.category is ResponseCategory.no_change
    accounting = json.loads(
        (root / "preprocess" / "release_accounting.json").read_text()
    )
    assert accounting["not_a_measurement"] == {
        "growth-curve cells '#N/A' (YHR087W, not tested)": 1,
        "spot-assay cells 'not tested'": 1,
    }
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


# --------------------------------------------------------------------------- #
# download() from a synthetic raw mirror
# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mirror(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic raw mirror whose manifest and module pins match its workbooks."""
    mirror = data_root / d.RAW_DIR_REL
    _write_raw(mirror / "si")
    files = []
    for table in d.RAW_TABLES:
        path = mirror / table.relpath
        monkeypatch.setattr(table, "sha256", _sha256(path))
        files.append(
            ArtifactRecord(
                path=table.relpath,
                role=ROLE_SI_DATA,
                bytes=path.stat().st_size,
                sha256=table.sha256,
                source="synthetic",
            )
        )
    manifest = Manifest(citation_key=d.CITATION_KEY, doi=d.DOI, files=files)
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    return mirror


def test_download_links_the_pinned_workbooks_and_builds(
    tmp_path: Path, small: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = _mirror(tmp_path / "data_root", monkeypatch)
    assert d.raw_mirror_dir() == mirror
    for cls, slug, files, n in (
        (d.Douglas2012BarflexOverexpressionDataset, "pooled", 6, SYNTHETIC_POOLED),
        (d.Douglas2012BarflexColonySizeDataset, "colony", 1, 3),
        (d.Douglas2012Dun1SdlConfirmationDataset, "confirm", 1, 6),
    ):
        root = tmp_path / slug
        dataset = cls(root=str(root))
        assert len(dataset) == n
        assert len(list((root / "raw").glob("*.xlsx"))) == files


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, small: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mirror(tmp_path / "data_root", monkeypatch)
    monkeypatch.setattr(d.S11, "sha256", "0" * 64)
    with pytest.raises(ManifestPinMismatchError):
        d.link_raw(str(tmp_path / "raw"), (d.S11,))


def test_download_names_a_file_missing_from_the_manifest_or_the_mirror(
    tmp_path: Path, small: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    mirror = _mirror(tmp_path / "data_root", monkeypatch)
    with pytest.raises(KeyError, match="si/absent.xlsx is not in the raw-mirror"):
        d.manifest_sha256(d.load_manifest(), "si/absent.xlsx")
    os.remove(mirror / d.S11.relpath)
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        d.link_raw(str(tmp_path / "raw"), (d.S11,))


def test_main_builds_the_three_stores(
    tmp_path: Path,
    small: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _mirror(tmp_path, monkeypatch)
    d.main()
    out = capsys.readouterr().out
    assert f"Douglas2012BarflexOverexpressionDataset: len = {SYNTHETIC_POOLED}" in out
    assert "Douglas2012BarflexColonySizeDataset: len = 3" in out
    assert "Douglas2012Dun1SdlConfirmationDataset: len = 6" in out


# --------------------------------------------------------------------------- #
# The real mirrors
# --------------------------------------------------------------------------- #
def _library_root() -> str | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    root = osp.join(data_root, "torchcell-library")
    return root if osp.isdir(osp.join(root, d.CITATION_KEY)) else None


def test_every_paper_value_is_backed_by_its_verbatim_quote() -> None:
    root = _library_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    assert len(d.SOURCED_VALUES) == 24
    assert d.ASSAY_TEMPERATURE_C == 30.0
    for value in d.SOURCED_VALUES:
        result = audit_sourced_value(value, root)
        assert result.passed, f"{value.value!r}: {result.message}"


def test_table_s1_states_the_strains() -> None:
    """The strain numbers and the collection label are Table S1's cells, verbatim."""
    from openpyxl import load_workbook

    root = _library_root()
    if root is None:
        pytest.skip("torchcell-library mirror not mounted")
    path = osp.join(root, d.CITATION_KEY, d.TABLE_S1_RELPATH)
    with open(path, "rb") as handle:
        assert hashlib.sha256(handle.read()).hexdigest() == d.TABLE_S1_SHA256
    rows = list(
        load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True)
    )
    by_strain = {row[0]: row[1:3] for row in rows[2:]}
    assert by_strain["BY4741"][0] == d.BARCODER_COLLECTION
    for name, strain in d.QUERY_STRAINS.values():
        assert by_strain[strain][1].endswith(f" {name}D::NATMX")
    assert by_strain["BY4923"][0] == "ura3D (Control)"
    assert by_strain["BY4924"][0] == "dun1D"


@pytest.mark.data
def test_real_release_counts_and_named_records(tmp_path: Path) -> None:
    pooled = d.Douglas2012BarflexOverexpressionDataset(root=str(tmp_path / "pooled"))
    assert len(pooled) == 5256
    experiments = _experiments(pooled)
    per_column = Counter(e.phenotype.screen_id for e in experiments)
    assert [per_column[c.screen_id] for c in d.POOLED_COLUMNS] == list(d.POOLED_CELLS)
    s10 = experiments[:4246]
    assert sum(e.phenotype.category is ResponseCategory.sensitive for e in s10) == 361
    by_label = {
        _released(e.genotype)["ho"].strain_label: e.phenotype.environment_response
        for e in s10
    }
    assert len(by_label) == 4246
    # Genes the article names as depleted in galactose (SPS22, KIP3, INM1).
    assert by_label["YCL048W::BFLEX"] == -4.14
    assert by_label["YGL216W::BFLEX"] == -4.79
    assert by_label["YHR046C::BFLEX"] == -5.027
    assert by_label["YPL137C::BFLEX"] == -6.156
    assert by_label["YLR130C::BFLEX"] == 2.767
    assert by_label["YDR524W-A::BFLEX2"] == 0.649
    # Figure 5 prints RLF2 as 6.4 (dun1) and 1.8 (control); Table S14 as released.
    assert experiments[4246].phenotype.environment_response == 6.495
    assert experiments[4246 + 52].phenotype.environment_response == 1.816

    colony = d.Douglas2012BarflexColonySizeDataset(root=str(tmp_path / "colony"))
    assert len(colony) == 422
    first = _experiments(colony)[0]
    assert _plasmid(first.genotype).systematic_gene_name == "YAL031C"
    assert first.phenotype.environment_response == 0.546411

    confirm = d.Douglas2012Dun1SdlConfirmationDataset(root=str(tmp_path / "confirm"))
    assert len(confirm) == 84
    assays = Counter(e.phenotype.assay_type for e in _experiments(confirm))
    assert assays == {AssayType.liquid_od_growth: 51, AssayType.spot_dilution: 33}


def test_the_liquid_media_group_under_the_articles_own_sd_label() -> None:
    from torchcell.datamodels.media import MEDIA_LIBRARY

    assert d.SD_BASE in MEDIA_LIBRARY
    assert d.pool_medium("galactose").base_medium == "SD"
    assert d.pool_medium("D-glucose").base_medium == "SD"
    assert d.growth_curve_medium("galactose").base_medium == "SD"
    # the plates name no base: they stay a released label with a typed gap
    assert d.plate_medium("galactose", d.COLONY_ASSAY).base_medium is None


def test_verify_build_picks_the_registry_entry_from_the_store_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.verification import runners

    assert set(d.REGISTRY_NAMES) <= set(runners.ENVIRONMENT_RESPONSE_DATASETS)
    assert {
        osp.basename(runners.ENVIRONMENT_RESPONSE_DATASETS[name]["root"])
        for name in d.REGISTRY_NAMES
    } == set(d.REGISTRY_NAMES)
    calls: list[tuple[str, str]] = []

    def entry(name: str, data_root: str) -> str:
        calls.append((name, data_root))
        return "report"

    monkeypatch.setattr(runners, "verify_environment_response_entry", entry)
    monkeypatch.setenv("DATA_ROOT", "/env-root")
    for name in d.REGISTRY_NAMES:
        assert d.verify_build(f"/store/data/torchcell/{name}/") == "report"
    assert d.verify_build("/x/dun1_sdl_confirmation_douglas2012", "/given") == "report"
    assert calls == [(name, "/env-root") for name in d.REGISTRY_NAMES] + [
        ("dun1_sdl_confirmation_douglas2012", "/given")
    ]
    with pytest.raises(ValueError, match="is not a Douglas 2012 store"):
        d.verify_build("/store/data/torchcell/other_douglas2012")
