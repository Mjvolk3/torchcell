# tests/torchcell/datasets/scerevisiae/test_kofoed2015.py
# [[tests.torchcell.datasets.scerevisiae.test_kofoed2015]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_kofoed2015.py
"""Kofoed 2015 loader: barcode intensities (Table S4) and P-body formation (Table S5).

No library in the env writes a BIFF ``.xls``, so each raw workbook is a placeholder and
``read_sheet_rows`` (the file-loader boundary) is monkeypatched to return the sheet rows
as xlrd would; everything downstream runs for real, and no genome is consulted.

Synthetic Table S4 (title, two blank rows, two heading rows, then data rows):

    scrapate block              competitive-growth block (Ctrl, Exp, SD, SD per block)
    YAL001C   100.0  N/A        YAL001C downtag  37C 110 55 1.0 2.0 | 34C 9 8 .1 .2 ...
    YAL002W   N/A    N/A        YAL002W-A uptag  37C 420 400 3.0 4.0
    YAL002W-A 300.0  400.0      YAL002W-A uptag  37C 40 30 5.0 6.0   (a repeated label)
    YBR003W   800.0  50.0       YBR003W downtag  37C 790 20 7.0 8.0
    (blank)                     YBR003W uptag    37C 60 61 9.0 10.0

5 scrapate records in sheet order (downtag before uptag in a row): YAL001C downtag,
YAL002W-A downtag, YAL002W-A uptag, YBR003W downtag, YBR003W uptag; 3 cells read N/A.
5 growth records, each with its own reference carrying the row's 37C control. The
34C, 30c and 25c blocks are counted and held out: 3 x 5 = 15.

Synthetic Table S5: three allele rows (one ORF and one allele with a trailing space, one
ORF ``YDR180w`` that is not systematic form) and the ``Wildtype`` row.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xlrd

from torchcell.data import RawSha256MismatchError
from torchcell.datamodels.media import SC_URA, YPD_AGAR, YPD_LIQUID
from torchcell.datamodels.morphology_features import (
    KOFOED2015_PBODY_ASSAY,
    MORPHOLOGY_ASSAYS,
    MorphologyFeatureGroup,
    MorphologyStatistic,
)
from torchcell.datamodels.schema import (
    ABSOLUTE_MEASUREMENT_TYPES,
    RELEASED_KIND_SO,
    AssayType,
    ConditionalAlleleClass,
    ConditionalAllelePerturbation,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    Genotype,
    MeasurementType,
    MorphologyExperiment,
    MorphologyExperimentReference,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import kofoed2015 as m
from torchcell.verification.sourced import ProvenanceGapReason, SourcedValue

SYMBOL = "Percent of cells with P-bodies"


def _growth_cells(c37: tuple[float, float, float, float], seed: float) -> list[float]:
    """The 16 competitive-growth cells of one row: the 37C block, then three others."""
    other = [9.0 + seed, 8.0 + seed, 0.1, 0.2]
    return [*c37, *other, *[v + 1.0 for v in other], *[v + 2.0 for v in other]]


def s4_rows() -> list[list[Any]]:
    """The synthetic Table S4 sheet described in the module docstring."""
    blank = [""] * 22
    heading = list(blank)
    columns = list(blank)
    for (r, c), text in m.S4_HEADER.items():
        (heading if r == 3 else columns)[c] = text
    data: list[tuple[list[Any], list[Any]]] = [
        (
            ["YAL001C", 100.0, "N/A"],
            ["YAL001C", "downtag", *_growth_cells((110.0, 55.0, 1.0, 2.0), 0.0)],
        ),
        (
            ["YAL002W ", "N/A", "N/A"],
            ["YAL002W-A", "uptag", *_growth_cells((420.0, 400.0, 3.0, 4.0), 30.0)],
        ),
        (
            ["YAL002W-A", 300.0, 400.0],
            ["YAL002W-A", "uptag", *_growth_cells((40.0, 30.0, 5.0, 6.0), 5.0)],
        ),
        (
            ["YBR003W", 800.0, 50.0],
            ["YBR003W", "downtag", *_growth_cells((790.0, 20.0, 7.0, 8.0), 70.0)],
        ),
        (
            ["", "", ""],
            ["YBR003W", "uptag", *_growth_cells((60.0, 61.0, 9.0, 10.0), 2.0)],
        ),
    ]
    return [
        [m.S4_TITLE, *[""] * 21],
        list(blank),
        list(blank),
        heading,
        columns,
        *[[*left, "", *right] for left, right in data],
    ]


def s5_rows() -> list[list[Any]]:
    """The synthetic Table S5 sheet described in the module docstring."""
    return [
        [m.S5_TITLE, "", "", ""],
        [m._S5_FOOTNOTE.quote, "", "", ""],
        list(m.S5_HEADER),
        ["YGL233W", "sec15-1", 102.0, 0.75],
        ["YDL132W ", "CDC53-PH1", 94.0, 0.5],
        ["YDR180w", "scc2-4 ", 50.0, 0.4],
        ["", "", "", ""],
        ["Wildtype", "-", 459.0, 0.125],
    ]


@pytest.fixture
def barcode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The barcode dataset built from the synthetic Table S4."""
    root = tmp_path / "barcode"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / m.TABLE_S4_NAME).write_bytes(b"placeholder")
    monkeypatch.setattr(m, "read_sheet_rows", lambda path: s4_rows())
    monkeypatch.setattr(m, "EXPECTED_SCRAPATE_ROWS", 4)
    monkeypatch.setattr(m, "EXPECTED_NOT_ON_ARRAY_CELLS", 3)
    monkeypatch.setattr(m, "EXPECTED_SCRAPATE_RECORDS", 5)
    monkeypatch.setattr(m, "EXPECTED_GROWTH_ROWS", 5)
    monkeypatch.setattr(m, "EXPECTED_REPEATED_LABELS", 1)
    return m.BarcodeIntensityKofoed2015Dataset(root=str(root))


@pytest.fixture
def pbody(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The P-body dataset built from the synthetic Table S5."""
    root = tmp_path / "pbody"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / m.TABLE_S5_NAME).write_bytes(b"placeholder")
    monkeypatch.setattr(m, "read_sheet_rows", lambda path: s5_rows())
    monkeypatch.setattr(m, "EXPECTED_PBODY_ROWS", 4)
    monkeypatch.setattr(m, "EXPECTED_PBODY_RECORDS", 3)
    return m.PBodyKofoed2015Dataset(root=str(root))


# ----------------------------------------------------------------------------- #
# schema and vocabulary additions
# ----------------------------------------------------------------------------- #
def test_barcode_intensity_is_an_absolute_measurement_type() -> None:
    assert MeasurementType.barcode_intensity.value == "barcode_intensity"
    assert MeasurementType.barcode_intensity in ABSOLUTE_MEASUREMENT_TYPES


def test_fluorescent_protein_tag_is_a_released_kind_with_its_so_pair() -> None:
    assert RELEASED_KIND_SO[ReleasedKind.fluorescent_protein_tag] == (
        "SO:0001218",
        "transgenic_insertion",
    )
    assert m.lsm1_gfp().mechanism_so == ("SO:0001218", "transgenic_insertion")


def test_the_pbody_assay_is_one_fraction_feature_keyed_by_the_table_header() -> None:
    assert MORPHOLOGY_ASSAYS["kofoed2015_lsm1_gfp_pbody"] is KOFOED2015_PBODY_ASSAY
    (feature,) = KOFOED2015_PBODY_ASSAY.features
    assert feature.symbol == SYMBOL == m.S5_HEADER[3]
    assert feature.statistic is MorphologyStatistic.fraction_of_cells
    assert feature.group is MorphologyFeatureGroup.subcellular_structure
    assert feature.unit is None
    assert KOFOED2015_PBODY_ASSAY.value_symbols == frozenset({SYMBOL})


def test_every_sourced_value_is_pinned_to_the_paper_or_a_table() -> None:
    sourced = {k: v for k, v in vars(m).items() if isinstance(v, SourcedValue)}
    assert len(sourced) == 14
    pins = {
        "paper.md": m._PAPER_MD_SHA256,
        "si/si7.xls": m.TABLE_S4_SHA256,
        "si/si8.xls": m.TABLE_S5_SHA256,
    }
    for value in sourced.values():
        assert value.provenance.citation_key == "kofoedUpdatedCollectionSequence2015"
        assert value.provenance.sha256 == pins[value.provenance.source_uri]
        assert value.quote
    assert m._TRIPLICATE.value == 3
    assert m._STDEV_HEADER.value is UncertaintyType.sample_sd
    assert m._GROWTH.value == {"medium": YPD_LIQUID.name, "generations": 20.0}
    assert m._PBODY_CULTURE.value == {
        "medium": SC_URA.name,
        "temperature": 37.0,
        "hours": 2.0,
    }
    assert "\x01" in m._GROWTH.quote


# ----------------------------------------------------------------------------- #
# Table S4 parsing
# ----------------------------------------------------------------------------- #
def test_parse_table_s4_reads_both_blocks_and_counts_the_cells_that_are_no_value() -> (
    None
):
    table = m.parse_table_s4(s4_rows())
    assert table.n_scrapate_rows == 4
    assert table.not_on_array == [
        ("YAL001C", "uptag"),
        ("YAL002W", "downtag"),
        ("YAL002W", "uptag"),
    ]
    assert [(c.gene, c.tag, c.intensity) for c in table.scrapate] == [
        ("YAL001C", "downtag", 100.0),
        ("YAL002W-A", "downtag", 300.0),
        ("YAL002W-A", "uptag", 400.0),
        ("YBR003W", "downtag", 800.0),
        ("YBR003W", "uptag", 50.0),
    ]
    assert [(r.gene, r.tag) for r in table.growth] == [
        ("YAL001C", "downtag"),
        ("YAL002W-A", "uptag"),
        ("YAL002W-A", "uptag"),
        ("YBR003W", "downtag"),
        ("YBR003W", "uptag"),
    ]
    first = table.growth[0]
    assert first.ctrl_avg == {"37C": 110.0, "34C": 9.0, "30c": 10.0, "25c": 11.0}
    assert first.exp_avg == {"37C": 55.0, "34C": 8.0, "30c": 9.0, "25c": 10.0}
    assert first.stdev_ctrl == {"37C": 1.0, "34C": 0.1, "30c": 1.1, "25c": 2.1}
    assert first.stdev_exp == {"37C": 2.0, "34C": 0.2, "30c": 1.2, "25c": 2.2}


def test_block_alignment_is_the_log2_pearson_r_against_the_scrapate_reading() -> None:
    table = m.parse_table_s4(s4_rows())
    scrapate = np.log2(np.array([100.0, 400.0, 400.0, 800.0, 50.0]) + 1.0)
    ctrl37 = np.log2(np.array([110.0, 420.0, 40.0, 790.0, 60.0]) + 1.0)
    ctrl34 = np.log2(np.array([9.0, 39.0, 14.0, 79.0, 11.0]) + 1.0)
    observed = m.block_alignment(table)
    assert list(observed) == ["37C", "34C", "30c", "25c"]
    assert observed["37C"] == pytest.approx(float(np.corrcoef(scrapate, ctrl37)[0, 1]))
    assert observed["34C"] == pytest.approx(float(np.corrcoef(scrapate, ctrl34)[0, 1]))


def test_parse_table_s4_refuses_another_layout() -> None:
    with pytest.raises(m.TableFormatError, match="Table S4 title cell reads None"):
        m.parse_table_s4([])
    rows = s4_rows()
    rows[0][0] = "Table S4"
    with pytest.raises(m.TableFormatError, match="title cell reads 'Table S4'"):
        m.parse_table_s4(rows)
    rows = s4_rows()
    rows[3][10] = "33C"
    with pytest.raises(
        m.TableFormatError, match=r"cell \(3, 10\) reads '33C', expected '34C'"
    ):
        m.parse_table_s4(rows)
    rows = s4_rows()
    rows[5][2] = "n.d."
    with pytest.raises(
        m.TableFormatError, match="row 5: scrapate uptag cell reads 'n.d.'"
    ):
        m.parse_table_s4(rows)
    rows = s4_rows()
    rows[6][5] = "midtag"
    with pytest.raises(m.TableFormatError, match="row 6: Tag reads 'midtag'"):
        m.parse_table_s4(rows)
    rows = s4_rows()
    rows[7][9] = ""
    with pytest.raises(
        m.TableFormatError, match="row 7: a competitive-growth cell is not a number"
    ):
        m.parse_table_s4(rows)


# ----------------------------------------------------------------------------- #
# Table S5 parsing
# ----------------------------------------------------------------------------- #
def test_parse_table_s5_strips_cells_and_separates_the_wildtype_row() -> None:
    table = m.parse_table_s5(s5_rows())
    assert [(r.orf, r.allele, r.n_cells, r.fraction) for r in table.alleles] == [
        ("YGL233W", "sec15-1", 102, 0.75),
        ("YDL132W", "CDC53-PH1", 94, 0.5),
        ("YDR180w", "scc2-4", 50, 0.4),
    ]
    assert table.wildtype == m.PBodyRow(
        orf="Wildtype", allele="-", n_cells=459, fraction=0.125
    )


def test_parse_table_s5_refuses_another_layout() -> None:
    with pytest.raises(m.TableFormatError, match="Table S5 title cell reads None"):
        m.parse_table_s5([])
    rows = s5_rows()
    rows[1][0] = "no footnote"
    with pytest.raises(m.TableFormatError, match="footnote cell reads 'no footnote'"):
        m.parse_table_s5(rows)
    rows = s5_rows()
    rows[2][2] = "n"
    with pytest.raises(m.TableFormatError, match="Table S5 header reads"):
        m.parse_table_s5(rows)
    rows = s5_rows()
    rows[3][2] = 102.5
    with pytest.raises(m.TableFormatError, match="row 3: N 102.5 or fraction 0.75"):
        m.parse_table_s5(rows)
    rows = s5_rows()
    rows[4][3] = "half"
    with pytest.raises(m.TableFormatError, match="row 4: N 94.0 or fraction 'half'"):
        m.parse_table_s5(rows)
    with pytest.raises(m.TableFormatError, match="has 0 'Wildtype' rows"):
        m.parse_table_s5(s5_rows()[:-1])


# ----------------------------------------------------------------------------- #
# genotype and environment
# ----------------------------------------------------------------------------- #
def test_a_systematic_identifier_is_placed_and_any_other_token_is_released() -> None:
    placed = m.ts_allele("YGL233W", "sec15-1")
    assert placed == ConditionalAllelePerturbation(
        systematic_gene_name="YGL233W",
        perturbed_gene_name="YGL233W",
        allele_class=ConditionalAlleleClass.temperature_sensitive,
        allele_name="sec15-1",
        marker="URA3",
        collection="diploid-shuffle ts allele collection (Kofoed et al. 2015)",
    )
    assert m.ts_allele("YAL034W-A").allele_name is None  # type: ignore[union-attr]
    released = m.ts_allele("YDR180w", "scc2-4")
    assert released == ReleasedIdentifierPerturbation(
        systematic_gene_name="YDR180w",
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name="YDR180w",
        identifier_kind="ORF column entry, as the table writes it",
        strain_label="scc2-4",
        released_kind=ReleasedKind.sequence_allele,
        cassette="URA3",
        collection="diploid-shuffle ts allele collection (Kofoed et al. 2015)",
    )


def test_the_lsm1_gfp_marker_is_stored_under_the_name_the_methods_write() -> None:
    assert m.lsm1_gfp() == ReleasedIdentifierPerturbation(
        systematic_gene_name="LSM1",
        gene_namespace="scerevisiae_s288c_sgd_systematic",
        perturbed_gene_name="LSM1",
        identifier_kind="gene name, as the Methods write it",
        strain_label="LSM1-GFP::NatMX",
        released_kind=ReleasedKind.fluorescent_protein_tag,
        cassette="NatMX",
        collection="yeast GFP collection (Huh et al. 2003)",
    )


def test_environments_state_what_the_paper_states_and_gap_the_rest() -> None:
    scrapate = m.scrapate_environment()
    assert scrapate.media == YPD_AGAR
    assert scrapate.temperature is not None and scrapate.temperature.value == 25.0
    assert scrapate.aerobicity is None
    assert scrapate.gapped_fields() == {"aerobicity"}
    growth = m.growth_environment()
    assert growth.media == YPD_LIQUID
    assert growth.temperature is not None and growth.temperature.value == 37.0
    assert growth.duration_generations == 20.0
    control = m.control_environment()
    assert control.media == YPD_LIQUID
    assert control.temperature is None
    assert control.gapped_fields() == {"aerobicity", "temperature"}
    pbody = m.pbody_environment()
    assert pbody.media == SC_URA
    assert pbody.temperature is not None and pbody.temperature.value == 37.0
    assert pbody.duration_hours == 2.0
    reference = m.genome_reference()
    assert (reference.species, reference.strain, reference.ploidy) == (
        "Saccharomyces cerevisiae",
        "S288C",
        "haploid",
    )


# ----------------------------------------------------------------------------- #
# the barcode build
# ----------------------------------------------------------------------------- #
def test_barcode_build_stores_every_scrapate_value_then_every_37c_row(
    barcode: Any,
) -> None:
    assert len(barcode) == 10
    assert barcode.experiment_class is EnvironmentResponseExperiment
    assert barcode.reference_class is EnvironmentResponseExperimentReference
    assert barcode.raw_file_names == ["si7.xls"]
    assert m.BarcodeIntensityKofoed2015Dataset.organism.value == "scerevisiae"
    stored = [
        (
            d["experiment"]["genotype"]["perturbations"][0]["systematic_gene_name"],
            d["experiment"]["phenotype"]["replicate_id"],
            d["experiment"]["phenotype"]["environment_response"],
            d["experiment"]["environment"]["temperature"]["value"],
        )
        for d in (barcode[i] for i in range(10))
    ]
    assert stored == [
        ("YAL001C", "downtag", 100.0, 25.0),
        ("YAL002W-A", "downtag", 300.0, 25.0),
        ("YAL002W-A", "uptag", 400.0, 25.0),
        ("YBR003W", "downtag", 800.0, 25.0),
        ("YBR003W", "uptag", 50.0, 25.0),
        ("YAL001C", "downtag", 55.0, 37.0),
        ("YAL002W-A", "uptag", 400.0, 37.0),
        ("YAL002W-A", "uptag", 30.0, 37.0),
        ("YBR003W", "downtag", 20.0, 37.0),
        ("YBR003W", "uptag", 61.0, 37.0),
    ]


def test_a_scrapate_record_is_one_value_with_typed_gaps_and_no_control(
    barcode: Any,
) -> None:
    record = barcode[0]
    experiment = EnvironmentResponseExperiment(**record["experiment"])
    phenotype = experiment.phenotype
    assert phenotype.measurement_type is MeasurementType.barcode_intensity
    assert phenotype.assay_type is AssayType.other
    assert phenotype.environment_response == 100.0
    assert phenotype.environment_response_uncertainty is None
    assert phenotype.n_samples is None and phenotype.sample_unit is None
    assert phenotype.gapped_fields() == {"n_samples", "sample_unit"}
    assert phenotype.units == m.SCRAPATE_UNITS
    assert experiment.environment == m.scrapate_environment()
    assert isinstance(experiment.genotype, Genotype)
    assert experiment.genotype.perturbations == [m.ts_allele("YAL001C")]
    reference = EnvironmentResponseExperimentReference(**record["reference"])
    assert reference.environment_reference == m.scrapate_environment()
    assert reference.phenotype_reference.environment_response is None
    assert reference.phenotype_reference.gapped_fields() == {
        "environment_response",
        "n_samples",
        "sample_unit",
    }
    assert {gap.reason for gap in reference.phenotype_reference.provenance_gaps} == {
        ProvenanceGapReason.not_reported_by_primary
    }
    assert record["publication"]["doi"] == "10.1534/g3.115.019174"


def test_a_growth_record_stores_exp_avg_and_its_reference_the_rows_control(
    barcode: Any,
) -> None:
    record = barcode[8]
    experiment = EnvironmentResponseExperiment(**record["experiment"])
    phenotype = experiment.phenotype
    assert phenotype.measurement_type is MeasurementType.barcode_intensity
    assert phenotype.assay_type is AssayType.pooled_competitive_growth_barcode
    assert phenotype.environment_response == 20.0
    assert phenotype.environment_response_uncertainty == 8.0
    assert phenotype.environment_response_uncertainty_type is UncertaintyType.sample_sd
    assert phenotype.n_samples == 3
    assert phenotype.sample_unit is SampleUnit.biological_replicate
    assert phenotype.environment_response_se == pytest.approx(8.0 / 3**0.5)
    assert phenotype.replicate_id == "downtag"
    assert phenotype.units == m.GROWTH_UNITS
    assert experiment.environment == m.growth_environment()
    reference = EnvironmentResponseExperimentReference(**record["reference"])
    assert reference.genome_reference == m.genome_reference()
    assert reference.environment_reference == m.control_environment()
    control = reference.phenotype_reference
    assert control.environment_response == 790.0
    assert control.environment_response_uncertainty == 7.0
    assert control.n_samples == 3
    assert control.replicate_id == "downtag"


def test_a_repeated_label_is_two_records_with_their_own_values(barcode: Any) -> None:
    first, second = barcode[6], barcode[7]
    assert first["experiment"]["genotype"] == second["experiment"]["genotype"]
    assert first["experiment"]["phenotype"]["environment_response"] == 400.0
    assert second["experiment"]["phenotype"]["environment_response"] == 30.0
    assert first["reference"]["phenotype_reference"]["environment_response"] == 420.0
    assert second["reference"]["phenotype_reference"]["environment_response"] == 40.0


def test_barcode_ledger_accounts_for_every_cell(barcode: Any) -> None:
    ledger = json.loads((Path(barcode.root) / m.LEDGER_FILENAME).read_text())
    alignment = ledger.pop("control_vs_scrapate_r")
    assert list(alignment) == ["37C", "34C", "30c", "25c"]
    assert ledger == {
        "dataset": "BarcodeIntensityKofoed2015Dataset",
        "n_scrapate_rows": 4,
        "n_scrapate_cells": 8,
        "n_not_on_array_cells": 3,
        "not_on_array": [
            ["YAL001C", "uptag"],
            ["YAL002W", "downtag"],
            ["YAL002W", "uptag"],
        ],
        "n_scrapate_records": 5,
        "n_growth_rows": 5,
        "n_growth_records": 5,
        "n_records": 10,
        "stored_block": "37C",
        "held_out": [
            {"block": block, "n_rows": 5, "reason": m.HELD_OUT_REASON}
            for block in ("34C", "30c", "25c")
        ],
        "n_held_out": 15,
        "repeated_labels": [{"gene": "YAL002W-A", "tag": "uptag", "n_rows": 2}],
    }
    assert ledger["n_scrapate_cells"] == (
        ledger["n_scrapate_records"] + ledger["n_not_on_array_cells"]
    )


def test_released_counts_are_the_pinned_tables_counts() -> None:
    assert m.EXPECTED_SCRAPATE_RECORDS == 2 * 600 - 25 == 1175
    assert m.EXPECTED_BARCODE_RECORDS == 1175 + 1183 == 2358
    assert m.EXPECTED_HELD_OUT == 3 * 1183 == 3549
    assert (m.EXPECTED_PBODY_ROWS, m.EXPECTED_PBODY_RECORDS) == (170, 169)
    assert m.STORED_BLOCK == "37C" and m.HELD_OUT_BLOCKS == ("34C", "30c", "25c")
    assert set(m.S4_BLOCKS) == {m.STORED_BLOCK, *m.HELD_OUT_BLOCKS}


def test_barcode_build_refuses_a_table_with_other_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "barcode"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / m.TABLE_S4_NAME).write_bytes(b"placeholder")
    monkeypatch.setattr(m, "read_sheet_rows", lambda path: s4_rows())
    with pytest.raises(m.TableFormatError) as info:
        m.BarcodeIntensityKofoed2015Dataset(root=str(root))
    assert str(info.value) == (
        "Table S4 counts (scrapate rows, N/A cells, scrapate records, growth rows, "
        "repeated labels) are (4, 3, 5, 5, 1), expected (600, 25, 1175, 1183, 8)"
    )
    assert not (root / "processed" / "lmdb").exists()


# ----------------------------------------------------------------------------- #
# the P-body build
# ----------------------------------------------------------------------------- #
def test_pbody_build_is_one_record_per_allele_row(pbody: Any) -> None:
    assert len(pbody) == 3
    assert pbody.experiment_class is MorphologyExperiment
    assert pbody.reference_class is MorphologyExperimentReference
    assert pbody.raw_file_names == ["si8.xls"]
    assert m.PBodyKofoed2015Dataset.organism.value == "scerevisiae"
    experiment = MorphologyExperiment(**pbody[1]["experiment"])
    assert isinstance(experiment.genotype, Genotype)
    # Genotype orders its perturbations by name, so LSM1 precedes the ORF.
    assert experiment.genotype.perturbations == [
        m.lsm1_gfp(),
        m.ts_allele("YDL132W", "CDC53-PH1"),
    ]
    assert experiment.environment == m.pbody_environment()
    assert experiment.phenotype.assay == "kofoed2015_lsm1_gfp_pbody"
    assert experiment.phenotype.morphology == {SYMBOL: 0.5}
    assert experiment.phenotype.n_samples == 94
    assert experiment.phenotype.sample_unit is SampleUnit.cell
    marker, released = pbody[2]["experiment"]["genotype"]["perturbations"]
    assert marker["systematic_gene_name"] == "LSM1"
    assert released["perturbation_type"] == "released_identifier"
    assert released["systematic_gene_name"] == "YDR180w"
    assert released["strain_label"] == "scc2-4"


def test_the_wildtype_row_is_the_reference_of_every_pbody_record(pbody: Any) -> None:
    references = [pbody[i]["reference"] for i in range(3)]
    assert references[0] == references[1] == references[2]
    reference = MorphologyExperimentReference(**references[0])
    assert reference.genome_reference == m.genome_reference()
    assert reference.environment_reference == m.pbody_environment()
    assert reference.phenotype_reference.morphology == {SYMBOL: 0.125}
    assert reference.phenotype_reference.n_samples == 459
    assert reference.phenotype_reference.sample_unit is SampleUnit.cell
    ledger = json.loads((Path(pbody.root) / m.LEDGER_FILENAME).read_text())
    assert ledger == {
        "dataset": "PBodyKofoed2015Dataset",
        "n_rows": 4,
        "n_allele_rows": 3,
        "n_wildtype_rows": 1,
        "n_records": 3,
        "n_under_systematic_name": 2,
        "n_under_released_identifier": 1,
        "wildtype_rule": m.WILDTYPE_RULE,
    }


def test_pbody_build_refuses_a_table_with_other_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "pbody"
    (root / "raw").mkdir(parents=True)
    (root / "raw" / m.TABLE_S5_NAME).write_bytes(b"placeholder")
    monkeypatch.setattr(m, "read_sheet_rows", lambda path: s5_rows())
    with pytest.raises(m.TableFormatError) as info:
        m.PBodyKofoed2015Dataset(root=str(root))
    assert str(info.value) == (
        "Table S5 has 4 rows and 3 allele rows, expected 170 and 169"
    )


# ----------------------------------------------------------------------------- #
# raw files
# ----------------------------------------------------------------------------- #
def test_download_copies_each_table_from_the_mirror_and_verifies_its_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    mirror = data_root / "torchcell-raw" / m.CITATION_KEY / "si"
    mirror.mkdir(parents=True)
    payload = {m.TABLE_S4_NAME: b"table s4 bytes", m.TABLE_S5_NAME: b"table s5 bytes"}
    for name, data in payload.items():
        (mirror / name).write_bytes(data)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    assert m.raw_mirror_dir() == str(data_root / "torchcell-raw" / m.CITATION_KEY)
    assert m.raw_mirror_dir("/x") == f"/x/torchcell-raw/{m.CITATION_KEY}"
    monkeypatch.setattr(
        m, "TABLE_S4_SHA256", hashlib.sha256(payload[m.TABLE_S4_NAME]).hexdigest()
    )
    monkeypatch.setattr(m, "read_sheet_rows", lambda path: s4_rows())
    for name, value in (
        ("EXPECTED_SCRAPATE_ROWS", 4),
        ("EXPECTED_NOT_ON_ARRAY_CELLS", 3),
        ("EXPECTED_SCRAPATE_RECORDS", 5),
        ("EXPECTED_GROWTH_ROWS", 5),
        ("EXPECTED_REPEATED_LABELS", 1),
    ):
        monkeypatch.setattr(m, name, value)
    dataset = m.BarcodeIntensityKofoed2015Dataset(root=str(tmp_path / "barcode"))
    assert (Path(dataset.raw_dir) / m.TABLE_S4_NAME).read_bytes() == b"table s4 bytes"
    dataset.download()  # a present file is left alone
    # Table S5 keeps its real pin, so the mirror's stand-in bytes are refused.
    with pytest.raises(RawSha256MismatchError, match=m.TABLE_S5_SHA256):
        m.PBodyKofoed2015Dataset(root=str(tmp_path / "pbody"))
    assert not (tmp_path / "pbody" / "raw" / m.TABLE_S5_NAME).exists()


def test_a_raw_file_off_the_pin_is_refused_at_build_time(off_pin_raw: Any) -> None:
    staged = off_pin_raw(m, [m.TABLE_S4_NAME])
    raw = staged.root / "raw" / m.TABLE_S4_NAME
    with pytest.raises(RawSha256MismatchError) as info:
        m.BarcodeIntensityKofoed2015Dataset(root=str(staged.root))
    assert str(info.value) == (
        f"sha256 mismatch for {raw}: expected {m.TABLE_S4_SHA256}, "
        f"observed {staged.observed}"
    )
    assert not (staged.root / "processed" / "lmdb").exists()


def test_read_sheet_rows_returns_the_first_sheet_row_by_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Sheet:
        nrows = 2

        def row_values(self, r: int) -> list[Any]:
            return [["a", 1.0], ["b", 2.0]][r]

    class Book:
        def sheet_by_index(self, index: int) -> Sheet:
            assert index == 0
            return Sheet()

    opened: list[str] = []

    def open_workbook(path: str) -> Book:
        opened.append(path)
        return Book()

    monkeypatch.setattr(xlrd, "open_workbook", open_workbook)
    assert m.read_sheet_rows("/raw/si7.xls") == [["a", 1.0], ["b", 2.0]]
    assert opened == ["/raw/si7.xls"]


def test_inline_construction_hooks_are_inert(barcode: Any, pbody: Any) -> None:
    for dataset in (barcode, pbody):
        assert dataset.preprocess_raw("df") == "df"
        with pytest.raises(NotImplementedError):
            dataset.create_experiment()


@pytest.mark.data
def test_real_tables_give_the_pinned_counts_and_named_values() -> None:
    """The pinned workbooks in the raw mirror: 1,175 scrapate values, 1,183 growth
    rows (of which only the 37C block is aligned with its labels), 169 allele rows and
    one wild-type row, with named cells as released.
    """
    mirror = Path(m.raw_mirror_dir(os.environ["DATA_ROOT"])) / "si"
    s4_path, s5_path = mirror / m.TABLE_S4_NAME, mirror / m.TABLE_S5_NAME
    assert hashlib.sha256(s4_path.read_bytes()).hexdigest() == m.TABLE_S4_SHA256
    assert hashlib.sha256(s5_path.read_bytes()).hexdigest() == m.TABLE_S5_SHA256
    s4 = m.parse_table_s4(m.read_sheet_rows(str(s4_path)))
    assert (s4.n_scrapate_rows, len(s4.not_on_array), len(s4.scrapate)) == (
        600,
        25,
        1175,
    )
    assert len(s4.growth) == 1183
    assert s4.scrapate[0] == m.ScrapateCell(
        gene="YAL025C", tag="uptag", intensity=1877.3
    )
    first, last = s4.growth[0], s4.growth[-1]
    assert (first.gene, first.tag) == ("YAL025C", "uptag")
    assert first.ctrl_avg["37C"] == 903.4
    assert first.exp_avg["37C"] == pytest.approx(551.4333333333333)
    assert first.stdev_exp["37C"] == pytest.approx(882.3664620401963)
    assert (last.gene, last.tag) == ("YPR190C", "uptag")
    assert last.exp_avg["37C"] == pytest.approx(246.83333333333334)
    alignment = m.block_alignment(s4)
    assert alignment["37C"] == pytest.approx(0.846, abs=5e-4)
    assert all(abs(alignment[block]) < 0.005 for block in m.HELD_OUT_BLOCKS)
    s5 = m.parse_table_s5(m.read_sheet_rows(str(s5_path)))
    assert len(s5.alleles) == 169
    assert s5.alleles[0] == m.PBodyRow(
        orf="YGL233W", allele="sec15-1", n_cells=102, fraction=100 / 102
    )
    assert s5.wildtype == m.PBodyRow(
        orf="Wildtype", allele="-", n_cells=459, fraction=70 / 459
    )
    assert [row.orf for row in s5.alleles if not m._SYSTEMATIC_RE.match(row.orf)] == [
        "YDR180w"
    ]
    paper = (
        Path(os.environ["DATA_ROOT"])
        / "torchcell-library"
        / m.CITATION_KEY
        / "paper.md"
    )
    text = paper.read_text()
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == m._PAPER_MD_SHA256
    for value in vars(m).values():
        if (
            isinstance(value, SourcedValue)
            and value.provenance.source_uri == "paper.md"
        ):
            assert value.quote in text
