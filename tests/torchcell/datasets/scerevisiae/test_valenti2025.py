# tests/torchcell/datasets/scerevisiae/test_valenti2025.py
# [[tests.torchcell.datasets.scerevisiae.test_valenti2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_valenti2025.py
"""Valenti 2025 loader: growth ratios, GFP triplets, the ledger and the new schema leaf.

Table S1 is written synthetically with openpyxl in the release's own two-row header
layout (group names only on the first column of each group), so the header carry-forward,
the column lookup and both builds run for real without the raw mirror or a genome.

    strain            growth rich / minimal / respiration   GFP triplets present
    YAL001C  TFC3     1.5    / 0.75   / 0                   all eight
    YBR002C  RER2     N/A    / 0.25   / N/A                 the four long-induction ones
    YCR003W  (blank)  2      / N/A    / 1.25                all eight

Growth records, medium by medium in sheet order: rich YAL001C 1.5, YCR003W 2.0; minimal
YAL001C 0.75, YBR002C 0.25; respiration YAL001C 0.0, YCR003W 1.25. Six records from six
released numbers, three ``N/A`` cells, reference index [[0, 1], [2, 3], [4, 5]].

Fluorescence records, session by session: the four short-induction sessions hold two
strains each and the four long-induction sessions three each, 8 + 12 = 20 records from
20 released triplets and 4 ``N/A`` triplets. A triplet's values are generated from the
strain and session position (``_triplet``) so every named record below has one value.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, cast

import openpyxl
import pytest
from pydantic import ValidationError

from torchcell.data import (
    ExperimentDataset,
    ExperimentReferenceIndex,
    Organism,
    RawSha256MismatchError,
    verify_raw_files,
)
from torchcell.datamodels import schema as s
from torchcell.datasets.scerevisiae import valenti2025 as m
from torchcell.verification.sourced import ProvenanceGapReason

NA = m.NOT_AVAILABLE
_STRAINS: list[tuple[str, str | None]] = [
    ("YAL001C", "TFC3"),
    ("YBR002C", "RER2"),
    ("YCR003W", None),
]
_GROWTH: list[tuple[Any, Any, Any]] = [(1.5, 0.75, 0), (NA, 0.25, NA), (2, NA, 1.25)]
#: Strains (by row) that have a short-induction triplet; every strain has the long ones.
_SHORT_ROWS = {0, 2}

_MT_MEAN = "Mean MT per cell fluorescence quantification,  long induction "
_MT_TOTAL = "Total MT per cell fluorescence quantification,  long induction"
_MITO_COUNT = "Mitochondria Count per cell,  long induction"
_SHORT_PCT = (
    "% reduction after 30 min for responsive, highly abundant, not essential strains"
)
_LONG_PCT = (
    "% reduction after 34h for responsive, highly abundant, not essential strains"
)


def _triplet(row: int, session: int) -> tuple[float, float, int]:
    """The synthetic (center, SD, n) of one strain in one session."""
    return (
        1000.0 * (session + 1) + row,
        10.0 * (session + 1) + row,
        100 + session + row,
    )


def _columns() -> list[tuple[str | None, str]]:
    """The synthetic sheet's (group cell, header) pairs, in the release's order."""
    columns: list[tuple[str | None, str]] = [
        ("General information", m.SYSTEMATIC_HEADER),
        (None, m.GENE_NAME_HEADER),
        (None, "Description"),
        (m.GROWTH_GROUP, "Growth ratio rich media"),
        (None, "Essential for  rich media (ratio <0.5)"),
        (None, "Growth ratio minimal media"),
        (None, "Growth ratio respiration media"),
    ]
    by_group: dict[str, list[m.FluorescenceSession]] = {}
    for session in m.FLUORESCENCE_SESSIONS:
        by_group.setdefault(session.group, []).append(session)
    for group, sessions in by_group.items():
        first: str | None = group
        if "Mean cell" in group:
            columns.append((group, _SHORT_PCT if "short" in group else _LONG_PCT))
            first = None
        for session in sessions:
            for header in session.headers:
                columns.append((first, header))
                first = None
    for group in (_MT_MEAN, _MT_TOTAL, _MITO_COUNT):
        columns.extend([(group, "24h-Median"), (None, "24h-SD"), (None, "24h-n")])
    columns.append(("Mitochondrial alterations", "Summary"))
    return columns


def _rows() -> list[list[Any]]:
    """The three synthetic strain rows, aligned with ``_columns``."""
    rows: list[list[Any]] = []
    for position, (systematic, gene) in enumerate(_STRAINS):
        row: list[Any] = [systematic, gene, "synthetic"]
        rich, minimal, respiration = _GROWTH[position]
        row += [rich, "NO", minimal, respiration]
        index = 0
        groups: dict[str, list[m.FluorescenceSession]] = {}
        for session in m.FLUORESCENCE_SESSIONS:
            groups.setdefault(session.group, []).append(session)
        for group, sessions in groups.items():
            if "Mean cell" in group:
                row.append(12.5 if position == 0 else "Not calculated")
            for session in sessions:
                index = m.FLUORESCENCE_SESSIONS.index(session)
                if session.series == "short" and position not in _SHORT_ROWS:
                    row += [NA, NA, NA]
                else:
                    row += list(_triplet(position, index))
        for _ in range(3):
            row += [150.0, 5.0, 300] if position != 1 else [NA, NA, NA]
        row.append("ok")
        rows.append(row)
    return rows


def _write_table(
    raw: Path,
    *,
    rows: list[list[Any]] | None = None,
    columns: list[tuple[str | None, str]] | None = None,
    sheet: str = m.S1_SHEET,
) -> Path:
    """Write the synthetic Table S1 into ``raw`` and return its path."""
    raw.mkdir(parents=True, exist_ok=True)
    columns = _columns() if columns is None else columns
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = sheet
    worksheet.append([group for group, _ in columns])
    worksheet.append([header for _, header in columns])
    for row in _rows() if rows is None else rows:
        worksheet.append(row)
    path = raw / m.S1_FILENAME
    workbook.save(path)
    _write_s6(raw)
    return path


#: Synthetic Table S6: two wells, the second missing one reading, then a blank row.
_S6_WELLS: list[list[Any]] = [
    ["NO", 1, "A01", "Group 1", 1, "Control", *[100.0 + i for i in range(9)], 101.0],
    ["YES", 1, "A02", "Group 2", 2, "TOM20", *[50.0 + i for i in range(8)], None, 51.0],
    [None] * 16,
]


def _write_s6(
    raw: Path, *, headers: list[str] | None = None, sheet: str = m.S6_SHEET
) -> Path:
    """Write the synthetic Table S6 into ``raw`` in the release's two-row layout."""
    raw.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = sheet
    worksheet.append(["Basal"] * 3 + [None] * 13)
    worksheet.append(
        ["5µM 5-Ph-IAA for 7h", "Repetition", "Well", "Group", "ID", "Group"]
        + (list(m.S6_MEASUREMENT_HEADERS) if headers is None else headers)
        + ["Basal"]
    )
    for well in _S6_WELLS:
        worksheet.append(well)
    path = raw / m.S6_FILENAME
    workbook.save(path)
    return path


def _set(rows: list[list[Any]], row: int, group: str, header: str, value: Any) -> None:
    """Overwrite one synthetic cell, addressed like the loader addresses it."""
    carried: list[tuple[str, str]] = []
    current = ""
    for cell, name in _columns():
        current = current if cell is None else cell
        carried.append((current, name))
    rows[row][carried.index((group, header))] = value


@pytest.fixture
def growth(tmp_path: Path) -> m.DegronGrowthValenti2025Dataset:
    """The growth dataset built over the synthetic table."""
    _write_table(tmp_path / "raw")
    return m.DegronGrowthValenti2025Dataset(root=str(tmp_path))


@pytest.fixture
def fluorescence(tmp_path: Path) -> m.ProteinFluorescenceValenti2025Dataset:
    """The fluorescence dataset built over the synthetic table."""
    _write_table(tmp_path / "raw")
    return m.ProteinFluorescenceValenti2025Dataset(root=str(tmp_path))


def _record(dataset: Any, index: int) -> dict[str, Any]:
    return cast(dict[str, Any], dataset[index])


def _groups(dataset: ExperimentDataset) -> list[ExperimentReferenceIndex]:
    index = dataset.experiment_reference_index
    assert index is not None
    return index


# --------------------------------------------------------------------------- #
# the growth dataset
# --------------------------------------------------------------------------- #
def test_growth_stores_one_record_per_released_ratio(
    growth: m.DegronGrowthValenti2025Dataset,
) -> None:
    assert len(growth) == 6
    stored = [
        (
            next(
                p["systematic_gene_name"]
                for p in _record(growth, i)["experiment"]["genotype"]["perturbations"]
                if p["perturbation_type"] == "degron"
            ),
            _record(growth, i)["experiment"]["environment"]["media"]["base_medium"],
            _record(growth, i)["experiment"]["phenotype"]["environment_response"],
        )
        for i in range(6)
    ]
    assert stored == [
        ("YAL001C", "YPD", 1.5),
        ("YCR003W", "YPD", 2.0),
        ("YAL001C", "SD", 0.75),
        ("YBR002C", "SD", 0.25),
        ("YAL001C", "YP", 0.0),
        ("YCR003W", "YP", 1.25),
    ]
    assert growth.organism is Organism.scerevisiae
    assert growth.experiment_class is s.EnvironmentResponseExperiment
    assert growth.reference_class is s.EnvironmentResponseExperimentReference
    assert growth.raw_file_names == [m.S1_FILENAME, m.S6_FILENAME]
    assert [list(r.member_indices) for r in _groups(growth)] == [[0, 1], [2, 3], [4, 5]]


def test_growth_record_is_a_two_colony_ratio_against_the_uninduced_plate(
    growth: m.DegronGrowthValenti2025Dataset,
) -> None:
    record = _record(growth, 4)
    experiment = s.EnvironmentResponseExperiment(**record["experiment"])
    reference = s.EnvironmentResponseExperimentReference(**record["reference"])
    phenotype = experiment.phenotype
    assert phenotype.measurement_type is s.MeasurementType.condition_growth_ratio
    assert phenotype.assay_type is s.AssayType.colony_size_array
    assert phenotype.environment_response == 0.0
    assert (phenotype.n_samples, phenotype.sample_unit) == (2, s.SampleUnit.colony)
    assert phenotype.units == m.GROWTH_UNITS
    assert [(g.field, g.reason) for g in phenotype.provenance_gaps] == [
        ("environment_response_se", ProvenanceGapReason.not_reported_by_primary)
    ]
    environment = experiment.environment
    assert environment.media == m.YPGLYCEROL_PLATE
    assert environment.temperature == s.Temperature(value=30.0)
    assert environment.duration_hours == 96.0
    (dose,) = environment.perturbations
    dose = cast(s.SmallMoleculePerturbation, dose)
    assert dose.compound.name == "5-Ph-IAA"
    assert dose.concentration == s.Concentration(
        value=5.0, unit=s.ConcentrationUnit.micromolar
    )
    assert dose.solvent is not None
    assert (dose.solvent.name, dose.solvent.percent) == ("DMSO", 0.005)
    assert reference.environment_reference.perturbations == []
    assert reference.environment_reference.media == m.YPGLYCEROL_PLATE
    assert reference.environment_reference.duration_hours == 96.0
    assert reference.phenotype_reference.environment_response == 1.0
    assert reference.phenotype_reference.units == m.GROWTH_REFERENCE_UNITS
    assert reference.genome_reference.strain == "S288C"
    assert record["publication"]["doi"] == "10.1083/jcb.202409050"


def test_growth_columns_carry_their_own_medium_and_duration() -> None:
    assert [(c.key, c.duration_hours) for c in m.GROWTH_COLUMNS] == [
        ("rich", 48.0),
        ("minimal", 48.0),
        ("respiration", 96.0),
    ]
    assert [c.media for c in m.GROWTH_COLUMNS] == [
        m.YPD_PLATE,
        m.SD_MINIMAL_PLATE,
        m.YPGLYCEROL_PLATE,
    ]
    uninduced = m.growth_environment(m.GROWTH_COLUMNS[0], induced=False)
    assert uninduced.perturbations == []
    assert uninduced.duration_hours == 48.0


def test_media_state_the_paper_recipes() -> None:
    def amounts(media: s.Media) -> dict[str, tuple[float | None, str | None]]:
        return {
            c.compound.name: (
                None if c.concentration is None else c.concentration.value,
                None
                if c.concentration is None or c.concentration.unit is None
                else c.concentration.unit.value,
            )
            for c in media.components
        }

    pct = s.ConcentrationUnit.percent_w_v.value
    gl = s.ConcentrationUnit.g_per_l.value
    ug = s.ConcentrationUnit.ug_per_ml.value
    plate = {"agar": (2.2, pct), "nourseothricin": (0.2, gl), "G418": (0.5, gl)}
    ynb = "yeast nitrogen base (w/o amino acids, with ammonium sulfate)"
    assert amounts(m.YPD_PLATE) == {
        "yeast extract": (1.0, pct),
        "peptone": (2.0, pct),
        "D-glucose": (2.0, pct),
        **plate,
    }
    assert amounts(m.YPGLYCEROL_PLATE) == {
        "yeast extract": (1.0, pct),
        "peptone": (2.0, pct),
        "glycerol": (3.0, pct),
        **plate,
    }
    assert amounts(m.SD_MINIMAL_PLATE) == {
        ynb: (0.67, pct),
        "D-glucose": (2.0, pct),
        "L-histidine": (3.5, ug),
        "L-methionine": (4.0, ug),
        "uracil": (4.0, ug),
        **plate,
    }
    assert amounts(m.SD_COMPLETE) == {
        ynb: (0.67, pct),
        "D-glucose": (2.0, pct),
        "OMM amino acid mix (Hanscho et al., 2012)": (None, None),
    }
    assert (m.SD_COMPLETE.state, m.YPD_PLATE.state) == ("liquid", "solid")
    assert m.SD_COMPLETE.components[2].definition is (
        s.ComponentDefinition.composition_deferred
    )


def test_genotype_is_the_degron_fusion_plus_the_tir1_integration() -> None:
    genotype = m.library_genotype("YAL001C", "TFC3")
    by_type = {p.perturbation_type: p for p in genotype.perturbations}
    degron = cast(s.DegronPerturbation, by_type["degron"])
    tir1 = cast(s.GeneAdditionPerturbation, by_type["gene_addition"])
    assert (degron.systematic_gene_name, degron.perturbed_gene_name) == (
        "YAL001C",
        "TFC3",
    )
    assert (degron.degron, degron.terminus, degron.cassette) == (
        "AID*-eGFP",
        "C",
        "G418",
    )
    assert (degron.adaptor, degron.inducing_condition) == ("OsTIR1(F74G)", "5-Ph-IAA")
    assert degron.collection == "C' AID-GFP library"
    assert tir1.systematic_gene_name == "OsTIR1(F74G)"
    assert tir1.integration_locus == "BPT1"
    assert tir1.source_organism == m.TIR1_SOURCE
    assert tir1.is_heterologous is True
    assert tir1.placement is None
    assert [(g.field, g.reason) for g in tir1.provenance_gaps] == [
        ("placement", ProvenanceGapReason.not_released_by_primary)
    ]


def test_growth_ledger_counts_every_cell(
    growth: m.DegronGrowthValenti2025Dataset, tmp_path: Path
) -> None:
    ledger = json.loads((tmp_path / m.ACCOUNTING_FILENAME).read_text())
    assert ledger["dataset"] == "DegronGrowthValenti2025Dataset"
    assert (ledger["n_strain_rows"], ledger["n_not_orf_shaped_names"]) == (3, 0)
    assert (ledger["n_released"], ledger["n_stored"]) == (6, 6)
    assert [
        (c["column"], c["n_released"], c["n_not_available"], c["n_stored"])
        for c in ledger["columns"]
    ] == [
        ("Growth ratio rich media", 2, 1, 2),
        ("Growth ratio minimal media", 2, 1, 2),
        ("Growth ratio respiration media", 2, 1, 2),
    ]
    assert [
        (c["column"], c["n_released"], c["n_stored"]) for c in ledger["held_out"]
    ] == [
        (f"{_MT_MEAN} / 24h", 2, 0),
        (f"{_MT_TOTAL} / 24h", 2, 0),
        (f"{_MITO_COUNT} / 24h", 2, 0),
        (
            f"Mean cell fluorescence quantification, short induction / {_SHORT_PCT}",
            1,
            0,
        ),
        (f"Mean cell fluorescence quantification, long induction / {_LONG_PCT}", 1, 0),
        ("Table S6 (OCR) / Measurement 1 to Measurement 9", 17, 0),
    ]
    oxygen = ledger["held_out"][-1]
    assert (oxygen["n_rows"], oxygen["n_not_available"]) == (2, 1)
    assert [c["quote"] for c in ledger["held_out"]] == [
        m.SOURCED_VALUES["held_out_mitotracker"].quote
    ] * 3 + [m.SOURCED_VALUES["held_out_percent_reduction"].quote] * 2 + [
        m.SOURCED_VALUES["held_out_oxygen_consumption"].quote
    ]
    assert all(c["quote"] is None for c in ledger["columns"])
    assert "Table S6" in ledger["held_out_rule"]
    assert ledger["held_out_rule"] == m.HELD_OUT_RULE


def test_s6_layout_refusals(tmp_path: Path) -> None:
    bad_sheet = _write_s6(tmp_path / "a", sheet="Sheet")
    with pytest.raises(m.SheetLayoutError, match="no sheet named 'OCR'"):
        m.oxygen_consumption_count(str(bad_sheet))
    headers = list(m.S6_MEASUREMENT_HEADERS)
    headers[8] = "Measurement 8"
    duplicated = _write_s6(tmp_path / "b", headers=headers)
    with pytest.raises(m.SheetLayoutError, match="'Measurement 8', found 2"):
        m.oxygen_consumption_count(str(duplicated))
    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = m.S6_SHEET
    worksheet.append(["only one row"])
    short = tmp_path / "c.xlsx"
    workbook.save(short)
    with pytest.raises(m.SheetLayoutError, match="fewer than 2 header rows"):
        m.oxygen_consumption_count(str(short))


# --------------------------------------------------------------------------- #
# the fluorescence dataset
# --------------------------------------------------------------------------- #
def test_fluorescence_stores_one_record_per_released_triplet(
    fluorescence: m.ProteinFluorescenceValenti2025Dataset, tmp_path: Path
) -> None:
    assert len(fluorescence) == 20
    assert fluorescence.experiment_class is s.ProteinFluorescenceExperiment
    assert fluorescence.reference_class is s.ProteinFluorescenceExperimentReference
    tagged = [
        _record(fluorescence, i)["experiment"]["phenotype"]["tagged_protein"]
        for i in range(20)
    ]
    assert tagged == ["YAL001C", "YCR003W"] * 4 + ["YAL001C", "YBR002C", "YCR003W"] * 4
    assert [list(r.member_indices) for r in _groups(fluorescence)] == [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [8, 9, 10],
        [11, 12, 13],
        [14, 15, 16],
        [17, 18, 19],
    ]
    ledger = json.loads((tmp_path / m.ACCOUNTING_FILENAME).read_text())
    assert (ledger["n_released"], ledger["n_stored"]) == (20, 20)
    assert [(c["n_released"], c["n_not_available"]) for c in ledger["columns"]] == [
        (2, 1)
    ] * 4 + [(3, 0)] * 4
    assert ledger["columns"][5]["column"] == (
        "Mean cell fluorescence quantification, long induction / 24h"
    )


def test_fluorescence_record_keeps_the_released_triplet(
    fluorescence: m.ProteinFluorescenceValenti2025Dataset,
) -> None:
    # record 12: YBR002C in session 5 (long induction, after 24 h, mean per cell)
    record = _record(fluorescence, 12)
    experiment = s.ProteinFluorescenceExperiment(**record["experiment"])
    reference = s.ProteinFluorescenceExperimentReference(**record["reference"])
    session = m.FLUORESCENCE_SESSIONS[5]
    phenotype = experiment.phenotype
    assert phenotype.tagged_protein == "YBR002C"
    assert phenotype.protein_fluorescence == 6001.0
    assert phenotype.protein_fluorescence_uncertainty == 61.0
    assert (
        phenotype.protein_fluorescence_uncertainty_type is s.UncertaintyType.sample_sd
    )
    assert (phenotype.n_samples, phenotype.sample_unit) == (106, s.SampleUnit.cell)
    assert phenotype.protein_fluorescence_se == pytest.approx(61.0 / math.sqrt(106))
    assert phenotype.quantity is s.ProteinFluorescenceQuantity.mean_intensity_per_cell
    assert phenotype.reporter_gene == "eGFP"
    assert phenotype.readout is s.ReporterReadout.microscopy_fluorescence
    assert phenotype.signal_units == m.signal_units(session)
    assert "1,000 ms exposure, 80% 488 nm laser" in phenotype.signal_units
    environment = experiment.environment
    assert environment.media == m.SD_COMPLETE
    assert environment.temperature == s.Temperature(value=30.0)
    assert environment.duration_hours == 24.0
    assert len(environment.perturbations) == 1
    control = reference.phenotype_reference
    assert control.protein_fluorescence == 194.0
    assert control.tagged_protein is None
    assert control.protein_fluorescence_uncertainty is None
    assert control.n_samples is None
    assert sorted(g.field for g in control.provenance_gaps) == [
        "n_samples",
        "protein_fluorescence_se",
        "protein_fluorescence_uncertainty",
        "protein_fluorescence_uncertainty_type",
        "sample_unit",
    ]
    assert control.signal_units.endswith("(strain YMS3553, no GFP)")
    assert reference.environment_reference == environment


def test_sessions_carry_their_environment_and_their_control() -> None:
    assert [
        (x.key, x.quantity.value, x.induced_hours, x.autofluorescence)
        for x in m.FLUORESCENCE_SESSIONS
    ] == [
        ("short_before_mean", "mean_intensity_per_cell", None, 146.0),
        ("short_after_mean", "mean_intensity_per_cell", 0.5, 137.0),
        ("short_before_total", "total_intensity_per_cell", None, 130000.0),
        ("short_after_total", "total_intensity_per_cell", 0.5, 121000.0),
        ("long_before_mean", "mean_intensity_per_cell", None, 196.0),
        ("long_after_mean", "mean_intensity_per_cell", 24.0, 194.0),
        ("long_before_total", "total_intensity_per_cell", None, 148000.0),
        ("long_after_total", "total_intensity_per_cell", 24.0, 130000.0),
    ]
    before, after = m.FLUORESCENCE_SESSIONS[0], m.FLUORESCENCE_SESSIONS[1]
    assert before.headers == ("0min-Median", "0min-SD", "0min-n")
    quiet = m.fluorescence_environment(before)
    assert quiet.perturbations == [] and quiet.duration_hours is None
    assert quiet.temperature == s.Temperature(value=30.0)
    assert quiet.provenance_gaps == []
    induced = m.fluorescence_environment(after)
    assert induced.temperature is None
    assert [(g.field, g.reason) for g in induced.provenance_gaps] == [
        ("temperature", ProvenanceGapReason.not_reported_by_primary)
    ]
    assert induced.duration_hours == 0.5
    assert "500 ms exposure, 70% 488 nm laser" in m.signal_units(after)
    assert "total (summed) GFP intensity" in m.signal_units(m.FLUORESCENCE_SESSIONS[2])
    sourced = m.autofluorescence_sourced(after)
    assert sourced.value == 137.0
    assert sourced.quote.endswith("Autofluorescent geometric mean = 137 +/- 7")
    assert sourced.provenance.sha256 == m.S1_SHA256


def test_every_sourced_value_is_pinned_to_a_mirror_file() -> None:
    pins = {
        "paper.md": m._PAPER_MD_SHA256,
        m.S1_RELPATH: m.S1_SHA256,
        m.S2_RELPATH: m.S2_SHA256,
    }
    for key, sourced in m.SOURCED_VALUES.items():
        assert sourced.quote.strip(), key
        assert sourced.provenance.citation_key == m.CITATION_KEY, key
        assert sourced.provenance.sha256 == pins[sourced.provenance.source_uri], key
    assert m.SOURCED_VALUES["inducer"].value == 5.0
    assert m.SOURCED_VALUES["growth_design"].value == 2
    assert m.SOURCED_VALUES["library_genotype"].provenance.source_uri == m.S2_RELPATH


# --------------------------------------------------------------------------- #
# refusals: nothing is stored from a sheet the loader does not understand
# --------------------------------------------------------------------------- #
def test_a_growth_cell_that_is_not_a_number_or_na_refuses(tmp_path: Path) -> None:
    rows = _rows()
    _set(rows, 1, m.GROWTH_GROUP, "Growth ratio minimal media", "#VALUE!")
    _write_table(tmp_path / "raw", rows=rows)
    with pytest.raises(m.CellValueError) as error:
        m.DegronGrowthValenti2025Dataset(root=str(tmp_path))
    assert str(error.value) == (
        "YBR002C / Growth ratio minimal media: cell '#VALUE!' is neither a number "
        "nor 'N/A'"
    )
    assert not (tmp_path / "processed" / "lmdb").exists()


def test_a_partly_missing_triplet_refuses(tmp_path: Path) -> None:
    rows = _rows()
    group = "Mean cell fluorescence quantification, long induction"
    _set(rows, 0, group, "24h-SD", NA)
    _write_table(tmp_path / "raw", rows=rows)
    with pytest.raises(m.CellValueError) as error:
        m.ProteinFluorescenceValenti2025Dataset(root=str(tmp_path))
    assert str(error.value) == (
        f"YAL001C / {group} / 24h: the (center, SD, n) triplet is partly 'N/A'"
    )
    assert not (tmp_path / "processed" / "lmdb").exists()


def test_cell_parsers_refuse_what_is_not_a_measurement() -> None:
    assert m.measurement(3, strain="Y", column="c") == 3.0
    assert m.measurement(" N/A ", strain="Y", column="c") is None
    assert m.cell_count(12.0, strain="Y", column="c") == 12
    assert m.cell_count(NA, strain="Y", column="c") is None
    assert not m.is_number(True) and not m.is_number("1") and m.is_number(0)
    with pytest.raises(m.CellValueError, match="non-finite value inf"):
        m.measurement(math.inf, strain="Y", column="c")
    with pytest.raises(m.CellValueError, match="neither a number nor 'N/A'"):
        m.measurement(True, strain="Y", column="c")
    with pytest.raises(m.CellValueError, match="neither a number nor 'N/A'"):
        m.measurement(None, strain="Y", column="c")
    with pytest.raises(m.CellValueError, match="12.5 is not a positive whole number"):
        m.cell_count(12.5, strain="Y", column="c")
    with pytest.raises(m.CellValueError, match="0 is not a positive whole number"):
        m.cell_count(0, strain="Y", column="c")


def test_sheet_layout_refusals(tmp_path: Path) -> None:
    path = _write_table(tmp_path / "a", sheet="Other")
    with pytest.raises(m.SheetLayoutError, match="no sheet named 'SupTable1'"):
        m.read_library_table(str(path))

    columns = _columns()
    columns[1] = (None, "Standard name")
    path = _write_table(tmp_path / "b", columns=columns)
    with pytest.raises(
        m.SheetLayoutError,
        match="first two columns are 'Systematic name' and 'Standard name'",
    ):
        m.read_library_table(str(path))

    rows = _rows()
    rows[1][0] = "  "
    path = _write_table(tmp_path / "c", rows=rows)
    with pytest.raises(m.SheetLayoutError, match="data row 4 has no systematic name"):
        m.read_library_table(str(path))

    workbook = openpyxl.Workbook()
    worksheet = workbook.active
    assert worksheet is not None
    worksheet.title = m.S1_SHEET
    worksheet.append(["General information"])
    (tmp_path / "d").mkdir()
    workbook.save(tmp_path / "d" / m.S1_FILENAME)
    with pytest.raises(m.SheetLayoutError, match="fewer than 2 header rows"):
        m.read_library_table(str(tmp_path / "d" / m.S1_FILENAME))

    table = m.read_library_table(str(_write_table(tmp_path / "e")))
    assert table.columns[1] == ("General information", "Gene name")
    assert table.columns[4] == (
        "Essentiality",
        "Essential for  rich media (ratio <0.5)",
    )
    assert len(table.rows) == 3
    with pytest.raises(
        m.SheetLayoutError,
        match="expected one column 'Growth ratio' under 'Essentiality', found 0",
    ):
        table.index(m.GROWTH_GROUP, "Growth ratio")


def test_a_blank_gene_name_falls_back_to_the_systematic_name() -> None:
    assert m._strain_names(("YCR003W", None)) == ("YCR003W", "YCR003W")
    assert m._strain_names((" YAL001C ", " TFC3 ")) == ("YAL001C", "TFC3")
    assert m._strain_names(("YAL001C", "  ")) == ("YAL001C", "YAL001C")


def test_the_real_pin_refuses_a_synthetic_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(m, "verify_raw_files", verify_raw_files)
    _write_table(tmp_path / "raw")
    with pytest.raises(RawSha256MismatchError) as error:
        m.DegronGrowthValenti2025Dataset(root=str(tmp_path))
    assert m.S1_SHA256 in str(error.value)
    assert not (tmp_path / "processed" / "lmdb").exists()


# --------------------------------------------------------------------------- #
# download: the mirror first, the PMC bucket only when the mirror lacks the file
# --------------------------------------------------------------------------- #
def _bare(tmp_path: Path) -> m.DegronGrowthValenti2025Dataset:
    dataset = m.DegronGrowthValenti2025Dataset.__new__(m.DegronGrowthValenti2025Dataset)
    dataset.root = str(tmp_path / "root")
    return dataset


def test_download_copies_from_the_mirror_and_checks_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    assert m.raw_mirror_dir() == f"{data_root}/torchcell-raw/{m.CITATION_KEY}"
    assert m.raw_mirror_dir("/x") == f"/x/torchcell-raw/{m.CITATION_KEY}"
    mirror = data_root / "torchcell-raw" / m.CITATION_KEY / "si"
    mirror.mkdir(parents=True)
    (mirror / m.S1_FILENAME).write_bytes(b"not the release")
    (mirror / m.S6_FILENAME).write_bytes(b"not the release either")
    dataset = _bare(tmp_path)
    with pytest.raises(RawSha256MismatchError):
        dataset.download()
    assert not (Path(dataset.raw_dir) / m.S1_FILENAME).exists()

    calls: list[tuple[str, str, str]] = []

    def fake_copy(src: str, dest: str, expected: str) -> None:
        calls.append((src, dest, expected))
        Path(dest).write_bytes(b"copied")

    monkeypatch.setattr(m, "copy_verified", fake_copy)
    dataset.download()
    raw = Path(dataset.raw_dir)
    assert calls == [
        (str(mirror / m.S1_FILENAME), str(raw / m.S1_FILENAME), m.S1_SHA256),
        (str(mirror / m.S6_FILENAME), str(raw / m.S6_FILENAME), m.S6_SHA256),
    ]
    assert dataset.raw_file_names == [m.S1_FILENAME, m.S6_FILENAME]
    dataset.download()  # the files are in raw/ now: nothing is copied again
    assert len(calls) == 2


def test_download_falls_back_to_the_pmc_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.request

    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "empty"))
    requested: list[tuple[str, float]] = []

    def fake_urlopen(url: str, timeout: float) -> io.BytesIO:
        requested.append((url, timeout))
        return io.BytesIO(b"bucket bytes")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    dataset = _bare(tmp_path)
    with pytest.raises(RawSha256MismatchError) as error:
        dataset.download()
    assert requested == [(m.S1_URL, 180)]
    assert m.S1_URL in str(error.value)
    assert not (Path(dataset.raw_dir) / m.S1_FILENAME).exists()

    # with Table S1 in raw/, only Table S6 is fetched, from its own URL
    (Path(dataset.raw_dir) / m.S1_FILENAME).write_bytes(b"placed")
    with pytest.raises(RawSha256MismatchError) as error:
        dataset.download()
    assert requested[1:] == [(m.S6_URL, 180)]
    assert m.S6_URL in str(error.value)
    assert not (Path(dataset.raw_dir) / m.S6_FILENAME).exists()


def test_main_builds_both_datasets_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda: True)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    for rel in ("degron_growth_valenti2025", "protein_fluorescence_valenti2025"):
        _write_table(tmp_path / "data" / "torchcell" / rel / "raw")
    m.main()
    out = capsys.readouterr().out
    assert "DegronGrowthValenti2025Dataset: len = 6" in out
    assert "ProteinFluorescenceValenti2025Dataset: len = 20" in out


# --------------------------------------------------------------------------- #
# verification entry point: each store runs its own family's gate
# --------------------------------------------------------------------------- #
class _Resolution:
    """What the stand-in genome says about a name: current, and its own name."""

    def __init__(self, name: str) -> None:
        self.status = "current"
        self.systematic_name = name
        self.standard_name = None


def _stub_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every released systematic name is a gene of the stand-in host."""
    from torchcell.verification import runners

    host = runners._Host(
        universe={name for name, _ in _STRAINS},
        resolve_gene_name=_Resolution,
        label="stand-in",
    )
    monkeypatch.setattr(runners, "_host_for_dataset", lambda *a, **k: host)


def test_released_triplets_key_every_released_reading(tmp_path: Path) -> None:
    table = m.read_library_table(str(_write_table(tmp_path / "raw")))
    released = m.released_triplets(table)
    # 8 short-induction readings of two strains and 12 long-induction ones of three
    assert len(released) == 20
    assert {len(triplets) for triplets in released.values()} == {1}
    assert {key[0] for key in released} == {name for name, _ in _STRAINS}
    from torchcell.verification.protein_fluorescence import environment_signature

    session = m.FLUORESCENCE_SESSIONS[0]
    key = (
        "YAL001C",
        session.quantity.value,
        m.signal_units(session),
        environment_signature(m.fluorescence_environment(session).model_dump()),
    )
    assert released[key] == [_triplet(0, 0)]
    # the before and after sessions of one series share units and differ in environment
    after = m.FLUORESCENCE_SESSIONS[1]
    assert m.signal_units(after) == m.signal_units(session)
    assert released[
        (
            *key[:3],
            environment_signature(m.fluorescence_environment(after).model_dump()),
        )
    ] == [_triplet(0, 1)]


def test_verify_build_runs_the_fluorescence_gate_on_the_built_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The 20 synthetic triplets pass every rule; with one stored value no longer in
    the release the released-values rule fails and names the strain.
    """
    from torchcell.verification import runners

    root = tmp_path / "data" / "torchcell" / m.FLUORESCENCE_ROOT_NAME
    _write_table(root / "raw")
    m.ProteinFluorescenceValenti2025Dataset(root=str(root))
    _stub_host(monkeypatch)
    spec = dict(runners.PROTEIN_FLUORESCENCE_DATASETS[m.FLUORESCENCE_ROOT_NAME])
    monkeypatch.setitem(
        runners.PROTEIN_FLUORESCENCE_DATASETS,
        m.FLUORESCENCE_ROOT_NAME,
        {**spec, "expected_count": 20},
    )
    report = m.verify_build(str(root), data_root=str(tmp_path))
    by_name = {result.name: result for result in report.results}
    assert report.dataset_name == m.FLUORESCENCE_ROOT_NAME
    assert report.passed
    assert by_name["count"].message == "observed 20, expected 20"
    assert by_name["reading_uniqueness"].details["n_keys"] == 20
    assert by_name["released_values"].details["n_released"] == 20
    assert by_name["uncertainty_over_cells"].details["n_with_uncertainty"] == 20
    assert by_name["units_declared"].details["readout_quantity"] == {
        "microscopy_fluorescence / mean_intensity_per_cell": 10,
        "microscopy_fluorescence / total_intensity_per_cell": 10,
    }
    assert by_name["reference_is_the_untagged_control"].passed
    # no library mirror under this data root, so no quote is audited
    assert "provenance_audit" not in by_name

    rows = _rows()
    session = m.FLUORESCENCE_SESSIONS[0]
    _set(rows, 0, session.group, session.headers[0], 1.0)
    _write_table(root / "raw", rows=rows)
    drifted = m.verify_build(str(root), data_root=str(tmp_path))
    released = {result.name: result for result in drifted.results}["released_values"]
    assert not drifted.passed and not released.passed
    assert [d["tagged_protein"] for d in released.details["drifted"]] == ["YAL001C"]
    assert released.details["n_unconsumed"] == 1


def test_verify_build_audits_the_paper_quotes_when_the_library_is_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification import runners, sourced
    from torchcell.verification.report import Level, LevelResult

    root = tmp_path / "data" / "torchcell" / m.FLUORESCENCE_ROOT_NAME
    _write_table(root / "raw")
    m.ProteinFluorescenceValenti2025Dataset(root=str(root))
    _stub_host(monkeypatch)
    spec = dict(runners.PROTEIN_FLUORESCENCE_DATASETS[m.FLUORESCENCE_ROOT_NAME])
    monkeypatch.setitem(
        runners.PROTEIN_FLUORESCENCE_DATASETS,
        m.FLUORESCENCE_ROOT_NAME,
        {**spec, "expected_count": 20},
    )
    (tmp_path / "torchcell-library").mkdir()
    audited: list[str] = []

    def audit(value: Any, library_root: str) -> LevelResult:
        audited.append(value.provenance.source_uri)
        assert library_root == str(tmp_path / "torchcell-library")
        return LevelResult(
            level=Level.L3, name="provenance_audit", passed=True, message="stub"
        )

    monkeypatch.setattr(sourced, "audit_sourced_value", audit)
    report = m.verify_build(str(root), data_root=str(tmp_path))
    n_paper = sum(
        value.provenance.source_uri == m.PAPER_MD for value in m.SOURCED_VALUES.values()
    )
    # only the quotes read from the paper's OCR; the spreadsheet cells are pinned by
    # the raw file's sha256
    assert n_paper > 0 and audited == [m.PAPER_MD] * n_paper
    assert sum(r.name == "provenance_audit" for r in report.results) == n_paper


def test_verify_build_runs_the_unit_scaled_growth_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The growth store goes through the environment-response entry, whose
    ``reference_unit_scaled`` declaration selects the ratio rule (reference 1.0).
    """
    from torchcell.verification import runners

    root = tmp_path / "data" / "torchcell" / m.GROWTH_ROOT_NAME
    _write_table(root / "raw")
    m.DegronGrowthValenti2025Dataset(root=str(root))
    _stub_host(monkeypatch)
    spec = dict(runners.ENVIRONMENT_RESPONSE_DATASETS[m.GROWTH_ROOT_NAME])
    assert spec["reference_unit_scaled"] is True
    monkeypatch.setitem(
        runners.ENVIRONMENT_RESPONSE_DATASETS,
        m.GROWTH_ROOT_NAME,
        {**spec, "expected_count": 6},
    )
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    report = m.verify_build(str(root))
    by_name = {result.name: result for result in report.results}
    assert report.passed
    assert by_name["count"].message == "observed 6, expected 6"
    assert by_name["reference_zero"].message.startswith(
        "ratio rule: reference response == 1 for all 6 records"
    )
    assert by_name["pair_uniqueness"].passed


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as error:
        m.verify_build(str(tmp_path / "other_store"), data_root=str(tmp_path))
    assert str(error.value) == (
        f"{tmp_path / 'other_store'}: not a Valenti 2025 store "
        "(degron_growth_valenti2025 or protein_fluorescence_valenti2025)"
    )


def test_unused_base_hooks() -> None:
    dataset = m.DegronGrowthValenti2025Dataset.__new__(m.DegronGrowthValenti2025Dataset)
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


# --------------------------------------------------------------------------- #
# the schema leaf (#1516)
# --------------------------------------------------------------------------- #
def _phenotype(**overrides: Any) -> s.ProteinFluorescencePhenotype:
    fields: dict[str, Any] = {
        "protein_fluorescence": 2095.98,
        "protein_fluorescence_uncertainty": 1283.95,
        "protein_fluorescence_uncertainty_type": "sample_sd",
        "n_samples": 1139,
        "sample_unit": "cell",
        "quantity": "mean_intensity_per_cell",
        "tagged_protein": "YMR116C",
        "reporter_gene": "eGFP",
        "readout": "microscopy_fluorescence",
        "signal_units": "a.u.",
    }
    fields.update(overrides)
    return s.ProteinFluorescencePhenotype(**fields)


def test_protein_fluorescence_phenotype_derives_its_standard_error() -> None:
    phenotype = _phenotype()
    assert (phenotype.graph_level, phenotype.label_name) == (
        "node",
        "protein_fluorescence",
    )
    assert phenotype.label_statistic_name == "protein_fluorescence_se"
    assert phenotype.protein_fluorescence_se == pytest.approx(1283.95 / math.sqrt(1139))
    given = _phenotype(protein_fluorescence_se=7.0)
    assert given.protein_fluorescence_se == 7.0
    bare = _phenotype(
        protein_fluorescence_uncertainty=None,
        protein_fluorescence_uncertainty_type=None,
        n_samples=None,
        sample_unit=None,
        tagged_protein=None,
    )
    assert bare.protein_fluorescence_se is None and bare.tagged_protein is None
    already = s.ProteinFluorescencePhenotype.model_validate(phenotype)
    assert already.protein_fluorescence == 2095.98


def test_protein_fluorescence_phenotype_holds_the_shared_leaf_fields() -> None:
    """The one fusion-fluorescence leaf: a replicate label, a released ratio with its
    scale and denominator, and a spread over cells whose cell count is not released.
    """
    plain = _phenotype()
    assert (
        plain.replicate_id,
        plain.fold_change,
        plain.fold_change_scale,
        plain.fold_change_reference_basis,
    ) == (None, None, None, None)
    replicate = _phenotype(
        replicate_id="Repeat 1",
        fold_change=1.4,
        fold_change_scale="linear",
        fold_change_reference_basis="Control",
    )
    assert replicate.replicate_id == "Repeat 1"
    assert replicate.fold_change == 1.4
    assert replicate.fold_change_scale is s.FoldChangeScale.linear
    assert replicate.fold_change_reference_basis == "Control"
    no_count = _phenotype(n_samples=None)
    assert no_count.protein_fluorescence_uncertainty == 1283.95
    assert no_count.sample_unit is s.SampleUnit.cell
    assert no_count.protein_fluorescence_se is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"protein_fluorescence": math.nan}, "protein_fluorescence must be finite"),
        (
            {
                "n_samples": 0,
                "protein_fluorescence_uncertainty": None,
                "protein_fluorescence_uncertainty_type": None,
            },
            "n_samples must be a positive integer or None",
        ),
        ({"n_samples": 0}, "required to derive SE from sample_sd"),
        ({"reporter_gene": " "}, "reporter_gene cannot be empty"),
        ({"signal_units": ""}, "signal_units cannot be empty"),
        (
            {"tagged_protein": " "},
            "tagged_protein cannot be empty; None names the control",
        ),
        (
            {"protein_fluorescence_uncertainty_type": None},
            "must both be set or both be None",
        ),
        (
            {"protein_fluorescence_uncertainty": -1.0},
            "protein_fluorescence_uncertainty must be finite and >= 0, got -1.0",
        ),
        ({"sample_unit": None}, "sample_unit is required for sample_sd"),
        (
            {
                "sample_unit": None,
                "protein_fluorescence_uncertainty": None,
                "protein_fluorescence_uncertainty_type": None,
            },
            "sample_unit is required when n_samples is set",
        ),
        (
            {"replicate_id": " "},
            "replicate_id cannot be empty; None means no replicate",
        ),
        ({"fold_change": 1.5}, "are set together or not at all"),
        (
            {"fold_change_scale": "linear", "fold_change_reference_basis": "Control"},
            "are set together or not at all",
        ),
        (
            {
                "fold_change": math.inf,
                "fold_change_scale": "linear",
                "fold_change_reference_basis": "Control",
            },
            "fold_change must be finite, got inf",
        ),
        (
            {
                "fold_change": 1.5,
                "fold_change_scale": "linear",
                "fold_change_reference_basis": " ",
            },
            "fold_change_reference_basis cannot be empty",
        ),
        ({"quantity": "median_intensity"}, "Input should be 'mean_intensity_per_cell'"),
    ],
)
def test_protein_fluorescence_phenotype_refusals(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _phenotype(**overrides)


def test_protein_fluorescence_family_is_registered_in_the_type_maps() -> None:
    assert s.EXPERIMENT_TYPE_MAP["protein_fluorescence"] is (
        s.ProteinFluorescenceExperiment
    )
    assert s.EXPERIMENT_REFERENCE_TYPE_MAP["protein_fluorescence"] is (
        s.ProteinFluorescenceExperimentReference
    )
    assert [q.value for q in s.ProteinFluorescenceQuantity] == [
        "mean_intensity_per_cell",
        "total_intensity_per_cell",
    ]
    import torchcell.datamodels as datamodels

    for name in (
        "ProteinFluorescencePhenotype",
        "ProteinFluorescenceExperiment",
        "ProteinFluorescenceExperimentReference",
        "ProteinFluorescenceQuantity",
    ):
        assert name in datamodels.__all__
        assert getattr(datamodels, name) is getattr(s, name)
