# tests/torchcell/datasets/ecoli/test_kochanowski2017.py
# [[tests.torchcell.datasets.ecoli.test_kochanowski2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/ecoli/test_kochanowski2017.py
"""Kochanowski 2017 loader (``torchcell.datasets.ecoli.kochanowski2017``).

The synthetic tests write the five Expanded View workbooks in the release's own layout
(four promoters, every declared condition, two cyclic AMP doses, two Crp carbon sources,
three shift time points, three metabolites) and drive the readers, the identity checks
and a full ``process()`` of each of the four stores into ``tmp_path``.

The ``@pytest.mark.data`` tests read the real mirror: each raw file's pinned sha256,
every quote verbatim in its pinned artifact, the released counts and named values.
"""

from __future__ import annotations

import json
import math
import os
import os.path as osp
import shutil
import statistics
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

import torchcell.datasets.ecoli.kochanowski2017 as k
from torchcell.data import ExperimentDataset, Organism, file_sha256
from torchcell.datamodels.schema import (
    CultureGrowthPhase,
    EnvironmentPhysicalPerturbation,
    HeterologousPathwayPerturbation,
    MeasurementType,
    PhysicalFactor,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    SmallMoleculePerturbation,
    UncertaintyType,
)

PROMOTERS = ("talA", "pck", "acs", "epd-const")
CRP_PROMOTERS = ("talA", "pck", "acs")
DOSES = (20.0, 0.625)
CRP_CARBON = ("glucose", "succinate")
HOURS = (4.1, 4.25, 4.5)
METABOLITES = ("FBP", "F1P", "cAMP", "NAD")
MODEL = k.ErrorModel(
    p1=-0.0123713862545893,
    p2=0.118459193272872,
    p3=-0.363311072280491,
    p4=0.47683443199101,
)
LABELS = [c.label for c in k.CONDITIONS]
STRESS = [c.label for c in k.STRESS_CONDITIONS]
MET_CONDITIONS = [c.label for c in k.METABOLOMICS_CONDITIONS]
GLC = MET_CONDITIONS.index(k.METABOLITE_REFERENCE_CONDITION)

N_PROMOTER_RECORDS = len(PROMOTERS) * (len(LABELS) + len(STRESS) + len(HOURS)) + len(
    CRP_PROMOTERS
) * (2 * len(DOSES) + len(CRP_CARBON))
N_GROWTH_RECORDS = (
    len(LABELS)
    + len(STRESS)
    + 2 * len(DOSES)
    + len(CRP_CARBON)
    + len(MET_CONDITIONS)
    + 2 * len(HOURS)
)


def steady(p: int, c: int) -> float:
    """Synthetic steady-state activity of promoter ``p`` in condition ``c``."""
    return 50.0 + 100.0 * p + 3.0 * c + 0.01 * p * c * c


def stress(p: int, c: int) -> float:
    return 20.0 + 40.0 * p + 7.0 * c


def growth(c: int) -> float:
    return round(0.1 + 0.02 * c, 2)


def third(total: float) -> float:
    """A mean of three nine-decimal rates."""
    return round(total, 9) / 3


def absolute(m: int, c: int) -> float:
    return 0.5 + m + 0.03 * c


# --------------------------------------------------------------------------- #
# Synthetic workbooks in the release's layout
# --------------------------------------------------------------------------- #
def _row(width: int, cells: dict[int, Any]) -> list[Any]:
    row: list[Any] = [None] * width
    for column, value in cells.items():
        row[column] = value
    return row


def write_ev1(path: Path) -> None:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = k.SHEET_EV1
    sheet.append(["TableEV 1: List of promoters"])
    sheet.append([])
    sheet.append(
        [
            "Promoter name",
            "Protein name (of first gene in operon)",
            "Sequence Primer 1",
            "Sequence Primer 2",
            "Source",
            "Backbone plasmid",
            "Additional information",
        ]
    )
    sheet.append(["p139", "promoter-less plasmid", "N/A", "N/A", "Zaslaver", None, "x"])
    for name in PROMOTERS:
        synthetic = name == "epd-const"
        sheet.append(
            [
                name,
                f"{name} protein",
                "CG",
                "CC",
                "this study",
                "pUA139" if synthetic else None,
                "full promoter sequence: GGCT" if synthetic else None,
            ]
        )
    sheet.append(["unused", "inactive promoter", "CG", "CC", "this study", "pUA66"])
    book.save(path)


def write_ev2(path: Path, *, description: str | None = None) -> None:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = k.SHEET_EV2
    sheet.append(["Table EV2: List of conditions used in this study."])
    sheet.append([])
    sheet.append([k._Q_EV2_GROWTH + " " + k._Q_EV2_MEDIUM])
    sheet.append([])
    sheet.append(
        [
            "Condition",
            "Condition abbreviated",
            "mean growth rate",
            "standard deviation growth rate",
            "Quantification of intracellular metabolite concentration",
        ]
    )
    sheet.append([None, None, "[h-1]", "[h-1]"])
    for index, condition in enumerate(k.CONDITIONS):
        text = condition.description
        if index == 0 and description is not None:
            text = description
        sheet.append([text, condition.label, growth(index), 0.01, "Yes"])
    book.save(path)


def _matrix_sheet(
    sheet: Any,
    labels: list[str],
    marker: str,
    value: Any,
    *,
    with_sd: bool,
    gap: int,
    lead: int,
    sd_scale: float = 1.0,
) -> None:
    """Write a promoters x conditions block the way EV3-1 / EV3-4 lay it out."""
    width = len(labels)
    sd_name = width + 1 + gap
    total = sd_name + width + 2
    for _ in range(lead):
        sheet.append(["text"])
    header = _row(total, {1 + i: label for i, label in enumerate(labels)})
    header[width + 1] = marker
    names = _row(total, {0: "Promoter name"})
    if with_sd:
        for i, label in enumerate(labels):
            header[sd_name + 1 + i] = label
        header[sd_name + 1 + width] = marker
        names[sd_name] = "Promoter name"
    sheet.append(header)
    sheet.append(names)
    for p, name in enumerate(PROMOTERS):
        row = _row(total, {0: name})
        for c in range(width):
            row[1 + c] = value(p, c)
            if with_sd:
                row[sd_name + 1 + c] = MODEL.sd(value(p, c)) * sd_scale
        if with_sd:
            row[sd_name] = name
        sheet.append(row)


def _zscores(transform: Any) -> Any:
    def value(p: int, c: int) -> float:
        row = [transform(steady(p, j)) for j in range(len(LABELS))]
        return float((row[c] - statistics.fmean(row)) / statistics.stdev(row))

    return value


def _strain_sheet(
    sheet: Any,
    key_header: str,
    keys: list[Any],
    *,
    wt_growth_column: int,
    wt_activity_column: int,
    lead: int,
    wt_activity: Any,
    wt_growth: Any,
    crp_growth: Any,
) -> None:
    """Write EV3-5 / EV3-6: growth mean and SD and three promoters, per strain."""
    total = wt_activity_column + 3
    for _ in range(lead):
        sheet.append(["text"])
    strains = _row(
        total, {1: "Crp deletion (Crp::)", wt_growth_column: "wild-type (WT)"}
    )
    for i, name in enumerate(CRP_PROMOTERS):
        strains[9 + i] = f"Crp:: {name}"
        strains[wt_activity_column + i] = f"WT {name}"
    sheet.append(strains)
    sheet.append(
        _row(
            total,
            {
                0: key_header,
                1: "mean",
                2: "standard devation",
                wt_growth_column: "mean",
                wt_growth_column + 1: "standard devation",
            },
        )
    )
    for r, key in enumerate(keys):
        row = _row(total, {0: key, 1: crp_growth(r), 2: 0.004 * r})
        wt_mean, wt_sd = wt_growth(r)
        row[wt_growth_column] = wt_mean
        row[wt_growth_column + 1] = wt_sd
        for i, name in enumerate(CRP_PROMOTERS):
            row[9 + i] = 10.0 + r + i
            row[wt_activity_column + i] = wt_activity(r, name)
        sheet.append(row)


def write_ev3(
    path: Path,
    *,
    sd_scale: float = 1.0,
    zscore_shift: float = 0.0,
    reprint_shift: float = 0.0,
    crp_growth_shift: float = 0.0,
) -> None:
    book = openpyxl.Workbook()
    info = book.active
    info.title = "information"
    info.append(["Table EV3: Steady state promoter activity."])
    _matrix_sheet(
        book.create_sheet(k.SHEET_STEADY),
        LABELS,
        "Condition abbreviated",
        steady,
        with_sd=True,
        gap=3,
        lead=5,
        sd_scale=sd_scale,
    )
    zscore = _zscores(float)
    _matrix_sheet(
        book.create_sheet(k.SHEET_ZSCORE),
        LABELS,
        "Condition abbreviated",
        lambda p, c: zscore(p, c) + zscore_shift,
        with_sd=False,
        gap=0,
        lead=4,
    )
    _matrix_sheet(
        book.create_sheet(k.SHEET_LOG_ZSCORE),
        LABELS,
        "Condition abbreviated",
        _zscores(math.log),
        with_sd=False,
        gap=0,
        lead=4,
    )
    stress_sheet = book.create_sheet(k.SHEET_STRESS)
    for _ in range(4):
        stress_sheet.append(["text"])
    stress_sheet.append(
        [
            "Condition Name",
            "growth rate [h-1]",
            "standard deviation across all strains",
            "Description",
        ]
    )
    for index, label in enumerate(STRESS):
        stress_sheet.append(
            [label, 0.4 + 0.05 * index, 0.02, k.STRESS_DESCRIPTIONS[label]]
        )
    stress_sheet.append([])
    _matrix_sheet(
        stress_sheet, STRESS, "Condition name", stress, with_sd=True, gap=3, lead=1
    )
    _strain_sheet(
        book.create_sheet(k.SHEET_CAMP),
        "extracellular cyclic AMP [mM]",
        list(DOSES),
        wt_growth_column=4,
        wt_activity_column=12,
        lead=5,
        wt_activity=lambda r, name: 100.0 + r + len(name),
        wt_growth=lambda r: (third(0.9 + 0.3 * r), 0.01),
        crp_growth=lambda r: third(0.702230006 + r),
    )
    _strain_sheet(
        book.create_sheet(k.SHEET_CRP_CARBON),
        "Condition",
        list(CRP_CARBON),
        wt_growth_column=5,
        wt_activity_column=14,
        lead=4,
        wt_activity=lambda r, name: (
            steady(PROMOTERS.index(name), LABELS.index(CRP_CARBON[r])) + reprint_shift
        ),
        wt_growth=lambda r: (growth(LABELS.index(CRP_CARBON[r])), 0.01),
        crp_growth=lambda r: third(0.279665634 * (1 - r)) + crp_growth_shift,
    )
    model = book.create_sheet(k.SHEET_ERROR_MODEL)
    model.append(["Errors were estimated ... " + k._Q_EV3_ERROR_FORMULA])
    for name, value in MODEL.model_dump().items():
        model.append(_row(9, {7: name, 8: value}))
    book.save(path)


def write_ev5(path: Path) -> None:
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = k.SHEET_DIAUXIC
    width = len(PROMOTERS)
    sd_start = 8 + width + 3
    total = sd_start + width
    for _ in range(3):
        sheet.append(["text"])
    sheet.append(_row(total, {8: "MEAN", sd_start: "STANDARD DEVIATION"}))
    header = _row(
        total,
        {
            0: "time [h]",
            2: "OD600",
            3: "standard deviation",
            5: "growth rate [h-1]",
            6: "standard deviation",
        },
    )
    for i, name in enumerate(PROMOTERS):
        header[8 + i] = name
        header[sd_start + i] = name
    sheet.append(header)
    for t, hour in enumerate(HOURS):
        row = _row(
            total, {0: hour, 2: 0.1 + 0.02 * t, 3: 0.004, 5: 0.77 - 0.1 * t, 6: 0.03}
        )
        for i in range(width):
            row[8 + i] = 200.0 * (i + 1) - 250.0 * t
            row[sd_start + i] = 5.0 + i + t
        sheet.append(row)
    book.save(path)


def write_ev6(path: Path, *, relative_scale: float = 1.0) -> None:
    book = openpyxl.Workbook()
    book.remove(book.active)
    width = len(MET_CONDITIONS)
    for title in (k.SHEET_ABSOLUTE, k.SHEET_RELATIVE):
        is_relative = title == k.SHEET_RELATIVE
        sheet = book.create_sheet(title)
        for _ in range(4):
            sheet.append(["text"])
        sheet.append([None, *(f" {label}" for label in MET_CONDITIONS), "Condition"])
        sheet.append(
            [None, *(0.2 + 0.03 * c for c in range(width)), "growth rate [h-1]"]
        )
        sheet.append(["Metabolite name"])
        blocks: dict[str, list[list[Any]]] = {"mean": [], "sd": []}
        for m, name in enumerate(METABOLITES):
            mean: list[Any] = []
            sd: list[Any] = []
            for c in range(width):
                if name in ("F1P", "NAD"):
                    mean.append(1.0 + 0.1 * (c - GLC) if is_relative else 0)
                    sd.append(0.2 if is_relative else 0)
                else:
                    base = absolute(m, GLC) if is_relative else 1.0
                    scale = relative_scale if is_relative else 1.0
                    mean.append(absolute(m, c) / base * scale)
                    sd.append(0.08 / base)
            if name == "FBP":
                mean[0] = sd[0] = -1
            if name == "F1P" and is_relative:
                mean[3] = sd[3] = -1
            blocks["mean"].append([name, *mean])
            blocks["sd"].append([name, *sd])
        for row in blocks["mean"]:
            sheet.append(row)
        sheet.append([])
        sheet.append(["Standard deviation"])
        for row in blocks["sd"]:
            sheet.append(row)
    book.save(path)


def write_release(raw: Path, **ev3: Any) -> Path:
    raw.mkdir(parents=True, exist_ok=True)
    write_ev1(raw / k.EV1)
    write_ev2(raw / k.EV2)
    write_ev3(raw / k.EV3, **ev3)
    write_ev5(raw / k.EV5)
    write_ev6(raw / k.EV6)
    return raw


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    return write_release(tmp_path / "raw")


def _reference_genome() -> ReferenceGenome:
    return ReferenceGenome(
        species="Escherichia coli",
        strain=k.REFERENCE_STRAIN,
        ploidy="haploid",
        assembly_set="ecoli_K12_BW25113_ASM75055v1",
        assembly_accession="GCA_000750555.1",
    )


def _patch(monkeypatch: pytest.MonkeyPatch, raw_dir: Path) -> None:
    """Point the pins at the synthetic workbooks and the counts at their shape."""
    monkeypatch.setattr(
        k, "DATA_SHA256", {name: file_sha256(raw_dir / name) for name in k.DATA_SHA256}
    )
    monkeypatch.setattr(k, "assembly_reference", lambda strain: _reference_genome())
    monkeypatch.setattr(k, "EXPECTED_PROMOTERS", len(PROMOTERS))
    monkeypatch.setattr(k, "EXPECTED_PROMOTER_RECORDS", N_PROMOTER_RECORDS)
    monkeypatch.setattr(k, "EXPECTED_ABSOLUTE_VALUES", 2 * len(MET_CONDITIONS) - 1)
    monkeypatch.setattr(k, "EXPECTED_RELATIVE_VALUES", 2 * len(MET_CONDITIONS) - 1)
    monkeypatch.setattr(k, "EXPECTED_GROWTH_RECORDS", N_GROWTH_RECORDS)


def _items(dataset: ExperimentDataset) -> list[dict[str, Any]]:
    return [dataset.transform_item(dataset[i]) for i in range(len(dataset))]


# --------------------------------------------------------------------------- #
# Declared tables
# --------------------------------------------------------------------------- #
def test_declared_tables_are_26_6_and_23_distinct_environments() -> None:
    assert len(k.CONDITIONS) == k.EXPECTED_CONDITIONS == 26
    assert len(k.STRESS_CONDITIONS) == 6
    assert len(k.METABOLOMICS_CONDITIONS) == k.EXPECTED_METABOLITE_RECORDS == 23
    for table in (k.CONDITIONS, k.STRESS_CONDITIONS):
        dumps = {k.build_environment(c).model_dump_json() for c in table}
        assert len(dumps) == len(table)
    metabolomics = [
        k.build_environment(c).model_dump_json() for c in k.METABOLOMICS_CONDITIONS
    ]
    # the two 2 g/L glucose columns are one environment, told apart by replicate_id
    assert len(set(metabolomics)) == 22
    repeated = [
        c.label
        for c in k.METABOLOMICS_CONDITIONS
        if metabolomics.count(k.build_environment(c).model_dump_json()) == 2
    ]
    assert set(repeated) == k.REPEATED_GLUCOSE_COLUMNS
    assert k.EXPECTED_PROMOTER_RECORDS == 64 * 26 + 64 * 6 + 72 + 36 + 64 * 54
    assert k.EXPECTED_GROWTH_RECORDS == 26 + 6 + 24 + 12 + 23 + 54 + 54


def test_environment_carries_what_the_release_states() -> None:
    glucose = k.build_environment(k.CONDITIONS_BY_LABEL["glucose"])
    assert glucose.media is k.M9_KOCHANOWSKI2017
    assert glucose.temperature is not None and glucose.temperature.value == 37.0
    assert glucose.growth_phase is CultureGrowthPhase.exponential
    (carbon,) = glucose.perturbations
    assert isinstance(carbon, EnvironmentPhysicalPerturbation)
    assert carbon.factor is PhysicalFactor.carbon_source
    assert carbon.magnitude is not None and carbon.magnitude.value == 5.0

    amino = k.build_environment(k.CONDITIONS_BY_LABEL["gluconate+AA"])
    supplement = amino.perturbations[1]
    assert isinstance(supplement, SmallMoleculePerturbation)
    assert supplement.concentration.value is None

    cmp0 = k.build_environment(k.CONDITIONS_BY_LABEL["Cmp 0 mueM"])
    assert len(cmp0.perturbations) == 1
    cmp10 = k.build_environment(k.CONDITIONS_BY_LABEL["Cmp 10 mueM"])
    drug = cmp10.perturbations[1]
    assert isinstance(drug, SmallMoleculePerturbation)
    assert drug.concentration.value == 10.0

    serine = k.build_environment(k.STRESS_BY_LABEL["N-source serine"])
    carbon, nitrogen = serine.perturbations
    assert isinstance(carbon, EnvironmentPhysicalPerturbation)
    assert carbon.magnitude is None
    assert [gap.field for gap in carbon.provenance_gaps] == ["magnitude"]
    assert isinstance(nitrogen, EnvironmentPhysicalPerturbation)
    assert nitrogen.factor is PhysicalFactor.nitrogen_source
    assert nitrogen.magnitude is not None and nitrogen.magnitude.value == 20.0

    warm = k.build_environment(k.STRESS_BY_LABEL["42°C"])
    assert warm.temperature is not None and warm.temperature.value == 42.0
    still = k.build_environment(k.STRESS_BY_LABEL["microaerobic"])
    assert still.aerobicity == "microaerobic"

    shift = k.diauxic_environment(4.5)
    assert shift.duration_hours == 4.5 and shift.growth_phase is None
    amounts = [
        p.magnitude.value
        for p in shift.perturbations
        if isinstance(p, EnvironmentPhysicalPerturbation) and p.magnitude is not None
    ]
    assert amounts == [0.5, 2.0]
    dose = k.build_environment(k.camp_condition(0.625))
    camp = dose.perturbations[1]
    assert isinstance(camp, SmallMoleculePerturbation)
    assert camp.concentration.value == 0.625


def test_sourced_values_name_their_pinned_artifacts() -> None:
    pins = {f"si/{name}": sha for name, sha in k.DATA_SHA256.items()}
    pins[k.PAPER_MD] = k.PAPER_MD_SHA256
    pins[k.SI1_MD] = k.SI1_MD_SHA256
    for value in k.SOURCED_VALUES.values():
        assert value.provenance.citation_key == k.CITATION_KEY
        assert value.provenance.source_uri is not None
        assert pins[value.provenance.source_uri] == value.provenance.sha256
        assert value.quote.strip()


def test_every_store_declares_its_own_organism_and_citation_key() -> None:
    assert k.CITATION_KEY == "kochanowskiFewRegulatoryMetabolites2017"
    assert len(k.DATASETS) == 4 and set(k.DATASETS) == set(k.ROOTS)
    for cls in k.DATASETS.values():
        assert vars(cls)["organism"] is Organism.ecoli
        assert cls.REFERENCE_STRAIN == "BW25113"


def test_genotypes() -> None:
    info = k.PromoterInfo(
        label="talA", protein_name="x", source="s", backbone="pUA66", additional=None
    )
    (reporter,) = k.build_genotype("WT", promoter="talA", info=info).perturbations
    assert isinstance(reporter, HeterologousPathwayPerturbation)
    assert reporter.promoter_name == "talA"
    assert reporter.construct_name == "pUA66"
    assert reporter.systematic_gene_name == "gfp"
    assert [gap.field for gap in reporter.provenance_gaps] == ["placement"]

    deletion, pooled = k.build_genotype("Crp::").perturbations
    assert isinstance(deletion, ReleasedIdentifierPerturbation)
    assert deletion.systematic_gene_name == "Crp"
    assert deletion.strain_label == "Crp::"
    assert isinstance(pooled, HeterologousPathwayPerturbation)
    assert pooled.promoter_name is None
    assert [gap.field for gap in pooled.provenance_gaps] == [
        "placement",
        "promoter_name",
    ]
    assert k.build_genotype("WT", reporter=False).perturbations == []
    with pytest.raises(ValueError, match="unknown strain"):
        k.build_genotype("crp")


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def test_readers_return_the_release_verbatim(raw: Path) -> None:
    promoters = k.read_promoter_list(raw / k.EV1)
    assert list(promoters) == ["p139", *PROMOTERS, "unused"]
    assert promoters["epd-const"].is_synthetic
    assert not promoters["talA"].is_synthetic
    assert promoters["epd-const"].backbone == "pUA139"

    conditions = k.read_conditions(raw / k.EV2)
    k.check_conditions(conditions)
    assert [row.label for row in conditions] == LABELS
    assert conditions[3].growth_rate == growth(3)

    matrix = k.read_activity_matrix(
        raw / k.EV3, k.SHEET_STEADY, "Condition abbreviated"
    )
    assert matrix.promoters == PROMOTERS
    assert list(matrix.conditions) == LABELS
    assert matrix.value("pck", "gluconate") == steady(1, 2)
    assert matrix.sd is not None
    assert matrix.sd[1][2] == pytest.approx(MODEL.sd(steady(1, 2)), rel=1e-12)

    stressed = k.read_activity_matrix(raw / k.EV3, k.SHEET_STRESS, "Condition name")
    assert list(stressed.conditions) == STRESS
    assert stressed.value("acs", "42°C") == stress(2, 4)
    rows = k.read_stress_conditions(raw / k.EV3)
    assert [row.label for row in rows] == STRESS
    assert rows[1].growth_rate == pytest.approx(0.45)

    camp = k.read_strain_series(
        raw / k.EV3, k.SHEET_CAMP, "extracellular cyclic AMP [mM]"
    )
    assert [row.key for row in camp] == ["20.0", "0.625"]
    assert camp[0].activity["Crp::"] == {"talA": 10.0, "pck": 11.0, "acs": 12.0}
    assert camp[1].activity["WT"]["pck"] == 104.0
    assert camp[0].growth["Crp::"] == pytest.approx((third(0.702230006), 0.0))

    carbon = k.read_strain_series(raw / k.EV3, k.SHEET_CRP_CARBON, "Condition")
    assert [row.key for row in carbon] == list(CRP_CARBON)
    assert carbon[1].growth["Crp::"] == (0.0, 0.004)

    assert k.read_error_model(raw / k.EV3) == MODEL
    assert MODEL.sd(10.0) == pytest.approx(2.19611166728801, rel=1e-12)

    series = k.read_diauxic(raw / k.EV5)
    assert series.hours == HOURS
    assert series.promoters == PROMOTERS
    assert series.mean[2][0] == -300.0
    assert series.sd[1] == (6.0, 7.0, 8.0, 9.0)
    assert series.od[0] == (0.1, 0.004)
    assert series.growth[1] == pytest.approx((0.67, 0.03))

    table = k.read_metabolites(raw / k.EV6, k.SHEET_ABSOLUTE)
    assert list(table.conditions) == MET_CONDITIONS
    assert table.metabolites == METABOLITES
    assert table.mean[0][0] == -1.0
    assert table.growth_rates[1] == pytest.approx(0.23)
    assert k.absolute_metabolites(table) == ("FBP", "cAMP")

    text = k.workbook_text(raw / k.EV2)
    assert k._Q_EV2_GROWTH in text and k._Q_EV2_MEDIUM in text


def test_identity_checks_pass_on_a_consistent_release(raw: Path) -> None:
    release = k.read_release(raw)
    assert release.checks == {
        "error_model_cells_steady": len(PROMOTERS) * 26,
        "error_model_cells_stress": len(PROMOTERS) * 6,
        "normalization_cells": 2 * len(PROMOTERS) * 26,
        "wild_type_reprint_cells": len(CRP_PROMOTERS) * len(CRP_CARBON),
        "three_strain_means": 2 * len(DOSES) + len(CRP_CARBON),
    }
    absolute_table = k.read_metabolites(raw / k.EV6, k.SHEET_ABSOLUTE)
    relative_table = k.read_metabolites(raw / k.EV6, k.SHEET_RELATIVE)
    # two quantified metabolites x 23 conditions, minus the withheld FBP cell
    assert k.check_relative_levels(absolute_table, relative_table) == 45


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sd_scale": 1.001}, "is not the error model"),
        ({"zscore_shift": 0.01}, "is not derived from"),
        ({"reprint_shift": 0.5}, "wild-type cell is not"),
        ({"crp_growth_shift": 1.3e-10}, "is not a mean of 3"),
    ],
)
def test_a_broken_identity_stops_the_build(
    tmp_path: Path, change: dict[str, float], message: str
) -> None:
    raw = write_release(tmp_path / "raw", **change)
    with pytest.raises(RuntimeError, match=message):
        k.read_release(raw)


def test_relative_sheet_must_be_the_absolute_over_glucose(tmp_path: Path) -> None:
    path = tmp_path / k.EV6
    write_ev6(path, relative_scale=1.01)
    absolute_table = k.read_metabolites(path, k.SHEET_ABSOLUTE)
    relative_table = k.read_metabolites(path, k.SHEET_RELATIVE)
    with pytest.raises(RuntimeError, match="over its M9 glucose column"):
        k.check_relative_levels(absolute_table, relative_table)
    other = relative_table.model_copy(update={"metabolites": ("a", "b", "c", "d")})
    with pytest.raises(k.SheetLayoutError, match="is not laid out"):
        k.check_relative_levels(absolute_table, other)
    half = relative_table.model_copy(
        update={"mean": ((1.0,) * 23, *relative_table.mean[1:])}
    )
    with pytest.raises(RuntimeError, match="withheld in one sheet only"):
        k.check_relative_levels(absolute_table, half)


def test_layout_errors_are_refused(tmp_path: Path, raw: Path) -> None:
    with pytest.raises(k.SheetLayoutError, match="not a number"):
        k._number("x", "cell")
    with pytest.raises(k.SheetLayoutError, match="not a number"):
        k._number(True, "cell")
    with pytest.raises(k.SheetLayoutError, match="not finite"):
        k._number(float("nan"), "cell")
    with pytest.raises(k.SheetLayoutError, match="no row with"):
        k.read_strain_series(raw / k.EV3, k.SHEET_CAMP, "absent header")
    with pytest.raises(k.SheetLayoutError, match="no header row"):
        k.read_activity_matrix(raw / k.EV3, k.SHEET_STEADY, "absent marker")
    with pytest.raises(k.SheetLayoutError, match="no condition header"):
        k.read_metabolites(raw / k.EV3, k.SHEET_STEADY)
    with pytest.raises(k.SheetLayoutError, match="parameters"):
        _raise_parameters(raw)
    plain = k.read_activity_matrix(raw / k.EV3, k.SHEET_ZSCORE, "Condition abbreviated")
    with pytest.raises(k.SheetLayoutError, match="no SD block"):
        k.check_error_model(plain, MODEL)
    with pytest.raises(k.SheetLayoutError, match="no SD block"):
        plain.sd_of(plain.promoters[0], plain.conditions[0])

    bad = tmp_path / "bad"
    bad.mkdir()
    write_ev2(bad / k.EV2, description="M9 minimal medium with 4g/L glucose")
    with pytest.raises(k.SheetLayoutError, match="not the declared condition table"):
        k.check_conditions(k.read_conditions(bad / k.EV2))


def _raise_parameters(raw: Path) -> None:
    """Read the error model from a workbook whose sheet of that name has no parameters."""
    book = openpyxl.Workbook()
    book.active.title = k.SHEET_ERROR_MODEL
    book.active.append(["no parameters here", None])
    path = raw / "empty_model.xlsx"
    book.save(path)
    k.read_error_model(path)


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def test_activity_phenotype_states_what_the_release_states() -> None:
    synthetic = k.PromoterInfo(
        label="epd-const",
        protein_name="x",
        source="s",
        backbone="pUA139",
        additional="full promoter sequence: GG",
    )
    steady_state = k.activity_phenotype(
        10.0, "epd-const", synthetic, "w", n_samples=2, sd=MODEL.sd(10.0)
    )
    assert steady_state.promoter_gene is None
    assert steady_state.promoter_activity_uncertainty == MODEL.sd(10.0)
    assert steady_state.promoter_activity_se == pytest.approx(
        2.19611166728801 / math.sqrt(2), rel=1e-12
    )
    assert steady_state.provenance_gaps == []
    unstated_n = k.activity_phenotype(
        10.0, "talA", None, "w", n_samples=k.N_UNSTATED_REPLICATES, sd=MODEL.sd(10.0)
    )
    assert unstated_n.promoter_activity_se == pytest.approx(2.19611166728801, rel=1e-12)
    unstated = k.activity_phenotype(10.0, "talA", None, "w")
    assert unstated.n_samples is None and unstated.sample_unit is None
    assert [(gap.field, gap.note) for gap in unstated.provenance_gaps] == [
        ("promoter_activity_uncertainty", k._NO_SD_NOTE),
        ("n_samples", k._N_NOT_STATED_NOTE),
    ]
    shift = k.activity_phenotype(-3.0, "talA", None, "w", n_samples=3, sd=6.0)
    assert shift.promoter_activity_uncertainty_type is UncertaintyType.sample_sd
    assert shift.promoter_activity_se == pytest.approx(6.0 / math.sqrt(3))
    assert shift.provenance_gaps == []


def test_growth_phenotype_keeps_a_zero_sd_and_gaps_a_missing_one() -> None:
    none = k.growth_phenotype(0.0, 0.0, k.SHEET_CRP_CARBON, n_samples=3)
    assert none.environment_response == 0.0
    assert none.environment_response_uncertainty == 0.0
    assert none.environment_response_se == 0.0
    bare = k.growth_phenotype(0.5, None, "s", n_samples=None, source=k.EV6)
    assert bare.environment_response_uncertainty is None
    assert bare.n_samples is None
    assert [gap.field for gap in bare.provenance_gaps] == [
        "environment_response_uncertainty"
    ]


# --------------------------------------------------------------------------- #
# Full builds
# --------------------------------------------------------------------------- #
def test_process_builds_one_record_per_promoter_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "promoter_activity_kochanowski2017"
    raw_dir = write_release(root / "raw")
    _patch(monkeypatch, raw_dir)

    dataset = k.PromoterActivityKochanowski2017Dataset(root=str(root))
    assert dataset.organism is Organism.ecoli
    assert len(dataset) == N_PROMOTER_RECORDS == 158
    items = _items(dataset)
    dataset.close_lmdb()
    by_well = {
        (i["experiment"].phenotype.promoter_name, i["experiment"].phenotype.well_id): i
        for i in items
    }
    assert len(by_well) == len(items)

    record = by_well[("pck", "EV table 3 - 1|pck|gluconate")]
    phenotype = record["experiment"].phenotype
    assert phenotype.promoter_activity == steady(1, 2)
    assert phenotype.n_samples == 2
    assert phenotype.promoter_gene == "pck"
    assert phenotype.promoter_activity_uncertainty == pytest.approx(
        MODEL.sd(steady(1, 2)), rel=1e-12
    )
    assert phenotype.promoter_activity_uncertainty_type is UncertaintyType.sample_sd
    assert phenotype.provenance_gaps == []
    reference = record["reference"].phenotype_reference
    assert reference.promoter_activity == steady(1, 0)
    assert reference.promoter_activity_uncertainty == pytest.approx(
        MODEL.sd(steady(1, 0)), rel=1e-12
    )
    assert reference.n_samples == 2
    assert reference.well_id == "EV table 3 - 1|pck|glucose"

    late = by_well[("talA", "EV table 3 - 1|talA|mannose")]["experiment"].phenotype
    assert late.n_samples == 1
    assert late.promoter_activity_se == late.promoter_activity_uncertainty

    stressed = by_well[("acs", "EV table 3 - 4|acs|42°C")]["experiment"]
    assert stressed.phenotype.promoter_activity == stress(2, 4)
    assert stressed.phenotype.promoter_activity_uncertainty == pytest.approx(
        MODEL.sd(stress(2, 4)), rel=1e-12
    )
    assert stressed.phenotype.n_samples == 1
    assert stressed.environment.temperature.value == 42.0

    crp = by_well[("talA", "EV table 3 - 5|Crp:: talA|20.0")]["experiment"]
    assert crp.phenotype.promoter_activity == 10.0
    assert [p.perturbation_type for p in crp.genotype.perturbations] == [
        "released_identifier",
        "heterologous_pathway",
    ]
    wild = by_well[("pck", "EV table 3 - 5|WT pck|0.625")]["experiment"]
    assert wild.phenotype.promoter_activity == 104.0
    assert len(wild.genotype.perturbations) == 1

    carbon = by_well[("acs", "EV table 3 - 6|Crp:: acs|succinate")]["experiment"]
    assert carbon.phenotype.promoter_activity == 13.0
    assert not any("EV table 3 - 6|WT" in well for _, well in by_well)

    shift = by_well[("epd-const", "EV table 5 - 1|epd-const|t=4.5")]["experiment"]
    assert shift.phenotype.promoter_activity == 300.0
    assert shift.phenotype.promoter_activity_uncertainty == 10.0
    assert shift.phenotype.n_samples == 3
    assert shift.phenotype.promoter_gene is None
    assert shift.environment.duration_hours == 4.5
    assert by_well[("talA", "EV table 5 - 1|talA|t=4.5")][
        "experiment"
    ].phenotype.promoter_activity == (-300.0)

    preprocess = Path(dataset.preprocess_dir)
    ledger = json.loads((preprocess / "dropped_records.json").read_text())
    assert ledger["kept_records"] == ledger["released_activity_values"] == 158
    assert ledger["records_by_table"] == {
        "EV table 3 - 1": 104,
        "EV table 3 - 4": 24,
        "EV table 3 - 5": 12,
        "EV table 3 - 6": 6,
        "EV table 5 - 1": 12,
    }
    assert ledger["stored_error_model_sd_cells"] == 128
    assert "estimated_sd_cells" not in ledger["not_stored"]
    assert ledger["table_ev1_promoters_without_a_released_value"] == 2
    assert len(pd.read_csv(preprocess / "records.csv")) == 158
    sourced = json.loads((preprocess / "sourced_values.json").read_text())
    assert sourced["host_strain"]["value"] == "BW25113"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert dataset.preprocess_raw(1) == 1
    assert dataset.raw_file_names == [k.EV1, k.EV2, k.EV3, k.EV5]


def test_process_builds_the_two_metabolite_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "metabolite_kochanowski2017"
    raw_dir = write_release(root / "raw")
    _patch(monkeypatch, raw_dir)
    dataset = k.MetaboliteKochanowski2017Dataset(root=str(root))
    assert len(dataset) == 23
    items = _items(dataset)
    dataset.close_lmdb()
    by_condition = {
        label: item["experiment"] for label, item in zip(MET_CONDITIONS, items)
    }
    first = by_condition[MET_CONDITIONS[0]].phenotype
    assert first.metabolite_level == {"cAMP": absolute(2, 0)}
    assert first.provenance_gaps[0].keys == ["FBP"]
    assert first.replicate_id is None
    acetate = by_condition["M9 acetate 3.6g per L"]
    assert acetate.phenotype.metabolite_level == {
        "FBP": absolute(0, 1),
        "cAMP": absolute(2, 1),
    }
    assert acetate.phenotype.metabolite_level_se == {"FBP": 0.04, "cAMP": 0.04}
    assert acetate.phenotype.n_replicates == {"FBP": 4, "cAMP": 4}
    assert acetate.phenotype.measurement_type == k.ABSOLUTE_MEASUREMENT
    assert acetate.genotype.perturbations == []
    assert acetate.environment.perturbations[0].magnitude.value == 3.6
    glucose = by_condition[k.METABOLITE_REFERENCE_CONDITION].phenotype
    assert glucose.replicate_id == k.METABOLITE_REFERENCE_CONDITION
    assert (
        by_condition["M9 glucose 0 mueM Chloramphenicol"].phenotype.replicate_id
        == "M9 glucose 0 mueM Chloramphenicol"
    )
    assert items[0]["reference"].phenotype_reference.metabolite_level == {
        "FBP": absolute(0, GLC),
        "cAMP": absolute(2, GLC),
    }
    ledger = json.loads(
        (Path(dataset.preprocess_dir) / "dropped_records.json").read_text()
    )
    assert ledger["kept_values"] == 45
    assert ledger["withheld_cells"] == 1
    assert ledger["metabolites"] == ["FBP", "cAMP"]
    assert ledger["not_stored"]["relative_cells_derivable"] == 45

    relative_root = tmp_path / "metabolite_relative_kochanowski2017"
    shutil.copytree(raw_dir, relative_root / "raw")
    relative = k.MetaboliteRelativeKochanowski2017Dataset(root=str(relative_root))
    assert len(relative) == 23
    relative_items = _items(relative)
    relative.close_lmdb()
    levels = [i["experiment"].phenotype.metabolite_level for i in relative_items]
    assert levels[GLC] == {"F1P": 1.0, "NAD": 1.0}
    assert levels[0] == {
        "F1P": pytest.approx(1.0 - 0.1 * GLC),
        "NAD": pytest.approx(1.0 - 0.1 * GLC),
    }
    assert levels[3] == {"NAD": pytest.approx(1.0 + 0.1 * (3 - GLC))}
    gaps = relative_items[3]["experiment"].phenotype.provenance_gaps
    assert gaps[0].keys == ["F1P"]


def test_an_all_withheld_record_is_refused_by_the_schema(raw: Path) -> None:
    table = k.read_metabolites(raw / k.EV6, k.SHEET_RELATIVE)
    with pytest.raises(ValueError, match="cannot be empty"):
        k.metabolite_phenotype(
            table, MET_CONDITIONS[3], ["F1P"], k.RELATIVE_MEASUREMENT
        )


def test_process_builds_one_record_per_growth_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "growth_rate_kochanowski2017"
    raw_dir = write_release(root / "raw")
    _patch(monkeypatch, raw_dir)
    dataset = k.GrowthRateKochanowski2017Dataset(root=str(root))
    assert len(dataset) == N_GROWTH_RECORDS == 67
    items = _items(dataset)
    dataset.close_lmdb()
    records = pd.read_csv(Path(dataset.preprocess_dir) / "records.csv")
    assert records["table"].str.split("|").str[0].value_counts().to_dict() == {
        k.SHEET_EV2: 26,
        k.SHEET_ABSOLUTE: 23,
        k.SHEET_STRESS: 6,
        k.SHEET_DIAUXIC: 6,
        k.SHEET_CAMP: 4,
        k.SHEET_CRP_CARBON: 2,
    }
    glucose = items[0]["experiment"]
    assert glucose.phenotype.environment_response == growth(0)
    assert glucose.phenotype.environment_response_uncertainty == 0.01
    assert glucose.phenotype.n_samples == 64
    assert glucose.phenotype.screen_id == k.SHEET_EV2
    assert glucose.phenotype.measurement_type is MeasurementType.growth_rate
    (pooled,) = glucose.genotype.perturbations
    assert pooled.promoter_name is None
    assert items[0]["reference"].phenotype_reference.environment_response == growth(0)

    crp = [i["experiment"] for i in items if i["experiment"].phenotype.n_samples == 3]
    assert len(crp) == 2 * len(DOSES) + len(CRP_CARBON)
    no_growth = crp[-1]
    assert no_growth.phenotype.environment_response == 0.0
    assert no_growth.phenotype.screen_id == k.SHEET_CRP_CARBON
    assert no_growth.genotype.perturbations[0].strain_label == "Crp::"

    plain = [
        i["experiment"] for i in items if not i["experiment"].genotype.perturbations
    ]
    assert len(plain) == 23
    assert plain[1].phenotype.environment_response == pytest.approx(0.23)
    assert plain[1].phenotype.environment_response_uncertainty is None

    od = [
        i
        for i in items
        if i["experiment"].phenotype.measurement_type is MeasurementType.optical_density
    ]
    assert [i["experiment"].phenotype.environment_response for i in od] == [
        pytest.approx(0.1),
        pytest.approx(0.12),
        pytest.approx(0.14),
    ]
    assert {i["reference"].phenotype_reference.measurement_type for i in od} == {
        MeasurementType.optical_density
    }
    assert od[2]["experiment"].environment.duration_hours == 4.5


def test_a_count_that_is_not_the_stated_one_stops_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "growth_rate_kochanowski2017"
    raw_dir = write_release(root / "raw")
    _patch(monkeypatch, raw_dir)
    monkeypatch.setattr(k, "EXPECTED_GROWTH_RECORDS", 1)
    with pytest.raises(RuntimeError, match="the module states 1"):
        k.GrowthRateKochanowski2017Dataset(root=str(root))


# --------------------------------------------------------------------------- #
# The raw mirror link and the CLI
# --------------------------------------------------------------------------- #
def _fake_mirror(data_root: Path, *, sha: str | None = None) -> None:
    mirror = data_root / k.RAW_DIR_REL
    write_release(mirror / "si")
    files = [
        {
            "path": f"si/{name}",
            "role": "raw_data",
            "bytes": (mirror / "si" / name).stat().st_size,
            "sha256": sha or file_sha256(mirror / "si" / name),
            "source": "synthetic",
        }
        for name in k.DATA_SHA256
    ]
    manifest = {
        "version": 1,
        "citation_key": k.CITATION_KEY,
        "doi": k.PAPER_DOI,
        "title": "synthetic",
        "library_id": "0",
        "zotero_item_key": "X",
        "collections": [],
        "files": files,
    }
    (mirror / "manifest.json").write_text(json.dumps(manifest))


def test_download_links_only_pinned_mirror_files_and_the_cli_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    _fake_mirror(data_root)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _patch(monkeypatch, data_root / k.RAW_DIR_REL / "si")
    assert k.raw_mirror_dir() == data_root / k.RAW_DIR_REL
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        k.manifest_sha256(k.load_manifest(), "si/absent.xlsx")

    assert k.main(["metabolite", "--root", "data/torchcell/metabolite_test"]) == 0
    built = data_root / "data/torchcell/metabolite_test"
    assert (built / "raw" / k.EV6).is_symlink()
    assert not (built / "raw" / k.EV3).exists()
    assert (built / "preprocess" / "dropped_records.json").exists()

    growth_root = data_root / "growth"
    dataset = k.GrowthRateKochanowski2017Dataset(root=str(growth_root))
    assert len(dataset) == N_GROWTH_RECORDS
    dataset.close_lmdb()
    assert sorted(p.name for p in (growth_root / "raw").iterdir()) == sorted(
        k.DATA_SHA256
    )

    (data_root / k.RAW_DIR_REL / "si" / k.EV1).unlink()
    with pytest.raises(RuntimeError, match="missing from mirror"):
        k.link_raw_files(str(tmp_path / "other_raw"), [k.EV1])


def test_download_refuses_a_manifest_that_disagrees_with_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    _fake_mirror(data_root, sha="0" * 64)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    with pytest.raises(Exception, match=k.EV6):
        k.link_raw_files(str(tmp_path / "raw"), [k.EV6])


# --------------------------------------------------------------------------- #
# Data-gated: the real mirror
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        pytest.skip("DATA_ROOT is not set")
    return data_root


def _real_raw() -> Path:
    path = Path(_data_root()) / k.RAW_DIR_REL / "si"
    if not path.exists():
        pytest.skip(f"raw mirror not deposited: {path}")
    return path


def _real_release(tmp_path: Path) -> Path:
    """The real workbooks under their raw file names, as ``raw/`` holds them."""
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in k.DATA_SHA256:
        os.symlink(_real_raw() / name, raw / name)
    return raw


@pytest.mark.data
def test_real_raw_files_match_their_pinned_sha256() -> None:
    raw = _real_raw()
    assert {name: file_sha256(raw / name) for name in k.DATA_SHA256} == k.DATA_SHA256
    manifest = k.load_manifest(_data_root())
    for name, sha in k.DATA_SHA256.items():
        assert k.manifest_sha256(manifest, f"si/{name}") == sha


@pytest.mark.data
def test_real_quotes_are_verbatim_in_their_pinned_artifacts() -> None:
    library = osp.join(_data_root(), "torchcell-library", k.CITATION_KEY)
    if not osp.exists(library):
        pytest.skip(f"literature mirror not present: {library}")
    for relpath, sha, quotes in (
        (k.PAPER_MD, k.PAPER_MD_SHA256, k.PAPER_QUOTES),
        (k.SI1_MD, k.SI1_MD_SHA256, k.SI1_QUOTES),
    ):
        path = osp.join(library, relpath)
        assert file_sha256(path) == sha
        text = Path(path).read_text()
        for name, quote in quotes.items():
            assert quote in text, name
    raw = _real_raw()
    for file_name, workbook_quotes in k.WORKBOOK_QUOTES.items():
        text = k.workbook_text(raw / file_name)
        for name, quote in workbook_quotes.items():
            assert quote in text, (file_name, name)
    texts = {
        "paper.md": Path(osp.join(library, k.PAPER_MD)).read_text(),
        "si/si1.md": Path(osp.join(library, k.SI1_MD)).read_text(),
        **{f"si/{n}": k.workbook_text(raw / n) for n in k.DATA_SHA256},
    }
    for name, value in k.SOURCED_VALUES.items():
        assert value.provenance.source_uri is not None
        assert value.quote in texts[value.provenance.source_uri], name


@pytest.mark.data
def test_real_release_counts_and_named_values(tmp_path: Path) -> None:
    raw = _real_release(tmp_path)
    release = k.read_release(raw)
    assert len(release.promoters) == 96
    assert len(release.steady.promoters) == 64
    assert release.checks == {
        "error_model_cells_steady": 1664,
        "error_model_cells_stress": 384,
        "normalization_cells": 3328,
        "wild_type_reprint_cells": 36,
        "three_strain_means": 36,
    }
    assert release.steady.value("eda1", "glucose") == 156.011749545
    assert release.steady.value("idnD", "gluconate") == 394.059039745
    assert release.stress.value("mqo", "32°C") == 524.10775488
    assert len(release.camp) == 12 and len(release.crp_carbon) == 12
    assert release.camp[0].activity["Crp::"]["talA"] == 60.6947495
    assert release.camp[0].activity["WT"]["pck"] == 300.575153
    assert release.crp_carbon[3].key == "succinate"
    assert release.crp_carbon[3].growth["Crp::"] == (0.0, 0.0)
    assert len(release.diauxic.hours) == 54
    assert release.diauxic.mean[0][:2] == (187.307870890105, 37.3252125509776)
    assert min(min(row) for row in release.diauxic.mean) == pytest.approx(
        -264.752827808471
    )
    assert sum(info.is_synthetic for info in release.promoters.values()) >= 7
    synthetic = [
        name
        for name in release.steady.promoters
        if release.promoters[name].is_synthetic
    ]
    assert synthetic == [
        "epd+Crp-Cra",
        "kbl-const",
        "epdIcd+Cra(epd)",
        "epdIcd+Cra(pykF)",
        "pykF-const",
        "epd-const",
        "epdIcd",
    ]

    promoter = k.promoter_records(release, "x")
    assert len(promoter) == k.EXPECTED_PROMOTER_RECORDS == 5612
    wells = {(row["promoter"], row["well_id"]) for _, _, row in promoter}
    assert len(wells) == 5612
    floor = sum(
        1
        for _, _, row in promoter
        if row["table"] == k.SHEET_STEADY and row["promoter_activity"] == 10.0
    )
    assert floor == 136

    absolute_table = k.read_metabolites(raw / k.EV6, k.SHEET_ABSOLUTE)
    relative_table = k.read_metabolites(raw / k.EV6, k.SHEET_RELATIVE)
    assert len(absolute_table.metabolites) == 47
    quantified = k.absolute_metabolites(absolute_table)
    assert len(quantified) == 35
    assert k.check_relative_levels(absolute_table, relative_table) == 795
    records = k.metabolite_records(
        absolute_table, quantified, k.ABSOLUTE_MEASUREMENT, "x"
    )
    assert len(records) == 23
    assert sum(row["n_metabolites"] for _, _, row in records) == 795
    galactose = records[0][0].phenotype
    assert galactose.metabolite_level["Glycerol-P"] == 0.303532669123625  # type: ignore[attr-defined]
    assert galactose.metabolite_level_se["Glycerol-P"] == pytest.approx(  # type: ignore[attr-defined]
        0.0329102962702545 / 2
    )
    assert galactose.provenance_gaps[0].keys == ["G6P", "F6P"]
    only_relative = tuple(m for m in relative_table.metabolites if m not in quantified)
    assert only_relative == (
        "F1P",
        "Lactate",
        "Acetyl-CoA",
        "AMP",
        "NAD",
        "NADH",
        "NADP",
        "NADPH",
        "GTTred",
        "GTTox",
        "Arginine",
        "UDP-hexose",
    )
    relative = k.metabolite_records(
        relative_table, only_relative, k.RELATIVE_MEASUREMENT, "x"
    )
    assert sum(row["n_metabolites"] for _, _, row in relative) == 274
    assert [row["withheld"] for _, _, row in relative][3:5] == ["Lactate", "Lactate"]

    growth_rows = k.growth_records(release, absolute_table, "x")
    assert len(growth_rows) == k.EXPECTED_GROWTH_RECORDS == 199
    first = growth_rows[0][2]
    assert (first["key"], first["value"], first["sd"]) == ("glucose", 0.64, 0.015)
    assert (
        sum(row["measurement_type"] == "optical_density" for *_, row in growth_rows)
        == 54
    )
