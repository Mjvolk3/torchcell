# tests/torchcell/datasets/scerevisiae/test_martinperez2017
# [[tests.torchcell.datasets.scerevisiae.test_martinperez2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_martinperez2017
"""Martin-Perez and Villen 2017: turnover, time-course and relative-intensity stores.

The synthetic tests write small workbooks in the release layout (caption in A1, a blank
row, one or two header lines, then data) and assert whole records. The ``data`` tests
build the three stores from the raw mirror and pin the released counts and named cells.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import os.path as osp
import sys
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest

from torchcell.data import ManifestPinMismatchError, RawSha256MismatchError
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    Genotype,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    ProteinTurnoverExperiment,
    ProteinTurnoverExperimentReference,
    ProteinTurnoverPhenotype,
)
from torchcell.datasets.scerevisiae import martinperez2017 as m
from torchcell.literature.manifest import ArtifactRecord, Manifest
from torchcell.verification.report import Level
from torchcell.verification.sourced import ProvenanceGapReason, audit_sourced_value

LN2 = math.log(2.0)
_ID_COLUMNS = ["Protein IDs", "Uniprot_KB", "Gene name", "Protein name"]
_GROUP = "Q0045;Q0050"

_S1A_CAPTION = (
    "Data S1A: List of protein half-lives (h) calculated in S. cerevisiae. This table "
    "also includes information about the method employed for the calculation"
)
_S1B_CAPTION = (
    "Data S1B: List of protein abundances (copies/cell) calculated in S. cerevisiae. "
    "This table also includes information about the individual values"
)
_CAPTIONS = {
    "S2": (
        "Data S2: List of relative protein intensities (in ppm) and half-lives (in "
        "hours) calculated by single-point method using our protocol (Op) and other "
        "labelling strategies including centrifugation steps (Cp). This table also "
        "includes information about the heavy to light SILAC ratio per protein at 2.5h "
        "after heavy pulse; and the relative half-lives normalized by the median "
        "half-life value per sample (n = 2 replicates)."
    ),
    "S4": (
        "Data S4: List of relative protein intensities (in ppm) and half-lives (in "
        "hours) calculated by single-point method in S. cerevisiae growing with (+Arg) "
        "or without (-Arg) arginine present in the culture media. This table also "
        "includes information about the heavy to light SILAC ratio per protein at 2h "
        "after heavy pulse; (n = 3 replicates)."
    ),
    "S5": (
        "Data S5: List of relative protein intensities (in ppm) and half-lives (in "
        "hours) calculated by single-point method in S. cerevisiae growing in "
        "raffinose (RF) and galactose (GAL) as the only carbon source. SILAC ratio per "
        "protein at 2h after heavy pulse; (n = 3 replicates)."
    ),
    "S6": (
        "Data S6: List of relative protein intensities (in ppm) and protein half-lives "
        "(in hours) calculated by single-point method in S. cerevisiae under salt "
        "osmotic stress. SILAC ratio per protein at 3h after salt treatment (NA) and "
        "in the control group (CT); (n = 3 replicates)."
    ),
}


# --------------------------------------------------------------------------- #
# synthetic release
# --------------------------------------------------------------------------- #
def _ids(key: str) -> list[Any]:
    return [key, "P00000", "GENE", "a protein"]


def _s1a_rows() -> list[list[Any]]:
    """Four proteins: both replicates, replicate 1 only, replicate 2 only, neither."""
    fit = ["exp", 0.1, 0.9, 0.05]
    blank = ["NA", "NA", "NA", "NA"]
    top = [
        *_ID_COLUMNS,
        "protein half-life (h)",
        None,
        None,
        "REPLICATE-1_protein half-life (h)",
        *[None] * 4,
        "REPLICATE-2_protein half-life (h)",
        *[None] * 4,
    ]
    names = ["half-life (h)", "method", "reduced χ2", "adj. R2", "cv"]
    return [
        [_S1A_CAPTION],
        [None],
        top,
        [None, None, None, None, "avg", "sd", "cv", *names, *names],
        [*_ids("YAL001C"), 3.0, 1.0, 0.33, 2.0, *fit, 4.0, *fit],
        [*_ids(_GROUP), 1, 0, 0, 1, "sgpt", "NA", "NA", 0, "NA", *blank],
        [*_ids("R0020C"), 8.0, 0, 0, "NA", *blank, 8.0, "sgpt", "NA", "NA", 0],
        [*_ids("YBR002C"), "NA", "NA", "NA", "NA", *blank, "NA", *blank],
    ]


#: Data S1B cells per protein: replicate 1's six time points, then replicate 2's.
_S1B_CELLS: dict[str, tuple[list[Any], list[Any]]] = {
    "YAL001C": (
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        [20.0, 30.0, 40.0, 50.0, 60.0, 70.0],
    ),
    _GROUP: ([4.0, "NA", "NA", "NA", "NA", 8.0], ["NA"] * 6),
    "R0020C": (["NA"] * 6, ["NA", 5.0, "NA", "NA", "NA", "NA"]),
}


def _mean(cells: list[Any]) -> Any:
    values = [c for c in cells if c != "NA"]
    return sum(values) / len(values) if values else "NA"


def _s1b_rows() -> list[list[Any]]:
    times = list(m.TIMECOURSE_HOURS)
    stats = ["avg", "sd", "cv"]
    top = [
        *_ID_COLUMNS,
        "protein abundance (copies /cell)",
        None,
        None,
        "REPLICATE-1_protein abundance (copies /cell)",
        *[None] * 8,
        "REPLICATE-2_protein abundance (copies /cell)",
        *[None] * 8,
    ]
    rows: list[list[Any]] = [
        [_S1B_CAPTION],
        [None],
        top,
        [None, None, None, None, *stats, *times, *stats, *times, *stats],
    ]
    for key, (first, second) in _S1B_CELLS.items():
        averages = [a for a in (_mean(first), _mean(second)) if a != "NA"]
        rows.append(
            [
                *_ids(key),
                sum(averages) / len(averages),
                0,
                0,
                *first,
                _mean(first),
                0,
                0,
                *second,
                _mean(second),
                0,
                0,
            ]
        )
    return rows


def _half_life(index: int, key: str) -> Any:
    """Synthetic single-point half-life of turnover sample ``index`` (2..23)."""
    if key == "YAL001C":
        return 1.0 + 0.25 * index
    return "NaN" if index % 2 else 2.0 + index


def _intensity(index: int, key: str) -> Any:
    """Synthetic relative intensity of intensity sample ``index`` (0..21)."""
    if key == "YAL001C":
        return 100.0 + index
    return "NaN" if index % 3 == 0 else 5.0 + index


def _single_point_rows(table: str) -> list[list[Any]]:
    """One single-point sheet: the consumed columns, plus Data S2's ``Op`` average."""
    half = [s for s in m.TURNOVER_SAMPLES if s.table == table]
    intensity = [s for s in m.INTENSITY_SAMPLES if s.table == table]
    header = [*_ID_COLUMNS, *[s.column for s in intensity], *[s.column for s in half]]
    if table == "S2":
        header.append(m.S2_OP_INTENSITY_AVERAGE)
    rows: list[list[Any]] = [[_CAPTIONS[table]], [None], header]
    for key in ("YAL001C", "R0020C"):
        row = [
            *_ids(key),
            *[_intensity(m.INTENSITY_SAMPLES.index(s), key) for s in intensity],
            *[_half_life(m.TURNOVER_SAMPLES.index(s), key) for s in half],
        ]
        if table == "S2":
            cells = [c for c in (_intensity(0, key), _intensity(1, key)) if c != "NaN"]
            row.append(sum(cells) / len(cells))
        rows.append(row)
    return rows


def _workbook(sheets: dict[str, list[list[Any]]]) -> bytes:
    wb = openpyxl.Workbook()
    assert wb.active is not None
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def _release() -> dict[str, bytes]:
    """The five consumed workbooks, by file name."""
    files = {
        m.DATA_S1_FILENAME: _workbook(
            {m.S1A.sheet: _s1a_rows(), m.S1B.sheet: _s1b_rows()}
        )
    }
    for spec in (m.S2, m.S4, m.S5, m.S6):
        files[spec.filename] = _workbook({spec.sheet: _single_point_rows(spec.name)})
    return files


def _write_raw(raw: Path, names: list[str]) -> None:
    raw.mkdir(parents=True)
    release = _release()
    for name in names:
        (raw / name).write_bytes(release[name])


@pytest.fixture
def turnover(tmp_path: Path) -> m.ProteinTurnoverMartinPerez2017Dataset:
    root = tmp_path / "turnover"
    _write_raw(root / "raw", m.TURNOVER_FILES)
    return m.ProteinTurnoverMartinPerez2017Dataset(root=str(root))


@pytest.fixture
def timecourse(tmp_path: Path) -> m.ProteomeTimecourseMartinPerez2017Dataset:
    root = tmp_path / "timecourse"
    _write_raw(root / "raw", m.TIMECOURSE_FILES)
    return m.ProteomeTimecourseMartinPerez2017Dataset(root=str(root))


@pytest.fixture
def intensity(tmp_path: Path) -> m.ProteomeMartinPerez2017Dataset:
    root = tmp_path / "intensity"
    _write_raw(root / "raw", m.INTENSITY_FILES)
    return m.ProteomeMartinPerez2017Dataset(root=str(root))


def _turnover_record(
    condition: str, replicate_id: str, half_life: dict[str, float]
) -> ProteinTurnoverExperiment:
    return ProteinTurnoverExperiment(
        dataset_name="ProteinTurnoverMartinPerez2017Dataset",
        genotype=Genotype(perturbations=[]),
        environment=m.CONDITIONS[condition].environment(),
        phenotype=ProteinTurnoverPhenotype(
            degradation_rate={k: LN2 / v for k, v in half_life.items()},
            degradation_rate_se=None,
            half_life=half_life,
            n_replicates={k: 1 for k in half_life},
            measurement_type=m.TURNOVER_MEASUREMENT_TYPE,
            replicate_id=replicate_id,
            provenance_gaps=[
                m.SYNTHESIS_RATE_GAP,
                m._single_se_gap("degradation_rate_se"),
            ],
        ),
    )


def _abundance_record(
    dataset: str,
    condition: str,
    hours: float,
    replicate_id: str,
    values: dict[str, float],
    measurement_type: str,
) -> ProteinAbundanceExperiment:
    return ProteinAbundanceExperiment(
        dataset_name=dataset,
        genotype=Genotype(perturbations=[]),
        environment=m.CONDITIONS[condition].environment(hours),
        phenotype=ProteinAbundancePhenotype(
            protein_abundance=values,
            protein_abundance_se=None,
            n_replicates={k: 1 for k in values},
            measurement_type=measurement_type,
            replicate_id=replicate_id,
            provenance_gaps=[m._single_se_gap("protein_abundance_se")],
        ),
    )


def _ledger(dataset: Any) -> m.ReleaseLedger:
    path = Path(dataset.root) / "preprocess" / "release_ledger.json"
    return m.ReleaseLedger.model_validate_json(path.read_text())


# --------------------------------------------------------------------------- #
# end-to-end builds
# --------------------------------------------------------------------------- #
def test_turnover_builds_one_record_per_released_half_life_column(
    turnover: m.ProteinTurnoverMartinPerez2017Dataset,
) -> None:
    """24 cultures; a missing cell is no key; a protein group keeps its released id."""
    assert len(turnover) == m.EXPECTED_TURNOVER_RECORDS == 24
    reference = ProteinTurnoverExperimentReference(
        dataset_name="ProteinTurnoverMartinPerez2017Dataset",
        genome_reference=m.GENOME_REFERENCE,
        environment_reference=m.CONDITIONS["timecourse"].environment(),
        phenotype_reference=ProteinTurnoverPhenotype(
            degradation_rate={
                "YAL001C": LN2 / 3.0,
                _GROUP: LN2 / 1.0,
                "R0020C": LN2 / 8.0,
            },
            degradation_rate_se=None,
            half_life={"YAL001C": 3.0, _GROUP: 1.0, "R0020C": 8.0},
            n_replicates={"YAL001C": 2, _GROUP: 1, "R0020C": 1},
            measurement_type=m.TURNOVER_MEASUREMENT_TYPE,
            replicate_id=None,
            provenance_gaps=[m.SYNTHESIS_RATE_GAP, m.REFERENCE_RATE_SE_GAP],
        ),
    )
    expected = {
        0: _turnover_record("timecourse", "1", {"YAL001C": 2.0, _GROUP: 1.0}),
        1: _turnover_record("timecourse", "2", {"YAL001C": 4.0, "R0020C": 8.0}),
        2: _turnover_record("direct_dilution", "1", {"YAL001C": 1.5, "R0020C": 4.0}),
        5: _turnover_record("centrifugation", "2", {"YAL001C": 2.25}),
        9: _turnover_record("arginine_minus", "1", {"YAL001C": 3.25}),
        12: _turnover_record("raffinose", "1", {"YAL001C": 4.0, "R0020C": 14.0}),
        17: _turnover_record("galactose", "3", {"YAL001C": 5.25}),
        18: _turnover_record("salt_control", "1", {"YAL001C": 5.5, "R0020C": 20.0}),
        23: _turnover_record("salt", "3", {"YAL001C": 6.75}),
    }
    for index, experiment in expected.items():
        assert turnover[index]["experiment"] == experiment.model_dump(), index
        assert turnover[index]["reference"] == reference.model_dump(), index
        assert turnover[index]["publication"] == m.PUBLICATION.model_dump()
    assert turnover[0]["reference"]["genome_reference"]["ploidy"] == "diploid"
    salt = turnover[23]["experiment"]["environment"]
    assert [p["compound"]["name"] for p in salt["perturbations"]] == ["sodium chloride"]
    assert salt["perturbations"][0]["concentration"]["value"] == 500.0
    assert turnover[18]["experiment"]["environment"]["perturbations"] == []
    assert sorted(
        {turnover[i]["experiment"]["environment"]["duration_hours"] for i in range(24)}
    ) == [2.5, 3.0, 4.0, 6.0]

    ledger = _ledger(turnover)
    assert ledger.release_rows == {"S1A": 4, "S2": 2, "S4": 2, "S5": 2, "S6": 2}
    assert (ledger.n_records, ledger.n_reference_proteins) == (24, 3)
    assert [s.n_measured for s in ledger.samples[:4]] == [2, 2, 2, 1]
    assert (ledger.n_measured_cells, ledger.n_missing_cells) == (37, 15)
    assert ledger.reference_column == "S1A protein half-life (h)|avg"
    data = pd.read_csv(Path(turnover.root) / "preprocess" / "data.csv")
    assert data["condition"].tolist() == [s.condition for s in m.TURNOVER_SAMPLES]
    assert int(data["n_measured"].sum()) == 37


def test_timecourse_builds_one_record_per_culture_and_time_point(
    timecourse: m.ProteomeTimecourseMartinPerez2017Dataset,
) -> None:
    """12 records: replicate 1 at 1..6 h, then replicate 2; the hour is the environment."""
    name = "ProteomeTimecourseMartinPerez2017Dataset"
    kind = m.TIMECOURSE_MEASUREMENT_TYPE
    assert len(timecourse) == m.EXPECTED_TIMECOURSE_RECORDS == 12
    reference = ProteinAbundanceExperimentReference(
        dataset_name=name,
        genome_reference=m.GENOME_REFERENCE,
        environment_reference=m.CONDITIONS["timecourse"].environment(),
        phenotype_reference=ProteinAbundancePhenotype(
            protein_abundance={"YAL001C": 40.0, _GROUP: 6.0, "R0020C": 5.0},
            protein_abundance_se=None,
            n_replicates={"YAL001C": 2, _GROUP: 1, "R0020C": 1},
            measurement_type=kind,
            replicate_id=None,
            provenance_gaps=[m.REFERENCE_ABUNDANCE_SE_GAP],
        ),
    )
    expected = {
        0: ("1", 1.0, {"YAL001C": 10.0, _GROUP: 4.0}),
        1: ("1", 1.5, {"YAL001C": 20.0}),
        5: ("1", 6.0, {"YAL001C": 60.0, _GROUP: 8.0}),
        7: ("2", 1.5, {"YAL001C": 30.0, "R0020C": 5.0}),
        11: ("2", 6.0, {"YAL001C": 70.0}),
    }
    for index, (replicate, hours, values) in expected.items():
        record = _abundance_record(name, "timecourse", hours, replicate, values, kind)
        assert timecourse[index]["experiment"] == record.model_dump(), index
        assert timecourse[index]["reference"] == reference.model_dump(), index
    ledger = _ledger(timecourse)
    assert ledger.release_rows == {"S1B": 3}
    assert (ledger.n_measured_cells, ledger.n_missing_cells) == (15, 21)
    assert [s.hours for s in ledger.samples[:6]] == [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def test_intensity_builds_one_record_per_single_point_culture(
    intensity: m.ProteomeMartinPerez2017Dataset,
) -> None:
    """22 records over Data S2, S4, S5 and S6; the reference is Data S2's Op mean."""
    name = "ProteomeMartinPerez2017Dataset"
    kind = m.INTENSITY_MEASUREMENT_TYPE
    assert len(intensity) == m.EXPECTED_INTENSITY_RECORDS == 22
    reference = ProteinAbundanceExperimentReference(
        dataset_name=name,
        genome_reference=m.GENOME_REFERENCE,
        environment_reference=m.CONDITIONS["direct_dilution"].environment(),
        phenotype_reference=ProteinAbundancePhenotype(
            protein_abundance={"YAL001C": 100.5, "R0020C": 6.0},
            protein_abundance_se=None,
            n_replicates={"YAL001C": 2, "R0020C": 1},
            measurement_type=kind,
            replicate_id=None,
            provenance_gaps=[m.REFERENCE_ABUNDANCE_SE_GAP],
        ),
    )
    expected = {
        0: ("direct_dilution", "1", 2.5, {"YAL001C": 100.0}),
        1: ("direct_dilution", "2", 2.5, {"YAL001C": 101.0, "R0020C": 6.0}),
        3: ("centrifugation", "2", 2.5, {"YAL001C": 103.0}),
        4: ("arginine_plus", "1", 4.0, {"YAL001C": 104.0, "R0020C": 9.0}),
        13: ("galactose", "1", 6.0, {"YAL001C": 113.0, "R0020C": 18.0}),
        21: ("salt", "3", 3.0, {"YAL001C": 121.0}),
    }
    for index, (condition, replicate, hours, values) in expected.items():
        record = _abundance_record(name, condition, hours, replicate, values, kind)
        assert intensity[index]["experiment"] == record.model_dump(), index
        assert intensity[index]["reference"] == reference.model_dump(), index
    ledger = _ledger(intensity)
    assert ledger.release_rows == {"S2": 2, "S4": 2, "S5": 2, "S6": 2}
    assert (ledger.n_measured_cells, ledger.n_missing_cells) == (36, 8)


def test_each_store_verifies_exactly_its_own_workbooks_before_reading(
    turnover: m.ProteinTurnoverMartinPerez2017Dataset,
    timecourse: m.ProteomeTimecourseMartinPerez2017Dataset,
    intensity: m.ProteomeMartinPerez2017Dataset,
    raw_pin_calls: list[Any],
) -> None:
    for dataset, files in (
        (turnover, m.TURNOVER_FILES),
        (timecourse, m.TIMECOURSE_FILES),
        (intensity, m.INTENSITY_FILES),
    ):
        calls = [c for c in raw_pin_calls if c[1] == dataset.raw_dir]
        assert len(calls) == 1
        assert calls[0][2] == {name: m.RAW_PINS[name] for name in files}
        assert dataset.raw_file_names == files
        assert len(dataset.gene_set) == 0
    assert m.TURNOVER_FILES == [
        "mmc2.xlsx",
        "mmc3.xlsx",
        "mmc5.xlsx",
        "mmc6.xlsx",
        "mmc7.xlsx",
    ]
    assert m.DATA_S3_FILENAME not in m.RAW_PINS


def test_an_off_pin_workbook_is_refused_before_any_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.data.experiment_dataset import verify_raw_files

    monkeypatch.setattr(m, "verify_raw_files", verify_raw_files)
    root = tmp_path / "offpin"
    _write_raw(root / "raw", m.TIMECOURSE_FILES)
    with pytest.raises(RawSha256MismatchError, match=m.DATA_S1_FILENAME):
        m.ProteomeTimecourseMartinPerez2017Dataset(root=str(root))
    assert not (root / "processed" / "lmdb").exists()


def test_a_short_store_is_refused() -> None:
    with pytest.raises(RuntimeError, match="wrote 23 records, the release holds 24"):
        m._check_record_count(23, 24, "turnover")
    m._check_record_count(24, 24, "turnover")


def test_the_base_hooks_are_not_record_paths(
    turnover: m.ProteinTurnoverMartinPerez2017Dataset,
    timecourse: m.ProteomeTimecourseMartinPerez2017Dataset,
) -> None:
    frame = pd.DataFrame({"a": [1]})
    assert turnover.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError, match="inside process"):
        turnover.create_experiment()
    with pytest.raises(NotImplementedError):
        m._AbundanceDataset._reference_columns(
            timecourse, m.Table(name="S1B", ids=[], columns={})
        )
    assert turnover.experiment_class is ProteinTurnoverExperiment
    assert turnover.reference_class is ProteinTurnoverExperimentReference
    assert timecourse.experiment_class is ProteinAbundanceExperiment
    assert timecourse.reference_class is ProteinAbundanceExperimentReference
    assert timecourse._extra_columns() == [m.S1B_AVERAGE, *m.S1B_REPLICATE_AVERAGES]
    assert m._AbundanceDataset._extra_columns(timecourse) == [m.S1B_AVERAGE]


# --------------------------------------------------------------------------- #
# sample columns
# --------------------------------------------------------------------------- #
def test_the_sample_columns_are_the_release_headers() -> None:
    assert len(m.TURNOVER_SAMPLES) == 24
    assert len(m.TIMECOURSE_SAMPLES) == 12
    assert len(m.INTENSITY_SAMPLES) == 22
    assert [s.column for s in m.TURNOVER_SAMPLES] == [
        "REPLICATE-1_protein half-life (h)|half-life (h)",
        "REPLICATE-2_protein half-life (h)|half-life (h)",
        "half-life Op_R1",
        "half-life Op_R2",
        "half-life Cp_R1",
        "half-life Cp_R2",
        "half-life +Arg_R1",
        "half-life +Arg_R2",
        "half-life +Arg_R3",
        "half-life -Arg_R1",
        "half-life -Arg_R2",
        "half-life -Arg_R3",
        "half-life RF_R1",
        "half-life RF_R2",
        "half-life RF_R3",
        "half-life GAL_R1",
        "half-life GAL_R2",
        "half-life GAL_R3",
        "half-life_CT1",
        "half-life_CT2",
        "half-life_CT3",
        "half-life_NA1",
        "half-life_NA2",
        "half-life_NA3",
    ]
    assert [s.column for s in m.INTENSITY_SAMPLES][:2] == [
        "rel.Intensity Op_R1",
        "rel.Intensity Op_R2",
    ]
    assert [s.column for s in m.INTENSITY_SAMPLES][10:13] == [
        "rel. Intensity RF_R1",
        "rel. Intensity RF_R2",
        "rel. Intensity RF_R3",
    ]
    assert m.INTENSITY_SAMPLES[-1].column == "rel.Intensity_NA3"
    assert m.TIMECOURSE_SAMPLES[7].column == (
        "REPLICATE-2_protein abundance (copies /cell)|1.5 h"
    )
    assert [(s.replicate_id, s.hours) for s in m.TIMECOURSE_SAMPLES[5:7]] == [
        ("1", 6.0),
        ("2", 1.0),
    ]
    assert sorted(m.CONDITIONS) == sorted({s.condition for s in m.TURNOVER_SAMPLES})
    for condition in m.CONDITIONS.values():
        assert set(condition.statements) <= set(m.SOURCED_VALUES)


# --------------------------------------------------------------------------- #
# workbook parsing
# --------------------------------------------------------------------------- #
def test_header_labels_carry_the_group_line_over_its_merged_cells() -> None:
    labels = m.header_labels(_s1a_rows(), m.S1A)
    assert labels[:5] == [
        "Protein IDs",
        "Uniprot_KB",
        "Gene name",
        "Protein name",
        "protein half-life (h)|avg",
    ]
    assert labels[7] == "REPLICATE-1_protein half-life (h)|half-life (h)"
    assert labels[8] == "REPLICATE-1_protein half-life (h)|method"
    assert labels[12] == "REPLICATE-2_protein half-life (h)|half-life (h)"
    ragged: list[list[Any]] = [["cap"], [None], ["Protein IDs", "g"], ["a", None, "x"]]
    assert m.header_labels(ragged, m.S1A) == ["Protein IDs|a", "g", "g|x"]
    single = m.header_labels(_single_point_rows("S6"), m.S6)
    assert single[0] == "Protein IDs" and "half-life_NA3" in single
    assert m.header_labels([["c"], [None], ["Protein IDs", None]], m.S2) == [
        "Protein IDs",
        "",
    ]


def test_table_from_rows_reads_numbers_and_the_missing_token() -> None:
    table = m.table_from_rows(_s1a_rows(), m.S1A, [m.S1A_AVERAGE])
    assert table.ids == ["YAL001C", _GROUP, "R0020C", "YBR002C"]
    assert table.columns[m.S1A_AVERAGE] == [3.0, 1.0, 8.0, None]
    assert table.measured(m.S1A_AVERAGE) == {"YAL001C": 3.0, _GROUP: 1.0, "R0020C": 8.0}
    short = [*_s1a_rows()[:4], *[row[:10] for row in _s1a_rows()[4:]]]
    with pytest.raises(m.SheetLayoutError, match="neither a number nor"):
        m.table_from_rows(
            short, m.S1A, ["REPLICATE-2_protein half-life (h)|half-life (h)"]
        )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda r: r[:4], "no data row under the header"),
        (lambda r: [["Data S9"], *r[1:]], "cell A1 is 'Data S9'"),
        (lambda r: [[], *r[1:]], "cell A1 is None"),
        (
            lambda r: [*r[:2], ["Gene", *r[2][1:]], *r[3:]],
            "the first header cell is 'Gene'",
        ),
        (lambda r: [*r, [None, "x"]], "row 9: Protein IDs cell is None"),
        (lambda r: [*r, []], "row 9: Protein IDs cell is None"),
        (lambda r: [*r, r[4]], "a Protein IDs cell repeats"),
        (
            lambda r: [*r[:4], [*r[4][:4], "n.d.", *r[4][5:]], *r[5:]],
            "row 5 'protein half-life \\(h\\)\\|avg': cell 'n.d.' is neither",
        ),
    ],
)
def test_table_from_rows_refuses_a_layout_it_was_not_written_for(
    edit: Any, message: str
) -> None:
    with pytest.raises(m.SheetLayoutError, match=message):
        m.table_from_rows(edit(_s1a_rows()), m.S1A, [m.S1A_AVERAGE])


def test_table_from_rows_refuses_a_missing_column_and_a_changed_caption() -> None:
    rows = _single_point_rows("S2")
    with pytest.raises(m.SheetLayoutError, match="'half-life Op_R3' occurs 0 times"):
        m.table_from_rows(rows, m.S2, ["half-life Op_R3"])
    doubled = [*rows[:2], [*rows[2], "half-life Op_R1"], *rows[3:]]
    with pytest.raises(m.SheetLayoutError, match="occurs 2 times"):
        m.table_from_rows(doubled, m.S2, ["half-life Op_R1"])
    other_time = [[rows[0][0].replace("2.5h", "3h")], *rows[1:]]
    with pytest.raises(
        m.SheetLayoutError, match="no longer states 'at 2.5h after heavy pulse'"
    ):
        m.table_from_rows(other_time, m.S2, ["half-life Op_R1"])
    with pytest.raises(m.SheetLayoutError, match="the first header cell is None"):
        m.table_from_rows([rows[0], [None], [], rows[3]], m.S2, [])


def test_cell_value_takes_numbers_and_the_sheet_token_only() -> None:
    assert m.cell_value(3, m.S1A, "x") == 3.0
    assert m.cell_value(0.5, m.S2, "x") == 0.5
    assert m.cell_value("NA", m.S1A, "x") is None
    assert m.cell_value("NaN", m.S2, "x") is None
    for cell, spec, message in [
        ("NaN", m.S1A, "neither a number nor the sheet's missing token 'NA'"),
        ("NA", m.S2, "missing token 'NaN'"),
        (None, m.S2, "cell None is neither"),
        (True, m.S2, "boolean cell True"),
        (float("inf"), m.S2, "non-finite cell inf"),
        (float("nan"), m.S2, "non-finite cell nan"),
    ]:
        with pytest.raises(m.SheetLayoutError, match=message):
            m.cell_value(cell, spec, "x")


def test_sheet_rows_names_a_missing_sheet(tmp_path: Path) -> None:
    path = tmp_path / "book.xlsx"
    path.write_bytes(_workbook({"Other": [["a", None, None]]}))
    with pytest.raises(m.SheetLayoutError, match="has no sheet 'DataS2'"):
        m.sheet_rows(str(path), m.S2)
    other = m.S2.model_copy(update={"sheet": "Other"})
    assert m.sheet_rows(str(path), other) == [["a"]]


def test_checked_aggregate_proves_the_released_mean() -> None:
    table = m.Table(
        name="S1A",
        ids=["a", "b", "c"],
        columns={
            "avg": [3.0, 1.0, None],
            "r1": [2.0, 1.0, None],
            "r2": [4.0, None, None],
        },
    )
    assert m.replicate_mean(table, ["r1", "r2"]) == (
        {"a": 3.0, "b": 1.0},
        {"a": 2, "b": 1},
    )
    assert m.checked_aggregate(table, "avg", ["r1", "r2"]) == (
        {"a": 3.0, "b": 1.0},
        {"a": 2, "b": 1},
    )
    off = table.model_copy(
        update={"columns": {**table.columns, "avg": [3.5, 1.0, None]}}
    )
    with pytest.raises(RuntimeError, match="a: released 3.5 is not the mean 3.0"):
        m.checked_aggregate(off, "avg", ["r1", "r2"])
    orphan = table.model_copy(
        update={"columns": {**table.columns, "avg": [3.0, 1.0, 9.0]}}
    )
    with pytest.raises(RuntimeError, match="1 proteins have an aggregate without"):
        m.checked_aggregate(orphan, "avg", ["r1", "r2"])


def test_a_half_life_must_be_positive_to_have_a_rate() -> None:
    assert m.total_turnover_rate(2.0, "x") == LN2 / 2.0
    for value in (0.0, -1.0):
        with pytest.raises(ValueError, match="is not positive"):
            m.total_turnover_rate(value, "Data S2 'half-life Op_R1' YAL001C")
    with pytest.raises(ValueError, match="Data S1A avg YAL001C"):
        m.reference_turnover({"YAL001C": 0.0}, {"YAL001C": 1})


def test_a_replicate_record_carries_its_single_measurement_gap() -> None:
    phenotype = m.replicate_turnover({"YAL001C": 2.0}, "2", "x")
    gaps = {g.field: g.reason for g in phenotype.provenance_gaps}
    assert gaps == {
        "synthesis_rate": ProvenanceGapReason.not_reported_by_primary,
        "degradation_rate_se": ProvenanceGapReason.not_applicable_single_measurement,
    }
    assert phenotype.replicate_id == "2"
    assert phenotype.degradation_rate == {"YAL001C": LN2 / 2.0}
    abundance = m.replicate_abundance({"YAL001C": 7.0}, "1", "kind")
    assert [g.reason for g in abundance.provenance_gaps] == [
        ProvenanceGapReason.not_applicable_single_measurement
    ]
    reference = m.reference_abundance({"YAL001C": 7.0}, {"YAL001C": 2}, "kind")
    assert reference.replicate_id is None
    assert reference.provenance_gaps == [m.REFERENCE_ABUNDANCE_SE_GAP]


# --------------------------------------------------------------------------- #
# media and conditions
# --------------------------------------------------------------------------- #
def _component(media: Any, name: str) -> Any:
    (hit,) = [c for c in media.components if c.compound.name == name]
    return hit


def _amount(component: Any) -> tuple[float, ConcentrationUnit]:
    assert component.concentration is not None
    return component.concentration.value, component.concentration.unit


def test_the_media_state_what_the_methods_print() -> None:
    for media in (
        m.SC_HEAVY_TIMECOURSE,
        m.SC_HEAVY,
        m.SC_LIGHT_CHASE,
        m.SC_ARG_PLUS,
        m.SC_ARG_MINUS,
        m.SC_RAFFINOSE,
        m.SC_GALACTOSE,
    ):
        ynb = media.components[0]
        assert ynb.compound.name == "yeast nitrogen base (w/o amino acids)"
        assert _amount(ynb) == (6.7, ConcentrationUnit.g_per_l)
        assert media.components[1].compound.name == "ammonium sulfate"
        assert _amount(media.components[2]) == (2.0, ConcentrationUnit.g_per_l)
        assert _amount(media.components[3]) == (2.0, ConcentrationUnit.percent_w_v)
        assert media.base_medium == "SC" and media.state == "liquid"
    assert _component(m.SC_HEAVY, m.HEAVY_LYSINE).concentration.value == 0.436
    assert _component(m.SC_HEAVY_TIMECOURSE, m.HEAVY_LYSINE).concentration is None
    assert _component(m.SC_LIGHT_CHASE, "L-lysine").concentration is None
    assert m.HEAVY_LYSINE not in [c.compound.name for c in m.SC_LIGHT_CHASE.components]
    assert m.SC_HEAVY.components[2].compound.name == m.DROPOUT_LYS
    assert m.SC_ARG_PLUS.components[2].compound.name == m.DROPOUT_LYS_ARG
    assert m.SC_ARG_MINUS.components[2].compound.name == m.DROPOUT_LYS_ARG
    arginine = _component(m.SC_ARG_PLUS, "L-arginine")
    assert (arginine.concentration.value, arginine.concentration.unit) == (
        0.436,
        ConcentrationUnit.millimolar,
    )
    assert "L-arginine" not in [c.compound.name for c in m.SC_ARG_MINUS.components]
    assert [c.name for c in m.SC_ARG_MINUS.dropouts] == ["L-arginine"]
    assert m.SC_ARG_PLUS.dropouts == []
    assert m.SC_RAFFINOSE.components[3].compound.name == "raffinose"
    assert m.SC_GALACTOSE.components[3].compound.name == "galactose"
    assert m.SC_HEAVY.components[3].compound.name == "D-glucose"


def test_the_conditions_differ_in_medium_stress_or_duration() -> None:
    environments = [c.environment() for c in m.CONDITIONS.values()]
    dumps = [e.model_dump_json() for e in environments]
    assert len(set(dumps)) == len(m.CONDITIONS) == 9
    assert {e.temperature.value for e in environments if e.temperature} == {30.0}
    assert {key: c.hours for key, c in m.CONDITIONS.items()} == {
        "timecourse": 6.0,
        "direct_dilution": 2.5,
        "centrifugation": 2.5,
        "arginine_plus": 4.0,
        "arginine_minus": 4.0,
        "raffinose": 6.0,
        "galactose": 6.0,
        "salt_control": 3.0,
        "salt": 3.0,
    }
    assert [c.release_label for c in m.CONDITIONS.values()] == [
        "REPLICATE",
        "Op",
        "Cp",
        "+Arg",
        "-Arg",
        "RF",
        "GAL",
        "CT",
        "NA",
    ]
    assert m.CONDITIONS["timecourse"].environment(1.5).duration_hours == 1.5
    assert m.CONDITIONS["salt"].environment().perturbations == [m.SALT_PERTURBATION]
    assert m.CONDITIONS["salt_control"].environment().perturbations == []
    assert m.wild_type() == Genotype(perturbations=[])


# --------------------------------------------------------------------------- #
# raw mirror
# --------------------------------------------------------------------------- #
def _deposit(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """Write a synthetic raw mirror and point the module pins at its bytes."""
    release = _release()
    pins = {name: hashlib.sha256(data).hexdigest() for name, data in release.items()}
    monkeypatch.setattr(m, "RAW_PINS", pins)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = m.raw_mirror_dir(str(data_root))
    (mirror / "data").mkdir(parents=True)
    records = []
    for name, data in release.items():
        (mirror / "data" / name).write_bytes(data)
        records.append(
            ArtifactRecord(
                path=m.mirror_relpath(name),
                role="raw_data",
                bytes=len(data),
                sha256=pins[name],
                source=f"https://example.org/{name}",
            )
        )
    manifest = Manifest(
        citation_key=m.CITATION_KEY, doi=m.DOI, title=m.TITLE, files=records
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json(indent=2))
    return release


def test_download_links_exactly_the_pinned_workbooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    release = _deposit(data_root, monkeypatch)
    assert m.raw_mirror_dir() == data_root / "torchcell-raw" / m.CITATION_KEY
    cls = m.ProteomeTimecourseMartinPerez2017Dataset
    dataset = cls.__new__(cls)
    dataset.root = str(tmp_path / "dl")
    dataset.download()
    raw = Path(dataset.raw_dir)
    assert [p.name for p in raw.iterdir()] == [m.DATA_S1_FILENAME]
    assert (raw / m.DATA_S1_FILENAME).read_bytes() == release[m.DATA_S1_FILENAME]
    assert os.readlink(raw / m.DATA_S1_FILENAME) == str(
        data_root / "torchcell-raw" / m.CITATION_KEY / "data" / m.DATA_S1_FILENAME
    )
    with pytest.raises(KeyError, match="data/mmc4.xlsx is not in the raw-mirror"):
        m.manifest_sha256(m.load_manifest(str(data_root)), "data/mmc4.xlsx")


def test_download_refuses_a_manifest_that_records_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "dr"
    _deposit(data_root, monkeypatch)
    monkeypatch.setattr(m, "RAW_PINS", {**m.RAW_PINS, m.DATA_S2_FILENAME: "0" * 64})
    cls = m.ProteomeMartinPerez2017Dataset
    dataset = cls.__new__(cls)
    dataset.root = str(tmp_path / "dl")
    with pytest.raises(ManifestPinMismatchError, match="data/mmc3.xlsx"):
        dataset.download()
    assert list(Path(dataset.raw_dir).iterdir()) == []


def test_main_builds_the_three_stores_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root = tmp_path / "dr"
    _deposit(data_root, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["martinperez2017"])
    m.main()
    assert (
        capsys.readouterr()
        .out.strip()
        .endswith(
            "turnover 24 records, time course 12 records, relative intensity 22 records"
        )
    )
    built = data_root / "data" / "torchcell"
    assert sorted(p.name for p in built.iterdir()) == [
        "protein_turnover_martinperez2017",
        "proteome_martinperez2017",
        "proteome_timecourse_martinperez2017",
    ]


# --------------------------------------------------------------------------- #
# the real mirror
# --------------------------------------------------------------------------- #
_DATA_ROOT = os.environ.get("DATA_ROOT", "")
_LIBRARY = osp.join(_DATA_ROOT, "torchcell-library")
_RAW = osp.join(_DATA_ROOT, m.RAW_DIR_REL)
_needs_library = pytest.mark.skipif(
    not osp.isdir(osp.join(_LIBRARY, m.CITATION_KEY)),
    reason="requires the Martin-Perez 2017 library mirror at $DATA_ROOT",
)
_needs_raw = pytest.mark.skipif(
    not osp.isfile(osp.join(_RAW, "manifest.json")),
    reason="requires the Martin-Perez 2017 raw mirror at $DATA_ROOT",
)


@pytest.mark.data
@_needs_library
@pytest.mark.parametrize("key", sorted(m.SOURCED_VALUES))
def test_every_sourced_value_audits_against_the_mirror(key: str) -> None:
    """Each quote is a verbatim substring of ``paper.md`` at the pinned sha256."""
    result = audit_sourced_value(m.SOURCED_VALUES[key], _LIBRARY)
    assert result.passed, result.message


@pytest.mark.data
@_needs_raw
def test_the_released_turnover_store_holds_24_cultures_and_37988_half_lives(
    tmp_path: Path,
) -> None:
    """Data S1A 3,318 rows, S2 1,978, S4 2,623, S5 2,192, S6 1,764; every numeric
    half-life cell of the 24 replicate columns is a stored key, 37,988 in all.
    """
    dataset = m.ProteinTurnoverMartinPerez2017Dataset(root=str(tmp_path / "t"))
    assert len(dataset) == 24
    ledger = _ledger(dataset)
    assert ledger.release_rows == {
        "S1A": 3318,
        "S2": 1978,
        "S4": 2623,
        "S5": 2192,
        "S6": 1764,
    }
    measured = [s.n_measured for s in ledger.samples]
    assert measured == [
        *[2944, 3120],
        *[920, 884, 1004, 960],
        *[1730, 1733, 1719, 1773, 1742, 1692],
        *[1564, 1550, 1527, 1559, 1548, 1538],
        *[1384, 1448, 1438, 1361, 1449, 1401],
    ]
    assert (ledger.n_measured_cells, ledger.n_missing_cells) == (37988, 16034)
    stored = [
        len(dataset[i]["experiment"]["phenotype"]["half_life"]) for i in range(24)
    ]
    assert stored == measured
    first = dataset[0]["experiment"]["phenotype"]
    assert first["half_life"]["Q0045"] == 2.4247265596370364
    assert first["degradation_rate"]["Q0045"] == LN2 / 2.4247265596370364
    assert first["half_life"]["YAL003W"] == 1.4738673698278324
    assert "Q0075" not in first["half_life"]
    assert dataset[1]["experiment"]["phenotype"]["half_life"]["Q0045"] == (
        2.1401684871685585
    )
    assert dataset[2]["experiment"]["phenotype"]["half_life"]["Q0250"] == (
        4.236164762026497
    )
    assert dataset[5]["experiment"]["phenotype"]["half_life"]["YAL003W"] == (
        2.229308173807541
    )
    assert dataset[9]["experiment"]["phenotype"]["half_life"]["Q0250"] == (
        2.415583825185014
    )
    assert dataset[15]["experiment"]["phenotype"]["half_life"]["YPR191W"] == (
        2.326033610253033
    )
    salt = dataset[21]["experiment"]
    assert salt["phenotype"]["half_life"]["YAL003W"] == 2.2481106950944767
    assert salt["phenotype"]["replicate_id"] == "1"
    assert len(salt["environment"]["perturbations"]) == 1
    assert (
        sum(";" in key for key in dataset[1]["experiment"]["phenotype"]["half_life"])
        > 0
    )
    reference = dataset[0]["reference"]["phenotype_reference"]
    assert ledger.n_reference_proteins == len(reference["half_life"]) == 3160
    assert reference["half_life"]["Q0045"] == 2.2824475234027974
    assert reference["n_replicates"]["Q0045"] == 2
    assert reference["n_replicates"]["Q0085"] == 1
    assert sum(n == 2 for n in reference["n_replicates"].values()) == 2904
    for i in range(24):
        phenotype = dataset[i]["experiment"]["phenotype"]
        assert min(phenotype["half_life"].values()) > 0.0
        assert set(phenotype["n_replicates"].values()) == {1}


@pytest.mark.data
@_needs_raw
def test_the_released_abundance_stores_hold_12_and_22_cultures(tmp_path: Path) -> None:
    """Data S1B: 30,631 numeric time-point cells over 12 columns; Data S2, S4, S5 and
    S6: 42,809 numeric relative-intensity cells over 22 columns.
    """
    timecourse = m.ProteomeTimecourseMartinPerez2017Dataset(root=str(tmp_path / "tc"))
    assert len(timecourse) == 12
    ledger = _ledger(timecourse)
    assert ledger.release_rows == {"S1B": 3318}
    assert [s.n_measured for s in ledger.samples] == [
        *[2414, 2828, 2666, 2498, 2525, 2303],
        *[2817, 2894, 2479, 3116, 1836, 2255],
    ]
    assert (ledger.n_measured_cells, ledger.n_missing_cells) == (30631, 9185)
    first = timecourse[0]["experiment"]
    assert first["environment"]["duration_hours"] == 1.0
    assert first["phenotype"]["protein_abundance"]["Q0045"] == 858.35
    assert timecourse[1]["experiment"]["phenotype"]["protein_abundance"]["Q0045"] == (
        8921.47
    )
    ninth = timecourse[9]["experiment"]
    assert (
        ninth["phenotype"]["replicate_id"],
        ninth["environment"]["duration_hours"],
    ) == ("2", 3.0)
    assert ninth["phenotype"]["protein_abundance"]["Q0045"] == 3947.36
    reference = timecourse[0]["reference"]["phenotype_reference"]
    assert len(reference["protein_abundance"]) == 3318
    assert reference["protein_abundance"]["Q0045"] == 4418.635
    assert sum(n == 2 for n in reference["n_replicates"].values()) == 3097

    intensity = m.ProteomeMartinPerez2017Dataset(root=str(tmp_path / "i"))
    assert len(intensity) == 22
    ledger = _ledger(intensity)
    assert ledger.release_rows == {"S2": 1978, "S4": 2623, "S5": 2192, "S6": 1764}
    assert [s.n_measured for s in ledger.samples] == [
        *[1597, 1581, 1470, 1400],
        *[2402, 2399, 2394, 2432, 2391, 2357],
        *[2025, 2033, 1984, 2052, 2025, 2019],
        *[1716, 1730, 1729, 1683, 1711, 1679],
    ]
    assert (ledger.n_measured_cells, ledger.n_missing_cells) == (42809, 4577)
    assert intensity[0]["experiment"]["phenotype"]["protein_abundance"]["Q0045"] == (
        17.54031365386454
    )
    assert intensity[19]["experiment"]["phenotype"]["protein_abundance"]["YAL003W"] == (
        4167.7363152398575
    )
    reference = intensity[0]["reference"]["phenotype_reference"]
    assert len(reference["protein_abundance"]) == 1796
    assert reference["protein_abundance"]["YPR191W"] == 1418.4091290686797
    assert sum(n == 2 for n in reference["n_replicates"].values()) == 1382


@pytest.mark.data
@_needs_raw
def test_data_s3_is_a_relisting_of_data_s1_with_no_measurement_of_its_own() -> None:
    """Data S3 (not consumed): 1,920 rows; each of its 1,391 numeric half-lives is the
    Data S1A ``avg`` of that protein (to a relative 1e-9), and each of its 1,438 abundances is the log10 of
    the geometric mean, over the two replicates, of the geometric mean of that
    protein's Data S1B time points.
    """
    path = osp.join(_RAW, m.mirror_relpath(m.DATA_S3_FILENAME))
    with open(path, "rb") as handle:
        assert hashlib.sha256(handle.read()).hexdigest() == m.DATA_S3_SHA256
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = [list(r) for r in workbook["DataS3"].iter_rows(values_only=True)][4:]
    assert len(rows) == 1920
    s1 = osp.join(_RAW, m.mirror_relpath(m.DATA_S1_FILENAME))
    average = m.table_from_rows(m.sheet_rows(s1, m.S1A), m.S1A, [m.S1A_AVERAGE])
    points = [s.column for s in m.TIMECOURSE_SAMPLES]
    copies = m.table_from_rows(m.sheet_rows(s1, m.S1B), m.S1B, points)
    half_life: dict[str, float] = {}
    log_copies: dict[str, float] = {}
    for i, group in enumerate(copies.ids):
        replicate_logs = []
        for r in ("1", "2"):
            cells = [
                copies.columns[s.column][i]
                for s in m.TIMECOURSE_SAMPLES
                if s.replicate_id == r
            ]
            logs = [math.log10(c) for c in cells if c is not None]
            if logs:
                replicate_logs.append(sum(logs) / len(logs))
        for member in group.split(";"):
            log_copies[member] = sum(replicate_logs) / len(replicate_logs)
    for group, value in average.measured(m.S1A_AVERAGE).items():
        for member in group.split(";"):
            half_life[member] = value
    numeric = [r for r in rows if isinstance(r[5], float)]
    assert len(numeric) == 1391
    assert all(math.isclose(half_life[r[0]], r[5], rel_tol=1e-9) for r in numeric)
    abundances = [r for r in rows if isinstance(r[6], float)]
    assert len(abundances) == 1438
    assert all(math.isclose(log_copies[r[0]], r[6], abs_tol=1e-9) for r in abundances)


# --------------------------------------------------------------------------- #
# verify_build
# --------------------------------------------------------------------------- #
_STORE_CLASSES: dict[str, Any] = {
    m.TURNOVER_STORE: m.ProteinTurnoverMartinPerez2017Dataset,
    m.TIMECOURSE_STORE: m.ProteomeTimecourseMartinPerez2017Dataset,
    m.INTENSITY_STORE: m.ProteomeMartinPerez2017Dataset,
}


def _built(tmp_path: Path, store: str) -> str:
    """A synthetic store built under its registered name; returns its root."""
    root = tmp_path / store
    _write_raw(root / "raw", list(m.STORES[store].files))
    _STORE_CLASSES[store](root=str(root))
    return str(root)


def _verify_parts(
    root: str,
) -> tuple[list[dict[str, Any]], m.StoreSpec, m.ReleaseLedger, dict[str, m.Table]]:
    spec = m.STORES[osp.basename(root)]
    ledger = m.ReleaseLedger.model_validate_json(
        (Path(root) / "preprocess" / "release_ledger.json").read_text()
    )
    tables = m.read_samples(
        osp.join(root, "raw"),
        spec.samples,
        {spec.reference_table: [spec.reference_column]},
    )
    return m.read_store(root), spec, ledger, tables


def _outcomes(report: Any) -> dict[str, bool]:
    return {r.name: r.passed for r in report.results}


def test_the_store_specs_name_each_class_root_and_count() -> None:
    """Each spec is keyed by the basename of its class's default root."""
    assert {
        name: (spec.expected_records, spec.released_key, spec.label_key, spec.se_key)
        for name, spec in m.STORES.items()
    } == {
        "protein_turnover_martinperez2017": (
            24,
            "half_life",
            "degradation_rate",
            "degradation_rate_se",
        ),
        "proteome_timecourse_martinperez2017": (
            12,
            "protein_abundance",
            "protein_abundance",
            "protein_abundance_se",
        ),
        "proteome_martinperez2017": (
            22,
            "protein_abundance",
            "protein_abundance",
            "protein_abundance_se",
        ),
    }
    assert {
        name: (list(spec.files), list(spec.samples)) for name, spec in m.STORES.items()
    } == {
        m.TURNOVER_STORE: (m.TURNOVER_FILES, m.TURNOVER_SAMPLES),
        m.TIMECOURSE_STORE: (m.TIMECOURSE_FILES, m.TIMECOURSE_SAMPLES),
        m.INTENSITY_STORE: (m.INTENSITY_FILES, m.INTENSITY_SAMPLES),
    }


@pytest.mark.parametrize("store", sorted(_STORE_CLASSES))
def test_verify_build_passes_a_store_built_from_its_release(
    store: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every rule holds on a fresh build; the turnover store adds the ln 2 identity."""
    root = _built(tmp_path, store)
    libraries: list[str] = []

    def sourced(library_root: str) -> Any:
        libraries.append(library_root)
        return m._result(Level.L3, "sourced_quotes_verbatim", True, "stub")

    monkeypatch.setattr(m, "check_sourced", sourced)
    report = m.verify_build(root, data_root=str(tmp_path / "dr"))
    assert libraries == [str(tmp_path / "dr" / "torchcell-library")]
    assert report.passed, report.summary()
    assert report.dataset_name == store
    first = m.STORES[store].files[0]
    assert report.provenance.sha256 == m.RAW_PINS[first]
    assert report.provenance.source_uri == (
        f"$DATA_ROOT/torchcell-raw/{m.CITATION_KEY}/data/{first}"
    )
    expected = [
        "structural",
        "count",
        "one_record_per_released_sample_column",
        "value_fidelity",
        "stored_cells_are_the_released_cells",
        "reference_is_the_released_aggregate",
        *(["half_life_is_ln2_over_rate"] if store == m.TURNOVER_STORE else []),
        "measurement_type_consistent",
        "replicate_id_names_one_replicate",
        "sourced_quotes_verbatim",
    ]
    assert [r.name for r in report.results] == expected
    assert all(r.finding_class.value == "gate" for r in report.results)


def test_verify_build_refuses_a_root_that_is_none_of_its_stores(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'not_a_store' is not a Martin-Perez 2017"):
        m.verify_build(str(tmp_path / "not_a_store"), data_root=str(tmp_path))


def test_a_changed_cell_fails_value_fidelity_to_the_release(tmp_path: Path) -> None:
    """One stored half-life off its released cell fails the cell rule and no other L2."""
    records, spec, ledger, tables = _verify_parts(_built(tmp_path, m.TURNOVER_STORE))
    assert _outcomes(m.verify_records(records, spec, ledger, tables))[
        "stored_cells_are_the_released_cells"
    ]
    phenotype = records[3]["experiment"]["phenotype"]
    key = next(iter(phenotype["half_life"]))
    phenotype["half_life"][key] *= 2.0
    cells, reference = m.check_values_match_release(records, spec, ledger, tables)
    assert (cells.passed, cells.details["off"]) == (False, [3])
    assert cells.details["n_cells"] == ledger.n_measured_cells == 37
    assert reference.passed
    identity = m.check_half_life_identity(records)
    assert not identity.passed
    assert identity.details["worst"] == pytest.approx(0.5)


def test_a_dropped_key_and_a_foreign_reference_fail(tmp_path: Path) -> None:
    """A missing stored cell breaks the ledger count; another reference is named."""
    records, spec, ledger, tables = _verify_parts(_built(tmp_path, m.INTENSITY_STORE))
    phenotype = records[0]["experiment"]["phenotype"]
    phenotype["protein_abundance"].pop(next(iter(phenotype["protein_abundance"])))
    reference = records[5]["reference"]["phenotype_reference"]["protein_abundance"]
    records[5]["reference"]["phenotype_reference"]["protein_abundance"] = {
        key: value + 1.0 for key, value in reference.items()
    }
    cells, aggregate = m.check_values_match_release(records, spec, ledger, tables)
    assert (cells.passed, cells.details["off"]) == (False, [0])
    assert cells.details["n_cells"] == ledger.n_measured_cells - 1 == 35
    assert (aggregate.passed, aggregate.details["off"]) == (False, [5])


def test_check_samples_names_a_record_off_its_column(tmp_path: Path) -> None:
    """Replicate label, hours, salt and the empty genotype are each held per record."""
    records, spec, ledger, _ = _verify_parts(_built(tmp_path, m.TURNOVER_STORE))
    assert m.check_samples(records, spec, ledger).passed
    records[1]["experiment"]["phenotype"]["replicate_id"] = "9"
    records[4]["experiment"]["environment"]["duration_hours"] = 99.0
    # record 18 is the salt control, record 23 a salt culture
    records[18]["experiment"]["environment"]["perturbations"] = ["x"]
    records[23]["experiment"]["environment"]["perturbations"] = []
    records[7]["experiment"]["genotype"]["perturbations"] = ["deletion"]
    result = m.check_samples(records, spec, ledger)
    assert (result.passed, result.details["wrong"]) == (False, [1, 4, 7, 18, 23])
    intact, _, _, _ = _verify_parts(str(tmp_path / m.TURNOVER_STORE))
    short = m.check_samples(intact[:-1], spec, ledger)
    assert (short.passed, short.details["wrong"]) == (False, [])
    renamed = ledger.model_copy(
        update={
            "samples": [
                ledger.samples[0].model_copy(update={"column": "other"}),
                *ledger.samples[1:],
            ]
        }
    )
    assert not m.check_samples(intact, spec, renamed).passed


def test_half_life_identity_refuses_unmatched_keys() -> None:
    record = {
        "experiment": {
            "phenotype": {
                "degradation_rate": {"A": LN2 / 2.0, "B": LN2},
                "half_life": {"A": 2.0},
            }
        }
    }
    result = m.check_half_life_identity([record])
    assert not result.passed
    assert result.details["n_pairs"] == 0
    record["experiment"]["phenotype"]["half_life"]["B"] = 1.0
    held = m.check_half_life_identity([record])
    assert held.passed
    assert held.details["n_pairs"] == 2


def test_read_store_names_a_missing_index(tmp_path: Path) -> None:
    """Keys must be ``"0"``..``"n-1"``; a gap is refused, not skipped."""
    import lmdb

    root = tmp_path / "s"
    (root / "processed").mkdir(parents=True)
    env = lmdb.open(str(root / "processed" / "lmdb"))
    with env.begin(write=True) as txn:
        txn.put(b"0", b"\x80\x04N.")
        txn.put(b"2", b"\x80\x04N.")
    env.close()
    with pytest.raises(KeyError, match="record 1 of 2 missing"):
        m.read_store(str(root))


def test_check_sourced_counts_the_quotes_that_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One failing audit fails the rule and is listed with its details."""
    from torchcell.verification import sourced

    keys = sorted(m.SOURCED_VALUES)
    seen: list[tuple[Any, str]] = []

    def audit(sv: Any, library_root: str) -> Any:
        seen.append((sv, library_root))
        bad = sv is m.SOURCED_VALUES[keys[0]]
        return m._result(Level.L3, "provenance_audit", not bad, "", bad=bad)

    monkeypatch.setattr(sourced, "audit_sourced_value", audit)
    result = m.check_sourced("/lib")
    assert [s for s, _ in seen] == list(m.SOURCED_VALUES.values())
    assert {root for _, root in seen} == {"/lib"}
    assert not result.passed
    assert result.details["failed"] == [{"bad": True}]
    assert (
        result.message == f"{len(keys) - 1}/{len(keys)} quotes verbatim in the mirror"
    )


@pytest.mark.data
@_needs_raw
@_needs_library
@pytest.mark.parametrize("store", sorted(_STORE_CLASSES))
def test_verify_build_passes_the_released_stores(store: str, tmp_path: Path) -> None:
    """The gate holds on a store built from the pinned workbooks of the mirror."""
    root = tmp_path / store
    _STORE_CLASSES[store](root=str(root))
    report = m.verify_build(str(root), data_root=_DATA_ROOT)
    assert report.passed, report.summary()
