# tests/torchcell/datasets/scerevisiae/test_flynn2020.py
# [[tests.torchcell.datasets.scerevisiae.test_flynn2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_flynn2020.py
"""Flynn 2020 Hsp90 deep mutational scan: a hermetic build from two hand-written xlsx.

The fixture workbooks carry the released sheet ``Selection coefficients`` with the
released headers and four variant rows each, then one padding row whose first cell is
the empty string (the release pads its sheets the same way) and a stray cell beyond it:

===  ========  ========  ===============  ===============
WT   position  mutation  Standard rep1    Standard rep2
===  ========  ========  ===============  ===============
A    2         *         -1.25            -1.5
A    2         W         0.02             `` --``
A    2         A         0.0025           0.006
S    3         Y         `` --``          `` --``
===  ========  ========  ===============  ===============

===  ====  ===  ========  =====  =======  =======  =====
WT   pos   mut  Nitrogen  Salt   Ethanol  Diamide  37°C
===  ====  ===  ========  =====  =======  =======  =====
A    2     *    -1.4      -1.46  -1.1     -1.6     -0.95
A    2     W    0.11      `` --``  -0.013   0.034    0.097
A    2     A    -0.03     -0.002 -0.048   0.115    0.71
S    3     Y    `` --``   0.09   -0.09    `` --``  0.42
===  ====  ===  ========  =====  =======  =======  =====

So 8 + 20 = 28 released cells: 5 + 17 = 22 hold a number and become records 0-21 in
file, row, column order, and 3 + 3 = 6 hold `` --`` and are counted, not stored.

The real-file tests read the pinned workbooks from the raw mirror and skip when it is
not mounted: they pin the released counts (102,259 numeric cells, 1,817 `` --`` cells)
and named records against the bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    AssayType,
    ConcentrationUnit,
    CultureGrowthPhase,
    DoseBasis,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    Localization,
    MeasurementType,
    PhysicalFactor,
    ReleasedKind,
    SampleUnit,
)
from torchcell.datasets.scerevisiae import flynn2020 as f
from torchcell.verification.sourced import ProvenanceGapReason

_SI1_ROWS: list[list[Any]] = [
    ["A", 2, "*", -1.25, -1.5],
    ["A", 2, "W", 0.02, " --"],
    ["A", 2, "A", 0.0025, 0.006],
    ["S", 3, "Y", " --", " --"],
]
_SI3_ROWS: list[list[Any]] = [
    ["A", 2, "*", -1.4, -1.46, -1.1, -1.6, -0.95],
    ["A", 2, "W", 0.11, " --", -0.013, 0.034, 0.097],
    ["A", 2, "A", -0.03, -0.002, -0.048, 0.115, 0.71],
    ["S", 3, "Y", " --", 0.09, -0.09, " --", 0.42],
]

#: (variant, column, replicate_id, value) of the 22 stored records, in store order.
_EXPECTED: list[tuple[str, str, str | None, float]] = [
    ("A2*", "s (Standard rep1)", "rep1", -1.25),
    ("A2*", "s (Standard rep2)", "rep2", -1.5),
    ("A2W", "s (Standard rep1)", "rep1", 0.02),
    ("A2A", "s (Standard rep1)", "rep1", 0.0025),
    ("A2A", "s (Standard rep2)", "rep2", 0.006),
    ("A2*", "s (Nitrogen Depletion)", None, -1.4),
    ("A2*", "s (Salt)", None, -1.46),
    ("A2*", "s (Ethanol)", None, -1.1),
    ("A2*", "s (Diamide)", None, -1.6),
    ("A2*", "s (37°C)", None, -0.95),
    ("A2W", "s (Nitrogen Depletion)", None, 0.11),
    ("A2W", "s (Ethanol)", None, -0.013),
    ("A2W", "s (Diamide)", None, 0.034),
    ("A2W", "s (37°C)", None, 0.097),
    ("A2A", "s (Nitrogen Depletion)", None, -0.03),
    ("A2A", "s (Salt)", None, -0.002),
    ("A2A", "s (Ethanol)", None, -0.048),
    ("A2A", "s (Diamide)", None, 0.115),
    ("A2A", "s (37°C)", None, 0.71),
    ("S3Y", "s (Salt)", None, 0.09),
    ("S3Y", "s (Ethanol)", None, -0.09),
    ("S3Y", "s (37°C)", None, 0.42),
]
_KEY_OF = {c.column: c.key for c in f.CONDITIONS}


def _columns(file: str) -> list[str]:
    return [c.column for c in f.CONDITIONS if c.file == file]


def _write(path: Path, columns: list[str], rows: list[list[Any]]) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = f.SHEET
    sheet.append([*f.ID_HEADER, *columns])
    for row in rows:
        sheet.append(row)
    sheet.append(["", None, None])
    sheet.cell(row=len(rows) + 3, column=len(columns) + 20, value="stray")
    workbook.create_sheet("Counts - Standard rep1")
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def _write_workbooks(raw: Path) -> None:
    _write(raw / f.SI1_FILENAME, _columns(f.SI1_FILENAME), _SI1_ROWS)
    _write(raw / f.SI3_FILENAME, _columns(f.SI3_FILENAME), _SI3_ROWS)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def dataset(tmp_path: Path) -> f.DmsHsp90Flynn2020Dataset:
    root = tmp_path / "dms_hsp90_flynn2020"
    _write_workbooks(root / "raw")
    return f.DmsHsp90Flynn2020Dataset(root=str(root))


def _allele(record: dict[str, Any]) -> dict[str, Any]:
    alleles: list[dict[str, Any]] = [
        p
        for p in record["experiment"]["genotype"]["perturbations"]
        if p["perturbation_type"] == "gene_addition"
    ]
    (allele,) = alleles
    return allele


def test_build_stores_every_numeric_cell_in_file_row_column_order(
    dataset: f.DmsHsp90Flynn2020Dataset,
) -> None:
    assert len(dataset) == 22
    assert dataset.experiment_class is EnvironmentResponseExperiment
    assert dataset.reference_class is EnvironmentResponseExperimentReference
    assert dataset.organism.value == "scerevisiae"
    stored = []
    for i in range(22):
        record = dataset[i]
        phenotype = record["experiment"]["phenotype"]
        stored.append(
            (
                _allele(record)["variant"],
                phenotype["replicate_id"],
                phenotype["environment_response"],
            )
        )
        assert record["experiment"]["dataset_name"] == "DmsHsp90Flynn2020Dataset"
        assert phenotype["measurement_type"] == MeasurementType.relative_fitness
        assert phenotype["assay_type"] == AssayType.pooled_competitive_growth_barcode
        assert phenotype["n_samples"] == 1
        assert phenotype["sample_unit"] == SampleUnit.pooled
        assert phenotype["units"] == f.UNITS
        assert phenotype["environment_response_se"] is None
        assert phenotype["environment_response_uncertainty"] is None
        assert (
            record["experiment"]["environment"]
            == f.environment_for(_KEY_OF[_EXPECTED[i][1]]).model_dump()
        )
    assert stored == [(variant, rep, value) for variant, _, rep, value in _EXPECTED]
    assert dataset[0]["publication"]["doi"] == "10.7554/eLife.53810"
    assert dataset[0]["publication"]["doi_url"] == "https://doi.org/10.7554/eLife.53810"


def test_genotype_is_the_plasmid_allele_on_the_shutoff_strain(
    dataset: f.DmsHsp90Flynn2020Dataset,
) -> None:
    record = dataset[2]
    perturbations = record["experiment"]["genotype"]["perturbations"]
    assert len(perturbations) == 4
    allele = _allele(record)
    assert allele["systematic_gene_name"] == "hsp82"
    assert allele["perturbed_gene_name"] == "hsp82"
    assert allele["variant"] == "A2W"
    assert allele["localization"] == Localization.episomal_replicon
    assert allele["replicon_statement"] == (
        "a low copy number plasmid with the trp1 selectable marker"
    )
    assert allele["construct_name"] == "p414ADH Δter"
    assert allele["is_heterologous"] is False
    assert allele["placement"] is None
    (gap,) = allele["provenance_gaps"]
    assert gap["field"] == "placement"
    assert gap["reason"] == ProvenanceGapReason.not_released_by_primary
    assert gap["looked_in"]["sha256"] == f.PAPER_MD_SHA256
    deletions = {
        p["strain_label"]: p
        for p in perturbations
        if p["perturbation_type"] == "released_identifier"
    }
    assert sorted(deletions) == ["hsc82::leu2", "hsp82::leu2"]
    assert deletions["hsc82::leu2"]["systematic_gene_name"] == "hsc82"
    assert deletions["hsp82::leu2"]["systematic_gene_name"] == "hsp82"
    assert all(p["released_kind"] == ReleasedKind.deletion for p in deletions.values())
    (shutoff,) = [
        p
        for p in perturbations
        if p["perturbation_type"] == "promoter_driven_gene_integration"
    ]
    assert shutoff["systematic_gene_name"] == "hsp82"
    assert shutoff["promoter_name"] == "pgals"
    assert shutoff["integration_locus"] == "ho"
    assert shutoff["is_inducible"] is True
    assert shutoff["construct_name"] == "ho::pgals-hsp82-his3"
    assert shutoff["provenance_gaps"][0]["field"] == "placement"
    assert f.BACKGROUND_GENES == {"hsp82", "hsc82"}
    assert sorted(dataset.gene_set) == ["hsc82", "hsp82"]


def test_one_reference_per_condition_is_the_wild_type_at_zero(
    dataset: f.DmsHsp90Flynn2020Dataset,
) -> None:
    index = dataset.experiment_reference_index
    assert index is not None
    assert len(index) == 6
    assert dataset[0]["reference"] == dataset[1]["reference"]
    assert dataset[0]["reference"] != dataset[5]["reference"]
    for i in (0, 5, 6, 7, 8, 9):
        record = dataset[i]
        reference = record["reference"]
        assert reference["dataset_name"] == "DmsHsp90Flynn2020Dataset"
        assert reference["environment_reference"] == record["experiment"]["environment"]
        phenotype = reference["phenotype_reference"]
        assert phenotype["environment_response"] == 0.0
        assert phenotype["replicate_id"] is None
        assert phenotype["measurement_type"] == MeasurementType.relative_fitness
        genome = reference["genome_reference"]
        assert genome["species"] == "Saccharomyces cerevisiae"
        assert genome["strain"] == "DBY288"


def test_each_condition_is_one_typed_edit_of_sd_minus_tryptophan() -> None:
    tryptophan = resolved_compound("L-tryptophan")
    assert f.SD_W.dropouts == [tryptophan]
    assert tryptophan.name not in {c.compound.name for c in f.SD_W.components}
    assert len(f.SD_W.components) == len(SC.components) - 1
    assert f.SD_W.provenance == [f.MEDIUM]

    standard = f.environment_for("standard")
    assert standard.media == f.SD_W
    assert standard.temperature is not None and standard.temperature.value == 30.0
    assert standard.perturbations == []
    assert standard.growth_phase is CultureGrowthPhase.exponential

    hot = f.environment_for("high_temperature")
    assert hot.temperature is not None and hot.temperature.value == 37.0
    assert hot.perturbations == []

    expected = {
        "salt": ("sodium chloride", 0.8, ConcentrationUnit.molar),
        "ethanol": ("ethanol", 7.5, ConcentrationUnit.percent),
        "diamide": ("diamide", 0.85, ConcentrationUnit.millimolar),
    }
    for key, (name, value, unit) in expected.items():
        environment = f.environment_for(key)
        assert environment.temperature is not None
        assert environment.temperature.value == 30.0
        (edit,) = environment.perturbations
        dumped = edit.model_dump()
        assert dumped["perturbation_type"] == "small_molecule"
        assert dumped["compound"]["name"] == name
        assert dumped["concentration"]["value"] == value
        assert dumped["concentration"]["unit"] == unit

    (nitrogen,) = f.environment_for("nitrogen_depletion").perturbations
    dumped = nitrogen.model_dump()
    assert dumped["factor"] == PhysicalFactor.nitrogen_source
    assert dumped["agent"]["name"] == "ammonium sulfate"
    assert dumped["magnitude"]["value"] == 0.0125
    assert dumped["magnitude"]["unit"] == ConcentrationUnit.percent
    assert dumped["magnitude"]["basis"] == DoseBasis.reduced_from_standard

    with pytest.raises(ValueError, match="unknown Flynn 2020 condition 'cold'"):
        f.environment_for("cold")


def test_drop_log_counts_the_cells_with_no_released_value(
    dataset: f.DmsHsp90Flynn2020Dataset,
) -> None:
    log = json.loads(
        (Path(dataset.preprocess_dir) / "dropped_records.json").read_text()
    )
    assert log["dataset"] == "DmsHsp90Flynn2020Dataset"
    assert log["source_records"] == 28
    assert log["kept_records"] == 22
    assert log["dropped_records"] == 6
    (rule,) = log["rules"]
    assert rule["rule"] == "no_value_released"
    assert rule["scope"] == "cell"
    assert rule["n_records"] == 6
    assert rule["items"] == [
        {"column": "s (Standard rep1)", "n_cells": 1},
        {"column": "s (Standard rep2)", "n_cells": 2},
        {"column": "s (Nitrogen Depletion)", "n_cells": 1},
        {"column": "s (Salt)", "n_cells": 1},
        {"column": "s (Ethanol)", "n_cells": 0},
        {"column": "s (Diamide)", "n_cells": 1},
        {"column": "s (37°C)", "n_cells": 0},
    ]


def test_a_drop_log_that_does_not_add_up_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "broken"
    _write_workbooks(root / "raw")

    real = f.DropLog

    def inflated(**kwargs: Any) -> f.DropLog:
        kwargs["dropped_records"] += 1
        return real(**kwargs)

    monkeypatch.setattr(f, "DropLog", inflated)
    with pytest.raises(RuntimeError, match="28 released cells, 22 records and 6 cells"):
        f.DmsHsp90Flynn2020Dataset(root=str(root))


def test_reader_returns_cells_as_released_and_stops_at_the_padding(
    tmp_path: Path,
) -> None:
    path = tmp_path / "si1.xlsx"
    columns = _columns(f.SI1_FILENAME)
    _write(path, columns, _SI1_ROWS)
    rows = f.read_selection_coefficients(path, columns)
    assert [(r.wt, r.position, r.mutation) for r in rows] == [
        ("A", 2, "*"),
        ("A", 2, "W"),
        ("A", 2, "A"),
        ("S", 3, "Y"),
    ]
    assert rows[1].cells == {"s (Standard rep1)": 0.02, "s (Standard rep2)": None}
    assert rows[3].cells == {"s (Standard rep1)": None, "s (Standard rep2)": None}


def test_reader_refuses_a_sheet_it_does_not_understand(tmp_path: Path) -> None:
    columns = _columns(f.SI1_FILENAME)
    wrong_header = tmp_path / "header.xlsx"
    _write(wrong_header, ["s (Standard rep1)", "s (Other)"], _SI1_ROWS)
    with pytest.raises(ValueError, match="unexpected header"):
        f.read_selection_coefficients(wrong_header, columns)

    text_cell = tmp_path / "cell.xlsx"
    _write(text_cell, columns, [["A", 2, "W", "n/a", 0.1]])
    with pytest.raises(
        ValueError,
        match=re.escape(
            "A2W 's (Standard rep1)' holds 'n/a', neither a number nor ' --'"
        ),
    ):
        f.read_selection_coefficients(text_cell, columns)

    blank_cell = tmp_path / "blank.xlsx"
    _write(blank_cell, columns, [["A", 2, "W", None, 0.1]])
    with pytest.raises(ValueError, match="holds None"):
        f.read_selection_coefficients(blank_cell, columns)

    bad_row = tmp_path / "row.xlsx"
    _write(bad_row, columns, [["A", "two", "W", 0.1, 0.1]])
    with pytest.raises(ValueError, match="malformed variant row"):
        f.read_selection_coefficients(bad_row, columns)


def _mirror(data_root: Path, digests: dict[str, str]) -> Path:
    mirror = f.raw_mirror_dir(str(data_root))
    if not (mirror / f.SI1_REL).exists():
        _write_workbooks(mirror / "si")
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": f.CITATION_KEY,
                "files": [
                    {
                        "path": rel,
                        "role": "si_data",
                        "bytes": (mirror / rel).stat().st_size,
                        "sha256": digests.get(rel, _sha256(mirror / rel)),
                    }
                    for rel in (f.SI1_REL, f.SI3_REL)
                ],
            }
        )
    )
    return mirror


def test_download_links_the_verified_mirror_and_refuses_drift_or_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    assert f.raw_mirror_dir() == data_root / "torchcell-raw" / f.CITATION_KEY
    mirror = _mirror(data_root, {})
    monkeypatch.setattr(f, "SI1_SHA256", _sha256(mirror / f.SI1_REL))
    monkeypatch.setattr(f, "SI3_SHA256", _sha256(mirror / f.SI3_REL))
    built = f.DmsHsp90Flynn2020Dataset(root=str(tmp_path / "a"))
    for name, rel in ((f.SI1_FILENAME, f.SI1_REL), (f.SI3_FILENAME, f.SI3_REL)):
        link = tmp_path / "a" / "raw" / name
        assert link.is_symlink()
        assert link.resolve() == (mirror / rel).resolve()
    assert len(built) == 22
    built.close_lmdb()

    with pytest.raises(
        KeyError, match="si/other.xlsx is not in the raw-mirror manifest"
    ):
        f.manifest_sha256(f.load_manifest(str(data_root)), "si/other.xlsx")

    _mirror(data_root, {f.SI3_REL: "0" * 64})
    with pytest.raises(ManifestPinMismatchError):
        f.DmsHsp90Flynn2020Dataset(root=str(tmp_path / "b"))

    _mirror(data_root, {})
    os.unlink(mirror / f.SI3_REL)
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            f"required raw artifact missing from mirror: {mirror / f.SI3_REL}"
        ),
    ):
        f.DmsHsp90Flynn2020Dataset(root=str(tmp_path / "c"))


def test_the_unused_base_hooks(dataset: f.DmsHsp90Flynn2020Dataset) -> None:
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


def test_released_counts_are_the_sum_of_the_seven_columns() -> None:
    assert [c.column for c in f.CONDITIONS] == [
        "s (Standard rep1)",
        "s (Standard rep2)",
        "s (Nitrogen Depletion)",
        "s (Salt)",
        "s (Ethanol)",
        "s (Diamide)",
        "s (37°C)",
    ]
    assert all(c.released_values + c.no_value_cells == 14_868 for c in f.CONDITIONS)
    assert f.VARIANT_ROWS == 14_868 == 708 * 21
    assert f.RELEASED_VALUES == 102_259
    assert f.NO_VALUE_CELLS == 1_817
    assert f.RELEASED_VALUES + f.NO_VALUE_CELLS == 7 * 14_868
    assert f.NULL_SCALE.value == -1.0 and f.RELATIVE_TO_WILD_TYPE.value == 0.0
    assert f.MINIMUM_READS.value == 100
    assert len(f.SOURCED_VALUES) == 17
    assert all(
        v.provenance.sha256 == f.PAPER_MD_SHA256 and v.quote for v in f.SOURCED_VALUES
    )


_DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = Path(_DATA_ROOT) / f.RAW_DIR_REL
_PAPER = Path(_DATA_ROOT) / f.LIBRARY_DIR_REL / f.PAPER_MD
_needs_mirror = pytest.mark.skipif(
    not (_DATA_ROOT and (_MIRROR / f.SI1_REL).exists() and _PAPER.exists()),
    reason="the Flynn 2020 raw mirror and paper OCR are not mounted",
)


@_needs_mirror
def test_real_workbooks_match_their_pins_counts_and_named_records() -> None:
    assert _sha256(_MIRROR / f.SI1_REL) == f.SI1_SHA256
    assert _sha256(_MIRROR / f.SI3_REL) == f.SI3_SHA256
    rows = {
        file: f.read_selection_coefficients(_MIRROR / "si" / file, _columns(file))
        for file in (f.SI1_FILENAME, f.SI3_FILENAME)
    }
    for condition in f.CONDITIONS:
        cells = [r.cells[condition.column] for r in rows[condition.file]]
        assert len(cells) == f.VARIANT_ROWS
        assert sum(c is not None for c in cells) == condition.released_values
        assert sum(c is None for c in cells) == condition.no_value_cells
    for file in rows:
        identities = [(r.wt, r.position, r.mutation) for r in rows[file]]
        assert len(set(identities)) == f.VARIANT_ROWS
        assert {r.position for r in rows[file]} == set(range(2, 710))
        assert sum(r.wt == r.mutation for r in rows[file]) == 708
        assert sum(r.mutation == "*" for r in rows[file]) == 708
    standard = {(r.wt, r.position, r.mutation): r.cells for r in rows[f.SI1_FILENAME]}
    stress = {(r.wt, r.position, r.mutation): r.cells for r in rows[f.SI3_FILENAME]}
    assert standard[("A", 2, "*")] == {
        "s (Standard rep1)": -1.243612727272727,
        "s (Standard rep2)": -1.22937837837838,
    }
    assert standard[("A", 2, "A")] == {
        "s (Standard rep1)": 0.00234835052187,
        "s (Standard rep2)": 0.00611338075997,
    }
    assert standard[("D", 79, "N")] == {
        "s (Standard rep1)": -1.15808441396,
        "s (Standard rep2)": -0.879322053167,
    }
    assert standard[("P", 700, "W")]["s (Standard rep2)"] == -0.285493005278
    assert stress[("A", 2, "Y")] == {
        "s (Nitrogen Depletion)": -0.0351412632222,
        "s (Salt)": 0.0596245705548,
        "s (Ethanol)": -0.139838888635,
        "s (Diamide)": 0.420428521871,
        "s (37°C)": 1.16218965457,
    }
    assert stress[("D", 79, "N")]["s (37°C)"] == -0.841905098244


@_needs_mirror
def test_every_quote_is_verbatim_in_the_pinned_paper_ocr() -> None:
    raw = _PAPER.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == f.PAPER_MD_SHA256
    text = raw.decode("utf-8")
    for sourced in f.SOURCED_VALUES:
        assert sourced.quote in text, sourced.quote
