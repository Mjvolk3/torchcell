# tests/torchcell/datasets/scerevisiae/test_breker2013
# [[tests.torchcell.datasets.scerevisiae.test_breker2013]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_breker2013
"""Breker 2013 Table S1: the reader, the release checks, both builds, the ledger."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import ManifestPinMismatchError
from torchcell.datamodels.media import SD
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    FoldChangeScale,
    Genotype,
    GfpFluorescenceAbundanceExperiment,
    GfpFluorescenceAbundanceExperimentReference,
    MarkedAllelePerturbation,
    MediaComponentRole,
    ProteinLocalizationExperiment,
    ProteinLocalizationExperimentReference,
    ReporterReadout,
    SampleUnit,
    SmallMoleculePerturbation,
    UncertaintyType,
)
from torchcell.datasets.scerevisiae import breker2013 as b
from torchcell.literature.manifest import ROLE_RAW_DATA, ArtifactRecord, Manifest
from torchcell.sequence.genome.registry import SGD_S288C_R64

# --------------------------------------------------------------------------- #
# A three-strain synthetic release
# --------------------------------------------------------------------------- #
NA = b.NOT_AVAILABLE


def _cells(
    median: float | None,
    sd: float | None,
    localization: str,
    fold_change: float | None = None,
) -> b.ConditionCells:
    return b.ConditionCells(
        median=median, sd=sd, fold_change=fold_change, localization=localization
    )


#: SCP1 is measured everywhere; CDC48 has no starvation median and a failed Repeat 1
#: well; MLC2 (bud neck) has a control STD with no control median.
ROWS = [
    b.ReleaseRow(
        orf="YOR367W",
        gene="SCP1",
        cells={
            "Control": _cells(13.5, 3.78, "below threshold"),
            "Repeat 1": _cells(11.38, 2.79, "below threshold"),
            "Repeat 2": _cells(15.63, 3.42, "below threshold"),
            "DTT": _cells(15.96, 5.95, "cytosol", 1.18),
            "H2O2": _cells(17.55, 3.6, "cytosol", 1.3),
            "Starvation": _cells(17.07, 5.82, "cytosol", 1.26),
        },
    ),
    b.ReleaseRow(
        orf="YDL126C",
        gene="CDC48",
        cells={
            "Control": _cells(227.7, 91.69, "cytosol"),
            "Repeat 1": _cells(None, None, b.TECHNICAL_PROBLEM),
            "Repeat 2": _cells(202.57, 84.15, "cytosol"),
            "DTT": _cells(314.32, 193.53, "cytosol", 1.38),
            "H2O2": _cells(52.02, 104.5, "cytosol", 0.22),
            "Starvation": _cells(None, None, "nucleus"),
        },
    ),
    b.ReleaseRow(
        orf="YPR188C",
        gene="MLC2",
        cells={
            "Control": _cells(None, 5.46, "bud neck"),
            "Repeat 1": _cells(None, None, "bud neck"),
            "Repeat 2": _cells(None, None, "bud neck"),
            "DTT": _cells(18.45, 6.23, "bud neck", 0.89),
            "H2O2": _cells(18.37, 4.51, "nucleus,cytosol", 0.89),
            "Starvation": _cells(20.16, 6.85, "cytosol", 0.97),
        },
    ),
]


def _build(cls: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real scratch build of the synthetic release."""
    monkeypatch.setattr(cls, "_read_release", lambda self: list(ROWS))
    monkeypatch.setattr(b, "check_release", lambda rows: None)
    monkeypatch.setattr(b, "verify_raw_files", lambda raw_dir, pins: None)
    raw = tmp_path / "store" / "raw"
    raw.mkdir(parents=True)
    (raw / b.TABLE_S1.filename).write_bytes(b"placeholder: the reader is stubbed")
    return cls(root=str(tmp_path / "store"))


@pytest.fixture
def abundance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    dataset = _build(b.GfpAbundanceBreker2013Dataset, tmp_path, monkeypatch)
    yield dataset
    dataset.close_lmdb()


@pytest.fixture
def localization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    dataset = _build(b.ProteinLocalizationBreker2013Dataset, tmp_path, monkeypatch)
    yield dataset
    dataset.close_lmdb()


def _ledger(dataset: Any) -> dict[str, Any]:
    path = Path(dataset.preprocess_dir) / "dropped_records.json"
    loaded: dict[str, Any] = json.loads(path.read_text())
    return loaded


# --------------------------------------------------------------------------- #
# The abundance build
# --------------------------------------------------------------------------- #
def test_abundance_build_stores_every_released_median(abundance: Any) -> None:
    assert len(abundance) == 13
    ledger = _ledger(abundance)
    assert ledger["source_records"] == 18
    assert ledger["kept_records"] == 13
    assert ledger["dropped_records"] == 5
    assert [(r["rule"], r["n_cells"]) for r in ledger["rules"]] == [
        ("median_not_released", 5),
        ("sd_without_median", 1),
    ]
    assert abundance.experiment_class is GfpFluorescenceAbundanceExperiment
    assert abundance.reference_class is GfpFluorescenceAbundanceExperimentReference
    assert abundance.raw_file_names == ["si7.xlsx"]
    assert abundance.organism.value == "scerevisiae"


def test_abundance_records_carry_the_released_values(abundance: Any) -> None:
    experiments = [
        GfpFluorescenceAbundanceExperiment.model_validate(abundance[i]["experiment"])
        for i in range(len(abundance))
    ]
    values = [
        (
            e.phenotype.tagged_protein,
            e.phenotype.replicate_id,
            e.phenotype.fluorescence_intensity,
            e.phenotype.fluorescence_intensity_uncertainty,
            e.phenotype.fold_change,
        )
        for e in experiments
    ]
    # MLC2's three ratios stand beside an NA Control Median: stored as released.
    assert values == [
        ("YOR367W", None, 13.5, 3.78, None),
        ("YOR367W", "Repeat 1", 11.38, 2.79, None),
        ("YOR367W", "Repeat 2", 15.63, 3.42, None),
        ("YOR367W", None, 15.96, 5.95, 1.18),
        ("YOR367W", None, 17.55, 3.6, 1.3),
        ("YOR367W", None, 17.07, 5.82, 1.26),
        ("YDL126C", None, 227.7, 91.69, None),
        ("YDL126C", "Repeat 2", 202.57, 84.15, None),
        ("YDL126C", None, 314.32, 193.53, 1.38),
        ("YDL126C", None, 52.02, 104.5, 0.22),
        ("YPR188C", None, 18.45, 6.23, 0.89),
        ("YPR188C", None, 18.37, 4.51, 0.89),
        ("YPR188C", None, 20.16, 6.85, 0.97),
    ]
    ratios = [e.phenotype for e in experiments if e.phenotype.fold_change is not None]
    assert len(ratios) == 8
    assert {(p.fold_change_scale, p.fold_change_reference_basis) for p in ratios} == {
        (FoldChangeScale.linear, b.FOLD_CHANGE_REFERENCE_BASIS)
    }
    assert all(
        e.phenotype.fold_change_scale is None
        and e.phenotype.fold_change_reference_basis is None
        for e in experiments
        if e.phenotype.fold_change is None
    )
    first = experiments[0].phenotype
    assert first.fluorescence_intensity_uncertainty_type is UncertaintyType.sample_sd
    assert first.sample_unit is SampleUnit.cell
    assert first.n_samples is None
    assert first.fluorescence_intensity_se is None
    assert sorted(gap.field for gap in first.provenance_gaps) == [
        "fluorescence_intensity_se",
        "n_samples",
    ]
    assert first.fluorophore == "GFP"
    assert first.readout is ReporterReadout.microscopy_fluorescence
    assert first.intensity_units.startswith("arbitrary units (a.u.)")
    assert experiments[0].dataset_name == abundance.name


def test_each_abundance_record_is_its_own_reference(abundance: Any) -> None:
    for index in (0, 3, 12):
        record = abundance[index]
        experiment = GfpFluorescenceAbundanceExperiment.model_validate(
            record["experiment"]
        )
        reference = GfpFluorescenceAbundanceExperimentReference.model_validate(
            dict(record["reference"])
        )
        assert reference.phenotype_reference == experiment.phenotype
        assert reference.environment_reference == experiment.environment
        assert reference.genome_reference.strain == "S288C"
        assert reference.genome_reference.assembly_set == SGD_S288C_R64
    assert abundance[0]["publication"]["pubmed_id"] == "23509072"
    assert abundance[0]["publication"]["doi"] == "10.1083/jcb.201301120"


def test_every_strain_is_a_c_terminal_gfp_fusion_named_as_released(
    abundance: Any,
) -> None:
    experiment = GfpFluorescenceAbundanceExperiment.model_validate(
        abundance[6]["experiment"]
    )
    assert isinstance(experiment.genotype, Genotype)
    (fusion,) = experiment.genotype.perturbations
    assert isinstance(fusion, MarkedAllelePerturbation)
    assert fusion.systematic_gene_name == "YDL126C"
    assert fusion.perturbed_gene_name == "CDC48"
    assert fusion.gene_namespace == "scerevisiae_s288c_sgd_systematic"
    assert (fusion.tag, fusion.terminus, fusion.cassette) == ("GFP", "C", "HIS3")
    assert fusion.allele_effect == "not_stated"
    assert fusion.collection == "GFP collection (Huh et al., 2003)"
    assert abundance.gene_set == {"YOR367W", "YDL126C", "YPR188C"}


# --------------------------------------------------------------------------- #
# The localization build
# --------------------------------------------------------------------------- #
def test_localization_build_stores_every_call(localization: Any) -> None:
    assert len(localization) == 17
    ledger = _ledger(localization)
    assert (ledger["source_records"], ledger["kept_records"]) == (18, 17)
    assert [(r["rule"], r["n_cells"]) for r in ledger["rules"]] == [
        ("technical_problem", 1)
    ]
    assert localization.experiment_class is ProteinLocalizationExperiment
    assert localization.reference_class is ProteinLocalizationExperimentReference
    experiments = [
        ProteinLocalizationExperiment.model_validate(localization[i]["experiment"])
        for i in range(len(localization))
    ]
    calls = [
        (e.phenotype.tagged_protein, e.phenotype.replicate_id, e.phenotype.localization)
        for e in experiments
    ]
    assert calls[:3] == [
        ("YOR367W", None, ["below threshold"]),
        ("YOR367W", "Repeat 1", ["below threshold"]),
        ("YOR367W", "Repeat 2", ["below threshold"]),
    ]
    assert calls[6:8] == [
        ("YDL126C", None, ["cytosol"]),
        ("YDL126C", "Repeat 2", ["cytosol"]),
    ]
    assert calls[10] == ("YDL126C", None, ["nucleus"])
    assert calls[11] == ("YPR188C", None, ["bud neck"])
    assert calls[15] == ("YPR188C", None, ["nucleus", "cytosol"])
    assert experiments[0].phenotype.assignment_method == (
        "manual assignment from images"
    )
    reference = ProteinLocalizationExperimentReference.model_validate(
        dict(localization[15]["reference"])
    )
    assert reference.phenotype_reference == experiments[15].phenotype


def test_a_ledger_that_does_not_account_for_the_difference_stops_the_build() -> None:
    rule = b.HeldOutRule(rule="median_not_released", description="x", n_cells=4)
    with pytest.raises(RuntimeError, match="5 released cells have no record"):
        b._ledger("d", 18, 13, [rule])


def test_inline_construction_hooks_are_inert(abundance: Any) -> None:
    assert abundance.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        abundance.create_experiment()
    with pytest.raises(NotImplementedError):
        b._Breker2013Base._record(abundance, ROWS[0], b.CONTROL, b.environment(b.DTT))
    with pytest.raises(NotImplementedError):
        b._Breker2013Base._held_out(abundance, ROWS)


# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #
def test_reference_groups_share_sd_at_30_c() -> None:
    control = b.environment(b.CONTROL)
    assert control == b.environment(b.REPEAT_1) == b.environment(b.REPEAT_2)
    assert control.media.base_medium == "SD"
    assert control.media.state == "liquid"
    assert control.temperature is not None
    assert control.temperature.value == 30.0
    assert control.perturbations == []
    assert control.duration_hours == 3.5
    assert control.aerobicity == "aerobic"
    assert control.media.provenance[-1].quote == b.N_STRAINS.quote


def test_stress_groups_carry_their_compound_dose_and_duration() -> None:
    dtt = b.environment(b.DTT)
    (added,) = dtt.perturbations
    assert isinstance(added, SmallMoleculePerturbation)
    assert added.compound.name == "dithiothreitol"
    assert added.concentration.value == 2.0
    assert added.concentration.unit is ConcentrationUnit.millimolar
    assert [gap.field for gap in added.provenance_gaps] == ["solvent"]
    assert dtt.duration_hours == 3.0
    peroxide = b.environment(b.H2O2)
    (oxidant,) = peroxide.perturbations
    assert isinstance(oxidant, SmallMoleculePerturbation)
    assert oxidant.compound.name == "hydrogen peroxide"
    assert oxidant.concentration.value == 1.0
    assert peroxide.duration_hours == 1.0
    assert dtt.media == peroxide.media == b.BREKER_SD


def test_starvation_is_sd_with_the_nitrogen_source_removed() -> None:
    starved = b.environment(b.STARVATION)
    assert starved.perturbations == []
    assert starved.duration_hours == 15.0
    roles = [component.role for component in starved.media.components]
    assert MediaComponentRole.nitrogen_source not in roles
    assert MediaComponentRole.carbon_source in roles
    assert starved.media.dropout_roles == [MediaComponentRole.nitrogen_source]
    assert len(starved.media.components) == len(SD.components) - 1
    assert starved.media.provenance == [b.STARVATION_MEDIUM]


def test_phenotype_builders_return_none_for_cells_with_no_value() -> None:
    assert b.abundance_phenotype(ROWS[1], b.STARVATION) is None
    assert b.abundance_phenotype(ROWS[2], b.CONTROL) is None
    assert b.localization_phenotype(ROWS[1], b.REPEAT_1) is None
    kept = b.localization_phenotype(ROWS[1], b.STARVATION)
    assert kept is not None
    assert kept.localization == ["nucleus"]
    assert b.localization_terms("cell periphery,bud neck") == [
        "cell periphery",
        "bud neck",
    ]


# --------------------------------------------------------------------------- #
# The reader, on a real workbook written to disk
# --------------------------------------------------------------------------- #
def _sheet_row(row: b.ReleaseRow) -> list[Any]:
    cells: list[Any] = [row.orf, row.gene]
    for spec in b.CONDITIONS:
        group = row.cells[spec.label]
        cells.append(NA if group.median is None else group.median)
        cells.append(NA if group.sd is None else group.sd)
        if spec.has_fold_change:
            cells.append(NA if group.fold_change is None else group.fold_change)
        cells.append(group.localization)
    return [*cells, "a description"]


def _workbook(path: Path, table: list[list[Any]], sheets: tuple[str, ...] = ()) -> Path:
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = b.SHEET
    for line in table:
        sheet.append(line)
    for extra in sheets:
        book.create_sheet(extra)
    book.save(path)
    return path


def _table(body: list[list[Any]] | None = None) -> list[list[Any]]:
    rows = [_sheet_row(row) for row in ROWS] if body is None else body
    return [
        ["A novel single-cell screening platform"],
        [],
        [b.TITLE_CELL],
        [],
        list(b.EXPECTED_HEADER),
        *rows,
    ]


def test_expected_header_is_the_released_24_columns() -> None:
    assert len(b.EXPECTED_HEADER) == 24
    assert b.EXPECTED_HEADER[:5] == (
        "ORF",
        "Gene",
        "Control Median",
        "Control STD",
        "Control Localization",
    )
    assert b.EXPECTED_HEADER[11:15] == (
        "DTT Median",
        "DTT STD",
        "DTT FoldChange",
        "DTT Localization",
    )
    assert b.EXPECTED_HEADER[-1] == "Description"


def test_reader_round_trips_the_workbook(tmp_path: Path) -> None:
    rows = b.read_release(_workbook(tmp_path / "s1.xlsx", _table()))
    assert rows == ROWS
    integer = _sheet_row(ROWS[0])
    integer[2] = 14
    (row,) = b.read_release(_workbook(tmp_path / "int.xlsx", _table([integer])))
    assert row.cells["Control"].median == 14.0
    assert isinstance(row.cells["Control"].median, float)


def _edited(index: int, value: Any) -> list[list[Any]]:
    line = _sheet_row(ROWS[0])
    line[index] = value
    return _table([line])


@pytest.mark.parametrize(
    ("table", "sheets", "message"),
    [
        (_table(), ("Sheet2",), "expected the single sheet"),
        ([[], [], ["another title"], [], list(b.EXPECTED_HEADER)], (), "table title"),
        (
            [[], [], [b.TITLE_CELL], [], ["ORF", "Gene"]],
            (),
            "unexpected Table S1 header",
        ),
        (_edited(2, "n/a"), (), "expected a number or 'NA'"),
        (_edited(2, True), (), "expected a number or 'NA'"),
        (_edited(4, " cytosol"), (), "expected unpadded text"),
        (_edited(1, 7), (), "row 6 Gene: expected unpadded text"),
        (_edited(0, None), (), "row 6 ORF: expected unpadded text"),
    ],
)
def test_reader_refuses_what_the_release_does_not_write(
    tmp_path: Path, table: list[list[Any]], sheets: tuple[str, ...], message: str
) -> None:
    path = _workbook(tmp_path / "bad.xlsx", table, sheets)
    with pytest.raises(ValueError, match=message):
        b.read_release(path)


# --------------------------------------------------------------------------- #
# The release checks
# --------------------------------------------------------------------------- #
def _spec_counts(monkeypatch: pytest.MonkeyPatch, rows: list[b.ReleaseRow]) -> None:
    """Point the pinned counts at a small release so one check can be broken at a time."""
    specs = tuple(
        spec.model_copy(
            update={
                "na_medians": sum(r.cells[spec.label].median is None for r in rows),
                "technical_problems": sum(
                    r.cells[spec.label].localization == b.TECHNICAL_PROBLEM
                    for r in rows
                ),
            }
        )
        for spec in b.CONDITIONS
    )
    monkeypatch.setattr(b, "CONDITIONS", specs)
    monkeypatch.setattr(b, "RELEASED_STRAINS", len(rows))
    monkeypatch.setattr(
        b,
        "SD_WITHOUT_MEDIAN",
        sum(
            c.median is None and c.sd is not None
            for r in rows
            for c in r.cells.values()
        ),
    )


def _with(row: b.ReleaseRow, label: str, **changes: Any) -> b.ReleaseRow:
    cells = dict(row.cells)
    cells[label] = cells[label].model_copy(update=changes)
    return row.model_copy(update={"cells": cells})


def test_check_release_passes_a_consistent_release_and_names_each_inconsistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _spec_counts(monkeypatch, ROWS)
    b.check_release(ROWS)  # the consistent release raises nothing
    with pytest.raises(RuntimeError, match="Table S1 has 2 strains, not 3"):
        b.check_release(ROWS[:2])
    with pytest.raises(RuntimeError, match="repeats an ORF"):
        b.check_release([ROWS[0], ROWS[1], ROWS[0]])
    shapeless = ROWS[2].model_copy(update={"orf": "YLR287-A"})
    with pytest.raises(RuntimeError, match=r"not ORF-shaped: \['YLR287-A'\]"):
        b.check_release([ROWS[0], ROWS[1], shapeless])
    unknown = _with(ROWS[0], "DTT", localization="peroxisome")
    with pytest.raises(
        RuntimeError, match=r"DTT: unknown localization \['peroxisome'\]"
    ):
        b.check_release([unknown, ROWS[1], ROWS[2]])
    fewer = _with(ROWS[1], "Starvation", median=1.0, sd=1.0, fold_change=1.0)
    with pytest.raises(RuntimeError, match="Starvation: 0 NA medians and 0 technical"):
        b.check_release([ROWS[0], fewer, ROWS[2]])
    no_sd = _with(ROWS[0], "H2O2", sd=None)
    with pytest.raises(
        RuntimeError, match="H2O2: a median is released without its STD"
    ):
        b.check_release([no_sd, ROWS[1], ROWS[2]])
    no_fold = _with(ROWS[0], "DTT", fold_change=None)
    with pytest.raises(RuntimeError, match="DTT: fold change and median disagree"):
        b.check_release([no_fold, ROWS[1], ROWS[2]])
    monkeypatch.setattr(b, "SD_WITHOUT_MEDIAN", 0)
    with pytest.raises(RuntimeError, match="1 STD cells without a median, not 0"):
        b.check_release(ROWS)


def test_pinned_absences_sum_to_the_documented_totals() -> None:
    assert sum(spec.na_medians for spec in b.CONDITIONS) == 1204
    assert sum(spec.technical_problems for spec in b.CONDITIONS) == 201
    assert b.RELEASED_STRAINS * len(b.CONDITIONS) == 31980
    assert [spec.replicate_id for spec in b.CONDITIONS] == [
        None,
        "Repeat 1",
        "Repeat 2",
        None,
        None,
        None,
    ]


# --------------------------------------------------------------------------- #
# Raw mirror and download
# --------------------------------------------------------------------------- #
def _mirror(data_root: Path, payload: bytes, recorded: str | None = None) -> Path:
    mirror = data_root / b.RAW_DIR_REL
    (mirror / "si").mkdir(parents=True)
    (mirror / b.TABLE_S1.raw_rel).write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    manifest = Manifest(citation_key=b.CITATION_KEY, doi=b.DOI, title="t")
    manifest.files.append(
        ArtifactRecord(
            path=b.TABLE_S1.raw_rel,
            role=ROLE_RAW_DATA,
            bytes=len(payload),
            sha256=recorded or digest,
            source="https://example.org/TableS1.xlsx",
        )
    )
    (mirror / "manifest.json").write_text(manifest.model_dump_json())
    return mirror


def test_manifest_helpers_read_the_recorded_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(RuntimeError, match="raw mirror manifest missing"):
        b.load_manifest(str(tmp_path))
    _mirror(tmp_path, b"bytes")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    assert b.raw_mirror_dir() == tmp_path / "torchcell-raw" / b.CITATION_KEY
    manifest = b.load_manifest()
    assert b.manifest_sha256(manifest, "si/si7.xlsx") == (
        hashlib.sha256(b"bytes").hexdigest()
    )
    with pytest.raises(KeyError, match="si/si8.xlsx is not in the raw-mirror manifest"):
        b.manifest_sha256(manifest, "si/si8.xlsx")


def test_download_links_the_pinned_file_and_refuses_another_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"table s1 stand-in"
    pinned = b.TABLE_S1.model_copy(
        update={"sha256": hashlib.sha256(payload).hexdigest()}
    )
    monkeypatch.setattr(b, "TABLE_S1", pinned)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    mirror = _mirror(tmp_path, payload)
    dataset = b.GfpAbundanceBreker2013Dataset.__new__(b.GfpAbundanceBreker2013Dataset)
    dataset.root = str(tmp_path / "store")
    dataset.download()
    linked = Path(dataset.raw_dir) / "si7.xlsx"
    assert linked.read_bytes() == payload
    assert linked.resolve() == (mirror / "si" / "si7.xlsx").resolve()

    (mirror / "manifest.json").write_text(
        (mirror / "manifest.json").read_text().replace(pinned.sha256, "0" * 64)
    )
    with pytest.raises(ManifestPinMismatchError):
        dataset.download()
    (mirror / "manifest.json").write_text(
        (mirror / "manifest.json").read_text().replace("0" * 64, pinned.sha256)
    )
    (mirror / "si" / "si7.xlsx").unlink()
    with pytest.raises(RuntimeError, match="required raw artifact missing"):
        dataset.download()


def test_read_release_boundary_reads_raw_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = b.ProteinLocalizationBreker2013Dataset.__new__(
        b.ProteinLocalizationBreker2013Dataset
    )
    dataset.root = str(tmp_path)
    Path(dataset.raw_dir).mkdir(parents=True)
    _workbook(Path(dataset.raw_dir) / "si7.xlsx", _table())
    assert dataset._read_release() == ROWS


def test_main_builds_both_stores_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built: list[str] = []

    class _Store:
        def __init__(self, root: str) -> None:
            built.append(root)

        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> str:
            return "record"

    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(b, "GfpAbundanceBreker2013Dataset", _Store)
    monkeypatch.setattr(b, "ProteinLocalizationBreker2013Dataset", _Store)
    b.main()
    assert built == [
        str(tmp_path / "data/torchcell/gfp_abundance_breker2013"),
        str(tmp_path / "data/torchcell/protein_localization_breker2013"),
    ]
    assert (
        capsys.readouterr().out == "_Store: len = 2\nrecord\n_Store: len = 2\nrecord\n"
    )


# --------------------------------------------------------------------------- #
# Verification entry point
# --------------------------------------------------------------------------- #
def test_released_cells_are_keyed_by_orf_and_column_group() -> None:
    abundance_cells = b.released_abundance(ROWS)
    # 18 cells, 5 NA medians (CDC48 Repeat 1 and Starvation; MLC2 Control, Repeat 1
    # and Repeat 2): 13 remain.
    assert len(abundance_cells) == 13
    assert abundance_cells[("YDL126C", "DTT")] == {
        "fluorescence_intensity": 314.32,
        "fluorescence_intensity_uncertainty": 193.53,
        "fold_change": 1.38,
    }
    assert abundance_cells[("YDL126C", "Control")]["fold_change"] is None
    assert ("YPR188C", "Control") not in abundance_cells
    calls = b.released_localization(ROWS)
    assert len(calls) == 17
    assert ("YDL126C", "Repeat 1") not in calls
    assert calls[("YPR188C", "H2O2")] == {"localization": ["nucleus", "cytosol"]}
    assert calls[("YDL126C", "Starvation")] == {"localization": ["nucleus"]}


def test_record_key_reads_the_column_group_back_from_the_record(abundance: Any) -> None:
    conditions = b._condition_index()
    assert sorted(conditions.values()) == sorted(s.label for s in b.CONDITIONS)
    keys = [b.record_key(abundance[i], conditions) for i in range(len(abundance))]
    assert keys[:6] == [("YOR367W", spec.label) for spec in b.CONDITIONS]
    assert set(keys) == set(b.released_abundance(ROWS))
    # A culture that is none of the six groups is not matched to one.
    record = abundance[0]
    record["experiment"]["environment"]["duration_hours"] = 99.0
    with pytest.raises(KeyError):
        b.record_key(record, conditions)


@pytest.mark.parametrize(
    ("cls", "name", "n_records"),
    [
        (b.GfpAbundanceBreker2013Dataset, "gfp_abundance_breker2013", 13),
        (b.ProteinLocalizationBreker2013Dataset, "protein_localization_breker2013", 17),
    ],
)
def test_verify_build_picks_the_store_from_its_root_and_passes(
    cls: Any, name: str, n_records: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path ``build_dataset_lmdb --verify`` takes, on a real scratch build.

    Table S1 is re-read from the store's own ``raw/`` (a workbook holding the
    synthetic release), so ``released_values`` compares stored against released in
    both directions. The genome universe is stubbed to one ORF: the gene rows it
    produces are findings and the store still passes.
    """
    from torchcell.verification import runners

    monkeypatch.setattr(cls, "_read_release", lambda self: list(ROWS))
    monkeypatch.setattr(b, "check_release", lambda rows: None)
    monkeypatch.setattr(b, "verify_raw_files", lambda raw_dir, pins: None)
    root = tmp_path / name
    (root / "raw").mkdir(parents=True)
    _workbook(root / "raw" / b.TABLE_S1.filename, _table())
    dataset = cls(root=str(root))
    assert len(dataset) == n_records
    dataset.close_lmdb()

    spec = dict(runners.FUSION_FLUORESCENCE_DATASETS[name])
    assert spec["root"] == f"data/torchcell/{name}"
    spec["expected_count"] = n_records
    monkeypatch.setitem(runners.FUSION_FLUORESCENCE_DATASETS, name, spec)
    monkeypatch.setattr(runners, "_sgd_gene_set", lambda data_root: {"YOR367W"})

    report = b.verify_build(str(root), data_root=str(tmp_path))
    assert report.dataset_name == name
    assert report.passed, [r.message for r in report.gate_results if not r.passed]
    released = next(r for r in report.results if r.name == "released_values")
    assert released.details["n_records"] == n_records
    assert released.details["n_released"] == n_records
    assert any(not r.passed for r in report.findings)


def test_verify_build_refuses_a_root_that_is_neither_store(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="some_other_store is not a Breker 2013 store"):
        b.verify_build(str(tmp_path / "some_other_store"), data_root=str(tmp_path))


def test_run_fusion_fluorescence_writes_one_report_per_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from torchcell.verification import runners
    from torchcell.verification.report import VerificationReport

    verdicts = {
        "gfp_abundance_breker2013": True,
        "protein_localization_breker2013": False,
    }

    def _verify(name: str, data_root: str) -> VerificationReport:
        report = VerificationReport(
            dataset_name=name,
            provenance=runners.FUSION_FLUORESCENCE_DATASETS[name]["provenance"],
        )
        from torchcell.verification.levels import l1_count

        return report.add(l1_count(1, 1 if verdicts[name] else 2))

    monkeypatch.setattr(runners, "verify_fusion_fluorescence_dataset", _verify)
    assert runners.run_fusion_fluorescence(str(tmp_path)) is False
    for name in verdicts:
        path = tmp_path / "data/torchcell" / name / "preprocess"
        assert (path / "verification_report.json").is_file()
    assert capsys.readouterr().out.count("-> wrote") == 2
    verdicts["protein_localization_breker2013"] = True
    assert runners.run_fusion_fluorescence(str(tmp_path)) is True


# --------------------------------------------------------------------------- #
# Audits against the mirrors (``--data``; skip when the mirrors are absent)
# --------------------------------------------------------------------------- #
def _data_root() -> Path | None:
    root = os.environ.get("DATA_ROOT")
    return None if root is None else Path(root)


def _library_root() -> Path | None:
    root = _data_root()
    if root is None:
        return None
    library = root / "torchcell-library"
    return library if (library / b.CITATION_KEY / b.PAPER_MD).exists() else None


def _table_s1() -> Path | None:
    root = _data_root()
    if root is None:
        return None
    path = root / b.RAW_DIR_REL / b.TABLE_S1.raw_rel
    return path if path.exists() else None


@pytest.mark.data
@pytest.mark.skipif(_library_root() is None, reason="literature mirror not present")
def test_every_sourced_value_is_a_verbatim_quote_in_its_pinned_mirror() -> None:
    root = _library_root()
    assert root is not None
    assert len(b.SOURCED_VALUES) == 27
    for value in b.SOURCED_VALUES:
        payload = value.source_path(root).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == value.provenance.sha256
        assert value.quote in payload.decode("utf-8"), value.value


@pytest.mark.data
@pytest.mark.skipif(_table_s1() is None, reason="raw mirror not present")
def test_the_deposited_release_reads_and_accounts_for_every_cell() -> None:
    path = _table_s1()
    assert path is not None
    assert hashlib.sha256(path.read_bytes()).hexdigest() == b.TABLE_S1.sha256
    assert path.stat().st_size == b.TABLE_S1.bytes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = b.read_release(path)
    b.check_release(rows)
    assert len(rows) == 5330
    abundance = sum(
        b.abundance_phenotype(row, spec) is not None
        for row in rows
        for spec in b.CONDITIONS
    )
    calls = sum(
        b.localization_phenotype(row, spec) is not None
        for row in rows
        for spec in b.CONDITIONS
    )
    assert (abundance, calls) == (30776, 31779)
    ratios = [
        (row, spec)
        for row in rows
        for spec in b.CONDITIONS
        if (phenotype := b.abundance_phenotype(row, spec)) is not None
        and phenotype.fold_change is not None
    ]
    # Every released FoldChange is stored; 184 stand beside an NA Control Median, so
    # the store could not recompute them from its medians.
    assert len(ratios) == 15107
    assert sum(row.cells["Control"].median is None for row, _ in ratios) == 184
    assert rows[0].orf == "YOR367W"
    scp1_dtt = b.abundance_phenotype(rows[0], b.DTT)
    assert scp1_dtt is not None
    assert scp1_dtt.fold_change == 1.18
    by_orf = {row.orf: row for row in rows}
    scp1 = by_orf["YOR367W"]
    assert scp1.gene == "SCP1"
    assert scp1.cells["Control"] == b.ConditionCells(
        median=13.5,
        sd=3.77773921800813,
        fold_change=None,
        localization="below threshold",
    )
    assert scp1.cells["Starvation"] == b.ConditionCells(
        median=17.07, sd=5.82, fold_change=1.26, localization="cytosol"
    )
    tad2 = by_orf["YJL035C"]
    assert tad2.cells["Repeat 1"].median == 21.558364
    assert tad2.cells["DTT"].localization == "nucleus,cytosol"
    mlc2 = by_orf["YPR188C"].cells["Control"]
    assert (mlc2.median, mlc2.sd, mlc2.localization) == (
        None,
        5.46109005329395,
        "bud neck",
    )
    assert by_orf["YDL126C"].cells["Starvation"].median is None
    ybl061c = b.abundance_phenotype(by_orf["YBL061C"], b.DTT)
    assert ybl061c is not None
    assert (by_orf["YBL061C"].cells["Control"].median, ybl061c.fold_change) == (
        None,
        0.91,
    )
    assert ybl061c.fluorescence_intensity == 26.75
