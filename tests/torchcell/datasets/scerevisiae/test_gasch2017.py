# tests/torchcell/datasets/scerevisiae/test_gasch2017.py
# [[tests.torchcell.datasets.scerevisiae.test_gasch2017]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_gasch2017.py
"""Gasch 2017 loader: release parsing, record building, and the real-release counts.

The hermetic tests build from a five-row, three-cell stand-in
(``_gasch2017_release``). The ``--data`` tests read the sha256-pinned GEO file in the
raw mirror and assert the exact release counts (6,789 rows, 163 cells, 1,106,607
values), exact values of named cells, and that a store built from it holds every one.
"""

from __future__ import annotations

import json
import os
import os.path as osp
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import pytest
from pydantic import ValidationError

from tests.torchcell.datasets.scerevisiae import _gasch2017_release as rel
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    FullLengthSingleCellExpressionExperiment,
    FullLengthSingleCellExpressionExperimentReference,
    MatingType,
    PreCultureSource,
    ReadCountNormalization,
    SmallMoleculePerturbation,
    Zygosity,
)
from torchcell.datasets.scerevisiae import gasch2017 as g
from torchcell.verification.sourced import ProvenanceGapReason


# --------------------------------------------------------------------------- #
# Column names and conditions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("cell_id", "condition"),
    [
        ("BY4741_Stressed_1784042160_C50_BY1", "Stressed"),
        ("BY4741_Unstressed_1784042189_BY94", "Unstressed"),
    ],
)
def test_cell_condition_reads_the_second_field(cell_id: str, condition: str) -> None:
    assert g.cell_condition(cell_id) == condition


def test_cell_condition_refuses_another_strain_or_condition() -> None:
    with pytest.raises(g.ReleaseShapeError, match="is not a BY4741_<condition> name"):
        g.cell_condition("W303_Stressed_1_BY1")
    with pytest.raises(g.ReleaseShapeError, match="is not a BY4741_<condition> name"):
        g.cell_condition("BY4741_Stressed")
    with pytest.raises(g.UnknownConditionError, match="names condition 'Heat'"):
        g.cell_condition("BY4741_Heat_1784042160_BY1")


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
def _release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> g.Release:
    root = rel.install(tmp_path, monkeypatch)
    return g.read_release(root / "raw" / g.MATRIX_NAME)


def test_read_release_keeps_every_row_cell_and_string(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _release(tmp_path, monkeypatch)
    assert release.cell_ids == rel.CELLS
    assert release.feature_ids == tuple(rel.ROWS)
    assert release.values == tuple(rel.ROWS.values())
    assert [release.feature_ids[i] for i in release.gene_rows] == [
        "Q0045",
        "YAL001C",
        "YFL014W",
    ]
    assert [release.feature_ids[i] for i in release.spike_in_rows] == [
        "ERCC-00002",
        "ERCC-00003",
    ]
    assert release.columns_of("Unstressed") == [1, 2]
    assert release.columns_of("Stressed") == [0]


def _rewrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cells: tuple[str, ...] = rel.CELLS,
    rows: dict[str, tuple[str, ...]] | None = None,
) -> Path:
    path = tmp_path / "edited" / g.MATRIX_NAME
    rel.pin_constants(monkeypatch, rel.write_matrix(path, cells, rows))
    return path


@pytest.mark.parametrize("bad", ["-1", "NA", "", "1e3", "1.2.3", "nan"])
def test_read_release_refuses_a_value_that_is_not_a_non_negative_decimal(
    bad: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows: dict[str, tuple[str, ...]] = {**rel.ROWS, "YAL001C": ("0", bad, "74.23")}
    path = _rewrite(tmp_path, monkeypatch, rows=rows)
    with pytest.raises(g.ReleaseShapeError, match="is not a non-negative decimal"):
        g.read_release(path)


def test_read_release_refuses_a_ragged_row_and_a_wrong_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows: dict[str, tuple[str, ...]] = {**rel.ROWS, "YAL001C": ("0", "0")}
    path = _rewrite(tmp_path, monkeypatch, rows=rows)
    with pytest.raises(g.ReleaseShapeError, match="line 5 has 3 cells, the header 4"):
        g.read_release(path)
    monkeypatch.setattr(g, "FEATURE_COLUMN", "orf")
    path = _rewrite(tmp_path, monkeypatch)
    monkeypatch.setattr(g, "FEATURE_COLUMN", "gene")
    with pytest.raises(g.ReleaseShapeError, match="first header cell is 'orf'"):
        g.read_release(path)


def test_read_release_refuses_a_repeated_cell_or_a_count_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _rewrite(tmp_path, monkeypatch, cells=(rel.CELLS[0], *rel.CELLS[:2]))
    with pytest.raises(g.ReleaseShapeError, match="a cell column name repeats"):
        g.read_release(path)
    fewer: dict[str, tuple[str, ...]] = {
        k: v for k, v in rel.ROWS.items() if k != "YAL001C"
    }
    path = _rewrite(tmp_path, monkeypatch, rows=fewer)
    with pytest.raises(g.ReleaseShapeError, match="release counts .*'rows': 4"):
        g.read_release(path)
    path = _rewrite(tmp_path, monkeypatch)
    monkeypatch.setattr(g, "PAPER_CELLS", {"Unstressed": 1, "Stressed": 2})
    with pytest.raises(g.ReleaseShapeError, match="'Unstressed': 2, 'Stressed': 1"):
        g.read_release(path)


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def test_cell_phenotype_is_the_released_column_zeros_included(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _release(tmp_path, monkeypatch)
    phenotype = g.cell_phenotype(release, 0, rel.GENES_DETECTED)
    assert dict(phenotype.normalized_read_count or {}) == {
        "Q0045": 0.0,
        "YAL001C": 0.0,
        "YFL014W": 1545.08,
    }
    assert dict(phenotype.spike_in_normalized_read_count or {}) == {
        "ERCC-00002": 2808.85,
        "ERCC-00003": 0.0,
    }
    assert phenotype.n_cells == 1
    assert phenotype.cell_ids == ["BY4741_Stressed_1784042160_C50_BY1"]
    assert phenotype.normalization is ReadCountNormalization.scnorm
    assert phenotype.measurement_type == "full_length_scrnaseq_read_count"
    assert phenotype.label_name == "normalized_read_count"
    # the GEO series carries the normalized matrix alone: the raw counts are a typed
    # gap anchored to the pinned matrix; S1 Table gives the genes-detected count
    assert phenotype.read_count is None
    assert phenotype.provenance_gaps == [g.READ_COUNT_GAP]
    assert (g.READ_COUNT_GAP.field, g.READ_COUNT_GAP.reason) == (
        "read_count",
        ProvenanceGapReason.not_released_by_primary,
    )
    looked_in = g.READ_COUNT_GAP.looked_in
    assert looked_in is not None
    # built at import, so it pins the real matrix, not the fixture the test patches in
    assert (looked_in.source_uri, looked_in.sha256) == (
        "data/GSE102475_GASCH_NaCl-scRNAseq_NormData.txt.gz",
        "7959f3fcebd73c2bc390a31f973891097e8273117d27082119a532891302c05d",
    )
    assert (
        phenotype.total_reads,
        phenotype.spike_in_reads,
        phenotype.n_genes_detected,
    ) == (None, None, 2380)


def _s1(
    tmp_path: Path,
    counts: dict[str, int] | None = None,
    header: tuple[str | None, ...] = g.S1_HEADER,
) -> Path:
    path = tmp_path / "s1" / g.S1_NAME
    rel.write_s1(path, counts, header)
    return path


def test_read_genes_detected_reads_the_s1_column_by_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _release(tmp_path, monkeypatch)
    assert g.read_genes_detected(_s1(tmp_path), release) == {
        "BY4741_Stressed_1784042160_C50_BY1": 2380,
        "BY4741_Unstressed_1784042189_BY1": 1479,
        "BY4741_Unstressed_1784042189_BY2": 2,
    }
    # an empty trailing header cell, as the real table carries, is accepted
    padded = _s1(tmp_path / "padded", header=(*g.S1_HEADER, None))
    assert g.read_genes_detected(padded, release) == rel.GENES_DETECTED


@pytest.mark.parametrize(
    ("counts", "header", "match"),
    [
        (None, ("Cell", *g.S1_HEADER[1:]), "S1 Table header"),
        (None, (*g.S1_HEADER, "extra"), "S1 Table header"),
        ({**rel.GENES_DETECTED, rel.CELLS[0]: -1}, g.S1_HEADER, "non-negative"),
        ({**rel.GENES_DETECTED, rel.CELLS[0]: 2.5}, g.S1_HEADER, "non-negative"),
        (dict(list(rel.GENES_DETECTED.items())[:2]), g.S1_HEADER, "differ from"),
        (
            {**rel.GENES_DETECTED, "BY4741_Stressed_X_BY9": 4},
            g.S1_HEADER,
            "differ from",
        ),
    ],
)
def test_read_genes_detected_refuses_a_table_off_the_release(
    counts: dict[str, Any] | None,
    header: tuple[str, ...],
    match: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = _release(tmp_path, monkeypatch)
    with pytest.raises(g.ReleaseShapeError, match=match):
        g.read_genes_detected(_s1(tmp_path, counts, header), release)


def test_read_genes_detected_refuses_a_repeated_or_unnamed_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _release(tmp_path, monkeypatch)
    for extra, match in (
        (rel.CELLS[0], "names cell .* twice"),
        (None, "S1 Table row 5"),
    ):
        path = _s1(tmp_path / str(extra))
        workbook = openpyxl.load_workbook(path)
        sheet = workbook.active
        assert sheet is not None
        sheet.append([extra, 1, 1, 0.1, 0.9, 2.0, 7, 1])
        workbook.save(path)
        with pytest.raises(g.ReleaseShapeError, match=match):
            g.read_genes_detected(path, release)


def test_pooled_phenotype_sums_in_exact_decimal_arithmetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = _release(tmp_path, monkeypatch)
    pooled = g.pooled_phenotype(release, release.columns_of("Unstressed"))
    # 0.1 + 0.2 is 0.30000000000000004 in binary floating point; the decimal sum is 0.3
    assert dict(pooled.normalized_read_count or {}) == {
        "Q0045": 0.3,
        "YAL001C": 74.23,
        "YFL014W": 0.21,
    }
    assert dict(pooled.spike_in_normalized_read_count or {}) == {
        "ERCC-00002": 3681.03,
        "ERCC-00003": 0.0,
    }
    assert pooled.n_cells == 2
    assert pooled.cell_ids == list(rel.CELLS[1:])
    assert pooled.n_genes_detected is None
    with pytest.raises(g.ReleaseShapeError, match="at least one cell column"):
        g.pooled_phenotype(release, [])
    with pytest.raises(g.ReleaseShapeError, match="per cell, not per pool"):
        g.pooled_phenotype(release, [1, 2], n_genes_detected=5)


# --------------------------------------------------------------------------- #
# Environment, background
# --------------------------------------------------------------------------- #
def test_condition_environment_states_each_culture() -> None:
    unstressed = g.condition_environment("Unstressed")
    stressed = g.condition_environment("Stressed")
    for environment in (unstressed, stressed):
        assert environment.media.base_medium == "YPD"
        assert environment.media.state == "liquid"
        assert environment.media.provenance[-1].quote == g.GROWTH_QUOTE
        assert environment.temperature is not None
        assert environment.temperature.value == 30.0
        # The Methods state no oxygen regime for the scRNA-seq culture: a typed gap.
        assert environment.aerobicity is None
        assert [
            (gap.field, gap.reason.value) for gap in environment.provenance_gaps
        ] == [("aerobicity", "not_reported_by_primary")]
        looked_in = environment.provenance_gaps[0].looked_in
        assert looked_in is not None
        assert (looked_in.source_uri, looked_in.sha256) == (
            "paper.md",
            g.PAPER_MD_SHA256,
        )
    assert unstressed.perturbations == []
    assert unstressed.duration_hours is None
    assert unstressed.pre_culture is None
    assert stressed.duration_hours == 0.5
    assert len(stressed.perturbations) == 1
    nacl = stressed.perturbations[0]
    assert isinstance(nacl, SmallMoleculePerturbation)
    assert nacl.compound.name == "sodium chloride"
    assert nacl.compound.inchikey == "FAPWRFPIFSIZLT-UHFFFAOYSA-M"
    assert (nacl.concentration.value, nacl.concentration.unit) == (
        0.7,
        ConcentrationUnit.molar,
    )
    assert stressed.pre_culture is not None
    assert stressed.pre_culture.source is PreCultureSource.log_phase_culture
    assert stressed.pre_culture.generations is None
    assert stressed.pre_culture.provenance[0].quote == g.GROWTH_QUOTE
    with pytest.raises(g.UnknownConditionError, match="'Heat' is neither"):
        g.condition_environment("Heat")


def test_the_background_is_by4741_with_its_genotype_pending_brachmann() -> None:
    reference = g.reference_genome()
    assert (reference.strain, reference.ploidy) == ("BY4741", "haploid")
    assert reference.assembly_set == "sgd_S288C_R64-4-1_20230830"
    background = reference.background
    assert background.name == "BY4741"
    assert background.provenance is not None
    assert [sv.quote for sv in background.provenance] == [
        "All experiments were done in the BY4741 background."
    ]
    assert getattr(background, "mating_type", MatingType.a) is None
    assert sorted(gap.field for gap in background.provenance_gaps) == [
        "construction",
        "mating_type",
        "parents",
    ]
    assert {gap.reason for gap in background.provenance_gaps} == {
        ProvenanceGapReason.deferred_pending_source_review
    }
    assert [a.allele_name for a in background.alleles] == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]
    assert {a.zygosity for a in background.alleles} == {Zygosity.haploid}
    assert all(not a.is_sourced for a in background.alleles)


def test_every_sourced_value_quotes_the_pinned_paper() -> None:
    assert set(g.PAPER_QUOTES) == {sv.quote for sv in g.SOURCED.values()}
    assert len(g.PAPER_QUOTES) == len(set(g.PAPER_QUOTES)) == 18
    for sourced in g.SOURCED.values():
        assert sourced.provenance.citation_key == "gaschSinglecellRNASequencing2017"
        assert sourced.provenance.source_uri == "paper.md"
        assert sourced.provenance.sha256 == g.PAPER_MD_SHA256
    assert g.SOURCED["nacl_molar"].value == 0.7
    assert g.SOURCED["stress_hours"].value == 0.5
    assert g.SOURCED["temperature_c"].value == 30.0
    assert g.SOURCED["cells_per_culture"].value == {"Unstressed": 83, "Stressed": 80}
    assert g.SOURCED["normalization"].value == "scnorm"


# --------------------------------------------------------------------------- #
# Ledger
# --------------------------------------------------------------------------- #
def _ledger_kwargs() -> dict[str, Any]:
    return dict(
        matrix_sha256="0" * 64,
        n_rows_released=5,
        n_gene_features=3,
        n_spike_in_features=2,
        n_cells_released=3,
        n_values_released=15,
        n_zero_values_released=7,
        n_records=3,
        n_references=2,
        n_values_stored=15,
        n_zero_values_stored=7,
        n_s1_rows_released=3,
        n_genes_detected_stored=3,
        cells_per_condition={"Unstressed": 2, "Stressed": 1},
        paper_cells_per_condition={"Unstressed": 2, "Stressed": 1},
        n_features_zero_in_every_cell=1,
        refused={},
    )


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"n_records": 2}, "records \\+ refused cells must equal released cells"),
        ({"n_gene_features": 2}, "gene \\+ spike-in features must equal released rows"),
        ({"n_values_released": 14}, "released values must equal rows x cells"),
        ({"n_values_stored": 14}, "stored values must equal released values"),
        ({"n_zero_values_stored": 6}, "stored zeros must equal released zeros"),
        ({"n_genes_detected_stored": 2}, "S1 Table genes-detected count"),
        ({"n_s1_rows_released": 4}, "S1 Table genes-detected count"),
        (
            {"cells_per_condition": {"Unstressed": 1, "Stressed": 2}},
            "cells per culture are not the paper's",
        ),
    ],
)
def test_release_ledger_refuses_an_unbalanced_account(
    update: dict[str, Any], message: str
) -> None:
    g.ReleaseLedger(**_ledger_kwargs())
    with pytest.raises(ValidationError, match=message):
        g.ReleaseLedger(**{**_ledger_kwargs(), **update})


# --------------------------------------------------------------------------- #
# The build
# --------------------------------------------------------------------------- #
def test_process_builds_one_record_per_released_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    dataset = g.SingleCellNaClGasch2017Dataset(root=str(root))
    assert len(dataset) == rel.N_RECORDS
    assert dataset.raw_file_names == [g.MATRIX_NAME, g.S1_NAME]
    assert dataset.experiment_class is FullLengthSingleCellExpressionExperiment
    assert dataset.reference_class is FullLengthSingleCellExpressionExperimentReference
    assert dataset.gene_set == set()
    rows = pd.read_csv(root / "preprocess" / "data.csv")
    assert rows["cell_id"].tolist() == list(rel.CELLS)
    assert rows["condition"].tolist() == ["Stressed", "Unstressed", "Unstressed"]

    first = dataset[0]
    experiment = FullLengthSingleCellExpressionExperiment.model_validate(
        first["experiment"]
    )
    reference = FullLengthSingleCellExpressionExperimentReference.model_validate(
        first["reference"]
    )
    assert experiment.experiment_type == "full_length_single_cell_expression"
    assert experiment.genotype.perturbations == []  # type: ignore[union-attr]
    assert experiment.phenotype == g.cell_phenotype(
        g.read_release(root / "raw" / g.MATRIX_NAME), 0, rel.GENES_DETECTED
    )
    assert experiment.phenotype.n_genes_detected == 2380
    assert experiment.environment == g.condition_environment("Stressed")
    assert reference.environment_reference == experiment.environment
    assert reference.genome_reference == g.reference_genome()
    assert reference.phenotype_reference.n_cells == 1
    assert reference.phenotype_reference.cell_ids == [rel.CELLS[0]]
    assert first["publication"]["doi"] == "10.1371/journal.pbio.2004050"

    last = dataset[2]
    assert last["experiment"]["phenotype"]["cell_ids"] == [rel.CELLS[2]]
    assert dict(last["experiment"]["phenotype"]["normalized_read_count"]) == {
        "Q0045": 0.2,
        "YAL001C": 74.23,
        "YFL014W": 0.21,
    }
    assert last["experiment"]["phenotype"]["n_genes_detected"] == 2
    assert last["experiment"]["environment"]["perturbations"] == []
    assert last["reference"]["phenotype_reference"]["n_cells"] == 2
    assert last["reference"]["phenotype_reference"]["n_genes_detected"] is None
    assert dict(last["reference"]["phenotype_reference"]["normalized_read_count"]) == {
        "Q0045": 0.3,
        "YAL001C": 74.23,
        "YFL014W": 0.21,
    }
    assert len(dataset.experiment_reference_index or []) == 2

    ledger = json.loads((root / "preprocess" / "release_ledger.json").read_text())
    assert ledger == {
        **_ledger_kwargs(),
        "matrix_sha256": g.MATRIX_SHA256,
        "cells_per_condition": {"Stressed": 1, "Unstressed": 2},
    }


def test_the_dataset_builds_only_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    dataset = g.SingleCellNaClGasch2017Dataset(root=str(root))
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        dataset.create_experiment()
    assert g.SingleCellNaClGasch2017Dataset.has_gene_perturbations is False
    assert g.SingleCellNaClGasch2017Dataset.organism.value == "scerevisiae"


def test_verify_build_hands_the_store_to_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.verification import runners

    calls: list[tuple[str, str, str | None]] = []

    def fake(name: str, data_root: str, abs_root: str | None = None) -> str:
        calls.append((name, data_root, abs_root))
        return "report"

    monkeypatch.setattr(runners, "verify_full_length_single_cell_dataset", fake)
    assert g.verify_build("/store", data_root="/data") == "report"
    assert calls == [("single_cell_nacl_gasch2017", "/data", "/store")]


def test_download_links_the_mirror_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.data import ManifestPinMismatchError
    from torchcell.literature.manifest import ArtifactRecord, Manifest

    data_root = tmp_path / "data"
    mirror = data_root / g.RAW_DIR_REL
    sha = rel.write_matrix(mirror / g.MATRIX_REL)
    s1_sha = rel.write_s1(mirror / g.S1_REL)
    rel.pin_constants(monkeypatch, sha, s1_sha)

    def write_manifest(recorded: str) -> None:
        records = [
            ArtifactRecord(
                path=g.MATRIX_REL, role="raw_data", bytes=1, sha256=recorded
            ),
            ArtifactRecord(path=g.S1_REL, role="raw_data", bytes=1, sha256=s1_sha),
        ]
        (mirror / "manifest.json").write_text(
            Manifest(citation_key=g.CITATION_KEY, files=records).model_dump_json()
        )

    monkeypatch.setattr(g, "_data_root", lambda: str(data_root))
    write_manifest("f" * 64)
    with pytest.raises(ManifestPinMismatchError):
        g.SingleCellNaClGasch2017Dataset(root=str(tmp_path / "refused"))
    write_manifest(sha)
    dataset = g.SingleCellNaClGasch2017Dataset(root=str(tmp_path / "store"))
    assert len(dataset) == rel.N_RECORDS
    linked = tmp_path / "store" / "raw" / g.MATRIX_NAME
    assert linked.is_symlink()
    assert os.readlink(linked) == str(mirror / g.MATRIX_REL)
    linked_s1 = tmp_path / "store" / "raw" / g.S1_NAME
    assert linked_s1.is_symlink()
    assert os.readlink(linked_s1) == str(mirror / g.S1_REL)
    with pytest.raises(KeyError, match="is not in the raw-mirror manifest"):
        g.manifest_sha256(g.load_manifest(str(data_root)), "data/other.txt.gz")


# --------------------------------------------------------------------------- #
# The real mirrors (``--data``)
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_MIRROR = osp.join(_data_root(), g.RAW_DIR_REL)
_PAPER = osp.join(_data_root(), "torchcell-library", g.CITATION_KEY, g.PAPER_MD)
_needs_mirror = pytest.mark.skipif(
    not osp.isfile(osp.join(_MIRROR, g.MATRIX_REL)),
    reason="Gasch 2017 raw mirror not on disk",
)


@pytest.mark.data
@pytest.mark.skipif(not osp.isfile(_PAPER), reason="Gasch 2017 paper OCR not on disk")
def test_every_quote_is_verbatim_in_the_pinned_paper() -> None:
    from torchcell.verification.report import sha256_file

    assert sha256_file(_PAPER) == g.PAPER_MD_SHA256
    text = Path(_PAPER).read_text(encoding="utf-8")
    assert [quote for quote in g.PAPER_QUOTES if quote not in text] == []


@pytest.mark.data
@_needs_mirror
def test_the_raw_mirror_holds_the_pinned_release() -> None:
    manifest = g.load_manifest(_data_root())
    assert g.manifest_sha256(manifest, g.MATRIX_REL) == g.MATRIX_SHA256
    assert g.MATRIX_SHA256 == (
        "7959f3fcebd73c2bc390a31f973891097e8273117d27082119a532891302c05d"
    )
    release = g.read_release(Path(_MIRROR, g.MATRIX_REL))
    assert len(release.feature_ids) == 6789
    assert len(release.gene_rows) == 6697
    assert len(release.spike_in_rows) == 92
    assert len(release.cell_ids) == 163
    assert len(release.columns_of("Unstressed")) == 83
    assert len(release.columns_of("Stressed")) == 80
    flat = [value for row in release.values for value in row]
    assert len(flat) == 1106607
    assert sum(float(value) == 0 for value in flat) == 681862
    assert release.feature_ids[0] == "ERCC-00002"
    assert release.feature_ids[92] == "Q0010"
    assert release.feature_ids[-1] == "YPR204W"
    assert sum(feature.startswith("Q") for feature in release.feature_ids) == 28
    assert release.cell_ids[0] == "BY4741_Stressed_1784042160_C50_BY1"
    assert release.cell_ids[80] == "BY4741_Unstressed_1784042189_BY1"
    assert release.cell_ids[162] == "BY4741_Unstressed_1784042189_BY94"


@pytest.mark.data
@_needs_mirror
def test_the_raw_mirror_holds_the_pinned_s1_table() -> None:
    """S1 Table: one row per released cell; its genes-detected column is the paper's
    "735–5,437 mRNAs (median = 2,351)".
    """
    manifest = g.load_manifest(_data_root())
    assert (
        g.manifest_sha256(manifest, g.S1_REL)
        == g.S1_SHA256
        == ("6e4ffdee5946a096391d348941b73708ca624f8c7ef5e24c5d898ad8bbc829ba")
    )
    release = g.read_release(Path(_MIRROR, g.MATRIX_REL))
    counts = g.read_genes_detected(Path(_MIRROR, g.S1_REL), release)
    assert len(counts) == 163
    ordered = sorted(counts.values())
    assert (ordered[0], ordered[81], ordered[-1]) == (735, 2351, 5437)
    assert counts["BY4741_Stressed_1784042160_C50_BY1"] == 2380
    assert counts["BY4741_Unstressed_1784042189_BY1"] == 1479
    assert counts["BY4741_Unstressed_1784042189_BY94"] == 1704


@pytest.mark.data
@_needs_mirror
def test_named_cells_and_both_references_hold_the_released_values() -> None:
    """Exact values read off the pinned GEO matrix on 2026-11-30.

    YFL014W (HSP12) is the check that the column-to-condition join is the paper's:
    it sums to 52.92 over the 83 unstressed cells and 112,070.96 over the 80 stressed.
    """
    release = g.read_release(Path(_MIRROR, g.MATRIX_REL))
    genes_detected = g.read_genes_detected(Path(_MIRROR, g.S1_REL), release)
    column = {cell: j for j, cell in enumerate(release.cell_ids)}
    expected = {
        "BY4741_Stressed_1784042160_C50_BY1": (
            {"YAL001C": 0.0, "YFL014W": 1545.08, "YGR192C": 8593.81, "YPR204W": 4.34},
            {"ERCC-00002": 2808.85, "ERCC-00130": 2888.9},
            2654,
        ),
        "BY4741_Unstressed_1784042189_BY1": (
            {"YAL001C": 0.0, "YFL014W": 0.0, "YGR192C": 4520.71, "YPR204W": 2.9},
            {"ERCC-00002": 3671.03, "ERCC-00130": 4466.71},
            1824,
        ),
        "BY4741_Unstressed_1784042189_BY94": (
            {"YAL001C": 74.23, "YFL014W": 0.0, "YGR192C": 4666.2, "YPR204W": 0.0},
            {"ERCC-00002": 5244.79, "ERCC-00130": 5001.13},
            1938,
        ),
    }
    for cell, (genes, spike_ins, n_detected) in expected.items():
        phenotype = g.cell_phenotype(release, column[cell], genes_detected)
        assert phenotype.n_genes_detected == genes_detected[cell]
        assert phenotype.cell_ids == [cell]
        normalized = phenotype.normalized_read_count
        assert normalized is not None
        assert len(normalized) == 6697
        assert len(phenotype.spike_in_normalized_read_count or {}) == 92
        for gene, value in genes.items():
            assert normalized[gene] == value
        for spike_in, value in spike_ins.items():
            assert (phenotype.spike_in_normalized_read_count or {})[spike_in] == value
        assert sum(v > 0 for v in normalized.values()) == n_detected
        assert phenotype.read_count is None
        assert phenotype.gapped_fields() == {"read_count"}
    references = {
        "Unstressed": (83, {"YAL001C": 3616.35, "YFL014W": 52.92, "Q0045": 439.45}),
        "Stressed": (80, {"YAL001C": 7963.83, "YFL014W": 112070.96, "Q0045": 319.27}),
    }
    for condition, (n_cells, genes) in references.items():
        pooled = g.pooled_phenotype(release, release.columns_of(condition))
        assert pooled.n_cells == n_cells
        for gene, value in genes.items():
            assert (pooled.normalized_read_count or {})[gene] == value
    unstressed = g.pooled_phenotype(release, release.columns_of("Unstressed"))
    assert (unstressed.spike_in_normalized_read_count or {})["ERCC-00002"] == 223215.87


@pytest.mark.data
@_needs_mirror
def test_a_store_built_from_the_mirror_holds_every_released_value(
    tmp_path: Path,
) -> None:
    """163 records, 2 references, 1,106,607 values, nothing refused."""
    dataset = g.SingleCellNaClGasch2017Dataset(root=str(tmp_path / "store"))
    assert len(dataset) == 163
    assert len(dataset.experiment_reference_index or []) == 2
    ledger = json.loads(
        (tmp_path / "store" / "preprocess" / "release_ledger.json").read_text()
    )
    assert ledger == {
        "matrix_sha256": g.MATRIX_SHA256,
        "n_rows_released": 6789,
        "n_gene_features": 6697,
        "n_spike_in_features": 92,
        "n_cells_released": 163,
        "n_values_released": 1106607,
        "n_zero_values_released": 681862,
        "n_records": 163,
        "n_references": 2,
        "n_values_stored": 1106607,
        "n_zero_values_stored": 681862,
        "n_s1_rows_released": 163,
        "n_genes_detected_stored": 163,
        "cells_per_condition": {"Stressed": 80, "Unstressed": 83},
        "paper_cells_per_condition": {"Unstressed": 83, "Stressed": 80},
        "n_features_zero_in_every_cell": 279,
        "refused": {},
    }
    record = dataset[162]
    phenotype = record["experiment"]["phenotype"]
    assert phenotype["cell_ids"] == ["BY4741_Unstressed_1784042189_BY94"]
    assert phenotype["normalized_read_count"]["YLR044C"] == 14447.88
    assert phenotype["spike_in_normalized_read_count"]["ERCC-00002"] == 5244.79
    assert phenotype["n_genes_detected"] == 1704
    assert record["experiment"]["environment"]["perturbations"] == []
    assert record["reference"]["phenotype_reference"]["n_cells"] == 83
    stressed = dataset[0]
    assert stressed["experiment"]["environment"]["duration_hours"] == 0.5
    assert stressed["reference"]["phenotype_reference"]["n_cells"] == 80
