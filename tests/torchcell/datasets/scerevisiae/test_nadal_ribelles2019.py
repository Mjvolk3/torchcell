# tests/torchcell/datasets/scerevisiae/test_nadal_ribelles2019.py
# [[tests.torchcell.datasets.scerevisiae.test_nadal_ribelles2019]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_nadal_ribelles2019.py
"""Nadal-Ribelles 2019 loader: every reader and refusal on a miniature release, the full
build on it, and (``data``-marked) the real mirror, its quotes and a build from it.

The miniature has five feature rows (one name on two rows, one multi-ORF row, one SUT),
two BY4741 cells and one YJM789 cell, so every expected number below is countable by
hand from the constants at the top of this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
from pathlib import Path

import pandas as pd
import pytest

from tests.torchcell.datasets.scerevisiae import _nadal_ribelles2019_release as rel
from torchcell.datamodels.identity import media_identity
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import (
    EukaryoticStrainBackground,
    MatingType,
    ReferenceGenome,
    SingleCellNormalizedExpressionExperiment,
    SingleCellNormalizedExpressionExperimentReference,
    StrainReferenceGenome,
)
from torchcell.datasets.scerevisiae import nadal_ribelles2019 as n
from torchcell.verification.sourced import ProvenanceGapReason


def _table(tmp_path: Path, text: str) -> n.ExpressionTable:
    rel.write_gz(tmp_path / "t.tab.gz", text)
    return n.read_expression_table(tmp_path / "t.tab.gz")


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def test_read_expression_table_keeps_every_row_and_column(tmp_path: Path) -> None:
    table = _table(tmp_path, rel.table_text(rel.BY4741_CELLS))
    assert table.feature_names == (
        "YAL001C",
        "YAL002W",
        "YAL002W",
        "SUT001",
        "YAL003W, snR18",
    )
    assert table.common_names == ("TFC3", "VPS8", "VPS8", "SUT001", "EFB1, snR18")
    assert table.cell_ids == ("iA1", "iA2")
    assert table.values == ((1.0, 0.0, 0.5, 2.5, 0.0), (0.25, 0.5, 0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("gene\tcomGeneName\tiA1\nYAL001C\tTFC3\t1\n", "expected leading columns"),
        ("geneName\tcomGeneName\tiA1\tiA1\nYAL001C\tTFC3\t1\t1\n", "cell titles"),
        ("geneName\tcomGeneName\tiA1\t \nYAL001C\tTFC3\t1\t1\n", "cell titles"),
        ("geneName\tcomGeneName\tiA1\nYAL001C\tTFC3\n", "2 cells for 3 columns"),
        ("geneName\tcomGeneName\tiA1\n\tTFC3\t1\n", "empty geneName"),
        ("geneName\tcomGeneName\tiA1\nYAL001C\tTFC3\t-1\n", "not a finite"),
        ("geneName\tcomGeneName\tiA1\nYAL001C\tTFC3\tnan\n", "not a finite"),
        ("geneName\tcomGeneName\tiA1\nYAL001C\tTFC3\tinf\n", "not a finite"),
    ],
)
def test_read_expression_table_refuses_a_malformed_table(
    tmp_path: Path, text: str, match: str
) -> None:
    with pytest.raises(n.ReleaseShapeError, match=match):
        _table(tmp_path, text)


def test_read_geo_samples_reads_strain_medium_and_table(tmp_path: Path) -> None:
    rel.write_gz(tmp_path / "m.txt.gz", "\n".join(rel.GEO_LINES) + "\n")
    samples = n.read_geo_samples(tmp_path / "m.txt.gz")
    assert [s.model_dump() for s in samples] == [
        {
            "title": "iA1",
            "accession": "GSM1",
            "strain": "BY4741",
            "medium": "YPD",
            "table": "normExpression_YPD_NatMicro.tab.gz",
        },
        {
            "title": "iA2",
            "accession": "GSM2",
            "strain": "BY4741",
            "medium": "YPD",
            "table": "normExpression_YPD_NatMicro.tab.gz",
        },
        {
            "title": "iB1",
            "accession": "GSM3",
            "strain": "YJM789",
            "medium": "YPD",
            "table": "normExpression_YJM_NatMicro.tab.gz",
        },
    ]
    assert n.GEO_CONTENT_QUOTE in n.series_matrix_text(tmp_path / "m.txt.gz")


def _release(
    tmp_path: Path,
    by4741: dict[str, list[str]] | None = None,
    yjm789: dict[str, list[str]] | None = None,
    yjm_features: list[tuple[str, str]] | None = None,
    geo: list[str] | None = None,
) -> tuple[dict[str, n.ExpressionTable], list[n.GeoSample]]:
    rel.write_gz(tmp_path / "a.gz", rel.table_text(by4741 or rel.BY4741_CELLS))
    rel.write_gz(
        tmp_path / "b.gz", rel.table_text(yjm789 or rel.YJM789_CELLS, yjm_features)
    )
    rel.write_gz(tmp_path / "m.gz", "\n".join(geo or rel.GEO_LINES) + "\n")
    tables = {
        "BY4741": n.read_expression_table(tmp_path / "a.gz"),
        "YJM789": n.read_expression_table(tmp_path / "b.gz"),
    }
    return tables, n.read_geo_samples(tmp_path / "m.gz")


def test_check_release_returns_each_cells_sample(tmp_path: Path) -> None:
    samples = n.check_release(*_release(tmp_path))
    assert {title: s.accession for title, s in samples.items()} == {
        "iA1": "GSM1",
        "iA2": "GSM2",
        "iB1": "GSM3",
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"yjm_features": [("YAL001C", "TFC3"), *rel.FEATURES[1:4], ("X", "X")]},
            "lists different features",
        ),
        (
            {"yjm_features": [("YAL001C", "OTHER"), *rel.FEATURES[1:]]},
            "lists different features",
        ),
        (
            {
                "by4741": {
                    "iA2": rel.BY4741_CELLS["iA2"],
                    "iA1": rel.BY4741_CELLS["iA1"],
                }
            },
            "samples in order",
        ),
        ({"by4741": {"iA1": rel.BY4741_CELLS["iA1"]}}, "samples in order"),
        (
            {
                "geo": [
                    line.replace('"strain: YJM789"', '"strain: BY4741"')
                    for line in rel.GEO_LINES
                ]
            },
            "are not YJM789 cells in YPD",
        ),
        (
            {
                "geo": [
                    line.replace(
                        '"growth media: YPD"\t"growth media: YPD"',
                        '"growth media: YPGal"\t"growth media: YPD"',
                    )
                    for line in rel.GEO_LINES
                ]
            },
            "are not BY4741 cells in YPD",
        ),
        (
            {
                "geo": [
                    line.replace('"iA2"', '"iA1"') if "Sample_title" in line else line
                    for line in rel.GEO_LINES
                ]
            },
            "repeats a sample title",
        ),
    ],
)
def test_check_release_refuses_a_release_that_disagrees_with_itself(
    tmp_path: Path, kwargs: dict[str, object], match: str
) -> None:
    tables, samples = _release(tmp_path, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(n.ReleaseShapeError, match=match):
        n.check_release(tables, samples)


def test_check_release_refuses_a_sample_of_no_table(tmp_path: Path) -> None:
    geo = [
        line + ('\t"other.tab.gz"' if "tab.gz" in line else '\t"x"')
        if line.startswith("!Sample_")
        else line
        for line in rel.GEO_LINES
    ]
    geo = [
        line.replace('\t"x"', '\t"strain: BY4741"')
        if "strain: " in line
        else line.replace('\t"x"', '\t"growth media: YPD"')
        if "growth media: " in line
        else line.replace('\t"x"', '\t"external control: ERCC"')
        if "external control" in line
        else line
        for line in geo
    ]
    tables, samples = _release(tmp_path, geo=geo)
    assert len(samples) == 4
    with pytest.raises(n.ReleaseShapeError, match="3 table columns for 4"):
        n.check_release(tables, samples)


def test_rows_of_one_name_stay_a_list_in_release_order() -> None:
    names = tuple(name for name, _ in rel.FEATURES)
    positions = n.row_positions(names)
    assert positions == {
        "YAL001C": [0],
        "YAL002W": [1, 2],
        "SUT001": [3],
        "YAL003W, snR18": [4],
    }
    assert n.column_expression(positions, (1.0, 0.0, 0.5, 2.5, 0.0)) == {
        "YAL001C": [1.0],
        "YAL002W": [0.0, 0.5],
        "SUT001": [2.5],
        "YAL003W, snR18": [0.0],
    }


def test_mean_column_and_lattice_deviation(tmp_path: Path) -> None:
    table = _table(tmp_path, rel.table_text(rel.BY4741_CELLS))
    assert n.mean_column(table) == (0.625, 0.25, 0.25, 1.25, 0.5)
    assert n.lattice_deviation((1.0, 0.0, 0.5, 2.5, 0.0)) == 0.0
    assert n.lattice_deviation((1.0, 0.0, 0.5, 0.75)) == 0.5
    assert n.lattice_deviation((0.0, 0.0)) == 0.0


# --------------------------------------------------------------------------- #
# Record parts
# --------------------------------------------------------------------------- #
def test_environment_is_liquid_ypd_with_two_typed_gaps() -> None:
    environment = n.environment()
    assert environment.media.base_medium == "YPD"
    assert environment.media.state == "liquid"
    assert media_identity(environment.media) == media_identity(YPD_LIQUID)
    assert [p.quote for p in environment.media.provenance[-2:]] == [
        n.MEDIUM_QUOTE,
        n.GROWTH_QUOTE,
    ]
    assert environment.temperature is None
    assert environment.aerobicity is None
    assert environment.perturbations == []
    assert [(g.field, g.reason) for g in environment.provenance_gaps] == [
        ("temperature", ProvenanceGapReason.not_reported_by_primary),
        ("aerobicity", ProvenanceGapReason.not_reported_by_primary),
    ]
    assert all(
        g.looked_in is not None and g.looked_in.sha256 == n.PAPER_MD_SHA256
        for g in environment.provenance_gaps
    )
    # The Supplementary Information PDF was not read; each gap says so, verbatim.
    si_tail = (
        "; the Supplementary Information PDF (NIHMS80827-supplement-1.pdf, "
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC6433287/) was not read: PMC file "
        "downloads are not scriptable and Europe PMC returned HTTP 403 (2026-11-30)"
    )
    assert [
        g.note is not None and g.note.endswith(si_tail)
        for g in environment.provenance_gaps
    ] == [True, True]


def test_reference_genome_states_each_strain_on_the_s288c_pin() -> None:
    by4741 = n.reference_genome("BY4741")
    assert isinstance(by4741, StrainReferenceGenome)
    background = by4741.background
    assert isinstance(background, EukaryoticStrainBackground)
    assert (by4741.strain, by4741.ploidy) == ("BY4741", "haploid")
    assert background.mating_type is MatingType.a
    assert [a.allele_name for a in background.alleles] == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]
    assert all(
        a.provenance is not None and a.provenance[0].quote == n.STRAINS_QUOTE
        for a in background.alleles
    )
    yjm789 = n.reference_genome("YJM789")
    assert type(yjm789) is ReferenceGenome
    assert yjm789.model_dump() == {
        "provenance_gaps": [],
        "species": "Saccharomyces cerevisiae",
        "strain": "YJM789",
        "ploidy": "haploid",
        "assembly_set": "sgd_S288C_R64-4-1_20230830",
        "assembly_accession": by4741.assembly_accession,
    }
    with pytest.raises(n.ReleaseShapeError, match="not one of the two released"):
        n.reference_genome("S288C")


def test_phenotype_and_publication() -> None:
    leaf = n.phenotype({"YAL002W": [0.0, 0.5], "SUT001": [2.5]}, ["iA1"])
    assert leaf.model_dump() == {
        "provenance_gaps": [],
        "graph_level": "node",
        "label_name": "normalized_expression",
        "label_statistic_name": None,
        "normalized_expression": {"SUT001": [2.5], "YAL002W": [0.0, 0.5]},
        "n_cells": 1,
        "cell_ids": ["iA1"],
        "normalization": "deseq2_median_ratio_size_factor",
        "measurement_type": "yscrnaseq_normalized_umi_count",
    }
    publication = n.publication()
    assert publication.doi == "10.1038/s41564-018-0346-9"
    assert publication.pubmed_id == "30718850"


def test_pinned_release_constants_agree_with_one_another() -> None:
    assert n.N_RECORDS == sum(n.N_CELLS.values()) == 175
    assert n.N_RELEASED_VALUES == n.N_RECORDS * n.N_FEATURE_ROWS == 1272600
    assert n.N_FEATURE_ROWS - n.N_DISTINCT_FEATURE_NAMES == n.N_REPEATED_FEATURE_NAMES
    assert sum(n.PAPER_SORTED_PER_STRAIN.values()) == n.PAPER_SORTED_CELLS == 285
    assert list(n.RAW_RELPATHS.values()) == [
        "data/GSE122392_normExpression_YPD_NatMicro.tab.gz",
        "data/GSE122392_normExpression_YJM_NatMicro.tab.gz",
        "data/GSE122392_series_matrix.txt.gz",
    ]
    assert set(n.PAPER_QUOTES) == {
        v.quote
        for v in n.SOURCED_VALUES.values()
        if v.provenance.source_uri == "paper.md"
    }
    assert all(
        v.provenance.citation_key == n.CITATION_KEY
        and v.provenance.sha256 == n.PAPER_MD_SHA256
        for v in n.SOURCED_VALUES.values()
    )


# --------------------------------------------------------------------------- #
# The build
# --------------------------------------------------------------------------- #
def _build(root: Path) -> n.SingleCellExpressionNadalRibelles2019Dataset:
    return n.SingleCellExpressionNadalRibelles2019Dataset(root=str(root))


def test_process_builds_one_record_per_released_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    dataset = _build(root)
    assert len(dataset) == 3
    assert len(dataset.gene_set) == 0
    records = [dataset[i] for i in range(3)]
    experiments = [
        SingleCellNormalizedExpressionExperiment.model_validate(r["experiment"])
        for r in records
    ]
    references = [
        SingleCellNormalizedExpressionExperimentReference.model_validate(r["reference"])
        for r in records
    ]
    assert [e.phenotype.cell_ids for e in experiments] == [["iA1"], ["iA2"], ["iB1"]]
    assert all(e.genotype.perturbations == [] for e in experiments)  # type: ignore[union-attr]
    assert dict(experiments[0].phenotype.normalized_expression) == {
        "SUT001": [2.5],
        "YAL001C": [1.0],
        "YAL002W": [0.0, 0.5],
        "YAL003W, snR18": [0.0],
    }
    assert dict(experiments[2].phenotype.normalized_expression) == {
        "SUT001": [0.0],
        "YAL001C": [0.0],
        "YAL002W": [4.0, 2.0],
        "YAL003W, snR18": [0.0],
    }
    assert [r.genome_reference.strain for r in references] == [
        "BY4741",
        "BY4741",
        "YJM789",
    ]
    assert isinstance(references[0].genome_reference, StrainReferenceGenome)
    assert type(references[2].genome_reference) is ReferenceGenome
    assert references[0].phenotype_reference.cell_ids == ["iA1", "iA2"]
    assert dict(references[0].phenotype_reference.normalized_expression) == {
        "SUT001": [1.25],
        "YAL001C": [0.625],
        "YAL002W": [0.25, 0.25],
        "YAL003W, snR18": [0.5],
    }
    assert references[2].phenotype_reference.n_cells == 1
    assert references[0].environment_reference == experiments[0].environment
    index = dataset.experiment_reference_index
    assert index is not None and len(index) == 2
    assert records[0]["publication"]["doi"] == n.PAPER_DOI

    rows = pd.read_csv(root / "preprocess" / "data.csv")
    assert rows.to_dict("list") == {
        "index": [0, 1, 2],
        "cell_id": ["iA1", "iA2", "iB1"],
        "strain": ["BY4741", "BY4741", "YJM789"],
        "geo_accession": ["GSM1", "GSM2", "GSM3"],
        "table": [n.BY4741_TABLE_NAME, n.BY4741_TABLE_NAME, n.YJM789_TABLE_NAME],
        "n_rows_nonzero": [3, 3, 2],
        "sum": [4.0, 1.75, 6.0],
    }
    features = pd.read_csv(root / "preprocess" / "features.csv")
    assert features["geneName"].tolist() == [name for name, _ in rel.FEATURES]
    assert features["comGeneName"].tolist() == [common for _, common in rel.FEATURES]

    ledger = json.loads((root / "preprocess" / "release_ledger.json").read_text())
    assert ledger["n_feature_rows"] == 5
    assert ledger["n_distinct_feature_names"] == 4
    assert ledger["repeated_feature_names"] == ["YAL002W"]
    assert ledger["n_multi_orf_rows"] == 1
    assert ledger["n_cells_released"] == {"BY4741": 2, "YJM789": 1}
    assert ledger["n_values_released"] == ledger["n_values_stored"] == 15
    assert (ledger["n_records"], ledger["n_references"]) == (3, 2)
    assert ledger["n_cells_not_released"] == 285 - 3
    assert ledger["n_undetected_rows"] == {"BY4741": 0, "YJM789": 3}
    assert ledger["max_lattice_deviation"] == 0.0
    assert sorted(ledger["not_stored"]) == [
        "cells_failing_quality_filter",
        "comGeneName",
        "geo_accession",
        "umi_counts",
    ]


def test_process_refuses_tables_the_series_matrix_does_not_describe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    swapped = {"iA2": rel.BY4741_CELLS["iA2"], "iA1": rel.BY4741_CELLS["iA1"]}
    root = rel.install(
        tmp_path, monkeypatch, **{n.BY4741_TABLE_NAME: rel.table_text(swapped)}
    )
    with pytest.raises(n.ReleaseShapeError, match="samples in order"):
        _build(root)


def test_process_refuses_a_raw_file_that_is_not_the_pinned_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.data.experiment_dataset import (
        RawSha256MismatchError,
        verify_raw_files,
    )

    # the module-scoped recorder stands in for the byte check; this test restores it
    monkeypatch.setattr(n, "verify_raw_files", verify_raw_files)
    root = rel.install(tmp_path, monkeypatch)
    rel.write_gz(root / "raw" / n.YJM789_TABLE_NAME, rel.table_text({"iB1": ["0"] * 5}))
    with pytest.raises(RawSha256MismatchError, match=n.YJM789_TABLE_NAME):
        _build(root)
    assert not (root / "processed" / "lmdb").exists()


def test_the_dataset_builds_only_in_process_and_declares_no_gene_perturbation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _build(rel.install(tmp_path, monkeypatch))
    with pytest.raises(NotImplementedError, match="builds its records in"):
        dataset.create_experiment()
    assert dataset.raw_file_names == list(n.RAW_FILES)
    assert dataset.has_gene_perturbations is False
    assert dataset.experiment_class is SingleCellNormalizedExpressionExperiment
    assert dataset.reference_class is SingleCellNormalizedExpressionExperimentReference
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame


def test_verify_build_hands_the_store_to_the_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.verification import runners

    calls: list[tuple[str, str, str | None]] = []

    def fake(name: str, data_root: str, abs_root: str | None = None) -> str:
        calls.append((name, data_root, abs_root))
        return "report"

    monkeypatch.setattr(
        runners, "verify_single_cell_normalized_expression_dataset", fake
    )
    assert n.verify_build("/store", data_root="/data") == "report"
    assert calls == [("single_cell_expression_nadal_ribelles2019", "/data", "/store")]


def test_download_links_the_mirror_files_and_main_prints_the_first_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from torchcell.literature.manifest import ArtifactRecord, Manifest

    data_root = tmp_path / "data"
    mirror = data_root / n.RAW_DIR_REL
    pins = rel.write_raw(mirror / "data")
    for name, sha in pins.items():
        monkeypatch.setitem(n.RAW_FILES, name, sha)
    records = [
        ArtifactRecord(path=relpath, role="raw_data", bytes=1, sha256=pins[name])
        for name, relpath in n.RAW_RELPATHS.items()
    ]
    (mirror / "manifest.json").write_text(
        Manifest(citation_key=n.CITATION_KEY, files=records).model_dump_json()
    )
    monkeypatch.setattr(n, "_data_root", lambda: str(data_root))
    assert n.raw_mirror_dir() == mirror
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        n.manifest_sha256(n.load_manifest(), "data/absent.gz")

    n.main()
    out = capsys.readouterr().out.splitlines()
    start = out.index("len = 3")
    assert out[start + 1] == "cell iA1: 4 feature names"
    assert '"strain": "BY4741"' in out[start + 2]
    assert len(out) == start + 3
    linked = data_root / n.DATASET_ROOT_REL / "raw" / n.BY4741_TABLE_NAME
    assert linked.is_symlink()
    assert os.readlink(linked) == str(mirror / "data" / n.BY4741_TABLE_NAME)


# --------------------------------------------------------------------------- #
# The real mirror and a build from it (``--data``)
# --------------------------------------------------------------------------- #
def _data_root() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("DATA_ROOT", "")


_MIRROR = osp.join(_data_root(), n.RAW_DIR_REL)
_PAPER = osp.join(_data_root(), "torchcell-library", n.CITATION_KEY, n.PAPER_MD)


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_MIRROR, "manifest.json")),
    reason="Nadal-Ribelles 2019 raw mirror not on disk",
)
def test_the_raw_mirror_holds_the_pinned_release() -> None:
    manifest = n.load_manifest(_data_root())
    for name, relpath in n.RAW_RELPATHS.items():
        assert n.manifest_sha256(manifest, relpath) == n.RAW_FILES[name]
        digest = hashlib.sha256(Path(_MIRROR, relpath).read_bytes()).hexdigest()
        assert digest == n.RAW_FILES[name]
    mirror = Path(_MIRROR, "data")
    tables = {
        strain: n.read_expression_table(mirror / name)
        for strain, name in n.STRAIN_TABLES.items()
    }
    samples = n.check_release(tables, n.read_geo_samples(mirror / n.SERIES_MATRIX_NAME))
    by4741, yjm789 = tables["BY4741"], tables["YJM789"]
    assert {s: len(t.cell_ids) for s, t in tables.items()} == n.N_CELLS
    assert len(by4741.feature_names) == len(yjm789.feature_names) == 7272
    assert (
        sum(len(t.cell_ids) * len(t.feature_names) for t in tables.values())
        == n.N_RELEASED_VALUES
    )
    positions = n.row_positions(by4741.feature_names)
    assert len(positions) == n.N_DISTINCT_FEATURE_NAMES
    repeated = {name: rows for name, rows in positions.items() if len(rows) > 1}
    assert len(repeated) == n.N_REPEATED_FEATURE_NAMES
    assert all(len(rows) == 2 for rows in repeated.values())
    assert repeated["YAL054C"] == [9, 10]
    assert sum("," in name for name in by4741.feature_names) == n.N_MULTI_ORF_ROWS
    assert (by4741.feature_names[0], by4741.common_names[1]) == ("SUT432", "SEO1")
    assert by4741.feature_names[-1] == "YIR036W-A, YIR037W"
    assert by4741.common_names[-1] == "YIR036W-A, HYR1"
    assert (by4741.cell_ids[0], by4741.cell_ids[-1]) == ("iH12", "iI93")
    assert (yjm789.cell_ids[0], yjm789.cell_ids[-1]) == ("iE4", "iE95")
    assert (samples["iH12"].accession, samples["iE95"].accession) == (
        "GSM3465697",
        "GSM3465871",
    )
    # the paper's own statistic, reproduced on the BY4741 table
    assert (
        sum(all(column[row] == 0.0 for column in by4741.values) for row in range(7272))
        == n.PAPER_UNDETECTED_ROWS_BY4741
    )
    assert max(
        n.lattice_deviation(column) for t in tables.values() for column in t.values
    ) == pytest.approx(5.4569682106375694e-12, abs=1e-15)
    matrix = n.series_matrix_text(mirror / n.SERIES_MATRIX_NAME)
    assert all(quote in matrix for quote in n.GEO_QUOTES)


@pytest.mark.data
@pytest.mark.skipif(not osp.isfile(_PAPER), reason="paper OCR not in the library")
def test_every_quote_is_verbatim_in_the_pinned_paper() -> None:
    from torchcell.verification.sourced import audit_sourced_value

    assert hashlib.sha256(Path(_PAPER).read_bytes()).hexdigest() == n.PAPER_MD_SHA256
    library = osp.join(_data_root(), "torchcell-library")
    for key, value in n.SOURCED_VALUES.items():
        assert audit_sourced_value(value, library).passed, key


@pytest.mark.data
@pytest.mark.skipif(
    not osp.isfile(osp.join(_MIRROR, "manifest.json")),
    reason="Nadal-Ribelles 2019 raw mirror not on disk",
)
def test_a_build_from_the_mirror_stores_every_released_value(tmp_path: Path) -> None:
    dataset = _build(tmp_path / "store")
    assert len(dataset) == 175
    first = dataset[0]["experiment"]["phenotype"]
    assert first["cell_ids"] == ["iH12"]
    assert len(first["normalized_expression"]) == 7247
    assert sum(len(v) for v in first["normalized_expression"].values()) == 7272
    assert first["normalized_expression"]["YGR192C"] == [324.300289687511]
    assert first["normalized_expression"]["YIR036W-A, YIR037W"] == [3.31482408539194]
    assert first["normalized_expression"]["YAL067C"] == [0.0]
    by4741_last = dataset[126]
    assert by4741_last["experiment"]["phenotype"]["cell_ids"] == ["iI93"]
    assert by4741_last["experiment"]["phenotype"]["normalized_expression"][
        "YAL054C"
    ] == [1.29824588580269, 0.0]
    assert by4741_last["reference"]["genome_reference"]["strain"] == "BY4741"
    assert by4741_last["reference"]["phenotype_reference"]["n_cells"] == 127
    yjm_first, yjm_last = dataset[127], dataset[174]
    assert yjm_first["experiment"]["phenotype"]["cell_ids"] == ["iE4"]
    expression = yjm_first["experiment"]["phenotype"]["normalized_expression"]
    assert expression["YGR192C"] == [190.715206429637]
    assert expression["YKR097W"] == [8.29196549694075, 0.0]
    assert expression["YDR009W"] == [1.50763009035286]
    assert yjm_last["experiment"]["phenotype"]["cell_ids"] == ["iE95"]
    assert yjm_last["experiment"]["phenotype"]["normalized_expression"]["YKR097W"] == [
        29.9638623014719,
        0.0,
    ]
    assert yjm_last["reference"]["genome_reference"]["strain"] == "YJM789"
    assert yjm_last["reference"]["phenotype_reference"]["n_cells"] == 48
    ledger = json.loads(
        (tmp_path / "store" / "preprocess" / "release_ledger.json").read_text()
    )
    assert ledger["n_values_released"] == ledger["n_values_stored"] == 1272600
    assert (ledger["n_records"], ledger["n_references"]) == (175, 2)
    assert ledger["n_cells_released"] == {"BY4741": 127, "YJM789": 48}
    assert ledger["n_cells_not_released"] == 110
    assert ledger["n_undetected_rows"] == {"BY4741": 252, "YJM789": 617}
    assert len(ledger["repeated_feature_names"]) == 25
    report = n.verify_build(str(tmp_path / "store"), _data_root())
    assert report.passed
    assert [r.name for r in report.open_findings] == ["gene_containment_sgd"]
    assert {r.name: r.passed for r in report.gate_results if r.level == 2} == {
        "value_fidelity": True,
        "released_values": True,
        "cell_unit_lattice": True,
    }
