# tests/torchcell/datasets/scerevisiae/test_urbonaite2021.py
# [[tests.torchcell.datasets.scerevisiae.test_urbonaite2021]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_urbonaite2021.py
"""Urbonaite 2021 loader: every reader and refusal on a miniature release, the full
build on it, and (``data``-marked) the real mirror and a build from it.

The miniature (``_urbonaite2021_release.py``) has five features and six cells over the
four samples, so every expected number below is countable by hand from that module.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from tests.torchcell.datasets.scerevisiae import _urbonaite2021_release as rel
from torchcell.datamodels.media import SC
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    DropSeqExpressionExperiment,
    DropSeqExpressionExperimentReference,
    EndpointRule,
    EukaryoticStrainBackground,
    MatingType,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae import urbonaite2021 as u
from torchcell.sequence.genome.registry import SGD_S288C_R64
from torchcell.verification.sourced import ProvenanceGapReason

DMSO_KEY = "IAZDPXIOMUYVGZ-UHFFFAOYSA-N"
GUANINE_KEY = "UYTPUPDQBNUYGX-UHFFFAOYSA-N"
MPA_KEY = "HPNSFSBZBAHARI-RUDMXATFSA-N"


def _gz(path: Path, lines: list[str]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- #
# Pins and constants
# --------------------------------------------------------------------------- #
def test_the_release_pins_are_the_four_geo_files() -> None:
    assert u.CITATION_KEY == "urbonaiteYeastoptimizedSinglecellTranscriptomics2021"
    assert u.PAPER_DOI == "10.1038/s42003-021-02320-w"
    assert u.RAW_FILES == {
        "GSE165686_yeastdropseq_dge.mtx.gz": (
            "a7c9239d84d148d165b43291fe314ccb964ce582c067f184930043551f3a41e8"
        ),
        "GSE165686_features.tsv.gz": (
            "6ddd640200d0959b05d6d4553152a1b0f193beeb535e05a77ff520616fcbf2e3"
        ),
        "GSE165686_barcodes.tsv.gz": (
            "f9a803cf5b6429d9faac9ae3f4d030b65385f705781688725d49d6bc580d433b"
        ),
        "GSE165686_metadata.tsv.gz": (
            "fe7b911210e3b6ccc6be78f54aaac90fbd5174a2c1a25069a962a5cbf1eebf5b"
        ),
    }
    assert u.RAW_RELPATHS == {name: f"data/{name}" for name in u.RAW_FILES}
    assert (
        u.PAPER_CELLS,
        u.N_RELEASED_FEATURES,
        u.N_NONZERO_ENTRIES,
        u.N_RELEASED_UMIS,
    ) == (844, 4777, 460503, 910561)
    assert u.PAPER_CELLS_PER_SAMPLE == {
        "DMSO": 233,
        "Guanine": 258,
        "MPA": 85,
        "Guanine_MPA": 268,
    }
    assert sum(u.PAPER_CELLS_PER_SAMPLE.values()) == u.PAPER_CELLS
    assert len(set(u.PAPER_QUOTES)) == len(u.PAPER_QUOTES) == 13


# --------------------------------------------------------------------------- #
# Small readers
# --------------------------------------------------------------------------- #
def test_read_indexed_list_returns_the_values_in_row_order(tmp_path: Path) -> None:
    path = _gz(tmp_path / "f.tsv.gz", rel.indexed_lines(rel.FEATURES))
    assert u.read_indexed_list(path, 5) == [
        "LSR1",
        "YAL001C",
        "YGR192C",
        "tP(UGG)H",
        "YLR110C",
    ]


@pytest.mark.parametrize(
    ("lines", "expected", "message"),
    [
        (["x", "1\tA"], 1, "header 'x' is not"),
        (["\tx", "2\tA"], 1, "row 1 is indexed '2'"),
        (["\tx", "1\tA", "2\tA"], 2, "2 rows, 1 distinct, expected 2 distinct"),
        (["\tx", "1\tA", "2\tB"], 3, "2 rows, 2 distinct, expected 3 distinct"),
    ],
)
def test_read_indexed_list_refuses_a_malformed_table(
    tmp_path: Path, lines: list[str], expected: int, message: str
) -> None:
    path = _gz(tmp_path / "f.tsv.gz", lines)
    with pytest.raises(u.ReleaseShapeError, match=message):
        u.read_indexed_list(path, expected)


def test_read_metadata_keeps_every_cell_as_released(tmp_path: Path) -> None:
    path = _gz(tmp_path / "m.tsv.gz", rel.metadata_lines())
    frame = u.read_metadata(path, rel.BARCODES)
    assert list(frame.columns) == ["barcode", *u.METADATA_COLUMNS[1:]]
    assert frame["sample"].tolist() == rel.SAMPLES
    assert frame.iloc[5].tolist() == [
        "TTGTTCCCCGGT",
        "Guanine_MPA",
        "MG.3",
        "2",
        "5.5",
        "-1.25",
        "0.1",
        "2.0",
        "-3.0",
    ]


def test_read_metadata_refuses_a_header_an_order_or_a_sample_it_does_not_know(
    tmp_path: Path,
) -> None:
    lines = rel.metadata_lines()
    with pytest.raises(u.ReleaseShapeError, match="is not the pinned one"):
        u.read_metadata(
            _gz(tmp_path / "a.gz", [lines[0] + "\textra", *lines[1:]]), rel.BARCODES
        )
    with pytest.raises(u.ReleaseShapeError, match="not the barcode list, in order"):
        u.read_metadata(
            _gz(tmp_path / "b.gz", [lines[0], lines[2], lines[1], *lines[3:]]),
            rel.BARCODES,
        )
    renamed = lines[3].replace("Guanine\t", "Adenine\t")
    with pytest.raises(u.ReleaseShapeError, match=r"samples \['Adenine'\]"):
        u.read_metadata(
            _gz(tmp_path / "c.gz", [*lines[:3], renamed, *lines[4:]]), rel.BARCODES
        )


def test_read_matrix_returns_each_cells_counts_by_feature_row(tmp_path: Path) -> None:
    path = _gz(tmp_path / "m.mtx.gz", rel.matrix_lines())
    assert u.read_matrix(path, 5, 6) == [
        {0: 1, 2: 5, 4: 2},
        {1: 3, 2: 1, 3: 1},
        {2: 2},
        {1: 1, 3: 4},
        {0: 2, 1: 2, 2: 2, 4: 1},
        {2: 3, 3: 1},
    ]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda x: ["%%MatrixMarket matrix array real general", *x[1:]], "banner"),
        (lambda x: [x[0], "5 7 15", *x[2:]], "5 x 7, the lists give 5 x 6"),
        (lambda x: x[:-1], "14 entries, header 15"),
        (lambda x: [*x[:2], "6 1 1", *x[3:]], "'6 1 1' is out of range"),
        (lambda x: [*x[:2], "1 1 0", *x[3:]], "'1 1 0' is not a positive count"),
        (lambda x: [*x[:3], x[2], *x[4:]], "repeats a cell"),
    ],
    ids=["banner", "size", "entry-count", "range", "zero", "repeat"],
)
def test_read_matrix_refuses_a_malformed_file(
    tmp_path: Path, edit: Any, message: str
) -> None:
    path = _gz(tmp_path / "m.mtx.gz", edit(rel.matrix_lines()))
    with pytest.raises(u.ReleaseShapeError, match=message):
        u.read_matrix(path, 5, 6)


def test_read_matrix_skips_comment_lines(tmp_path: Path) -> None:
    lines = rel.matrix_lines()
    path = _gz(tmp_path / "m.mtx.gz", [lines[0], "% a comment", *lines[1:]])
    assert u.read_matrix(path, 5, 6)[2] == {2: 2}


# --------------------------------------------------------------------------- #
# read_release
# --------------------------------------------------------------------------- #
def test_read_release_reads_and_cross_checks_the_four_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    release = u.read_release(root / "raw")
    assert release.features == rel.FEATURES
    assert release.barcodes == rel.BARCODES
    assert release.samples == rel.SAMPLES
    assert release.universe_sha256 == rel.UNIVERSE_SHA256
    assert [release.cell_total(i) for i in range(6)] == rel.TOTALS
    assert release.columns_of("Guanine_MPA") == [4, 5]
    assert release.columns_of("DMSO") == [0, 1]


@pytest.mark.parametrize(
    ("constant", "value", "message"),
    [
        (
            "PAPER_CELLS_PER_SAMPLE",
            {"DMSO": 3, "Guanine": 1, "MPA": 1, "Guanine_MPA": 1},
            "cells per sample",
        ),
        ("N_NONZERO_ENTRIES", 16, "15 entries and 31 UMIs, pinned 16 and 31"),
        ("N_RELEASED_UMIS", 30, "15 entries and 31 UMIs, pinned 15 and 30"),
        ("FEATURE_UNIVERSE_SHA256", "0" * 64, "not the pinned universe"),
        (
            "PAPER_MEAN_UMIS_PER_CELL",
            {"DMSO": 6.51},
            "DMSO: mean UMIs per cell 6.50, the paper states 6.51",
        ),
        (
            "PAPER_MEAN_FEATURES_PER_CELL",
            {"MPA": 3},
            "MPA: mean features per cell 2.00, the paper states 3",
        ),
    ],
)
def test_read_release_refuses_a_release_off_its_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    constant: str,
    value: Any,
    message: str,
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    monkeypatch.setattr(u, constant, value)
    with pytest.raises(u.ReleaseShapeError, match=message):
        u.read_release(root / "raw")


def test_read_release_refuses_a_cell_with_no_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    cells = [*rel.CELLS[:2], (*rel.CELLS[2][:3], {}), *rel.CELLS[3:]]
    _gz(root / "raw" / u.MATRIX_NAME, rel.matrix_lines(cells))
    monkeypatch.setattr(u, "N_NONZERO_ENTRIES", 14)
    monkeypatch.setattr(u, "N_RELEASED_UMIS", 29)
    with pytest.raises(u.ReleaseShapeError, match="a released cell holds no count"):
        u.read_release(root / "raw")


# --------------------------------------------------------------------------- #
# Conditions, background and medium
# --------------------------------------------------------------------------- #
def test_the_four_conditions_are_the_methods_compounds_at_ten_micromolar() -> None:
    assert {s: c.compounds for s, c in u.CONDITIONS.items()} == {
        "DMSO": ("DMSO",),
        "MPA": ("DMSO", "mycophenolic acid"),
        "Guanine_MPA": ("DMSO", "guanine", "mycophenolic acid"),
        "Guanine": ("guanine",),
    }
    assert {s: (c.numeral, c.paper_abbreviation) for s, c in u.CONDITIONS.items()} == {
        "DMSO": ("i", "D"),
        "MPA": ("ii", "M"),
        "Guanine_MPA": ("iii", "MG"),
        "Guanine": ("iv", "G"),
    }
    assert set(u.CONDITIONS) == set(u.PAPER_CELLS_PER_SAMPLE)
    keys = {}
    for sample, spec in u.CONDITIONS.items():
        environment = u.condition_environment(spec)
        compounds = [
            p
            for p in environment.perturbations
            if isinstance(p, SmallMoleculePerturbation)
        ]
        assert len(compounds) == len(environment.perturbations) == len(spec.compounds)
        assert all(
            p.concentration.value == 10.0
            and p.concentration.unit is ConcentrationUnit.micromolar
            and p.solvent is None
            for p in compounds
        )
        keys[sample] = [p.compound.inchikey for p in compounds]
    assert keys == {
        "DMSO": [DMSO_KEY],
        "MPA": [DMSO_KEY, MPA_KEY],
        "Guanine_MPA": [DMSO_KEY, GUANINE_KEY, MPA_KEY],
        "Guanine": [GUANINE_KEY],
    }


def test_the_culture_states_what_the_methods_state_and_gaps_the_rest() -> None:
    environment = u.condition_environment(u.CONDITIONS["MPA"])
    assert environment.duration_hours == 18.0
    assert environment.temperature is None
    assert environment.aerobicity is None
    assert environment.pre_culture is None
    assert environment.auxotroph_supplements == []
    assert environment.culture_format is not None
    assert environment.culture_format.working_volume_ul == 10_000.0
    assert environment.culture_format.vessel is None
    assert environment.culture_format.endpoint is EndpointRule.fixed_duration
    assert [
        (gap.field, gap.reason, gap.looked_in.sha256 if gap.looked_in else None)
        for gap in environment.provenance_gaps
    ] == [
        (field, ProvenanceGapReason.not_reported_by_primary, u.PAPER_MD_SHA256)
        for field in ("temperature", "aerobicity", "pre_culture")
    ]
    assert (
        environment.perturbations[1].description
        == "10 uM mycophenolic acid in the growth medium (condition ii)"
    )


def test_the_medium_is_the_papers_token_on_the_library_sc_composition() -> None:
    medium = u.culture_medium()
    assert medium.name == "CSM minimal media containing 2% glucose"
    assert (medium.state, medium.is_synthetic, medium.base_medium) == (
        "liquid",
        True,
        "SC",
    )
    assert medium.components == SC.components
    assert medium.provenance[:-1] == SC.provenance
    stated = medium.provenance[-1]
    assert stated.quote == u.BACKGROUND_QUOTE
    assert (stated.provenance.citation_key, stated.provenance.sha256) == (
        u.CITATION_KEY,
        u.PAPER_MD_SHA256,
    )
    assert SC.name != medium.name


def test_the_background_is_haploid_mata_by4741_on_the_s288c_pin() -> None:
    genome = u.reference_genome()
    assert (genome.strain, genome.ploidy, genome.assembly_set) == (
        "BY4741",
        "haploid",
        SGD_S288C_R64,
    )
    background = genome.background
    assert isinstance(background, EukaryoticStrainBackground)
    assert background.mating_type is MatingType.a
    assert [a.allele_name for a in background.alleles] == [
        "his3Δ1",
        "leu2Δ0",
        "met15Δ0",
        "ura3Δ0",
    ]
    assert background.provenance_gaps == []
    assert all(
        a.provenance is not None and a.provenance[0].quote == u.BACKGROUND_QUOTE
        for a in background.alleles
    )
    assert u.wild_type_genotype().perturbations == []


# --------------------------------------------------------------------------- #
# Phenotypes
# --------------------------------------------------------------------------- #
def test_cells_phenotype_is_one_cell_or_a_samples_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = rel.install(tmp_path, monkeypatch)
    release = u.read_release(root / "raw")
    cell = u.cells_phenotype(release, [4])
    assert dict(cell.dropseq_umi_count) == {
        "LSR1": 2,
        "YAL001C": 2,
        "YGR192C": 2,
        "YLR110C": 1,
    }
    assert (cell.total_umis, cell.n_features, cell.n_cells) == (7, 5, 1)
    assert cell.feature_universe_sha256 == rel.UNIVERSE_SHA256
    assert (cell.cell_barcodes, cell.cell_libraries, cell.cell_total_umis) == (
        ["GGGGGATTATGA"],
        ["Guanine_MPA"],
        [7],
    )
    assert cell.library_cell_counts == {"Guanine_MPA": 1}
    assert cell.measurement_type == u.MEASUREMENT_TYPE == "dropseq_umi_count"
    assert cell.provenance_gaps == []
    pooled = u.cells_phenotype(release, [0, 1])
    assert dict(pooled.dropseq_umi_count) == rel.REFERENCE_COUNTS
    assert (pooled.total_umis, pooled.n_cells) == (13, 2)
    assert pooled.cell_barcodes == ["AAAAGATTATGA", "AAACAAAGAGGA"]
    assert pooled.cell_total_umis == [8, 5]
    assert pooled.library_cell_counts == {"DMSO": 2}


# --------------------------------------------------------------------------- #
# The build on the miniature
# --------------------------------------------------------------------------- #
@pytest.fixture
def built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> u.DrugTreatmentDropSeqUrbonaite2021Dataset:
    root = rel.install(tmp_path, monkeypatch)
    return u.DrugTreatmentDropSeqUrbonaite2021Dataset(root=str(root))


def test_the_build_stores_one_record_per_released_cell(
    built: u.DrugTreatmentDropSeqUrbonaite2021Dataset,
) -> None:
    assert len(built) == 6
    assert built.experiment_class is DropSeqExpressionExperiment
    assert built.reference_class is DropSeqExpressionExperimentReference
    assert built.has_gene_perturbations is False
    assert built.raw_file_names == list(u.RAW_FILES)
    records = [built[i] for i in range(6)]
    for record in records:
        DropSeqExpressionExperiment.model_validate(dict(record["experiment"]))
        DropSeqExpressionExperimentReference.model_validate(dict(record["reference"]))
    phenotypes = [r["experiment"]["phenotype"] for r in records]
    assert [p["cell_barcodes"] for p in phenotypes] == [[b] for b in rel.BARCODES]
    assert [p["cell_libraries"] for p in phenotypes] == [[s] for s in rel.SAMPLES]
    assert [p["total_umis"] for p in phenotypes] == rel.TOTALS
    assert [dict(p["dropseq_umi_count"]) for p in phenotypes] == [
        dict(sorted(cell[3].items())) for cell in rel.CELLS
    ]
    assert {p["n_cells"] for p in phenotypes} == {1}
    assert {(p["n_features"], p["feature_universe_sha256"]) for p in phenotypes} == {
        (5, rel.UNIVERSE_SHA256)
    }
    assert [r["experiment"]["genotype"]["perturbations"] for r in records] == [[]] * 6
    assert [
        [p["compound"]["name"] for p in r["experiment"]["environment"]["perturbations"]]
        for r in records
    ] == [
        ["dimethyl sulfoxide"],
        ["dimethyl sulfoxide"],
        ["guanine"],
        ["dimethyl sulfoxide", "mycophenolic acid"],
        ["dimethyl sulfoxide", "guanine", "mycophenolic acid"],
        ["dimethyl sulfoxide", "guanine", "mycophenolic acid"],
    ]
    assert {r["publication"]["doi"] for r in records} == {u.PAPER_DOI}
    assert {r["experiment"]["dataset_name"] for r in records} == {
        "DrugTreatmentDropSeqUrbonaite2021Dataset"
    }


def test_the_one_reference_is_the_dmso_cells_summed_in_the_dmso_culture(
    built: u.DrugTreatmentDropSeqUrbonaite2021Dataset,
) -> None:
    index = built.experiment_reference_index
    assert index is not None and len(index) == 1
    assert sorted(int(i) for i in index[0].member_indices) == [0, 1, 2, 3, 4, 5]
    reference = built[3]["reference"]
    phenotype = reference["phenotype_reference"]
    assert dict(phenotype["dropseq_umi_count"]) == rel.REFERENCE_COUNTS
    assert (phenotype["total_umis"], phenotype["n_cells"]) == (13, 2)
    assert phenotype["cell_barcodes"] == ["AAAAGATTATGA", "AAACAAAGAGGA"]
    assert [
        p["compound"]["name"]
        for p in reference["environment_reference"]["perturbations"]
    ] == ["dimethyl sulfoxide"]
    assert reference["genome_reference"]["strain"] == "BY4741"
    assert reference["genome_reference"]["background"]["mating_type"] == MatingType.a


def test_the_build_writes_the_ledger_and_the_per_cell_table(
    built: u.DrugTreatmentDropSeqUrbonaite2021Dataset,
) -> None:
    ledger = json.loads(
        (Path(built.preprocess_dir) / "release_ledger.json").read_text()
    )
    assert ledger == {
        "matrix_sha256": u.MATRIX_SHA256,
        "n_cells_released": 6,
        "n_cells_stored": 6,
        "paper_cells": 6,
        "n_features_released": 5,
        "n_nonzero_entries_released": 15,
        "n_nonzero_entries_stored": 15,
        "n_umis_released": 31,
        "n_umis_stored": 31,
        "n_records": 6,
        "n_references": 1,
        "n_reference_cells": 2,
        "cells_per_sample": {"DMSO": 2, "Guanine": 1, "MPA": 1, "Guanine_MPA": 2},
        "umis_per_sample": {"DMSO": 13, "MPA": 5, "Guanine_MPA": 11, "Guanine": 2},
        "conserved_doublets_in_paper": 12,
        "metadata_columns_not_in_records": [
            "sc3_8_clusters",
            "sc3_4_clusters",
            "PC_1",
            "PC_2",
            "PC_3",
            "UMAP_1",
            "UMAP_2",
        ],
        "refused": {},
    }
    table = pd.read_csv(Path(built.preprocess_dir) / "data.csv", dtype=str)
    assert list(table.columns) == [
        "barcode",
        "sample",
        "total_umis",
        "n_detected_features",
        *u.ANALYSIS_COLUMNS,
    ]
    assert table["barcode"].tolist() == rel.BARCODES
    assert table["n_detected_features"].tolist() == ["3", "3", "1", "2", "4", "2"]
    assert table["sc3_8_clusters"].tolist() == [c[2] for c in rel.CELLS]
    assert table["PC_2"].tolist() == ["-1.25"] * 6


def test_create_experiment_is_not_the_build_path(
    built: u.DrugTreatmentDropSeqUrbonaite2021Dataset,
) -> None:
    with pytest.raises(NotImplementedError, match="builds its records in process"):
        built.create_experiment()
    frame = pd.DataFrame({"a": [1]})
    assert built.preprocess_raw(frame) is frame


def _ledger(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "matrix_sha256": "a" * 64,
        "n_cells_released": 6,
        "n_cells_stored": 6,
        "paper_cells": 6,
        "n_features_released": 5,
        "n_nonzero_entries_released": 15,
        "n_nonzero_entries_stored": 15,
        "n_umis_released": 31,
        "n_umis_stored": 31,
        "n_records": 6,
        "n_references": 1,
        "n_reference_cells": 2,
        "cells_per_sample": {"DMSO": 2},
        "umis_per_sample": {"DMSO": 13},
        "conserved_doublets_in_paper": 12,
        "metadata_columns_not_in_records": [],
        "refused": {},
    }
    fields.update(overrides)
    return fields


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_cells_stored": 5, "n_records": 5}, "stored \\+ refused cells"),
        ({"paper_cells": 7}, "cell count is not the paper's"),
        ({"n_records": 5}, "a record is one cell"),
        ({"n_umis_stored": 30}, "stored UMIs must equal released UMIs"),
        ({"n_nonzero_entries_stored": 14}, "stored nonzero entries"),
    ],
)
def test_the_ledger_refuses_an_unaccounted_release(
    overrides: dict[str, Any], message: str
) -> None:
    assert u.ReleaseLedger(**_ledger()).n_records == 6
    with pytest.raises(ValidationError, match=message):
        u.ReleaseLedger(**_ledger(**overrides))


# --------------------------------------------------------------------------- #
# Raw mirror plumbing
# --------------------------------------------------------------------------- #
def test_download_links_the_mirror_files_after_the_manifest_agrees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    data_root = tmp_path / "dr"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    mirror = u.raw_mirror_dir(str(data_root))
    assert mirror == data_root / "torchcell-raw" / u.CITATION_KEY
    pins = rel.write_raw(mirror / "data")
    for name, sha in pins.items():
        monkeypatch.setitem(u.RAW_FILES, name, sha)
    (mirror / "manifest.json").write_text(
        json.dumps(
            {
                "citation_key": u.CITATION_KEY,
                "files": [
                    {
                        "path": f"data/{name}",
                        "role": "raw_data",
                        "bytes": (mirror / "data" / name).stat().st_size,
                        "sha256": sha,
                    }
                    for name, sha in pins.items()
                ],
            }
        )
    )
    manifest = u.load_manifest(str(data_root))
    assert u.manifest_sha256(manifest, u.MATRIX_REL) == pins[u.MATRIX_NAME]
    with pytest.raises(KeyError, match="data/absent.gz is not in the raw-mirror"):
        u.manifest_sha256(manifest, "data/absent.gz")
    dataset = u.DrugTreatmentDropSeqUrbonaite2021Dataset.__new__(
        u.DrugTreatmentDropSeqUrbonaite2021Dataset
    )
    dataset.root = str(tmp_path / "build")
    dataset.download()
    linked = sorted(p.name for p in (tmp_path / "build" / "raw").iterdir())
    assert linked == sorted(u.RAW_FILES)
    assert all(
        os.path.realpath(tmp_path / "build" / "raw" / name)
        == str(mirror / "data" / name)
        for name in u.RAW_FILES
    )


# --------------------------------------------------------------------------- #
# The real mirror (``--data``)
# --------------------------------------------------------------------------- #
def _data_root() -> Path:
    from dotenv import load_dotenv

    load_dotenv()
    return Path(os.environ["DATA_ROOT"])


@pytest.mark.data
def test_every_quote_is_verbatim_in_the_pinned_paper() -> None:
    paper = _data_root() / "torchcell-library" / u.CITATION_KEY / u.PAPER_MD
    assert hashlib.sha256(paper.read_bytes()).hexdigest() == u.PAPER_MD_SHA256
    text = paper.read_text(encoding="utf-8")
    assert [q for q in u.PAPER_QUOTES if q not in text] == []


@pytest.mark.data
def test_the_real_mirror_holds_the_pinned_bytes_and_manifest() -> None:
    data_root = _data_root()
    manifest = u.load_manifest(str(data_root))
    for name, relpath in u.RAW_RELPATHS.items():
        path = u.raw_mirror_dir(str(data_root)) / relpath
        assert hashlib.sha256(path.read_bytes()).hexdigest() == u.RAW_FILES[name]
        assert u.manifest_sha256(manifest, relpath) == u.RAW_FILES[name]


@pytest.mark.data
def test_the_real_release_gives_the_papers_numbers_and_named_cells() -> None:
    release = u.read_release(u.raw_mirror_dir(str(_data_root())) / "data")
    assert (len(release.features), len(release.barcodes)) == (4777, 844)
    assert release.universe_sha256 == u.FEATURE_UNIVERSE_SHA256
    assert sum(len(c) for c in release.cells) == 460503
    assert sum(release.cell_total(i) for i in range(844)) == 910561
    assert {s: len(release.columns_of(s)) for s in u.CONDITIONS} == {
        "DMSO": 233,
        "MPA": 85,
        "Guanine_MPA": 268,
        "Guanine": 258,
    }
    assert {
        s: sum(release.cell_total(i) for i in release.columns_of(s))
        for s in u.CONDITIONS
    } == {"DMSO": 311199, "MPA": 102788, "Guanine_MPA": 279806, "Guanine": 216768}
    # the release orders the samples DMSO, Guanine, MPA, Guanine_MPA
    assert [release.samples[i] for i in (0, 232, 233, 490, 491, 575, 576, 843)] == [
        "DMSO",
        "DMSO",
        "Guanine",
        "Guanine",
        "MPA",
        "MPA",
        "Guanine_MPA",
        "Guanine_MPA",
    ]
    assert release.features[:4] == ["LSR1", "RDN5-1", "RUF20", "TLC1"]
    assert release.features[-2:] == ["tP(UGG)H", "tS(AGA)G"]

    first = u.cells_phenotype(release, [0])
    assert first.cell_barcodes == ["AAAAGATTATGA"]
    assert first.cell_libraries == ["DMSO"]
    assert (first.total_umis, len(first.dropseq_umi_count)) == (2643, 1012)
    assert {
        k: first.dropseq_umi_count[k] for k in ("YGR192C", "YLR110C", "YHR174W")
    } == {"YGR192C": 84, "YLR110C": 45, "YHR174W": 41}
    assert first.dropseq_umi_count["TLC1"] == 1
    assert "LSR1" not in first.dropseq_umi_count

    second = u.cells_phenotype(release, [1])
    assert (second.cell_barcodes, second.total_umis, len(second.dropseq_umi_count)) == (
        ["AAACAAAGAGGA"],
        538,
        369,
    )
    assert (
        second.dropseq_umi_count["YGR192C"],
        second.dropseq_umi_count["YMR251W-A"],
    ) == (15, 11)

    guanine = u.cells_phenotype(release, [233])
    assert (guanine.cell_barcodes, guanine.cell_libraries) == (
        ["AAACGCCGCCGG"],
        ["Guanine"],
    )
    assert (guanine.total_umis, len(guanine.dropseq_umi_count)) == (491, 297)
    assert (
        guanine.dropseq_umi_count["YFR032C-A"],
        guanine.dropseq_umi_count["YGR192C"],
    ) == (10, 8)

    last = u.cells_phenotype(release, [843])
    assert (last.cell_barcodes, last.cell_libraries) == (
        ["TTGTTCCCCGGT"],
        ["Guanine_MPA"],
    )
    assert (last.total_umis, len(last.dropseq_umi_count)) == (1217, 682)
    assert (last.dropseq_umi_count["YGR192C"], last.dropseq_umi_count["YJR104C"]) == (
        25,
        9,
    )

    reference = u.cells_phenotype(release, release.columns_of("DMSO"))
    assert (
        reference.n_cells,
        reference.total_umis,
        len(reference.dropseq_umi_count),
    ) == (233, 311199, 3500)
    assert {
        k: reference.dropseq_umi_count[k] for k in ("YGR192C", "YNL143C", "YLR109W")
    } == {"YGR192C": 6616, "YNL143C": 4571, "YLR109W": 4318}


@pytest.mark.data
def test_a_build_from_the_real_mirror_stores_all_844_cells(tmp_path: Path) -> None:
    _data_root()
    dataset = u.DrugTreatmentDropSeqUrbonaite2021Dataset(root=str(tmp_path / "store"))
    assert len(dataset) == 844
    index = dataset.experiment_reference_index
    assert index is not None and len(index) == 1
    ledger = json.loads(
        (Path(dataset.preprocess_dir) / "release_ledger.json").read_text()
    )
    assert (
        ledger["n_cells_released"],
        ledger["n_cells_stored"],
        ledger["n_records"],
        ledger["n_umis_stored"],
        ledger["n_nonzero_entries_stored"],
        ledger["refused"],
    ) == (844, 844, 844, 910561, 460503, {})
    first = dataset[0]["experiment"]
    assert first["phenotype"]["cell_barcodes"] == ["AAAAGATTATGA"]
    assert first["phenotype"]["total_umis"] == 2643
    assert first["phenotype"]["dropseq_umi_count"]["YGR192C"] == 84
    assert [p["compound"]["inchikey"] for p in first["environment"]["perturbations"]] == [
        DMSO_KEY
    ]  # fmt: skip
    last = dataset[843]["experiment"]
    assert last["phenotype"]["cell_barcodes"] == ["TTGTTCCCCGGT"]
    assert last["phenotype"]["total_umis"] == 1217
    assert [p["compound"]["inchikey"] for p in last["environment"]["perturbations"]] == [
        DMSO_KEY,
        GUANINE_KEY,
        MPA_KEY,
    ]  # fmt: skip
    assert dataset[843]["reference"]["phenotype_reference"]["n_cells"] == 233
