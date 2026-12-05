# tests/torchcell/datasets/scerevisiae/test_renganaath2020
# [[tests.torchcell.datasets.scerevisiae.test_renganaath2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_renganaath2020
"""Renganaath 2020 MPRA loader on a synthetic release, plus the real release when mounted.

The synthetic release has the real one's shape: a count workbook with a ``TSS`` and an
``Upstream`` sheet, ``DNA_<sample>`` and ``RNA_<sample>`` columns, one DNA column per
sheet left empty, a zero count, and a design table listing one oligo the count
workbook never mentions. The count workbook is written with openpyxl under the
release's ``.xls`` name; pandas sniffs the zip container and reads it, so no ``.xls``
writer is needed. The last test reads the pinned release itself and is skipped where
the raw mirror is not mounted.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    Phenotype,
    PooledBarcodeMpraExperiment,
    PooledBarcodeMpraExperimentReference,
    PooledBarcodeMpraPhenotype,
    PooledSortSeqExpressionPhenotype,
    PromoterActivityPhenotype,
)
from torchcell.datasets.scerevisiae import renganaath2020 as r
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

# --------------------------------------------------------------------------- #
# Synthetic release
# --------------------------------------------------------------------------- #
SEQUENCES = {
    "firstTileUTR_00001": "GGCGCGCCACGTACGTAA",
    "firstTileUTR_00002": "GGCGCGCCACGTACGTAC",
    "singleVariantTiles_00001": "GGCGCGCCTTTTGGGGCC",
    "singleVariantTiles_00002": "ACCGATTTTTTTGGGGCA",
    "singleVariantTiles_00009": "GGCGCGCCAAAAAAAAAA",  # designed, never counted
}

TSS_COLUMNS = [
    "oligoID",
    "DNA_T_1",
    "DNA_T_2",
    "DNA_T_3",
    "RNA_T_1",
    "RNA_T_2",
    "RNA_T_3",
]
TSS_ROWS: list[list[object]] = [
    ["firstTileUTR_00001", 10, 0, None, 20, 0, 7],
    ["firstTileUTR_00002", 11, 5, None, 21, 9, 8],
]
UPSTREAM_COLUMNS = ["oligoID", "DNA_U_A", "DNA_U_B", "RNA_U_A", "RNA_U_B"]
UPSTREAM_ROWS: list[list[object]] = [
    ["singleVariantTiles_00001", 167.0, None, 113.0, 91.0],
    ["singleVariantTiles_00002", 136.0, None, 81.0, 122.0],
]
SHEETS = {"TSS": (TSS_COLUMNS, TSS_ROWS), "Upstream": (UPSTREAM_COLUMNS, UPSTREAM_ROWS)}

#: (library, oligo, sample, rna, dna) in release order: sheet, row, RNA column.
EXPECTED = [
    ("TSS", "firstTileUTR_00001", "T_1", 20, 10),
    ("TSS", "firstTileUTR_00001", "T_2", 0, 0),
    ("TSS", "firstTileUTR_00001", "T_3", 7, None),
    ("TSS", "firstTileUTR_00002", "T_1", 21, 11),
    ("TSS", "firstTileUTR_00002", "T_2", 9, 5),
    ("TSS", "firstTileUTR_00002", "T_3", 8, None),
    ("Upstream", "singleVariantTiles_00001", "U_A", 113, 167),
    ("Upstream", "singleVariantTiles_00001", "U_B", 91, None),
    ("Upstream", "singleVariantTiles_00002", "U_A", 81, 136),
    ("Upstream", "singleVariantTiles_00002", "U_B", 122, None),
]


def _write_counts(
    path: Path, sheets: dict[str, tuple[list[str], list[list[object]]]]
) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, (columns, rows) in sheets.items():
            pd.DataFrame(rows, columns=columns, dtype=object).to_excel(
                writer, sheet_name=name, index=False
            )


def _write_design(path: Path, sequences: dict[str, str]) -> None:
    table = pd.DataFrame(
        {
            "oligoID": list(sequences),
            "oligoBlock": ["block"] * len(sequences),
            "sequence": list(sequences.values()),
        }
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="oligoDesign", index=False)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def shape(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rebind the release's shape constants to the synthetic release."""
    monkeypatch.setattr(r, "LIBRARIES", {"TSS": (2, 3), "Upstream": (2, 2)})
    monkeypatch.setattr(r, "EXPECTED_DESIGN_ROWS", len(SEQUENCES))
    monkeypatch.setattr(r, "EXPECTED_RECORDS", len(EXPECTED))
    monkeypatch.setattr(r, "EXPECTED_EMPTY_DNA_RECORDS", 4)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: None) -> Path:
    """A DATA_ROOT holding the synthetic raw mirror, with the pins rebound."""
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    mirror = r.raw_mirror_dir(str(root))
    (mirror / "si").mkdir(parents=True)
    _write_counts(mirror / r.COUNTS_REL, SHEETS)
    _write_design(mirror / r.DESIGN_REL, SEQUENCES)
    monkeypatch.setattr(
        r,
        "RAW_FILES",
        {
            r.COUNTS_NAME: _sha(mirror / r.COUNTS_REL),
            r.DESIGN_NAME: _sha(mirror / r.DESIGN_REL),
        },
    )
    return root


@pytest.fixture
def dataset(data_root: Path) -> r.PooledBarcodeMpraRenganaath2020Dataset:
    """The built store over the synthetic release."""
    return r.PooledBarcodeMpraRenganaath2020Dataset(root=str(data_root / "store"))


def _records(dataset: r.PooledBarcodeMpraRenganaath2020Dataset) -> list[dict[str, Any]]:
    return [dataset[i] for i in range(len(dataset))]


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #
def test_the_store_holds_one_record_per_oligo_and_sample(
    dataset: r.PooledBarcodeMpraRenganaath2020Dataset,
) -> None:
    """Ten records in release order, each with the cell pair the release prints."""
    assert dataset.organism.value == "scerevisiae"
    assert dataset.raw_file_names == [r.COUNTS_NAME, r.DESIGN_NAME]
    assert dataset.experiment_class is PooledBarcodeMpraExperiment
    assert dataset.reference_class is PooledBarcodeMpraExperimentReference
    assert len(dataset) == 10
    stored = [
        (
            p["library_id"],
            p["sequence_id"],
            p["replicate_id"],
            p["rna_count"],
            p["dna_count"],
        )
        for p in (rec["experiment"]["phenotype"] for rec in _records(dataset))
    ]
    assert stored == EXPECTED
    assert {rec["experiment"]["experiment_type"] for rec in _records(dataset)} == {
        "pooled_barcode_mpra"
    }


def test_an_empty_dna_cell_is_a_typed_gap_and_a_zero_is_a_count(
    dataset: r.PooledBarcodeMpraRenganaath2020Dataset,
) -> None:
    """The unsequenced DNA library is None beside a gap; the zero stays 0, ungapped."""
    records = _records(dataset)
    zero = records[1]["experiment"]["phenotype"]
    assert (zero["rna_count"], zero["dna_count"]) == (0, 0)
    assert zero["provenance_gaps"] == []
    empty = records[2]["experiment"]["phenotype"]
    assert empty["dna_count"] is None
    assert empty["rna_count"] == 7
    assert [g["field"] for g in empty["provenance_gaps"]] == ["dna_count"]
    gap = empty["provenance_gaps"][0]
    assert gap["reason"] == ProvenanceGapReason.not_reported_by_primary
    assert gap["looked_in"]["sha256"] == r.COUNTS_SHA256
    assert gap["looked_in"]["page"] == "sheet TSS, column DNA_T_3"
    assert (
        sum(rec["experiment"]["phenotype"]["dna_count"] is None for rec in records) == 4
    )


def test_every_record_carries_the_released_oligo_sequence_on_its_construct(
    dataset: r.PooledBarcodeMpraRenganaath2020Dataset,
) -> None:
    """The genotype is the reporter construct of the record's library and oligo."""
    for rec, (library, oligo, _, _, _) in zip(_records(dataset), EXPECTED, strict=True):
        (perturbation,) = rec["experiment"]["genotype"]["perturbations"]
        assert perturbation["perturbation_type"] == "variable_promoter_reporter"
        assert perturbation["promoter_variant_id"] == oligo
        assert perturbation["promoter_sequence"] == SEQUENCES[oligo]
        assert perturbation["scaffold_name"] == r.SCAFFOLDS[library]
        assert perturbation["construct_name"] == r.CONSTRUCT_NAMES[library]
        assert perturbation["perturbed_gene_name"] == "yEGFP"
        assert perturbation["systematic_gene_name"] == "addgene8728:yEGFP"
        assert perturbation["localization"] == "episomal_replicon"
        assert perturbation["replicon_statement"] == "CEN/ARS"
        assert perturbation["variable_region_start"] is None
        assert perturbation["placement"] is None
        (gap,) = perturbation["provenance_gaps"]
        assert gap["field"] == "placement"
        assert gap["reason"] == ProvenanceGapReason.deferred_pending_source_review
        assert gap["resolve_with"]["sha256"] == r.PLASMID_MAP_SHA256


def test_the_environment_is_the_defined_g418_medium_at_thirty(
    dataset: r.PooledBarcodeMpraRenganaath2020Dataset,
) -> None:
    """YNB (MSG) + glucose + G418, 30 C, and no environmental edit."""
    env = _records(dataset)[0]["experiment"]["environment"]
    assert env["media"]["name"] == "YNB (MSG) + glucose + G418"
    assert env["media"]["state"] == "liquid"
    assert env["temperature"]["value"] == 30.0
    assert env["perturbations"] == []
    by_role = {c["role"]: c for c in env["media"]["components"]}
    assert by_role["nitrogen_source"]["concentration"]["value"] == 1.0
    assert by_role["carbon_source"]["concentration"]["value"] == 2.0
    assert by_role["selection_agent"]["concentration"] is None
    assert by_role["other"]["concentration"]["value"] == 6.7


def test_the_reference_and_the_publication_are_the_papers(
    dataset: r.PooledBarcodeMpraRenganaath2020Dataset,
) -> None:
    """The reference pins the S288C set under the strain as written; the DOI is eLife."""
    rec = _records(dataset)[6]
    reference = rec["reference"]
    assert reference["experiment_reference_type"] == "pooled_barcode_mpra"
    assert reference["genome_reference"]["strain"] == "BY (YLK1879)"
    assert reference["genome_reference"]["assembly_set"] == "sgd_S288C_R64-4-1_20230830"
    assert reference["phenotype_reference"] == rec["experiment"]["phenotype"]
    assert reference["environment_reference"] == rec["experiment"]["environment"]
    assert rec["publication"]["doi"] == "10.7554/eLife.62669"
    assert rec["publication"]["pubmed_id"] == "33179598"


def test_the_preprocess_table_is_the_cell_pairs(
    dataset: r.PooledBarcodeMpraRenganaath2020Dataset,
) -> None:
    """``preprocess/data.csv`` restates the ten cell pairs, empty DNA cells blank."""
    table = pd.read_csv(Path(dataset.preprocess_dir) / "data.csv")
    assert list(table.columns) == [
        "library_id",
        "sequence_id",
        "replicate_id",
        "rna_count",
        "dna_count",
    ]
    assert len(table) == 10
    assert table["rna_count"].tolist() == [e[3] for e in EXPECTED]
    assert int(table["dna_count"].isna().sum()) == 4
    frame = pd.DataFrame({"a": [1]})
    assert dataset.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


# --------------------------------------------------------------------------- #
# Download and the build-time counts
# --------------------------------------------------------------------------- #
def test_download_refuses_a_mirror_file_with_other_bytes(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mirror file that does not hash to the pin never reaches ``raw/``."""
    monkeypatch.setitem(r.RAW_FILES, r.DESIGN_NAME, "0" * 64)
    with pytest.raises(RuntimeError, match="does not have the recorded sha256"):
        r.PooledBarcodeMpraRenganaath2020Dataset(root=str(data_root / "store"))
    assert not (data_root / "store" / "raw" / r.DESIGN_NAME).exists()


def test_download_refuses_a_missing_mirror_file(data_root: Path) -> None:
    """An absent mirror file is an error that names the path."""
    os.replace(r.raw_mirror_dir(str(data_root)) / r.COUNTS_REL, data_root / "moved.xls")
    with pytest.raises(RuntimeError, match="raw mirror file not found"):
        r.PooledBarcodeMpraRenganaath2020Dataset(root=str(data_root / "store"))


def test_download_keeps_a_file_already_in_raw(
    dataset: r.PooledBarcodeMpraRenganaath2020Dataset,
) -> None:
    """A second ``download()`` copies nothing over the files already placed."""
    before = {
        name: (Path(dataset.raw_dir) / name).stat().st_mtime_ns for name in r.RAW_FILES
    }
    dataset.download()
    after = {
        name: (Path(dataset.raw_dir) / name).stat().st_mtime_ns for name in r.RAW_FILES
    }
    assert before == after


@pytest.mark.parametrize(
    ("constant", "value", "message"),
    [
        ("EXPECTED_RECORDS", 11, r"10 \(oligo, sample\) cells, expected 11"),
        ("EXPECTED_EMPTY_DNA_RECORDS", 3, "4 empty DNA cells, expected 3"),
    ],
)
def test_the_build_refuses_a_release_whose_counts_moved(
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    constant: str,
    value: int,
    message: str,
) -> None:
    """The record and empty-cell counts are checked before anything is written."""
    monkeypatch.setattr(r, constant, value)
    with pytest.raises(ValueError, match=message):
        r.PooledBarcodeMpraRenganaath2020Dataset(root=str(data_root / "store"))


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def _counts_file(
    tmp_path: Path, sheets: dict[str, tuple[list[str], list[list[object]]]]
) -> Path:
    path = tmp_path / "counts.xls"
    _write_counts(path, sheets)
    return path


def _with_tss(
    columns: list[str], rows: list[list[object]]
) -> dict[str, tuple[list[str], list[list[object]]]]:
    return {"TSS": (columns, rows), "Upstream": (UPSTREAM_COLUMNS, UPSTREAM_ROWS)}


def test_read_counts_returns_nullable_integers(tmp_path: Path, shape: None) -> None:
    """Float-typed cells come back as integers and an empty cell as ``<NA>``."""
    counts = r.read_counts(_counts_file(tmp_path, SHEETS))
    assert str(counts["rna_count"].dtype) == "Int64"
    assert str(counts["dna_count"].dtype) == "Int64"
    assert counts["rna_count"].tolist() == [e[3] for e in EXPECTED]
    assert [None if pd.isna(v) else int(v) for v in counts["dna_count"]] == [
        e[4] for e in EXPECTED
    ]


@pytest.mark.parametrize(
    ("sheets", "message"),
    [
        ({"TSS": (TSS_COLUMNS, TSS_ROWS)}, "count workbook sheets are"),
        (_with_tss(["oligo", *TSS_COLUMNS[1:]], TSS_ROWS), "first column is 'oligo'"),
        (
            _with_tss([*TSS_COLUMNS[:6], "note"], TSS_ROWS),
            "a column is neither DNA_ nor RNA_",
        ),
        (
            _with_tss([*TSS_COLUMNS[:6], "RNA_T_9"], TSS_ROWS),
            "DNA and RNA sample labels differ",
        ),
        (
            _with_tss(
                TSS_COLUMNS, [*TSS_ROWS, ["firstTileUTR_00003", 1, 1, 1, 1, 1, 1]]
            ),
            "3 oligos x 3 samples, expected 2 x 3",
        ),
        (
            _with_tss(TSS_COLUMNS, [TSS_ROWS[0], TSS_ROWS[0]]),
            "the sheet repeats an oligoID",
        ),
        (
            _with_tss(
                TSS_COLUMNS, [TSS_ROWS[0], ["firstTileUTR_00002", 1.5, 1, 1, 1, 1, 1]]
            ),
            "TSS/firstTileUTR_00002/T_1: count cell is not a non-negative integer: 1.5",
        ),
        (
            _with_tss(
                TSS_COLUMNS, [TSS_ROWS[0], ["firstTileUTR_00002", 1, 1, 1, -2, 1, 1]]
            ),
            "count cell is not a non-negative integer: -2",
        ),
        (
            _with_tss(
                TSS_COLUMNS, [TSS_ROWS[0], ["firstTileUTR_00002", 1, 1, 1, "x", 1, 1]]
            ),
            "count cell is not a number: 'x'",
        ),
    ],
)
def test_read_counts_refuses_a_workbook_that_is_not_the_release(
    tmp_path: Path,
    shape: None,
    sheets: dict[str, tuple[list[str], list[list[object]]]],
    message: str,
) -> None:
    """Each structural surprise stops the build instead of producing records."""
    with pytest.raises(ValueError, match=message):
        r.read_counts(_counts_file(tmp_path, sheets))


def test_read_design_keeps_the_sequence_verbatim_and_refuses_surprises(
    tmp_path: Path, shape: None
) -> None:
    """The design table is ``{oligoID: sequence}``; a moved or repeated row raises."""
    path = tmp_path / "design.xlsx"
    _write_design(path, SEQUENCES)
    assert r.read_design(path) == SEQUENCES
    _write_design(path, dict(list(SEQUENCES.items())[:4]))
    with pytest.raises(ValueError, match="design table has 4 rows, expected 5"):
        r.read_design(path)
    repeated = pd.DataFrame(
        {
            "oligoID": [*list(SEQUENCES)[:4], list(SEQUENCES)[0]],
            "sequence": list(SEQUENCES.values()),
        }
    )
    repeated.to_excel(path, index=False)
    with pytest.raises(ValueError, match="design table repeats an oligoID"):
        r.read_design(path)


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def test_every_sourced_value_quotes_the_mirrored_paper() -> None:
    """Each hardcoded value names the paper's OCR text by key and sha256.

    The quotes are re-read against the mirror bytes when the library is mounted, and
    the file must then hash to the pin every value carries.
    """
    assert set(r.SOURCED_VALUES) == {
        "strain",
        "replicon",
        "reporter",
        "scaffolds",
        "readout",
        "count_units",
        "missing_dna",
        "media",
        "temperature",
    }
    for name, value in r.SOURCED_VALUES.items():
        assert value.provenance.citation_key == r.CITATION_KEY, name
        assert value.provenance.source_uri == "paper.md", name
        assert value.provenance.sha256 == r._PAPER.sha256, name
        assert value.quote.strip(), name
    assert r.SOURCED_VALUES["temperature"].value == 30.0
    assert r.SOURCED_VALUES["strain"].value == "BY (YLK1879)"
    paper = (
        Path(os.environ.get("DATA_ROOT", "/nonexistent"))
        / "torchcell-library"
        / r.CITATION_KEY
        / "paper.md"
    )
    if paper.is_file():
        assert _sha(paper) == r._PAPER.sha256
        text = paper.read_text()
        for name, value in r.SOURCED_VALUES.items():
            assert value.quote in text, name


def test_the_empty_cell_gap_names_the_column_it_read() -> None:
    """An RNA gap points at the RNA column, a DNA gap at the DNA column."""
    rna = r.empty_count_gap("rna_count", "Upstream", "UpStream_1")
    dna = r.empty_count_gap("dna_count", "Upstream", "UpStream_1")
    assert isinstance(rna, ProvenanceGap)
    assert rna.looked_in is not None and dna.looked_in is not None
    assert rna.looked_in.page == "sheet Upstream, column RNA_UpStream_1"
    assert dna.looked_in.page == "sheet Upstream, column DNA_UpStream_1"
    both = r.phenotype("Upstream", "o", "UpStream_1", None, None)
    assert both.gapped_fields() == {"rna_count", "dna_count"}


# --------------------------------------------------------------------------- #
# The schema leaf (#1427)
# --------------------------------------------------------------------------- #
def _leaf(**overrides: Any) -> PooledBarcodeMpraPhenotype:
    fields: dict[str, Any] = {
        "rna_count": 113,
        "dna_count": 167,
        "sequence_id": "singleVariantTiles_00005",
        "library_id": "Upstream",
        "replicate_id": "UpStream_1",
        "reporter_gene": "yEGFP",
        "count_units": "summed barcode reads",
    }
    fields.update(overrides)
    return PooledBarcodeMpraPhenotype(**fields)


def test_the_leaf_is_a_sibling_keyed_on_sequence_and_sample() -> None:
    """A third reporter sibling under Phenotype, labelled by its RNA count."""
    leaf = _leaf()
    assert PooledBarcodeMpraPhenotype.__bases__[0] is Phenotype
    assert not issubclass(PooledBarcodeMpraPhenotype, PooledSortSeqExpressionPhenotype)
    assert not issubclass(PooledBarcodeMpraPhenotype, PromoterActivityPhenotype)
    assert (leaf.label_name, leaf.label_statistic_name) == ("rna_count", None)
    assert leaf["rna_count"] == 113
    assert leaf.graph_level == "node"
    assert EXPERIMENT_TYPE_MAP["pooled_barcode_mpra"] is PooledBarcodeMpraExperiment
    assert EXPERIMENT_REFERENCE_TYPE_MAP["pooled_barcode_mpra"] is (
        PooledBarcodeMpraExperimentReference
    )
    aggregate = _leaf(library_id=None, replicate_id=None)
    assert (aggregate.library_id, aggregate.replicate_id) == (None, None)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rna_count": -1}, "a barcode count is a non-negative integer"),
        ({"dna_count": -3}, "a barcode count is a non-negative integer, got: -3"),
        ({"rna_count": 1.5}, "rna_count"),
        ({"dna_count": None}, "dna_count is unset and carries no ProvenanceGap"),
        ({"rna_count": None}, "rna_count is unset and carries no ProvenanceGap"),
        ({"sequence_id": " "}, "sequence_id cannot be empty"),
        ({"library_id": ""}, "library_id is a released label or None"),
        ({"replicate_id": " "}, "replicate_id is a released label or None"),
        ({"reporter_gene": ""}, "reporter_gene cannot be empty"),
        ({"count_units": " "}, "count_units cannot be empty"),
    ],
)
def test_the_leaf_refuses_a_count_or_label_that_is_not_one(
    overrides: dict[str, Any], message: str
) -> None:
    """Negative or fractional counts, a silent None and blank labels are all refused."""
    with pytest.raises(ValidationError, match=message):
        _leaf(**overrides)


# --------------------------------------------------------------------------- #
# The pinned release
# --------------------------------------------------------------------------- #
@pytest.mark.data
def test_the_pinned_release_has_the_recorded_counts_and_named_cells() -> None:
    """The real workbook: 148,034 cell pairs, 32,110 empty DNA cells, named values."""
    mirror = Path(os.environ.get("DATA_ROOT", "/nonexistent")) / "torchcell-raw"
    counts_path = mirror / r.CITATION_KEY / r.COUNTS_REL
    design_path = mirror / r.CITATION_KEY / r.DESIGN_REL
    if not (counts_path.is_file() and design_path.is_file()):
        pytest.skip("raw mirror not mounted")
    assert _sha(counts_path) == r.COUNTS_SHA256
    assert _sha(design_path) == r.DESIGN_SHA256
    design = r.read_design(design_path)
    counts = r.read_counts(counts_path)
    assert len(design) == r.EXPECTED_DESIGN_ROWS == 17093
    assert len(counts) == r.EXPECTED_RECORDS == 148034
    assert counts.groupby("library_id").size().to_dict() == {
        "TSS": 90482,
        "Upstream": 57552,
    }
    assert int(counts["dna_count"].isna().sum()) == r.EXPECTED_EMPTY_DNA_RECORDS
    assert int(counts["rna_count"].isna().sum()) == 0
    assert counts[counts["dna_count"].isna()].groupby(
        ["library_id", "replicate_id"]
    ).size().to_dict() == {
        ("TSS", "TSS_2018_A"): 6463,
        ("TSS", "TSS_2018_B"): 6463,
        ("Upstream", "UpStream_November2016_upstream_2018_2"): 9592,
        ("Upstream", "UpStream_November2016_upstream_2018_4"): 9592,
    }
    assert int(counts["rna_count"].sum()) == 354368094
    assert int(counts["dna_count"].sum()) == 271907717
    assert set(counts["sequence_id"]) <= set(design)
    assert len(set(design) - set(counts["sequence_id"])) == 1038
    first = counts.iloc[90482]
    assert (first["sequence_id"], first["replicate_id"]) == (
        "singleVariantTiles_00005",
        "UpStream_1",
    )
    assert (int(first["rna_count"]), int(first["dna_count"])) == (113, 167)
    second = counts.iloc[90483]
    assert second["replicate_id"] == "UpStream_November2016_upstream_2018_2"
    assert int(second["rna_count"]) == 91 and pd.isna(second["dna_count"])
    assert design["singleVariantTiles_00005"].startswith("GGCGCGCCCCCCCTTCAAATTGCC")
    assert len(design["singleVariantTiles_00005"]) == 152


# --------------------------------------------------------------------------- #
# The family runner and the build's verification entry point
# --------------------------------------------------------------------------- #
def test_the_family_runner_verifies_the_store_it_is_pointed_at(
    data_root: Path,
    dataset: r.PooledBarcodeMpraRenganaath2020Dataset,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``verify_pooled_barcode_mpra_dataset`` re-reads the store's own ``raw/`` for L2.

    Every level is in the report once and passes on the ten-record store: four records
    carry the release's empty DNA cell as a typed gap, and the two samples that state
    no DNA count are reported by L4, not refused.
    """
    from torchcell.verification import runners

    name = "pooled_barcode_mpra_renganaath2020"
    spec = dict(runners.POOLED_BARCODE_MPRA_DATASETS[name])
    assert spec["expected_count"] == 148034 == 6463 * 14 + 9592 * 6
    spec["expected_count"] = len(dataset)
    monkeypatch.setitem(runners.POOLED_BARCODE_MPRA_DATASETS, name, spec)
    report = runners.verify_pooled_barcode_mpra_dataset(
        name, str(data_root), abs_root=str(data_root / "store")
    )
    assert [result.name for result in report.results] == [
        "structural",
        "count",
        "sample_key_uniqueness",
        "value_fidelity",
        "units_declared",
        "sequence_is_the_genotype",
        "count_is_stated_or_gapped",
        "released_counts",
        "sample_coverage",
    ]
    assert report.passed, [x.message for x in report.results if not x.passed]
    by_name = {result.name: result for result in report.results}
    assert by_name["count"].details == {"observed": 10, "expected": 10}
    assert by_name["value_fidelity"].details["n_values"] == 16
    assert by_name["count_is_stated_or_gapped"].details["n_gapped"] == {
        "rna_count": 0,
        "dna_count": 4,
    }
    assert by_name["released_counts"].details["n_released"] == 10
    assert by_name["released_counts"].details["n_absent_agree"] == 4
    assert by_name["sample_coverage"].details["n_samples_without_dna"] == 2


def test_the_family_runner_fails_a_store_whose_count_is_not_the_oracle(
    data_root: Path, dataset: r.PooledBarcodeMpraRenganaath2020Dataset
) -> None:
    """Against the release's literal 148,034 the ten-record store fails L1 count only."""
    from torchcell.verification import runners

    report = runners.verify_pooled_barcode_mpra_dataset(
        "pooled_barcode_mpra_renganaath2020",
        str(data_root),
        abs_root=str(data_root / "store"),
    )
    assert [x.name for x in report.results if not x.passed] == ["count"]


def test_run_verification_writes_the_report_beside_the_store(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build's ``--verify`` entry point verifies the registry root under DATA_ROOT."""
    from torchcell.verification import runners

    name = "pooled_barcode_mpra_renganaath2020"
    built = r.PooledBarcodeMpraRenganaath2020Dataset(
        root=str(data_root / r.DATASET_ROOT_REL)
    )
    spec = dict(runners.POOLED_BARCODE_MPRA_DATASETS[name])
    spec["expected_count"] = len(built)
    monkeypatch.setitem(runners.POOLED_BARCODE_MPRA_DATASETS, name, spec)
    report = r.run_verification()
    assert report.passed
    assert report.dataset_name == "PooledBarcodeMpraRenganaath2020Dataset"
    written = sorted(
        p.name for p in (data_root / r.DATASET_ROOT_REL / "preprocess").iterdir()
    )
    assert any(name_.endswith(".json") for name_ in written), written
    monkeypatch.setattr(
        runners, "verify_pooled_barcode_mpra_dataset", lambda *a, **k: report
    )
    assert runners.run_pooled_barcode_mpra(str(data_root)) is True
