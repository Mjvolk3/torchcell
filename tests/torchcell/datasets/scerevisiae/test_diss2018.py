# tests/torchcell/datasets/scerevisiae/test_diss2018.py
# [[tests.torchcell.datasets.scerevisiae.test_diss2018]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_diss2018.py
"""Diss 2018 deepPCA loader, end to end on synthetic workbooks.

``DATA_ROOT`` points into ``tmp_path`` and the raw mirror holds two synthetic
workbooks with the released layout (a ``Sheet1`` legend, then the data sheet with the
38 leading columns and 16 epistasis columns). The class-level ``library`` pins stating
the REAL release's size are rebound to the synthetic release's.

- trans: three double-mutant rows over Fos ``1aA``, ``1bE`` and Jun ``1aD``, ``1bG``:
  3 x 3 double-mutant records + 4 x 3 single-mutant records = 21.
- cis: two rows, ``1aA`` + ``1bE`` and ``1bE`` + ``1cA``, so ``1bE`` is printed once
  as ``id2`` and once as ``id1``: 2 x 3 + 3 x 3 = 15.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from torchcell.data import Organism
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    ProteinInteractionScoreExperiment,
    ProteinInteractionScoreExperimentReference,
    ProteinInteractionScorePhenotype,
    SampleUnit,
)
from torchcell.datasets.scerevisiae import diss2018 as d
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

#: Per single mutant: three inputs, three outputs, three scores.
SINGLE: dict[tuple[str, str], tuple[list[int], list[int], list[float]]] = {
    (d.FOS, "1aA"): ([100, 110, 120], [200, 210, 220], [1.01, 1.02, 1.03]),
    (d.FOS, "1bE"): ([130, 140, 150], [90, 80, 70], [0.81, 0.82, 0.83]),
    (d.FOS, "1cA"): ([160, 170, 180], [60, 50, 40], [0.61, 0.62, 0.63]),
    (d.JUN, "1aD"): ([300, 310, 320], [30, 31, 32], [0.51, 0.52, 0.53]),
    (d.JUN, "1bG"): ([400, 410, 420], [500, 510, 520], [0.95, 0.96, 0.97]),
}
#: Per double-mutant row: three inputs, three outputs, three scores.
TRANS_ROWS: dict[tuple[str, str], tuple[list[int], list[int], list[float]]] = {
    ("1aA", "1aD"): ([11, 12, 13], [1, 2, 3], [0.41, 0.42, 0.43]),
    ("1aA", "1bG"): ([21, 22, 23], [41, 42, 43], [0.91, 0.92, 0.93]),
    ("1bE", "1aD"): ([31, 32, 33], [5, 6, 7], [0.31, 0.32, 0.33]),
}
CIS_ROWS: dict[tuple[str, str], tuple[list[int], list[int], list[float]]] = {
    ("1aA", "1bE"): ([51, 52, 53], [61, 62, 63], [0.71, 0.72, 0.73]),
    ("1bE", "1cA"): ([71, 72, 73], [8, 9, 10], [0.21, 0.22, 0.23]),
}
EPISTASIS = [f"epistasis_{i}" for i in range(16)]


def _row(
    id1: str,
    id2: str,
    gene1: str,
    gene2: str,
    double: tuple[list[int], list[int], list[float]],
) -> list[Any]:
    wt1 = d.ZIPPER_WT[gene1][d.variant_position(id1) - 1]
    wt2 = d.ZIPPER_WT[gene2][d.variant_position(id2) - 1]
    row: list[Any] = [
        id1,
        id2,
        d.variant_position(id1),
        d.variant_position(id2),
        wt1,
        wt2,
        id1[-1],
        id2[-1],
    ]
    blocks = (SINGLE[(gene1, id1)], SINGLE[(gene2, id2)], double)
    for inputs, outputs, _ in blocks:
        row += [*inputs, *outputs]
    for _, _, scores in blocks:
        row += [*scores, sum(scores) / 3]
    return [*row, *[0.0] * len(EPISTASIS)]


def _table(
    rows: dict[tuple[str, str], tuple[list[int], list[int], list[float]]],
    gene1: str,
    gene2: str,
) -> pd.DataFrame:
    return pd.DataFrame(
        [_row(a, b, gene1, gene2, double) for (a, b), double in rows.items()],
        columns=[*d.LEADING_COLUMNS, *EPISTASIS],
    )


def _workbook(path: Path, sheet: str, table: pd.DataFrame) -> Path:
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"column": ["id1"], "description": ["id of Fos mutant"]}).to_excel(
            writer, sheet_name="Sheet1", index=False
        )
        table.to_excel(writer, sheet_name=sheet, index=False)
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


TRANS_LIBRARY = d.TRANS.model_copy(update={"expected_rows": 3, "expected_singles": 4})
CIS_LIBRARY = d.CIS.model_copy(update={"expected_rows": 2, "expected_singles": 3})


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A DATA_ROOT whose raw mirror holds the two synthetic workbooks, pins rebound."""
    root = tmp_path / "data_root"
    si = root / "torchcell-raw" / d.CITATION_KEY / "si"
    si.mkdir(parents=True)
    trans = _workbook(
        si / d.TRANS_NAME, d.TRANS_SHEET, _table(TRANS_ROWS, d.FOS, d.JUN)
    )
    cis = _workbook(si / d.CIS_NAME, d.CIS_SHEET, _table(CIS_ROWS, d.FOS, d.FOS))
    monkeypatch.setenv("DATA_ROOT", str(root))
    monkeypatch.setattr(d, "TRANS_RAW_FILES", {d.TRANS_NAME: _sha(trans)})
    monkeypatch.setattr(d, "CIS_RAW_FILES", {d.CIS_NAME: _sha(cis)})
    monkeypatch.setattr(d.PpiTransDiss2018Dataset, "library", TRANS_LIBRARY)
    monkeypatch.setattr(d.PpiCisDiss2018Dataset, "library", CIS_LIBRARY)
    return root


@pytest.fixture
def trans(data_root: Path) -> d.PpiTransDiss2018Dataset:
    """The built trans store over the synthetic release."""
    return d.PpiTransDiss2018Dataset(root=str(data_root / "trans"))


@pytest.fixture
def cis(data_root: Path) -> d.PpiCisDiss2018Dataset:
    """The built cis store over the synthetic release."""
    return d.PpiCisDiss2018Dataset(root=str(data_root / "cis"))


def _records(dataset: Any) -> list[dict[str, Any]]:
    return [dataset[i] for i in range(len(dataset))]


def _key(record: dict[str, Any]) -> tuple[str | None, str | None, str]:
    fos, jun = record["experiment"]["genotype"]["perturbations"]
    return (
        fos["variant"],
        jun["variant"],
        record["experiment"]["phenotype"]["replicate_id"],
    )


# --------------------------------------------------------------------------- #
# The real release's pins
# --------------------------------------------------------------------------- #
def test_the_real_release_pins_are_the_measured_ones() -> None:
    """The sizes and digests of the two workbooks the classes read."""
    assert d.TRANS_RAW_FILES == {
        "si1.xlsx": "d5f722dd29dbfc72a9f7bd01b562650114ac052256e82ce41ea56fcd9549aa54"
    }
    assert d.CIS_RAW_FILES == {
        "si4.xlsx": "71bac3f22a4ec2de1427b8588ed2695729a14235245aa22d6889843bea423676"
    }
    assert (d.TRANS.expected_rows, d.TRANS.expected_singles) == (107618, 1215)
    assert (d.CIS.expected_rows, d.CIS.expected_singles) == (17467, 218)
    assert (d.TRANS.sheet, d.CIS.sheet) == ("table1.txt", "Table4.txt")
    assert (d.TRANS.gene1, d.TRANS.gene2) == ("FOS", "JUN")
    assert (d.CIS.gene1, d.CIS.gene2) == ("FOS", "FOS")
    assert len(d.LEADING_COLUMNS) == 38
    assert d.LEADING_COLUMNS[8:14] == [
        "s1_i1",
        "s1_i2",
        "s1_i3",
        "s1_o1",
        "s1_o2",
        "s1_o3",
    ]
    assert d.LEADING_COLUMNS[-4:] == ["do_ppi1", "do_ppi2", "do_ppi3", "do_mppi"]
    assert len(d.FOS_ZIPPER_WT) == len(d.JUN_ZIPPER_WT) == 32
    assert d.PpiTransDiss2018Dataset.organism == Organism.scerevisiae
    assert d.PpiCisDiss2018Dataset.organism == Organism.scerevisiae


# --------------------------------------------------------------------------- #
# Reading the release
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("variant_id", "position"),
    [("1aA", 1), ("1gK", 7), ("2aV", 8), ("3dL", 18), ("5dY", 32)],
)
def test_variant_position_reads_heptad_and_register(
    variant_id: str, position: int
) -> None:
    """Position = 7 x (heptad - 1) + register index, 1-based."""
    assert d.variant_position(variant_id) == position


@pytest.mark.parametrize("variant_id", ["", "6aA", "1hA", "1a*", "1aAA", "aA"])
def test_variant_position_refuses_what_is_not_a_released_id(variant_id: str) -> None:
    """A string outside the released id form raises instead of being placed."""
    with pytest.raises(RuntimeError, match="is not a released variant id"):
        d.variant_position(variant_id)


def _read(tmp_path: Path, table: pd.DataFrame, library: d.Library) -> pd.DataFrame:
    return d.read_release(
        _workbook(tmp_path / "book.xlsx", library.sheet, table), library
    )


def test_read_release_keeps_every_row(tmp_path: Path) -> None:
    """Three rows in, three rows out, ids and values untouched."""
    table = _read(tmp_path, _table(TRANS_ROWS, d.FOS, d.JUN), TRANS_LIBRARY)
    assert list(zip(table.id1, table.id2, strict=True)) == list(TRANS_ROWS)
    assert list(table.do_ppi2) == [0.42, 0.92, 0.32]
    assert list(table.do_o1) == [1, 41, 5]


def test_read_release_refuses_other_columns(tmp_path: Path) -> None:
    """A renamed consumed column or a missing trailing column stops the read."""
    table = _table(TRANS_ROWS, d.FOS, d.JUN)
    with pytest.raises(RuntimeError, match="unexpected columns"):
        _read(tmp_path, table.rename(columns={"do_ppi1": "ppi"}), TRANS_LIBRARY)
    with pytest.raises(RuntimeError, match="unexpected columns"):
        _read(tmp_path, table.drop(columns=["epistasis_15"]), TRANS_LIBRARY)


def test_read_release_refuses_another_row_count(tmp_path: Path) -> None:
    """The row count is pinned, so a truncated sheet is not built."""
    table = _table(TRANS_ROWS, d.FOS, d.JUN).iloc[:2]
    with pytest.raises(RuntimeError, match="2 rows in sheet 'table1.txt', expected 3"):
        _read(tmp_path, table, TRANS_LIBRARY)


def test_read_release_refuses_a_repeated_pair(tmp_path: Path) -> None:
    """A variant pair is one row."""
    table = _table(TRANS_ROWS, d.FOS, d.JUN)
    table.iloc[2] = table.iloc[0]
    with pytest.raises(RuntimeError, match="repeats a variant pair"):
        _read(tmp_path, table, TRANS_LIBRARY)


def test_read_release_refuses_a_fractional_count(tmp_path: Path) -> None:
    """A UMI count is an integer."""
    table = _table(TRANS_ROWS, d.FOS, d.JUN).astype({"do_i1": float})
    table.loc[0, "do_i1"] = 11.5
    with pytest.raises(RuntimeError, match="count column 'do_i1' is not all integers"):
        _read(tmp_path, table, TRANS_LIBRARY)


def test_read_release_refuses_an_empty_score(tmp_path: Path) -> None:
    """An empty score cell is a shape the release does not have."""
    table = _table(TRANS_ROWS, d.FOS, d.JUN).astype({"do_ppi3": object})
    table.loc[1, "do_ppi3"] = ""
    with pytest.raises(RuntimeError, match="score column 'do_ppi3' is not all numbers"):
        _read(tmp_path, table, TRANS_LIBRARY)


@pytest.mark.parametrize(
    ("column", "value"), [("pos1", 2), ("wt1", "A"), ("mut2", "E"), ("wt2", "D")]
)
def test_read_release_refuses_an_identity_that_disagrees_with_its_id(
    tmp_path: Path, column: str, value: Any
) -> None:
    """``pos``, ``wt`` and ``mut`` restate the id, and a disagreement is not stored."""
    table = _table(TRANS_ROWS, d.FOS, d.JUN)
    table.loc[0, column] = value
    with pytest.raises(RuntimeError, match="disagrees with pos"):
        _read(tmp_path, table, TRANS_LIBRARY)


def test_read_release_refuses_a_substitution_to_the_wild_type(tmp_path: Path) -> None:
    """Fos position 1 is threonine, so ``1aT`` is not a variant."""
    table = _table(TRANS_ROWS, d.FOS, d.JUN)
    table.loc[0, ["id1", "mut1"]] = ["1aT", "T"]
    with pytest.raises(RuntimeError, match="disagrees with pos"):
        _read(tmp_path, table, TRANS_LIBRARY)


def test_single_mutants_are_listed_once_in_position_order() -> None:
    """Four trans single mutants, Fos before Jun, each with its nine numbers."""
    singles = d.single_mutants(_table(TRANS_ROWS, d.FOS, d.JUN), TRANS_LIBRARY)
    assert list(zip(singles.gene, singles.id, strict=True)) == [
        ("FOS", "1aA"),
        ("FOS", "1bE"),
        ("JUN", "1aD"),
        ("JUN", "1bG"),
    ]
    assert list(singles.single_i2) == [110, 140, 310, 410]
    assert list(singles.single_o3) == [220, 70, 32, 520]
    assert list(singles.single_ppi1) == [1.01, 0.81, 0.51, 0.95]


def test_a_cis_single_mutant_printed_in_both_slots_is_one_strain() -> None:
    """``1bE`` is ``id2`` on one row and ``id1`` on the other: one single mutant."""
    singles = d.single_mutants(_table(CIS_ROWS, d.FOS, d.FOS), CIS_LIBRARY)
    assert list(zip(singles.gene, singles.id, strict=True)) == [
        ("FOS", "1aA"),
        ("FOS", "1bE"),
        ("FOS", "1cA"),
    ]


def test_single_mutants_refuse_a_table_that_disagrees_with_itself() -> None:
    """One single mutant, two different outputs on two rows: the build stops."""
    table = _table(TRANS_ROWS, d.FOS, d.JUN)
    table.loc[1, "s1_o2"] = 999
    with pytest.raises(RuntimeError, match=r"different values on different rows.*1aA"):
        d.single_mutants(table, TRANS_LIBRARY)


def test_single_mutants_refuse_another_count() -> None:
    """The number of single mutants is pinned."""
    with pytest.raises(RuntimeError, match="4 single mutants in the trans table"):
        d.single_mutants(_table(TRANS_ROWS, d.FOS, d.JUN), d.TRANS)


def test_measurements_are_the_rows_by_replicate_then_the_singles() -> None:
    """21 trans measurements: nine of double mutants in row order, twelve of singles."""
    listed = list(d.measurements(_table(TRANS_ROWS, d.FOS, d.JUN), TRANS_LIBRARY))
    assert len(listed) == 21
    assert listed[0] == d.Measurement(("1aA",), ("1aD",), "1", 11, 1, 0.41)
    assert listed[5] == d.Measurement(("1aA",), ("1bG",), "3", 23, 43, 0.93)
    assert listed[9] == d.Measurement(("1aA",), (), "1", 100, 200, 1.01)
    assert listed[20] == d.Measurement((), ("1bG",), "3", 420, 520, 0.97)
    cis = list(d.measurements(_table(CIS_ROWS, d.FOS, d.FOS), CIS_LIBRARY))
    assert len(cis) == 15
    assert cis[3] == d.Measurement(("1bE", "1cA"), (), "1", 71, 8, 0.21)
    assert cis[14] == d.Measurement(("1cA",), (), "3", 180, 40, 0.63)


# --------------------------------------------------------------------------- #
# The stores
# --------------------------------------------------------------------------- #
def test_the_trans_store_holds_every_replicate_of_every_variant(
    trans: d.PpiTransDiss2018Dataset,
) -> None:
    """3 rows x 3 replicates + 4 single mutants x 3 replicates = 21 records."""
    assert len(trans) == 21
    records = _records(trans)
    assert [_key(r) for r in records[:9]] == [
        (fos, jun, k) for fos, jun in TRANS_ROWS for k in ("1", "2", "3")
    ]
    assert [_key(r) for r in records[9:]] == [
        *[("1aA", None, k) for k in "123"],
        *[("1bE", None, k) for k in "123"],
        *[(None, "1aD", k) for k in "123"],
        *[(None, "1bG", k) for k in "123"],
    ]
    assert {r["experiment"]["experiment_type"] for r in records} == {
        "protein_interaction_score"
    }
    assert pd.read_csv(Path(trans.preprocess_dir) / "data.csv").shape == (21, 6)


def test_a_named_trans_record_carries_its_released_numbers(
    trans: d.PpiTransDiss2018Dataset,
) -> None:
    """Fos 1bE x Jun 1aD, replicate 2: score 0.32 on 32 input and 6 output UMIs."""
    by_key = {_key(r): r for r in _records(trans)}
    phenotype = by_key[("1bE", "1aD", "2")]["experiment"]["phenotype"]
    assert phenotype["interaction_score"] == 0.32
    assert (phenotype["input_count"], phenotype["output_count"]) == (32, 6)
    assert phenotype["count_unit"] == "unique UMIs"
    assert phenotype["library_id"] == "trans"
    assert phenotype["measurement_type"] == "deeppca_dhfr_pca_ppi_score"
    assert (phenotype["interactor_a"], phenotype["interactor_b"]) == ("Fos", "Jun")
    assert phenotype["n_samples"] is None
    assert phenotype["score_units"] == d.SCORE_UNITS
    single = by_key[(None, "1bG", "3")]["experiment"]["phenotype"]
    assert single["interaction_score"] == 0.97
    assert (single["input_count"], single["output_count"]) == (420, 520)


def test_the_cis_store_puts_both_substitutions_on_fos(
    cis: d.PpiCisDiss2018Dataset,
) -> None:
    """2 rows x 3 + 3 single mutants x 3 = 15 records; Jun is wild type in all."""
    assert len(cis) == 15
    records = _records(cis)
    assert [_key(r) for r in records] == [
        *[("1aA;1bE", None, k) for k in "123"],
        *[("1bE;1cA", None, k) for k in "123"],
        *[("1aA", None, k) for k in "123"],
        *[("1bE", None, k) for k in "123"],
        *[("1cA", None, k) for k in "123"],
    ]
    phenotype = records[4]["experiment"]["phenotype"]
    assert phenotype["interaction_score"] == 0.22
    assert (phenotype["input_count"], phenotype["output_count"]) == (72, 9)
    assert phenotype["library_id"] == "cis"


def test_every_genotype_is_the_two_zippers_on_the_plasmid(
    trans: d.PpiTransDiss2018Dataset,
) -> None:
    """Two heterologous gene additions on pGD012, the placement a typed gap."""
    for record in _records(trans):
        fos, jun = record["experiment"]["genotype"]["perturbations"]
        assert (fos["systematic_gene_name"], jun["systematic_gene_name"]) == (
            "pGD012:FOS",
            "pGD012:JUN",
        )
        for zipper in (fos, jun):
            assert zipper["perturbation_type"] == "gene_addition"
            assert zipper["source_organism"] == "Homo sapiens"
            assert zipper["is_heterologous"] is True
            assert zipper["localization"] == "episomal_replicon"
            assert zipper["construct_name"] == "pGD012"
            assert zipper["replicon_statement"] == d.REPLICON_STATEMENT
            assert zipper["placement"] is None
            assert [g["field"] for g in zipper["provenance_gaps"]] == ["placement"]
            assert zipper["provenance_gaps"][0]["reason"] == (
                ProvenanceGapReason.not_released_by_primary
            )


def test_the_environment_is_the_competition_medium(
    trans: d.PpiTransDiss2018Dataset,
) -> None:
    """SC minus uracil, adenine and methionine, with methotrexate and DMSO, at 30 C."""
    environment = _records(trans)[0]["experiment"]["environment"]
    assert environment["media"]["name"] == "SC -ura/ade/met"
    assert [c["name"] for c in environment["media"]["dropouts"]] == [
        "uracil",
        "adenine",
        "L-methionine",
    ]
    assert environment["temperature"]["value"] == 30.0
    assert environment["aerobicity"] == "aerobic"
    methotrexate, dmso = environment["perturbations"]
    assert methotrexate["compound"]["name"] == "methotrexate"
    assert methotrexate["compound"]["inchikey"] == "FBOZXECLQNJBKD-ZDUSSCGKSA-N"
    assert methotrexate["concentration"]["value"] == 200.0
    assert methotrexate["concentration"]["unit"] == "ug/mL"
    assert dmso["compound"]["name"] == "dimethyl sulfoxide"
    assert dmso["concentration"]["value"] == 2.0
    assert dmso["concentration"]["unit"] == "percent"


def test_the_reference_is_the_wild_type_pair_of_the_same_replicate(
    trans: d.PpiTransDiss2018Dataset,
) -> None:
    """Score one by normalization, no counts, BY4742, the record's own environment."""
    for record in _records(trans):
        reference = record["reference"]
        phenotype = reference["phenotype_reference"]
        assert reference["experiment_reference_type"] == "protein_interaction_score"
        assert reference["genome_reference"]["strain"] == "BY4742"
        assert phenotype["interaction_score"] == 1.0
        assert phenotype["input_count"] is None
        assert phenotype["output_count"] is None
        assert phenotype["count_unit"] is None
        assert (
            phenotype["replicate_id"]
            == record["experiment"]["phenotype"]["replicate_id"]
        )
        assert reference["environment_reference"] == record["experiment"]["environment"]


def test_the_publication_is_the_paper(trans: d.PpiTransDiss2018Dataset) -> None:
    """Every record names the eLife paper by DOI."""
    for record in _records(trans):
        assert record["publication"]["doi"] == "10.7554/eLife.32472"
        assert record["publication"]["doi_url"] == (
            "https://doi.org/10.7554/eLife.32472"
        )


def test_the_classes_name_the_new_family(trans: d.PpiTransDiss2018Dataset) -> None:
    """The experiment and reference classes are the protein-interaction-score pair."""
    assert trans.experiment_class is ProteinInteractionScoreExperiment
    assert trans.reference_class is ProteinInteractionScoreExperimentReference
    assert EXPERIMENT_TYPE_MAP["protein_interaction_score"] is trans.experiment_class
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["protein_interaction_score"]
        is trans.reference_class
    )
    frame = pd.DataFrame({"a": [1]})
    assert trans.preprocess_raw(frame) is frame
    with pytest.raises(NotImplementedError):
        trans.create_experiment()
    with pytest.raises(NotImplementedError):
        d._Diss2018Dataset._pins(trans)


def test_download_copies_from_the_mirror_once_and_names_a_missing_file(
    data_root: Path,
) -> None:
    """The workbook is copied under its pin; with no mirror file the error names it."""
    dataset = d.PpiCisDiss2018Dataset.__new__(d.PpiCisDiss2018Dataset)
    dataset.root = str(data_root / "download_only")
    dataset.download()
    copied = Path(dataset.raw_dir) / d.CIS_NAME
    assert _sha(copied) == d.CIS_RAW_FILES[d.CIS_NAME]
    stamp = copied.stat().st_mtime_ns
    dataset.download()
    assert copied.stat().st_mtime_ns == stamp
    os.remove(copied)
    os.remove(d.raw_mirror_dir() / d.CIS_REL)
    with pytest.raises(RuntimeError, match="raw mirror file not found"):
        dataset.download()


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def test_every_sourced_value_quotes_the_paper_text() -> None:
    """Each hardcoded value names the OCR text of the paper by key and sha256."""
    assert set(d.SOURCED_VALUES) == {
        "strain",
        "replicates",
        "medium",
        "competition_medium",
        "temperature",
        "cis_competition",
        "construct",
        "genes",
        "replicon",
        "assay",
        "counts",
        "score",
        "wild_type_score",
        "wild_type_excluded",
        "restricted_trans",
    }
    for name, value in d.SOURCED_VALUES.items():
        assert value.provenance.citation_key == d.CITATION_KEY, name
        assert value.provenance.source_uri == "paper.md", name
        assert value.provenance.sha256 == (
            "e3e7da929aea49c71a78b8c5acf96ca120882a7e6ab56934e1d49cfe7cd20b8d"
        ), name
        assert value.quote.strip(), name
    assert d.SOURCED_VALUES["competition_medium"].value == 200.0
    assert "200** m**g/mL methotrexate" in d.SOURCED_VALUES["competition_medium"].quote
    assert d.SOURCED_VALUES["wild_type_score"].value == 1.0
    assert d.SOURCED_VALUES["replicates"].value == 3
    assert d.REPLICON_STATEMENT in d.SOURCED_VALUES["replicon"].quote


def test_the_placement_gap_says_the_plasmid_sequence_is_not_deposited() -> None:
    """The gap names the field, the reason and the paper it looked in."""
    gap = d.placement_gap()
    assert isinstance(gap, ProvenanceGap)
    assert gap.field == "placement"
    assert gap.reason is ProvenanceGapReason.not_released_by_primary
    assert gap.looked_in is not None
    assert gap.looked_in.citation_key == d.CITATION_KEY


# --------------------------------------------------------------------------- #
# The phenotype leaf
# --------------------------------------------------------------------------- #
def _phenotype(**overrides: Any) -> ProteinInteractionScorePhenotype:
    fields: dict[str, Any] = {
        "interaction_score": 0.5,
        "measurement_type": d.MEASUREMENT_TYPE,
        "score_units": "dimensionless",
        "interactor_a": "Fos",
        "interactor_b": "Jun",
        "input_count": 10,
        "output_count": 0,
        "count_unit": "unique UMIs",
        "replicate_id": "1",
    }
    fields.update(overrides)
    return ProteinInteractionScorePhenotype(**fields)


def test_the_leaf_reads_as_an_edge_label() -> None:
    """The score is the label, on an edge, with no statistic field."""
    phenotype = _phenotype()
    assert phenotype.graph_level == "edge"
    assert phenotype.label_name == "interaction_score"
    assert phenotype.label_statistic_name is None
    assert phenotype["interaction_score"] == 0.5
    assert phenotype.output_count == 0


def test_the_leaf_takes_an_aggregate_or_a_typed_gap() -> None:
    """An aggregate states n and its unit; an absent score is a typed gap."""
    aggregate = _phenotype(
        replicate_id=None, n_samples=3, sample_unit=SampleUnit.biological_replicate
    )
    assert aggregate.n_samples == 3
    gap = ProvenanceGap(
        field="interaction_score",
        reason=ProvenanceGapReason.not_reported_by_primary,
        note="no score released",
    )
    absent = _phenotype(interaction_score=None, provenance_gaps=[gap])
    assert absent.interaction_score is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"interaction_score": None}, "carries no ProvenanceGap"),
        ({"interaction_score": float("nan")}, "interaction_score must be finite"),
        ({"interaction_score": float("inf")}, "interaction_score must be finite"),
        ({"measurement_type": " "}, "measurement_type cannot be blank"),
        ({"score_units": ""}, "score_units cannot be blank"),
        ({"interactor_a": ""}, "interactor_a cannot be blank"),
        ({"interactor_b": " "}, "interactor_b cannot be blank"),
        ({"input_count": -1}, "input_count must be non-negative"),
        ({"output_count": -2}, "output_count must be non-negative"),
        ({"count_unit": None}, "a stored count needs a count_unit"),
        ({"count_unit": " "}, "a stored count needs a count_unit"),
        ({"library_id": " "}, "library_id is a released label or None"),
        (
            {
                "replicate_id": None,
                "n_samples": 0,
                "sample_unit": "biological_replicate",
            },
            "n_samples must be a positive integer",
        ),
        ({"replicate_id": None, "n_samples": 3}, "set together or not at all"),
        (
            {"n_samples": 3, "sample_unit": "biological_replicate"},
            "one replicate \\(replicate_id\\) or an aggregate",
        ),
    ],
)
def test_the_leaf_refuses_what_it_cannot_state(
    overrides: dict[str, Any], message: str
) -> None:
    """Each invariant of the leaf has its own refusal."""
    with pytest.raises(ValueError, match=message):
        _phenotype(**overrides)


# --------------------------------------------------------------------------- #
# The mirror, when it is mounted
# --------------------------------------------------------------------------- #
_PAPER_MD = (
    Path(os.environ.get("DATA_ROOT", "/nonexistent"))
    / "torchcell-library"
    / d.CITATION_KEY
    / "paper.md"
)


@pytest.mark.skipif(not _PAPER_MD.exists(), reason="literature mirror not mounted")
def test_every_quote_is_in_the_mirrored_paper_text() -> None:
    """Each quote is a verbatim substring of the pinned ``paper.md``."""
    data = _PAPER_MD.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest() == d.SOURCED_VALUES["strain"].provenance.sha256
    )
    text = data.decode("utf-8")
    assert [k for k, v in d.SOURCED_VALUES.items() if v.quote not in text] == []


# --------------------------------------------------------------------------- #
# The verifier (the path the slurm build's ``--verify`` takes)
# --------------------------------------------------------------------------- #
VERIFIER_RULES = [
    "structural",
    "count",
    "variant_replicate_uniqueness",
    "value_fidelity",
    "units_declared",
    "interactors_are_on_the_genotype",
    "replicate_design_is_stated",
    "score_is_stated_or_gapped",
    "released_values",
    "count_coverage",
]


@pytest.mark.parametrize(
    ("name", "dataset_class", "n_records"),
    [
        ("ppi_trans_diss2018", d.PpiTransDiss2018Dataset, 21),
        ("ppi_cis_diss2018", d.PpiCisDiss2018Dataset, 15),
    ],
)
def test_verify_build_passes_every_level_on_the_built_store(
    name: str,
    dataset_class: type[Any],
    n_records: int,
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L0 to L4 pass on each library's store, against the release read back from it.

    21 = 3 replicates x (3 rows + 4 single mutants); 15 = 3 x (2 rows + 3 singles).
    """
    from torchcell.verification import runners

    root = data_root / name
    dataset = dataset_class(root=str(root))
    assert len(dataset) == n_records
    spec = dict(runners.PROTEIN_INTERACTION_SCORE_DATASETS[name])
    spec["expected_count"] = n_records
    monkeypatch.setitem(runners.PROTEIN_INTERACTION_SCORE_DATASETS, name, spec)
    report = d.verify_build(str(root))
    assert report.passed, [r.message for r in report.results if not r.passed]
    assert report.dataset_name == dataset_class.__name__
    assert [r.name for r in report.results] == VERIFIER_RULES
    released = next(r for r in report.results if r.name == "released_values")
    assert released.details["max_abs_delta"] == 0.0
    assert released.details["n_records"] == n_records
    assert released.details["n_released"] == n_records
    coverage = next(r for r in report.results if r.name == "count_coverage")
    assert coverage.details["n_with_counts"] == n_records


def test_verify_build_fails_the_count_against_the_real_oracle(data_root: Path) -> None:
    """With the registry's real count the synthetic store fails L1 ``count`` alone."""
    root = data_root / "ppi_trans_diss2018"
    d.PpiTransDiss2018Dataset(root=str(root))
    report = d.verify_build(str(root), data_root=str(data_root))
    assert [r.name for r in report.results if not r.passed] == ["count"]


def test_verify_build_refuses_a_root_that_is_not_a_diss_store(data_root: Path) -> None:
    """The gate is picked by the root's basename, so another name is an error."""
    with pytest.raises(ValueError, match="is not a Diss 2018 store"):
        d.verify_build(str(data_root / "trans"))


def test_the_family_runner_writes_each_stores_report(
    data_root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``run_protein_interaction_score`` verifies both stores and writes both reports."""
    from torchcell.verification import runners

    counts = {"ppi_trans_diss2018": 21, "ppi_cis_diss2018": 15}
    classes = {
        "ppi_trans_diss2018": d.PpiTransDiss2018Dataset,
        "ppi_cis_diss2018": d.PpiCisDiss2018Dataset,
    }
    monkeypatch.setitem(
        runners.__dict__,
        "PROTEIN_INTERACTION_SCORE_DATASETS",
        {
            name: {**spec, "root": name, "expected_count": counts[name]}
            for name, spec in runners.PROTEIN_INTERACTION_SCORE_DATASETS.items()
        },
    )
    for name, dataset_class in classes.items():
        dataset_class(root=str(data_root / name))
    assert runners.run_protein_interaction_score(str(data_root)) is True
    out = capsys.readouterr().out
    for name in counts:
        assert (data_root / name / "preprocess" / "verification_report.json").is_file()
    assert out.count("-> wrote") == 2


def test_the_registry_counts_are_the_release_counts() -> None:
    """Each oracle is 3 replicates x (released rows + single mutants) of its library."""
    from torchcell.verification.runners import PROTEIN_INTERACTION_SCORE_DATASETS

    assert {
        name: spec["expected_count"]
        for name, spec in PROTEIN_INTERACTION_SCORE_DATASETS.items()
    } == {
        "ppi_trans_diss2018": 3 * (d.TRANS.expected_rows + d.TRANS.expected_singles),
        "ppi_cis_diss2018": 3 * (d.CIS.expected_rows + d.CIS.expected_singles),
    }
    assert {
        name: spec["provenance"].sha256
        for name, spec in PROTEIN_INTERACTION_SCORE_DATASETS.items()
    } == {"ppi_trans_diss2018": d.TRANS_SHA256, "ppi_cis_diss2018": d.CIS_SHA256}
