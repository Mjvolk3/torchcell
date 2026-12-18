# tests/torchcell/datasets/scerevisiae/test_sharifpoor2012.py
# [[tests.torchcell.datasets.scerevisiae.test_sharifpoor2012]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_sharifpoor2012.py
"""Sharifpoor 2012 loaders: Tables S3, S4 and S7 as records, S4/S6 rows held out.

The supplementary workbook is written synthetically with openpyxl into ``<root>/raw/``
so PyG never calls ``download()``; ``process()`` runs for real. The synthetic sheets
carry the shapes the real ones do: the asterisked ORF cell and the integer-zero p-value
of Table S3, the citation-in-place-of-a-value rows and the twice-printed pair of Table
S4, the two headed lists of Table S6, and the ``_damp`` / ``_tsq`` query cells and the
twice-printed pair of Table S7. No genome is consulted.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.data import Organism
from torchcell.datamodels.media import SGA_DM_SELECTION
from torchcell.datamodels.schema import (
    GeneAdditionPerturbation,
    GeneInteractionExperiment,
    GeneInteractionExperimentReference,
    SgaDampPerturbation,
    SgaNatMxDeletionPerturbation,
    SgaTsAllelePerturbation,
)
from torchcell.datasets.scerevisiae import sharifpoor2012 as m

_SDL_ROWS: list[tuple[Any, ...]] = [
    ("YBL009W", "ALK2", "YPR058W", "YMC1", -0.504, 1.843e-06),
    ("YDR507C", "GIN4", "YMR306W*", "YMR306W*", -0.339, 0.001928),
    ("YDR283C", "GCN2", "YMR198W", "CIK1", -0.356, 0),
]
_SPOT_ROWS: list[tuple[Any, ...]] = [
    ("YJL095W", "BCK1", "YHL007C", "STE20", -0.91, "High"),
    ("YDR507C", "GIN4", "YGL003C", "CDH1", -0.516, "High"),
    ("YDR507C", "GIN4", "YGL003C", "CDH1", -0.223, "High"),
    ("YDR507C", "GIN4", "YHR135C", "YCK1", -0.0556, "Medium"),
    ("YPL031C", "PHO85", "YHR075C", "PPE1", "Sopko et al, 2006", "Sopko et al, 2006"),
    ("YNL298W", "CLA4", "YAL001C", "TFC3", -0.1, "Low"),
    ("YPL031C", "PHO85", "YFR034C", "PHO4", "Sopko et al, 2006", "Sopko et al, 2006"),
]
_SGA_ROWS: list[tuple[Any, ...]] = [
    ("YAL017W", "PSK1", "YBL007C", "SLA1", -0.082, 0.00879, "QA"),
    ("YAL025C_damp", "MAK16", "YJL095W", "BCK1", -0.2, 0.01, "A"),
    ("YDR189W_tsq251", "SLY1", "YHR030C", "SLT2", 0.12, 0, "A"),
    ("YDL101C", "DUN1", "YBR274W", "CHK1", -0.462, 1.18e-24, "Q"),
    ("YDL101C", "DUN1", "YBR274W", "CHK1", -0.4624, 1.1816e-24, "A"),
]
_SGA_SEVENTH_HEADER = (
    "Kinase query or array?       (Q: Query, A: Array, QA: query and array)"
)


def _write_workbook(
    path: Path,
    *,
    sdl_rows: list[tuple[Any, ...]] = _SDL_ROWS,
    spot_rows: list[tuple[Any, ...]] = _SPOT_ROWS,
    sga_rows: list[tuple[Any, ...]] = _SGA_ROWS,
    sdl_header: tuple[str, ...] = m.SDL_HEADER,
) -> None:
    """The four sheets the loader reads, laid out as the release lays them out."""
    workbook = openpyxl.Workbook()
    s3 = workbook.active
    s3.title = m.SHEET_SDL
    s3.append(["TABLE S3- The SDL scored interaction network |ε|≥0.2, P<0.05"])
    s3.append([None])
    s3.append(list(sdl_header))
    for row in sdl_rows:
        s3.append(list(row))
    s3.append([None, None, None, None, None, None])
    s4 = workbook.create_sheet(m.SHEET_SPOT)
    s4.append(["TABLE S4- The confirmed SDL interaction network"])
    s4.append([None])
    s4.append(list(m.SPOT_HEADER))
    for row in spot_rows:
        s4.append(list(row))
    s6 = workbook.create_sheet(m.SHEET_CONDITIONAL)
    s6.append(["Table S6- Conditional SDL interactions for hog1Δ and cmk1Δ"])
    s6.append([m.CONDITIONAL_HEADINGS[0]])
    s6.append(["YOR188W", "MSB1"])
    s6.append(["YOR151C", "RPB2"])
    s6.append([None, None])
    s6.append([m.CONDITIONAL_HEADINGS[1]])
    s6.append(["YBR088C", "POL30"])
    s7 = workbook.create_sheet(m.SHEET_SGA)
    s7.append(["Table S7- Positive and negative genetic interactions of the kinome"])
    s7.append([*m.SGA_HEADER, _SGA_SEVENTH_HEADER])
    for row in sga_rows:
        s7.append(list(row))
    s7.append([None] * 7)
    workbook.save(path)


def _root(tmp_path: Path, slug: str, **kwargs: Any) -> Path:
    root = tmp_path / slug
    (root / "raw").mkdir(parents=True)
    _write_workbook(root / "raw" / m.XLSX_NAME, **kwargs)
    return root


def _by_type(record: dict[str, Any], perturbation_type: str) -> dict[str, Any]:
    """The one perturbation of a stored record with the given type."""
    hits = [
        p
        for p in record["experiment"]["genotype"]["perturbations"]
        if p["perturbation_type"] == perturbation_type
    ]
    assert len(hits) == 1
    found: dict[str, Any] = hits[0]
    return found


def _accounting(root: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (root / "preprocess" / "release_accounting.json").read_text()
    )
    return loaded


# --------------------------------------------------------------------------- #
# Table S3: the screen.
# --------------------------------------------------------------------------- #
def test_sdl_screen_stores_every_row(tmp_path: Path) -> None:
    root = _root(tmp_path, "sdl_sharifpoor2012")
    dataset = m.SdlSharifpoor2012Dataset(root=str(root))
    assert dataset.organism is Organism.scerevisiae
    assert dataset.experiment_class is GeneInteractionExperiment
    assert dataset.reference_class is GeneInteractionExperimentReference
    assert dataset.raw_file_names == [m.XLSX_NAME]
    assert len(dataset) == 3

    first = dataset[0]
    assert first["experiment"]["dataset_name"] == "SdlSharifpoor2012Dataset"
    deletion = _by_type(first, "sga_natmx_deletion")
    assert deletion["systematic_gene_name"] == "YBL009W"
    assert deletion["perturbed_gene_name"] == "ALK2"
    assert deletion["strain_id"] == "YBL009W"
    addition = _by_type(first, "gene_addition")
    assert addition["systematic_gene_name"] == "YPR058W"
    assert addition["perturbed_gene_name"] == "YMC1"
    assert addition["is_heterologous"] is False
    assert addition["source_organism"] == "Saccharomyces cerevisiae"
    assert addition["localization"] == "episomal_replicon"
    assert addition["replicon_statement"] == "multicopy plasmid"
    assert addition["construct_name"] == "pEGH-GAL1/10-GST-ORF-URA3"
    assert addition["placement"] is None
    assert [g["field"] for g in addition["provenance_gaps"]] == ["placement"]
    phenotype = first["experiment"]["phenotype"]
    assert phenotype["gene_interaction"] == -0.504
    assert phenotype["gene_interaction_p_value"] == 1.843e-06
    assert phenotype["graph_level"] == "edge"
    assert phenotype["n_samples"] == 8
    assert phenotype["sample_unit"] == "colony"

    environment = first["experiment"]["environment"]
    assert environment["temperature"]["value"] == 30.0
    assert environment["duration_hours"] is None
    media = environment["media"]
    assert media["name"] == "SG-Ura/Arg/His/Lys+ canavanine + thialysine +cloNAT"
    assert media["state"] == "solid"
    assert [c["name"] for c in media["dropouts"]] == [
        m._URA.name,
        m._ARG.name,
        m._HIS.name,
        m._LYS.name,
    ]
    galactose = [c for c in media["components"] if c["role"] == "carbon_source"]
    assert len(galactose) == 1
    assert galactose[0]["concentration"]["value"] == 2.0
    drugs = [c for c in media["components"] if c["role"] == "selection_agent"]
    assert len(drugs) == 3
    assert {c["concentration"]["value"] for c in drugs} == {100.0}

    reference = first["reference"]
    assert reference["phenotype_reference"]["gene_interaction"] == 0.0
    assert reference["genome_reference"]["strain"] == "S288C"
    assert first["publication"]["doi"] == "10.1101/gr.129213.111"
    assert first["publication"]["pubmed_id"] == "22282571"


def test_sdl_screen_keeps_asterisk_and_integer_zero_p(tmp_path: Path) -> None:
    root = _root(tmp_path, "sdl_sharifpoor2012")
    dataset = m.SdlSharifpoor2012Dataset(root=str(root))
    starred = _by_type(dataset[1], "gene_addition")
    assert starred["systematic_gene_name"] == "YMR306W*"
    assert starred["perturbed_gene_name"] == "YMR306W*"
    zero = dataset[2]["experiment"]["phenotype"]
    assert zero["gene_interaction"] == -0.356
    assert zero["gene_interaction_p_value"] == 0.0
    assert isinstance(zero["gene_interaction_p_value"], float)


def test_sdl_screen_ledgers(tmp_path: Path) -> None:
    root = _root(tmp_path, "sdl_sharifpoor2012")
    m.SdlSharifpoor2012Dataset(root=str(root))
    accounting = _accounting(root)
    assert accounting["sheet"] == "Table S3-SDL dataset"
    assert accounting["workbook_sha256"] == m.XLSX_SHA256
    assert accounting["n_released_rows"] == 3
    assert accounting["n_stored"] == 3
    assert accounting["n_held_out"] == 0
    assert accounting["n_pairs_on_more_than_one_row"] == 0
    assert accounting["n_related_rows_not_stored"] == 3
    assert accounting["related_rows_rule"] == m.HELD_OUT_CONDITIONAL_RULE
    assert accounting["related_rows"] == [
        {
            "row_index": 3,
            "heading": "HOG1 interactions (78)",
            "sdl_orf": "YOR188W",
            "sdl_gene": "MSB1",
        },
        {
            "row_index": 4,
            "heading": "HOG1 interactions (78)",
            "sdl_orf": "YOR151C",
            "sdl_gene": "RPB2",
        },
        {
            "row_index": 7,
            "heading": "CMK1 interactions (11)",
            "sdl_orf": "YBR088C",
            "sdl_gene": "POL30",
        },
    ]
    lines = (root / "preprocess" / "data.csv").read_text().splitlines()
    assert lines[0] == "row_index," + ",".join(m.SDL_HEADER)
    assert lines[1] == "4,YBL009W,ALK2,YPR058W,YMC1,-0.504,1.843e-06"
    assert len(lines) == 4
    sourced = json.loads((root / "preprocess" / "sourced_values.json").read_text())
    assert sorted(sourced) == sorted(m.SOURCED_VALUES)
    assert sourced["sdl_n_samples"]["value"] == 8
    assert sourced["sdl_n_samples"]["provenance"]["sha256"] == m.PAPER_MD_SHA256
    assert sourced["spot_score"]["provenance"]["source_uri"] == "si/si2.md"
    assert sourced["construct_name"]["provenance"]["sha256"] == m.XLSX_SHA256


# --------------------------------------------------------------------------- #
# Table S4: the spot assay.
# --------------------------------------------------------------------------- #
def test_spot_assay_stores_valued_rows_and_holds_out_citations(tmp_path: Path) -> None:
    root = _root(tmp_path, "sdl_spot_assay_sharifpoor2012")
    dataset = m.SdlSpotAssaySharifpoor2012Dataset(root=str(root))
    assert len(dataset) == 5
    first = dataset[0]
    assert _by_type(first, "sga_natmx_deletion")["systematic_gene_name"] == "YJL095W"
    assert _by_type(first, "gene_addition")["systematic_gene_name"] == "YHL007C"
    phenotype = first["experiment"]["phenotype"]
    assert phenotype["gene_interaction"] == -0.91
    assert phenotype["gene_interaction_p_value"] is None
    assert phenotype["n_samples"] is None
    assert [g["field"] for g in phenotype["provenance_gaps"]] == [
        "gene_interaction_p_value",
        "n_samples",
    ]
    environment = first["experiment"]["environment"]
    assert environment["temperature"]["value"] == 30.0
    assert environment["duration_hours"] == 72.0
    media = environment["media"]
    assert media["name"] == "SG-U+cloNat"
    assert [c["name"] for c in media["dropouts"]] == [m._URA.name]
    galactose = [c for c in media["components"] if c["role"] == "carbon_source"]
    assert galactose[0]["concentration"] is None
    assert len([c for c in media["components"] if c["role"] == "selection_agent"]) == 1

    # The pair printed twice is two records with the two released values, in order.
    assert dataset[1]["experiment"]["phenotype"]["gene_interaction"] == -0.516
    assert dataset[2]["experiment"]["phenotype"]["gene_interaction"] == -0.223
    assert dataset[4]["experiment"]["phenotype"]["gene_interaction"] == -0.1

    accounting = _accounting(root)
    assert accounting["n_released_rows"] == 7
    assert accounting["n_stored"] == 5
    assert accounting["n_held_out"] == 2
    assert accounting["held_out_rule"] == m.HELD_OUT_SPOT_RULE
    assert accounting["held_out_rows"] == [
        {
            "row_index": 8,
            "kinase_orf": "YPL031C",
            "kinase_gene": "PHO85",
            "sdl_orf": "YHR075C",
            "sdl_gene": "PPE1",
            "value_cell": "Sopko et al, 2006",
            "bin_cell": "Sopko et al, 2006",
        },
        {
            "row_index": 10,
            "kinase_orf": "YPL031C",
            "kinase_gene": "PHO85",
            "sdl_orf": "YFR034C",
            "sdl_gene": "PHO4",
            "value_cell": "Sopko et al, 2006",
            "bin_cell": "Sopko et al, 2006",
        },
    ]
    assert accounting["n_pairs_on_more_than_one_row"] == 1
    assert accounting["n_rows_beyond_first_of_pair"] == 1
    lines = (root / "preprocess" / "data.csv").read_text().splitlines()
    assert lines[4] == "7,YDR507C,GIN4,YHR135C,YCK1,-0.0556,Medium"
    assert len(lines) == 6


# --------------------------------------------------------------------------- #
# Table S7: the SGA scores.
# --------------------------------------------------------------------------- #
def test_sga_stores_every_row_with_query_kinds(tmp_path: Path) -> None:
    root = _root(tmp_path, "dmi_sharifpoor2012")
    dataset = m.DmiSharifpoor2012Dataset(root=str(root))
    assert len(dataset) == 5

    first = dataset[0]
    query = _by_type(first, "sga_natmx_deletion")
    assert query["systematic_gene_name"] == "YAL017W"
    assert query["perturbed_gene_name"] == "PSK1"
    assert query["strain_id"] == "YAL017W"
    array = _by_type(first, "sga_kanmx_deletion")
    assert array["systematic_gene_name"] == "YBL007C"
    assert array["perturbed_gene_name"] == "SLA1"
    assert array["strain_id"] == "YBL007C"
    phenotype = first["experiment"]["phenotype"]
    assert phenotype["gene_interaction"] == -0.082
    assert phenotype["gene_interaction_p_value"] == 0.00879
    assert phenotype["n_samples"] is None
    assert [g["field"] for g in phenotype["provenance_gaps"]] == ["n_samples"]
    environment = first["experiment"]["environment"]
    assert environment["temperature"] is None
    assert [g["field"] for g in environment["provenance_gaps"]] == ["temperature"]
    assert environment["media"]["name"] == SGA_DM_SELECTION.name
    assert environment["media"]["provenance"][-1]["quote"].startswith(
        "For analysis of growth defects in double deletion mutants"
    )

    damp = _by_type(dataset[1], "damp")
    assert damp["systematic_gene_name"] == "YAL025C"
    assert damp["strain_id"] == "YAL025C_damp"
    ts = _by_type(dataset[2], "temperature_sensitive_allele")
    assert ts["systematic_gene_name"] == "YDR189W"
    assert ts["perturbed_gene_name"] == "SLY1"
    assert ts["strain_id"] == "YDR189W_tsq251"
    assert dataset[2]["experiment"]["phenotype"]["gene_interaction_p_value"] == 0.0

    # The pair printed twice (kinase as query, then as array) is two records.
    assert dataset[3]["experiment"]["phenotype"]["gene_interaction"] == -0.462
    assert dataset[4]["experiment"]["phenotype"]["gene_interaction"] == -0.4624
    assert dataset[4]["experiment"]["phenotype"]["gene_interaction_p_value"] == (
        1.1816e-24
    )

    accounting = _accounting(root)
    assert accounting["n_released_rows"] == 5
    assert accounting["n_stored"] == 5
    assert accounting["n_held_out"] == 0
    assert accounting["n_pairs_on_more_than_one_row"] == 1
    assert accounting["n_rows_beyond_first_of_pair"] == 1
    lines = (root / "preprocess" / "data.csv").read_text().splitlines()
    assert lines[0] == "row_index," + ",".join(m.SGA_HEADER) + ",kinase_side"
    assert lines[2] == "4,YAL025C_damp,MAK16,YJL095W,BCK1,-0.2,0.01,A"


def test_sga_cross_printed_twice_is_stored_once(tmp_path: Path) -> None:
    # Sheet rows 1966 (DUN1's query block, flag Q) and 3710 (BCK1's array block, flag
    # QA) print one cross twice: equal in columns A to F, the flag aside. The first
    # printed row is the record; the later row is in the dropped-records ledger.
    printed_twice = [
        ("YDL101C", "DUN1", "YJL095W", "BCK1", 0.098, 0.00414, "Q"),
        ("YDL101C", "DUN1", "YJL095W", "BCK1", 0.098, 0.00414, "QA"),
    ]
    root = _root(tmp_path, "dmi_sharifpoor2012", sga_rows=_SGA_ROWS + printed_twice)
    dataset = m.DmiSharifpoor2012Dataset(root=str(root))
    assert len(dataset) == 6
    assert dataset[5]["experiment"]["phenotype"]["gene_interaction"] == 0.098
    experiments = [dataset[i]["experiment"] for i in range(6)]
    assert all(
        experiments[i] != experiments[j] for i in range(6) for j in range(i + 1, 6)
    )
    # The two DUN1 x CHK1 rows print different values: both stay records.
    assert dataset[3]["experiment"]["phenotype"]["gene_interaction"] == -0.462
    assert dataset[4]["experiment"]["phenotype"]["gene_interaction"] == -0.4624

    rows = m.read_sga(root / "raw" / m.XLSX_NAME)
    repeats = m.sga_measurement_repeats(rows)
    assert [[r.row_index for r in group] for group in repeats] == [[8, 9]]
    kept, dropped = m.split_printed_twice(rows)
    assert [r.row_index for r in kept] == [3, 4, 5, 6, 7, 8]
    assert [r.model_dump() for r in dropped] == [
        {
            "row_index": 9,
            "query_cell": "YDL101C",
            "query_gene": "DUN1",
            "array_orf": "YJL095W",
            "array_gene": "BCK1",
            "score": 0.098,
            "p_value": 0.00414,
            "kinase_side": "QA",
            "repeats_row_index": 8,
            "repeats_kinase_side": "Q",
            "reason": m.SGA_PRINTED_TWICE_RULE,
        }
    ]

    ledger = json.loads((root / "preprocess" / "dropped_records.json").read_text())
    assert (
        ledger["source_records"],
        ledger["kept_records"],
        ledger["dropped_records"],
    ) == (7, 6, 1)
    assert ledger["rule"] == m.SGA_PRINTED_TWICE_RULE
    assert ledger["rule"].startswith("the source printed one measurement twice")
    assert [row["row_index"] for row in ledger["rows"]] == [9]
    accounting = _accounting(root)
    assert (
        accounting["n_released_rows"],
        accounting["n_stored"],
        accounting["n_held_out"],
    ) == (7, 6, 1)
    assert accounting["held_out_rows"] == ledger["rows"]
    assert accounting["duplicate_rule"] == m.SGA_DUPLICATE_RULE
    # Only the DUN1 x CHK1 pair with two different values remains repeated.
    assert accounting["n_pairs_on_more_than_one_row"] == 1
    lines = (root / "preprocess" / "data.csv").read_text().splitlines()
    assert lines[-1] == "8,YDL101C,DUN1,YJL095W,BCK1,0.098,0.00414,Q"
    assert len(lines) == 7


def test_sga_query_kinds_and_refusal() -> None:
    assert isinstance(m.sga_query("YAL017W", "PSK1"), SgaNatMxDeletionPerturbation)
    assert isinstance(m.sga_query("YAL025C_damp", "MAK16"), SgaDampPerturbation)
    assert isinstance(m.sga_query("YDR189W_tsq251", "SLY1"), SgaTsAllelePerturbation)
    with pytest.raises(ValueError, match="Table S7 query cell of unknown form"):
        m.sga_query("YAL017W_sn12", "PSK1")


def test_record_parts() -> None:
    deletion = m.kinase_deletion("YBL009W", "ALK2")
    assert isinstance(deletion, SgaNatMxDeletionPerturbation)
    assert deletion.strain_id == "YBL009W"
    addition = m.gst_orf_overexpression("YER109C*", "YER109C*")
    assert isinstance(addition, GeneAdditionPerturbation)
    assert addition.systematic_gene_name == "YER109C*"
    assert addition.gene_namespace == "scerevisiae_s288c_sgd_systematic"
    assert m.SGA_MEDIA.components == SGA_DM_SELECTION.components
    assert len(m.SGA_MEDIA.provenance) == len(SGA_DM_SELECTION.provenance) + 1


# --------------------------------------------------------------------------- #
# Readers refuse a sheet that is not the released shape.
# --------------------------------------------------------------------------- #
def test_reader_refuses_missing_header(tmp_path: Path) -> None:
    path = tmp_path / "wrong.xlsx"
    _write_workbook(path, sdl_header=("Kinase", "Gene", "ORF", "Name", "e", "P"))
    with pytest.raises(ValueError, match="expected one header row"):
        m.read_sdl_screen(path)


def test_reader_refuses_text_where_a_number_is_released(tmp_path: Path) -> None:
    path = tmp_path / "text.xlsx"
    _write_workbook(
        path, sdl_rows=[("YBL009W", "ALK2", "YPR058W", "YMC1", "n/a", 0.01)]
    )
    with pytest.raises(ValueError, match="row 4: ε-Score is not a number: 'n/a'"):
        m.read_sdl_screen(path)


def test_reader_refuses_non_text_identifier(tmp_path: Path) -> None:
    path = tmp_path / "ident.xlsx"
    _write_workbook(path, sdl_rows=[("YBL009W", "ALK2", 17, "YMC1", -0.5, 0.01)])
    with pytest.raises(ValueError, match=r"row 4: SDL \(ORF\) is not text: 17"):
        m.read_sdl_screen(path)


def test_reader_refuses_unknown_bin(tmp_path: Path) -> None:
    path = tmp_path / "bin.xlsx"
    _write_workbook(
        path, spot_rows=[("YJL095W", "BCK1", "YHL007C", "STE20", -0.91, "Higher")]
    )
    with pytest.raises(ValueError, match="row 4: unknown confidence bin 'Higher'"):
        m.read_sdl_spot(path)


def test_reader_refuses_unknown_kinase_side(tmp_path: Path) -> None:
    path = tmp_path / "side.xlsx"
    _write_workbook(
        path, sga_rows=[("YAL017W", "PSK1", "YBL007C", "SLA1", -0.082, 0.00879, "X")]
    )
    with pytest.raises(ValueError, match="row 3: unknown kinase side 'X'"):
        m.read_sga(path)


def test_readers_on_the_synthetic_workbook(tmp_path: Path) -> None:
    path = tmp_path / "ok.xlsx"
    _write_workbook(path)
    screen = m.read_sdl_screen(path)
    assert [r.row_index for r in screen] == [4, 5, 6]
    kept, held = m.read_sdl_spot(path)
    assert [r.confidence_bin for r in kept] == ["High", "High", "High", "Medium", "Low"]
    assert [r.row_index for r in held] == [8, 10]
    assert [r.heading for r in m.read_conditional_sdl(path)] == [
        "HOG1 interactions (78)",
        "HOG1 interactions (78)",
        "CMK1 interactions (11)",
    ]
    assert [r.kinase_side for r in m.read_sga(path)] == ["QA", "A", "A", "Q", "A"]


# --------------------------------------------------------------------------- #
# Retrieval and the build entry.
# --------------------------------------------------------------------------- #
def test_download_links_from_the_raw_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data_root"
    mirror = data_root / "torchcell-raw" / m.CITATION_KEY / "si"
    mirror.mkdir(parents=True)
    _write_workbook(mirror / m.XLSX_NAME)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    assert m.raw_mirror_dir() == data_root / "torchcell-raw" / m.CITATION_KEY
    calls: list[tuple[str, str, str]] = []

    def fake_link(src: Any, dest: Any, expected: str) -> None:
        calls.append((str(src), str(dest), expected))
        os.symlink(src, dest)

    monkeypatch.setattr(m, "link_verified", fake_link)
    root = tmp_path / "sdl_sharifpoor2012"
    dataset = m.SdlSharifpoor2012Dataset(root=str(root))
    assert calls == [
        (str(mirror / m.XLSX_NAME), str(root / "raw" / m.XLSX_NAME), m.XLSX_SHA256)
    ]
    assert len(dataset) == 3
    # A second download with the file in place returns without linking again.
    dataset.download()
    assert len(calls) == 1


def test_download_refuses_an_absent_mirror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "empty"))
    with pytest.raises(FileNotFoundError, match="raw mirror file .* is absent"):
        m.DmiSharifpoor2012Dataset(root=str(tmp_path / "dmi_sharifpoor2012"))


def test_base_stubs(tmp_path: Path) -> None:
    root = _root(tmp_path, "sdl_sharifpoor2012")
    dataset = m.SdlSharifpoor2012Dataset(root=str(root))
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()


def test_main_builds_the_three_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import dotenv

    data_root = tmp_path / "data_root"
    for slug in (
        "sdl_sharifpoor2012",
        "sdl_spot_assay_sharifpoor2012",
        "dmi_sharifpoor2012",
    ):
        _root(data_root / "data" / "torchcell", slug)
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: True)
    m.main()
    out = capsys.readouterr().out
    assert "sdl_sharifpoor2012 len = 3" in out
    assert "sdl_spot_assay_sharifpoor2012 len = 5" in out
    assert "dmi_sharifpoor2012 len = 5" in out


# --------------------------------------------------------------------------- #
# The real mirror: quotes and released row counts (skipped where it is absent).
# --------------------------------------------------------------------------- #
def _mirror(tree: str) -> Path:
    return Path(os.environ.get("DATA_ROOT", "/nonexistent")) / tree / m.CITATION_KEY


@pytest.mark.data
def test_every_quote_is_in_the_mirrored_text() -> None:
    library = _mirror("torchcell-library")
    if not (library / m.PAPER_MD).exists():
        pytest.skip("library mirror absent")
    texts = {
        m.PAPER_MD: (library / m.PAPER_MD).read_text(),
        m.SI_METHODS_MD: (library / m.SI_METHODS_MD).read_text(),
    }
    for key, sourced in m.SOURCED_VALUES.items():
        uri = sourced.provenance.source_uri
        if uri in texts:
            assert sourced.quote in texts[uri], key
    for quote in (
        m._SYNTHETIC_RECIPE_QUOTE,
        m._DROPOUT_QUOTE,
        m._DRUG_QUOTE,
        m._SCREEN_PLATE_QUOTE,
        m._SPOT_PLATE_QUOTE,
    ):
        assert quote in texts[m.SI_METHODS_MD], quote


@pytest.mark.data
def test_released_row_counts_on_the_pinned_workbook() -> None:
    path = _mirror("torchcell-raw") / m.XLSX_RELPATH
    if not path.exists():
        pytest.skip("raw mirror absent")
    screen = m.read_sdl_screen(path)
    assert len(screen) == 934
    assert len({r.kinase_orf for r in screen}) == 69
    assert sorted(r.sdl_orf for r in screen if r.sdl_orf.endswith("*")) == [
        "YER109C*",
        "YMR306W*",
    ]
    assert (screen[0].kinase_orf, screen[0].sdl_orf, screen[0].score) == (
        "YBL009W",
        "YPR058W",
        -0.504,
    )
    kept, held = m.read_sdl_spot(path)
    assert (len(kept), len(held)) == (626, 65)
    assert {r.kinase_gene for r in held} == {"PHO85"}
    assert (kept[0].kinase_gene, kept[0].sdl_gene) == ("BCK1", "STE20")
    assert kept[0].score == -0.9101658449720702
    conditional = m.read_conditional_sdl(path)
    assert [
        sum(r.heading == h for r in conditional) for h in m.CONDITIONAL_HEADINGS
    ] == [78, 11]
    sga = m.read_sga(path)
    assert len(sga) == 7427
    assert sum(r.query_cell.endswith("_damp") for r in sga) == 158
    assert sum("_tsq" in r.query_cell for r in sga) == 441
    assert (sga[0].query_cell, sga[0].array_orf, sga[0].score, sga[0].p_value) == (
        "YAL017W",
        "YBL007C",
        -0.082,
        0.00879,
    )


def _block_of(rows: list[m.SgaRow], i: int) -> tuple[str, str]:
    """The kinase block of sheet-order row ``i``: ("query", cell) or ("array", ORF).

    A block is a run of rows that share the query cell (one kinase as the query) or the
    array ORF (one kinase as the array strain); a row belongs to the longer of its two
    runs.
    """

    def run(value: Any, key: Any) -> int:
        lo = hi = i
        while lo > 0 and key(rows[lo - 1]) == value:
            lo -= 1
        while hi < len(rows) - 1 and key(rows[hi + 1]) == value:
            hi += 1
        return hi - lo + 1

    def query(r: m.SgaRow) -> str:
        return r.query_cell

    def array(r: m.SgaRow) -> str:
        return r.array_orf

    if run(rows[i].query_cell, query) >= run(rows[i].array_orf, array):
        return ("query", rows[i].query_cell)
    return ("array", rows[i].array_orf)


@pytest.mark.data
def test_table_s7_prints_36_measurements_twice() -> None:
    path = _mirror("torchcell-raw") / m.XLSX_RELPATH
    if not path.exists():
        pytest.skip("raw mirror absent")
    rows = m.read_sga(path)
    # Columns H to K of the sheet are empty on every row: G is the last released cell.
    sheet = m._sheet(path, m.SHEET_SGA)
    assert all(all(c is None for c in row[7:]) for row in sheet)

    by_pair: dict[tuple[str, str], list[m.SgaRow]] = {}
    for row in rows:
        by_pair.setdefault((row.query_cell, row.array_orf), []).append(row)
    repeated = [group for group in by_pair.values() if len(group) > 1]
    assert sorted(len(group) for group in repeated) == [2] * 47
    every_cell = [
        g
        for g in repeated
        if len({r.model_dump_json(exclude={"row_index"}) for r in g}) == 1
    ]
    flag_only = [
        g
        for g in repeated
        if g not in every_cell
        and len({(r.score, r.p_value, r.query_gene, r.array_gene) for r in g}) == 1
    ]
    assert (len(every_cell), len(flag_only)) == (23, 13)
    assert all(sorted(r.kinase_side for r in g) == ["Q", "QA"] for g in flag_only)

    repeats = m.sga_measurement_repeats(rows)
    assert sum(len(g) - 1 for g in repeats) == m.SGA_ROWS_PRINTED_TWICE == 36
    kept, dropped = m.split_printed_twice(rows)
    assert (len(rows), len(kept), len(dropped)) == (
        m.SGA_RELEASED_ROWS,
        m.SGA_RECORDS,
        m.SGA_ROWS_PRINTED_TWICE,
    )
    assert m.SGA_RECORDS == 7391
    # Of the 47 repeated pairs only the 11 printed with two different values remain.
    kept_pairs: dict[tuple[str, str], int] = {}
    for row in kept:
        kept_pairs[(row.query_cell, row.array_orf)] = (
            kept_pairs.get((row.query_cell, row.array_orf), 0) + 1
        )
    assert sorted(n for n in kept_pairs.values() if n > 1) == [2] * 11
    assert all(d.repeats_row_index < d.row_index for d in dropped)
    assert sorted(g[0].row_index for g in repeats) == sorted(
        g[0].row_index for g in every_cell + flag_only
    )
    # Sheet rows of the two examples the build preflight printed (LMDB key = row - 3).
    pairs = {tuple(r.row_index for r in g) for g in repeats}
    assert {(1966, 3710), (2034, 4146)} <= pairs

    # Each repeat is one cross listed under both of its kinases: one row in the query
    # kinase's query block, the other in the array kinase's array block.
    index = {r.row_index: i for i, r in enumerate(rows)}
    for group in repeats:
        blocks = sorted(_block_of(rows, index[r.row_index]) for r in group)
        assert blocks == [("array", group[0].array_orf), ("query", group[0].query_cell)]
    # The flag is constant within every kinase block: it labels the block, not the cross.
    flags: dict[tuple[str, str], set[str]] = {}
    for i, row in enumerate(rows):
        flags.setdefault(_block_of(rows, i), set()).add(row.kinase_side)
    assert all(len(v) == 1 for v in flags.values())
    kinds = [kind for kind, _ in flags]
    assert (kinds.count("query"), kinds.count("array")) == (75, 36)
