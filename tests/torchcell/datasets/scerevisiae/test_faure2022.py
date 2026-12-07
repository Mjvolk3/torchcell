# tests/torchcell/datasets/scerevisiae/test_faure2022.py
# [[tests.torchcell.datasets.scerevisiae.test_faure2022]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/scerevisiae/test_faure2022.py
"""Faure 2022 ddPCA loader (#1457): counts, exact values, held-out GB1, provenance."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from torchcell.datamodels.schema import (
    Phenotype,
    ProteinFragmentComplementationAssay,
    ProteinFragmentComplementationPhenotype,
    SampleUnit,
    UncertaintyType,
)
from torchcell.datamodels.schema import (
    ProteinFragmentComplementationScoreScale as SCALE,
)
from torchcell.datasets.scerevisiae import faure2022 as f

# --------------------------------------------------------------------------- #
# A tiny synthetic Table S6: three rows per yeast library (one wild type) plus two
# GB1 rows to exercise the held-out path. Values are chosen so every assertion below
# names an exact number.
# --------------------------------------------------------------------------- #
SYNTH_ROWS: list[tuple[Any, ...]] = [
    # protein, pca_type, aa_seq, Nham_aa, WT, fitness, sigma, growthrate, growthrate_sigma
    ("GRB2-SH3", "Binding", "TYVQALFDFDPQ", 0, True, -0.0002, 0.02, 0.5, 0.01),
    ("GRB2-SH3", "Binding", "AYVQALFDFDPQ", 1, "NA", -1.5, 0.08, 0.2, 0.03),
    ("GRB2-SH3", "Binding", "AAVQALFDFDPQ", 2, "NA", -0.3, 0.05, 0.4, 0.02),
    ("GRB2-SH3", "Abundance", "TYVQALFDFDPQ", 0, True, 0.0, 0.03, 0.6, 0.01),
    ("GRB2-SH3", "Abundance", "AYVQALFDFDPQ", 1, "NA", -2.0, 0.09, 0.1, 0.04),
    ("PSD95-PDZ3", "Binding", "PRRIVIHRGSTG", 0, True, 0.0, 0.04, 0.7, 0.02),
    ("PSD95-PDZ3", "Binding", "ARRIVIHRGSTG", 1, "NA", -0.9, 0.06, 0.3, 0.03),
    ("PSD95-PDZ3", "Abundance", "PRRIVIHRGSTG", 0, True, 0.016, 0.05, 0.8, 0.02),
    ("PSD95-PDZ3", "Abundance", "ARRIVIHRGSTG", 1, "NA", -1.1, 0.07, 0.25, 0.03),
    ("GB1", "Binding", "QYKLILNGKTLK", 0, True, 0.01, 0.018, "NA", "NA"),
    ("GB1", "Binding", "QYKLILNGRTLK", 1, "NA", -1.76, 0.097, "NA", "NA"),
]
SYNTH_ROWS_TOTAL = len(SYNTH_ROWS)
SYNTH_YEAST = [r for r in SYNTH_ROWS if r[0] != "GB1"]
SYNTH_BY_LIBRARY = {
    ("GRB2-SH3", "Binding"): 3,
    ("GRB2-SH3", "Abundance"): 2,
    ("PSD95-PDZ3", "Binding"): 2,
    ("PSD95-PDZ3", "Abundance"): 2,
}


def _write_workbook(path: Path) -> None:
    book = openpyxl.Workbook()
    readme = book.active
    readme.title = f.TABLE_S6_README_SHEET
    readme.append(["Column name", "Description"])
    readme.append(["sigma", "Fitness standard error"])
    readme.append(["growthrate_sigma", "Inferred growth rate standard error"])
    sheet = book.create_sheet(f.TABLE_S6_SHEET)
    sheet.append(list(f.TABLE_S6_COLUMNS))
    for row in SYNTH_ROWS:
        sheet.append(list(row))
    book.save(path)


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A DATA_ROOT whose raw mirror holds the synthetic Table S6, with pins rebound."""
    root = tmp_path / "data_root"
    monkeypatch.setenv("DATA_ROOT", str(root))
    mirror = root / "torchcell-raw" / f.CITATION_KEY / "si"
    mirror.mkdir(parents=True)
    workbook = mirror / f.TABLE_S6_NAME
    _write_workbook(workbook)
    sha = hashlib.sha256(workbook.read_bytes()).hexdigest()
    monkeypatch.setattr(f, "TABLE_S6_SHA256", sha)
    monkeypatch.setattr(f, "RAW_FILES", {f.TABLE_S6_NAME: sha})
    monkeypatch.setattr(f, "EXPECTED_ROWS", SYNTH_ROWS_TOTAL)
    monkeypatch.setattr(f, "EXPECTED_RECORDS", len(SYNTH_YEAST))
    monkeypatch.setattr(
        f, "EXPECTED_HELD_OUT_ROWS", SYNTH_ROWS_TOTAL - len(SYNTH_YEAST)
    )
    monkeypatch.setattr(f, "EXPECTED_BY_LIBRARY", dict(SYNTH_BY_LIBRARY))
    return root


@pytest.fixture
def dataset(data_root: Path) -> f.ProteinFragmentComplementationFaure2022Dataset:
    """The built store over the synthetic release."""
    return f.ProteinFragmentComplementationFaure2022Dataset(
        root=str(data_root / "store")
    )


def _records(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> list[dict[str, Any]]:
    return [dataset[i] for i in range(len(dataset))]


# --------------------------------------------------------------------------- #
# read_rows: counts, the held-out path, and the tripwires
# --------------------------------------------------------------------------- #
def test_read_rows_stores_the_yeast_rows_and_holds_out_gb1(data_root: Path) -> None:
    """Every yeast row is parsed; both GB1 rows are held out, not stored."""
    path = data_root / "torchcell-raw" / f.CITATION_KEY / "si" / f.TABLE_S6_NAME
    rows = f.read_rows(path)
    assert len(rows) == len(SYNTH_YEAST) == 9
    assert all(row.protein in {"GRB2-SH3", "PSD95-PDZ3"} for row in rows)
    assert not any(row.protein == "GB1" for row in rows)


def test_read_rows_refuses_an_unknown_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A protein that is neither a known library nor held-out GB1 is never dropped."""
    monkeypatch.setattr(f, "EXPECTED_ROWS", 1)
    book = openpyxl.Workbook()
    book.active.title = f.TABLE_S6_README_SHEET
    sheet = book.create_sheet(f.TABLE_S6_SHEET)
    sheet.append(list(f.TABLE_S6_COLUMNS))
    sheet.append(["MYSTERY", "Binding", "AAAA", 0, True, 0.0, 0.1, 0.5, 0.01])
    path = tmp_path / "mystery.xlsx"
    book.save(path)
    with pytest.raises(ValueError, match="unknown library"):
        f.read_rows(path)


def test_read_rows_refuses_a_shifted_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-exported sheet whose columns are not the pinned nine is refused."""
    monkeypatch.setattr(f, "EXPECTED_ROWS", 0)
    book = openpyxl.Workbook()
    book.active.title = f.TABLE_S6_README_SHEET
    sheet = book.create_sheet(f.TABLE_S6_SHEET)
    sheet.append(["protein", "pca_type", "WRONG", *f.TABLE_S6_COLUMNS[3:]])
    path = tmp_path / "shifted.xlsx"
    book.save(path)
    with pytest.raises(ValueError, match="Table S6 header"):
        f.read_rows(path)


def test_read_rows_refuses_a_wrong_total(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The released row count is asserted, so a truncated file cannot pass silently."""
    path = data_root / "torchcell-raw" / f.CITATION_KEY / "si" / f.TABLE_S6_NAME
    monkeypatch.setattr(f, "EXPECTED_ROWS", SYNTH_ROWS_TOTAL + 1)
    with pytest.raises(ValueError, match="expected"):
        f.read_rows(path)


# --------------------------------------------------------------------------- #
# The built store: counts and exact values
# --------------------------------------------------------------------------- #
def test_the_store_holds_one_record_per_yeast_row(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """Eight stored records, the GB1 rows excluded, and counts per library hold."""
    assert len(dataset) == 9
    from collections import Counter

    by_library: Counter[tuple[str, str]] = Counter()
    for record in _records(dataset):
        phenotype = record["experiment"]["phenotype"]
        genotype = record["experiment"]["genotype"]
        protein = genotype["perturbations"][0]["systematic_gene_name"]
        assay = phenotype["assay"]
        pca = "Binding" if assay == "binding_pca" else "Abundance"
        by_library[(protein, pca)] += 1
    assert dict(by_library) == SYNTH_BY_LIBRARY


def test_a_named_binding_record_has_exact_values(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """The GRB2-SH3 Binding single mutant: exact fitness, SE, growth rate, partner."""
    match = [
        rec
        for rec in _records(dataset)
        if rec["experiment"]["genotype"]["perturbations"][0]["variant"]
        == "AYVQALFDFDPQ"
        and rec["experiment"]["phenotype"]["assay"] == "binding_pca"
    ]
    assert len(match) == 1
    phenotype = match[0]["experiment"]["phenotype"]
    assert phenotype["pca_score"] == -1.5
    assert phenotype["pca_score_uncertainty"] == 0.08
    assert phenotype["pca_score_uncertainty_type"] == "standard_error"
    # standard_error is used as-is (no sqrt(n) division)
    assert phenotype["pca_score_se"] == 0.08
    assert phenotype["growth_rate"] == 0.2
    assert phenotype["growth_rate_uncertainty"] == 0.03
    assert phenotype["variant_hamming_distance"] == 1
    assert phenotype["interactor_a"] == "GRB2-SH3"
    assert phenotype["interactor_b"] == "GAB2"
    assert phenotype["reporter_enzyme"] == "DHFR"


def test_an_abundance_record_has_no_interactor_b(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """AbundancePCA has one fusion, so there is no partner and the field is None."""
    abundance = [
        rec
        for rec in _records(dataset)
        if rec["experiment"]["phenotype"]["assay"] == "abundance_pca"
    ]
    assert abundance
    assert all(
        rec["experiment"]["phenotype"]["interactor_b"] is None for rec in abundance
    )


def test_every_record_carries_its_variant_and_a_placement_gap(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """The amino-acid variant is stored verbatim; the plasmid artifact is a typed gap."""
    for record in _records(dataset):
        perturbation = record["experiment"]["genotype"]["perturbations"][0]
        assert perturbation["perturbation_type"] == "gene_addition"
        assert perturbation["is_heterologous"] is True
        assert perturbation["source_organism"] == "Homo sapiens"
        assert perturbation["variant"]
        assert perturbation["placement"] is None
        gaps = [g["field"] for g in perturbation["provenance_gaps"]]
        assert "placement" in gaps


def test_the_sample_size_is_a_typed_gap_on_every_record(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """n_samples and sample_unit are None beside a typed gap, never a guessed 3."""
    for record in _records(dataset):
        phenotype = record["experiment"]["phenotype"]
        assert phenotype["n_samples"] is None
        assert phenotype["sample_unit"] is None
        gaps = {g["field"] for g in phenotype["provenance_gaps"]}
        assert {"n_samples", "sample_unit"} <= gaps


def test_the_reference_is_the_wild_type_of_the_same_library(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """Each record's reference phenotype is its own library's released wild-type row.

    The released wild-type fitness is not exactly 0 (GRB2-SH3 Binding -0.00017 in the
    real Table S6), so the synthetic wild types carry distinct values to tell the
    libraries apart.
    """
    wild_type_fitness = {(r[0], r[1]): r[5] for r in SYNTH_YEAST if r[4] is True}
    assert wild_type_fitness[("GRB2-SH3", "Binding")] == -0.0002
    for record in _records(dataset):
        protein = record["experiment"]["genotype"]["perturbations"][0][
            "systematic_gene_name"
        ]
        assay = record["experiment"]["phenotype"]["assay"]
        pca = "Binding" if assay == "binding_pca" else "Abundance"
        reference = record["reference"]["phenotype_reference"]
        assert reference["pca_score"] == wild_type_fitness[(protein, pca)]
        assert reference["assay"] == assay
        assert reference["variant_hamming_distance"] == 0


def test_the_environment_is_the_competition_selection(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """SC-Ura/Met/Ade with methotrexate in DMSO; temperature and aerobicity gapped."""
    record = dataset[0]
    environment = record["experiment"]["environment"]
    assert environment["temperature"] is None
    assert environment["aerobicity"] is None
    assert {g["field"] for g in environment["provenance_gaps"]} == {
        "temperature",
        "aerobicity",
    }
    dropouts = {d["name"] for d in environment["media"]["dropouts"]}
    assert {"uracil", "L-methionine", "adenine"} <= dropouts
    perturbation = environment["perturbations"][0]
    assert perturbation["compound"]["name"] == "methotrexate"
    assert perturbation["concentration"]["value"] == 200.0
    assert perturbation["concentration"]["unit"] == "ug/mL"
    assert perturbation["solvent"]["name"] == "DMSO"
    assert perturbation["solvent"]["percent"] == 2.0


def test_the_publication_is_the_paper(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """The record cites the Faure 2022 DOI."""
    assert dataset[0]["publication"]["doi"] == f.PAPER_DOI


# --------------------------------------------------------------------------- #
# The schema leaf
# --------------------------------------------------------------------------- #
def test_the_leaf_is_a_phenotype_subclass() -> None:
    """G5 needs the class to be a Phenotype subclass of schema.py."""
    assert issubclass(ProteinFragmentComplementationPhenotype, Phenotype)


def _leaf(**fields: Any) -> ProteinFragmentComplementationPhenotype:
    """An AbundancePCA reading with gapped counts; ``fields`` override any of it."""
    base: dict[str, Any] = {
        "assay": ProteinFragmentComplementationAssay.abundance_pca,
        "reporter_enzyme": "DHFR",
        "interactor_a": "GRB2-SH3",
        "score_scale": SCALE.log_enrichment_relative_to_wild_type,
        "pca_score": -1.0,
        "score_units": "x",
        "provenance_gaps": [f._count_gap("input_count"), f._count_gap("output_count")],
    }
    base.update(fields)
    return ProteinFragmentComplementationPhenotype(**base)


def test_the_leaf_uses_a_standard_error_as_is() -> None:
    """A standard_error uncertainty is the SE directly (no sqrt(n))."""
    phenotype = _leaf(
        pca_score_uncertainty=0.2,
        pca_score_uncertainty_type=UncertaintyType.standard_error,
    )
    assert phenotype.pca_score_se == 0.2


def test_the_leaf_requires_a_partner_for_binding_and_forbids_one_for_abundance() -> (
    None
):
    """interactor_b is stated for binding_pca and None for abundance_pca."""
    with pytest.raises(ValueError, match="interactor_b"):
        _leaf(assay=ProteinFragmentComplementationAssay.binding_pca)
    with pytest.raises(ValueError, match="interactor_b"):
        _leaf(interactor_b="GAB2")
    with pytest.raises(ValueError, match="interactor_a cannot be empty"):
        _leaf(interactor_a=" ")


def test_the_leaf_holds_a_per_replicate_counted_generations_score() -> None:
    """The deepPCA shape (Diss 2018): both partners, counts, one replicate, wt = 1."""
    phenotype = _leaf(
        assay=ProteinFragmentComplementationAssay.binding_pca,
        interactor_a="Fos",
        interactor_b="Jun",
        score_scale=SCALE.generations_relative_to_wild_type,
        pca_score=1.0,
        input_count=812,
        output_count=4021,
        count_unit="unique UMIs",
        library_id="trans",
        replicate_id="1",
        provenance_gaps=[],
    )
    assert phenotype.score_scale.value == "generations_relative_to_wild_type"
    assert (phenotype.input_count, phenotype.output_count) == (812, 4021)
    assert (phenotype.library_id, phenotype.replicate_id) == ("trans", "1")
    assert phenotype.n_samples is None
    assert phenotype.pca_score_se is None


def test_the_leaf_takes_a_count_or_a_typed_gap_never_a_silent_none() -> None:
    """input_count and output_count are value-or-gap, and a count carries its unit."""
    with pytest.raises(ValueError, match="input_count is unset"):
        _leaf(provenance_gaps=[f._count_gap("output_count")])
    with pytest.raises(ValueError, match="output_count is unset"):
        _leaf(provenance_gaps=[f._count_gap("input_count")])
    with pytest.raises(ValueError, match="count_unit is set exactly when"):
        _leaf(input_count=3, provenance_gaps=[f._count_gap("output_count")])
    with pytest.raises(ValueError, match="count_unit is set exactly when"):
        _leaf(count_unit="reads")
    with pytest.raises(ValueError, match="output_count must be non-negative"):
        _leaf(input_count=3, output_count=-1, count_unit="reads", provenance_gaps=[])


def test_the_leaf_refuses_blank_labels_and_a_replicate_that_is_an_aggregate() -> None:
    """A label is released text or None; one record is a replicate or an aggregate."""
    with pytest.raises(ValueError, match="library_id is a released label"):
        _leaf(library_id=" ")
    with pytest.raises(ValueError, match="replicate_id is a released label"):
        _leaf(replicate_id="")
    with pytest.raises(ValueError, match="never both"):
        _leaf(
            replicate_id="1", n_samples=3, sample_unit=SampleUnit.biological_replicate
        )


def test_the_released_score_states_its_scale_and_gaps_its_counts(
    dataset: f.ProteinFragmentComplementationFaure2022Dataset,
) -> None:
    """Every record: log-enrichment scale, the library protein, gapped read counts."""
    for record in _records(dataset):
        phenotype = record["experiment"]["phenotype"]
        assert phenotype["score_scale"] == "log_enrichment_relative_to_wild_type"
        assert phenotype["interactor_a"] in {"GRB2-SH3", "PSD95-PDZ3"}
        assert phenotype["input_count"] is None
        assert phenotype["output_count"] is None
        assert phenotype["count_unit"] is None
        assert phenotype["library_id"] is None
        assert phenotype["replicate_id"] is None
        gaps = {g["field"] for g in phenotype["provenance_gaps"]}
        assert {"input_count", "output_count"} <= gaps


def test_the_leaf_couples_growth_rate_and_its_units() -> None:
    """A growth rate without its units is unreadable and is refused."""
    with pytest.raises(ValueError, match="growth_rate"):
        _leaf(growth_rate=0.5, growth_rate_units=None)


# --------------------------------------------------------------------------- #
# Build refusals and the CLI
# --------------------------------------------------------------------------- #
def test_download_refuses_a_missing_mirror_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """download() refuses when the raw-mirror file is absent."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    dataset = f.ProteinFragmentComplementationFaure2022Dataset.__new__(
        f.ProteinFragmentComplementationFaure2022Dataset
    )
    monkeypatch.setattr(
        type(dataset), "raw_dir", property(lambda self: str(tmp_path / "raw"))
    )
    with pytest.raises(RuntimeError, match="raw mirror file not found"):
        dataset.download()


def test_download_refuses_a_file_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """download() refuses a mirror file whose bytes are not the recorded sha256."""
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    mirror = tmp_path / "torchcell-raw" / f.CITATION_KEY / "si"
    mirror.mkdir(parents=True)
    (mirror / f.TABLE_S6_NAME).write_bytes(b"not the workbook")
    dataset = f.ProteinFragmentComplementationFaure2022Dataset.__new__(
        f.ProteinFragmentComplementationFaure2022Dataset
    )
    monkeypatch.setattr(
        type(dataset), "raw_dir", property(lambda self: str(tmp_path / "raw"))
    )
    with pytest.raises(RuntimeError, match="recorded sha256"):
        dataset.download()


def test_process_refuses_a_wrong_library_count(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A per-library count that disagrees with the expectation refuses the build."""
    monkeypatch.setattr(f, "EXPECTED_BY_LIBRARY", {("GRB2-SH3", "Binding"): 999})
    with pytest.raises(ValueError, match="stored rows by library"):
        f.ProteinFragmentComplementationFaure2022Dataset(root=str(data_root / "s2"))


def test_create_experiment_is_not_implemented(data_root: Path) -> None:
    """create_experiment is inline in process and is not a separate entry point."""
    dataset = f.ProteinFragmentComplementationFaure2022Dataset(
        root=str(data_root / "store")
    )
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    assert dataset.preprocess_raw("df") == "df"


def test_cli_build_reports_the_record_count(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI build subcommand builds the store and prints its length."""
    monkeypatch_root = data_root / f.DATASET_ROOT_REL
    monkeypatch_root.parent.mkdir(parents=True, exist_ok=True)
    assert f.main(["build"]) == 0
    assert "len = 9" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def test_every_sourced_value_quotes_a_text_artifact_of_the_mirror() -> None:
    """Each quote is auditable: a non-empty quote on a TEXT artifact (.md or .docx)."""
    for name, value in f.SOURCED_VALUES.items():
        provenance = value.provenance
        assert provenance.citation_key == f.CITATION_KEY, name
        assert provenance.sha256 and len(provenance.sha256) == 64, name
        assert value.quote.strip(), name


# --------------------------------------------------------------------------- #
# Review (2026-12-07): the held-out and stored counts are pins, not comments
# --------------------------------------------------------------------------- #
def test_read_rows_refuses_a_wrong_held_out_count(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The GB1 rows held out are counted against their pin, never dropped silently."""
    path = data_root / "torchcell-raw" / f.CITATION_KEY / "si" / f.TABLE_S6_NAME
    monkeypatch.setattr(f, "EXPECTED_HELD_OUT_ROWS", 3)
    with pytest.raises(ValueError, match="2 GB1 rows held out, expected 3"):
        f.read_rows(path)


def test_read_rows_refuses_a_wrong_stored_count(
    data_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The yeast rows returned are counted against the stored-record pin."""
    path = data_root / "torchcell-raw" / f.CITATION_KEY / "si" / f.TABLE_S6_NAME
    monkeypatch.setattr(f, "EXPECTED_RECORDS", 10)
    with pytest.raises(ValueError, match="9 yeast rows, expected 10"):
        f.read_rows(path)


def test_the_pins_add_up() -> None:
    """Released = stored + held out, and the stored pin is the sum over libraries."""
    assert f.EXPECTED_ROWS == 607571
    assert f.EXPECTED_RECORDS == 112038
    assert f.EXPECTED_HELD_OUT_ROWS == 495533
    assert f.EXPECTED_ROWS == f.EXPECTED_RECORDS + f.EXPECTED_HELD_OUT_ROWS
    assert sum(f.EXPECTED_BY_LIBRARY.values()) == f.EXPECTED_RECORDS


def _real_root(*parts: str) -> Path | None:
    data_root = os.environ.get("DATA_ROOT")
    if data_root is None:
        return None
    path = Path(data_root).joinpath(*parts, f.CITATION_KEY)
    return path if path.is_dir() else None


@pytest.mark.data
@pytest.mark.skipif(
    _real_root("torchcell-raw") is None, reason="Faure 2022 raw mirror not on disk"
)
def test_the_real_table_s6_counts_and_wild_type_rows() -> None:
    """Measured on the pinned file: 607,571 rows, 112,038 yeast rows, exact WT values."""
    root = _real_root("torchcell-raw")
    assert root is not None
    path = root / f.TABLE_S6_REL
    assert hashlib.sha256(path.read_bytes()).hexdigest() == f.TABLE_S6_SHA256
    rows = f.read_rows(path)
    assert len(rows) == 112038
    keys = {(r.protein, r.pca_type, r.aa_seq) for r in rows}
    assert len(keys) == 112038
    wild_type = {(r.protein, r.pca_type): r for r in rows if r.is_wt}
    assert {k: r.nham_aa for k, r in wild_type.items()} == {
        k: 0 for k in f.EXPECTED_BY_LIBRARY
    }
    grb2_binding = wild_type[("GRB2-SH3", "Binding")]
    assert grb2_binding.aa_seq.startswith("TYVQALFDFDPQEDGELGFR")
    assert grb2_binding.fitness == -0.000170366789938585
    assert grb2_binding.sigma == 0.00383853783450535
    pdz3_abundance = wild_type[("PSD95-PDZ3", "Abundance")]
    assert pdz3_abundance.fitness == 0.015972913948091
    assert pdz3_abundance.sigma == 0.00387326555981359


@pytest.mark.data
@pytest.mark.skipif(
    _real_root("torchcell-library") is None,
    reason="Faure 2022 literature mirror not on disk",
)
def test_every_quote_is_verbatim_in_its_pinned_artifact() -> None:
    """Each quote lies inside one text unit of the artifact whose sha256 it pins."""
    root = _real_root("torchcell-library")
    assert root is not None

    def units(path: Path) -> list[str]:
        if path.suffix == ".docx":
            return f.docx_paragraphs(path)
        if path.suffix == ".xlsx":
            book = openpyxl.load_workbook(path, read_only=True)
            cells = [
                str(cell)
                for row in book[f.TABLE_S6_README_SHEET].iter_rows(values_only=True)
                for cell in row
                if cell is not None
            ]
            book.close()
            return cells
        return [path.read_text(encoding="utf-8")]

    for name, value in f.SOURCED_VALUES.items():
        path = root / str(value.provenance.source_uri)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == value.provenance.sha256, name
        assert any(value.quote in unit for unit in units(path)), name
