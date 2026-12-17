# tests/torchcell/datasets/ecoli/test_taniguchi2010.py
"""Tests for the Taniguchi 2010 protein copy-number loader.

Two layers. The synthetic tests feed the parser rows that reproduce Table S6's header
and exercise every record builder with no ``$DATA_ROOT`` and no network, plus an
end-to-end build over a synthetic W3110 assembly report. The ``@requires_mirror``
tests read the real raw mirror: they assert the pinned sha256 of the table and of the
two OCR texts, that every quote is a verbatim substring of its text, and that the
released row count and named records are exactly what the loader stores.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

import torchcell.datasets.bacteria_common as bacteria_common
import torchcell.datasets.ecoli.taniguchi2010 as tan
from torchcell.datamodels.schema import (
    MarkedAllelePerturbation,
    ProteinFluorescenceExperiment,
    ProteinFluorescenceExperimentReference,
    ProteinFluorescenceQuantity,
    ReporterReadout,
    SampleUnit,
    UncertaintyType,
)
from torchcell.verification.sourced import ProvenanceGapReason

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = Path(DATA_ROOT, "torchcell-raw", tan.CITATION_KEY) if DATA_ROOT else None

requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / tan.TABLE_S6_FILE).exists(),
    reason="the Taniguchi 2010 raw mirror is not deposited under $DATA_ROOT",
)

ASSEMBLY_REPORT = """# Assembly name:  ASM1024v1
# Organism name:  Escherichia coli str. K-12 substr. W3110 (E. coli)
# Infraspecific name:  strain=K-12 substr. W3110
# Taxid:          316407
# GenBank assembly accession: GCA_000010245.1
# RefSeq assembly accession: GCF_000010245.2
# RefSeq assembly and GenBank assemblies identical: yes
#
## Assembly-Units:
"""
ASSEMBLY_REPORT_MEMBER = "GCF_000010245.2_ASM1024v1_assembly_report.txt"

#: Table S6's 35 column headers, in release order.
HEADER = [
    "Gene Name",
    "B Number",
    "Class",
    "Description",
    "Mean_Protein",
    "Mean err_Protein",
    "SD_Protein",
    *[f"other_{i}" for i in range(28)],
]


def _row(gene: str, b_number: str, mean: float, err: float, sd: float) -> list[Any]:
    """One synthetic Table S6 data row; the 28 unread columns are empty cells."""
    return [gene, b_number, "noessential", "text", mean, err, sd, *[""] * 28]


SYNTHETIC_ROWS: list[list[Any]] = [
    HEADER,
    _row("yaaA", "b0006", 14.738, 0.156, 6.95),
    _row("dnaK", "b0014", 2435.911, 10.089, 912.887),
    _row("b0725", "b0725", 3.5, 0.25, 4.0),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# The parser (pure)
# --------------------------------------------------------------------------- #
def test_parse_rows_returns_every_data_row_in_order() -> None:
    rows = tan.parse_rows(SYNTHETIC_ROWS)
    assert [row.b_number for row in rows] == ["b0006", "b0014", "b0725"]
    assert rows[1] == tan.StrainRow(
        gene_name="dnaK", b_number="b0014", mean=2435.911, mean_err=10.089, sd=912.887
    )


def test_parse_rows_finds_columns_by_header_not_position() -> None:
    order = [6, 5, 4, 3, 2, 1, 0, *range(7, 35)]
    shuffled = [[row[i] for i in order] for row in SYNTHETIC_ROWS]
    assert tan.parse_rows(shuffled) == tan.parse_rows(SYNTHETIC_ROWS)


def test_a_header_of_the_wrong_width_is_refused() -> None:
    with pytest.raises(RuntimeError, match="not 35"):
        tan.parse_rows([HEADER[:-1], SYNTHETIC_ROWS[1][:-1]])


def test_an_empty_identity_cell_is_refused() -> None:
    with pytest.raises(RuntimeError, match="row 2: an identity cell is empty"):
        tan.parse_rows([HEADER, _row("yaaA", "", 1.0, 0.1, 1.0)])


def test_a_non_numeric_value_cell_is_refused() -> None:
    bad = _row("yaaA", "b0006", 1.0, 0.1, 1.0)
    bad[4] = ""
    with pytest.raises(RuntimeError, match="row 2: a value cell is not a number"):
        tan.parse_rows([HEADER, bad])


def test_read_table_refuses_any_count_but_the_released_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tan, "sheet_rows", lambda path: SYNTHETIC_ROWS)
    with pytest.raises(RuntimeError, match="read 3 rows, not the 1018 released"):
        tan.read_table("unused.xls")
    monkeypatch.setattr(tan, "EXPECTED_RECORDS", 3)
    assert len(tan.read_table("unused.xls")) == 3


# --------------------------------------------------------------------------- #
# Record builders (pure)
# --------------------------------------------------------------------------- #
ROW = tan.StrainRow(
    gene_name="dnaK", b_number="b0014", mean=2435.911, mean_err=10.089, sd=912.887
)


def test_the_genotype_is_one_c_terminal_venus_fusion_with_the_cam_cassette() -> None:
    (perturbation,) = tan.genotype(ROW).perturbations
    assert isinstance(perturbation, MarkedAllelePerturbation)
    assert perturbation.systematic_gene_name == "b0014"
    assert perturbation.perturbed_gene_name == "dnaK"
    assert perturbation.gene_namespace == "ecoli_k12_mg1655_bnumber"
    assert (perturbation.tag, perturbation.terminus) == ("Venus", "C")
    assert perturbation.cassette == "CAM"
    assert perturbation.allele_effect == "not_stated"
    assert perturbation.collection == "chromosomal YFP fusion library"


def test_the_phenotype_stores_the_mean_the_cell_sd_and_the_released_error() -> None:
    phenotype = tan.phenotype(ROW)
    assert phenotype.protein_fluorescence == 2435.911
    assert phenotype.protein_fluorescence_uncertainty == 912.887
    assert phenotype.protein_fluorescence_uncertainty_type is UncertaintyType.sample_sd
    assert phenotype.protein_fluorescence_se == 10.089
    assert phenotype.sample_unit is SampleUnit.cell
    assert phenotype.n_samples is None
    assert phenotype.tagged_protein == "b0014"
    assert phenotype.reporter_gene == "Venus"
    assert phenotype.readout is ReporterReadout.microscopy_fluorescence
    assert phenotype.quantity is ProteinFluorescenceQuantity.total_intensity_per_cell
    assert "copies per average cell volume" in phenotype.signal_units
    (gap,) = phenotype.provenance_gaps
    assert gap.field == "n_samples"
    assert gap.reason is ProvenanceGapReason.not_released_by_primary
    assert gap.looked_in is not None and gap.looked_in.sha256 == tan.SOM_MD_SHA256


def test_released_triplets_key_each_row_as_the_verifier_keys_a_record() -> None:
    rows = tan.parse_rows(SYNTHETIC_ROWS)
    released = tan.released_triplets(rows)
    assert len(released) == 3
    key = next(k for k in released if k[0] == "b0014")
    assert key[1:3] == ("total_intensity_per_cell", tan.SIGNAL_UNITS)
    assert released[key] == [(2435.911, 912.887, None)]
    # a b-number the release lists twice keeps both triplets, in file order
    twice = tan.released_triplets([rows[0], rows[0]])
    assert list(twice.values()) == [[(14.738, 6.95, None)] * 2]


def test_the_reference_phenotype_is_the_fluorophore_free_control() -> None:
    phenotype = tan.reference_phenotype()
    assert phenotype.tagged_protein is None
    assert phenotype.protein_fluorescence == 0.0
    assert phenotype.protein_fluorescence_uncertainty is None
    assert phenotype.quantity is tan.phenotype(ROW).quantity
    assert phenotype.readout is tan.phenotype(ROW).readout
    assert phenotype.signal_units.startswith(tan.SIGNAL_UNITS)
    assert {gap.field for gap in phenotype.provenance_gaps} == {
        "protein_fluorescence_uncertainty",
        "protein_fluorescence_uncertainty_type",
        "protein_fluorescence_se",
        "n_samples",
        "sample_unit",
    }


def test_the_medium_is_m9_glucose_with_unstated_supplements() -> None:
    medium = tan.medium()
    assert medium.base_medium == "M9"
    assert medium.is_synthetic is True
    by_name = {component.compound.name: component for component in medium.components}
    glucose = by_name["D-glucose"]
    assert glucose.concentration is not None
    assert glucose.concentration.value == 0.4
    for name in ("amino acids", "vitamin"):
        assert by_name[name].concentration is None
        assert by_name[name].definition.value == "composition_deferred"
    salts = [c for c in medium.components if c.note and c.note.startswith("an M9")]
    assert len(salts) == len(medium.components) - 3
    assert all(salt.concentration is None for salt in salts)


def test_the_environment_is_30_c_and_aerobic() -> None:
    environment = tan.environment()
    assert environment.temperature is not None
    assert environment.temperature.value == 30.0
    assert environment.aerobicity == "aerobic"
    assert environment.perturbations == []


def test_the_host_background_is_dy330_on_w3110() -> None:
    background = tan.host_background()
    assert background.name == "DY330"
    assert background.reference_strain == "W3110"
    assert background.assembly_set == "ecoli_K12_W3110_ASM1024v1"
    assert background.parents == ["W3110"]
    assert background.genotype_statement is None
    assert background.alleles == []
    assert background.provenance == [tan.Q_HOST, tan.Q_PARENT_LIBRARY]


def test_the_experiment_pairs_genotype_environment_and_phenotype() -> None:
    record = tan.experiment("probe", ROW)
    assert isinstance(record, ProteinFluorescenceExperiment)
    assert record.dataset_name == "probe"
    assert record.phenotype.tagged_protein == "b0014"


def test_quotes_cite_the_pinned_text_they_name() -> None:
    assert len(tan.SOURCED_VALUES) == 17
    for sourced in tan.SOURCED_VALUES.values():
        provenance = sourced.provenance
        assert provenance.citation_key == tan.CITATION_KEY
        assert (provenance.source_uri, provenance.sha256) in {
            (tan.PAPER_MD, tan.PAPER_MD_SHA256),
            (tan.SOM_MD, tan.SOM_MD_SHA256),
        }
    assert tan.Q_VENUS.provenance.source_uri == "paper.md"
    assert tan.Q_MEDIUM.provenance.source_uri == "si/si1.md"


def test_the_loader_declares_its_organism_schema_classes_and_raw_file() -> None:
    cls = tan.ProteinCopyNumberTaniguchi2010Dataset
    assert cls.organism.value == "ecoli"
    assert cls.REFERENCE_STRAIN == "W3110"
    assert tan.RAW_PINS == {
        "si/si2/TableS6.xls": (
            "c170d9b14e9d6e446eb05602b7d8b7f9dbb3686b29718b037a92878ba495b197"
        )
    }


def test_build_accounting_refuses_a_ledger_that_does_not_add_up() -> None:
    base: dict[str, Any] = {"dataset": "d", "distinct_b_numbers": 3, "notes": []}
    tan.BuildAccounting(
        source_rows=3, kept_records=3, dropped_records=0, **base
    ).check()
    with pytest.raises(RuntimeError, match="is not the 3 source rows"):
        tan.BuildAccounting(
            source_rows=3, kept_records=2, dropped_records=0, **base
        ).check()
    with pytest.raises(RuntimeError, match="declines no released row"):
        tan.BuildAccounting(
            source_rows=3, kept_records=2, dropped_records=1, **base
        ).check()


# --------------------------------------------------------------------------- #
# End-to-end build over a synthetic assembly report (no real $DATA_ROOT)
# --------------------------------------------------------------------------- #
@pytest.fixture
def synthetic_w3110(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the W3110 assembly report so ``assembly_reference`` resolves the pin."""
    report = tmp_path / "tier" / ASSEMBLY_REPORT_MEMBER
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(ASSEMBLY_REPORT)

    def serve_report(assembly_set: str, filename: str, **_: Any) -> str:
        if filename != ASSEMBLY_REPORT_MEMBER:
            raise FileNotFoundError(f"{assembly_set}/{filename} not in the fixture")
        return str(report)

    monkeypatch.setattr(bacteria_common, "resolve", serve_report)


def test_the_host_reference_pins_the_refseq_w3110_assembly(
    synthetic_w3110: None,
) -> None:
    reference = tan.host_reference()
    assert reference.species == "Escherichia coli"
    assert reference.strain == "DY330"
    assert reference.assembly_set == "ecoli_K12_W3110_ASM1024v1"
    assert reference.assembly_accession == "GCF_000010245.2"


def test_an_end_to_end_build_stores_one_record_per_row(
    synthetic_w3110: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / tan.RAW_DIR_REL / tan.TABLE_S6_FILE
    table.parent.mkdir(parents=True)
    table.write_bytes(b"stand-in for the workbook; the rows come from sheet_rows")
    monkeypatch.setattr(tan, "RAW_PINS", {tan.TABLE_S6_FILE: _sha256(table)})
    monkeypatch.setattr(tan, "sheet_rows", lambda path: SYNTHETIC_ROWS)
    monkeypatch.setattr(tan, "EXPECTED_RECORDS", 3)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    root = str(tmp_path / tan.DEV_TREE_RELPATH)
    dataset = tan.ProteinCopyNumberTaniguchi2010Dataset(root=root)
    assert len(dataset) == 3
    assert dataset.experiment_class is ProteinFluorescenceExperiment
    assert dataset.reference_class is ProteinFluorescenceExperimentReference
    assert dataset.raw_file_names == [tan.TABLE_S6_FILE]
    assert dataset.preprocess_raw("frame") == "frame"
    with pytest.raises(NotImplementedError):
        dataset.create_experiment()
    dataset.close_lmdb()

    from torchcell.verification.runners import load_records

    records = load_records(root)
    assert len(records) == 3
    stored = {
        record["experiment"]["phenotype"]["tagged_protein"]: record
        for record in records
    }
    phenotype = stored["b0725"]["experiment"]["phenotype"]
    assert phenotype["protein_fluorescence"] == 3.5
    assert phenotype["protein_fluorescence_uncertainty"] == 4.0
    assert phenotype["protein_fluorescence_se"] == 0.25
    reference = stored["b0725"]["reference"]
    assert reference["genome_reference"]["background"]["name"] == "DY330"
    assert reference["phenotype_reference"]["tagged_protein"] is None
    accounting = Path(root) / "preprocess" / "build_accounting.json"
    assert '"kept_records": 3' in accounting.read_text()

    # The verification family re-reads the release from the store's own raw/ and
    # finds every stored (mean, SD, no cell count) in it, each exactly once.
    from torchcell.verification import protein_fluorescence as pf
    from torchcell.verification.runners import _protein_fluorescence_release

    released, quotes = _protein_fluorescence_release(tan.DATASET_SLUG, root)
    assert sorted(key[0] for key in released) == ["b0006", "b0014", "b0725"]
    assert quotes == list(tan.SOURCED_VALUES.values())
    fidelity = pf.l2_released_values(records, released)
    assert fidelity.passed and fidelity.details["n_released"] == 3
    spread = pf.l2_uncertainty_over_cells(records)
    assert spread.passed and spread.details["n_samples_typed_gap"] == 3
    assert pf.l3_reference_is_the_untagged_control(records).passed

    tan._build(str(tmp_path))


# --------------------------------------------------------------------------- #
# The real raw mirror (skipped without $DATA_ROOT)
# --------------------------------------------------------------------------- #
@requires_mirror
def test_the_table_and_the_ocr_texts_match_their_pinned_sha256() -> None:
    assert _MIRROR is not None
    assert _sha256(_MIRROR / tan.TABLE_S6_FILE) == tan.TABLE_S6_SHA256
    assert _sha256(_MIRROR / tan.PAPER_MD) == tan.PAPER_MD_SHA256
    assert _sha256(_MIRROR / tan.SOM_MD) == tan.SOM_MD_SHA256


@requires_mirror
def test_every_quote_is_a_verbatim_substring_of_its_pinned_text() -> None:
    assert _MIRROR is not None
    texts = {name: (_MIRROR / name).read_text() for name in (tan.PAPER_MD, tan.SOM_MD)}
    missing = [
        key
        for key, sourced in tan.SOURCED_VALUES.items()
        if sourced.quote not in texts[sourced.provenance.source_uri]
    ]
    assert missing == []


@requires_mirror
def test_the_release_holds_exactly_1018_rows_and_1018_b_numbers() -> None:
    assert _MIRROR is not None
    raw = tan.sheet_rows(_MIRROR / tan.TABLE_S6_FILE)
    assert len(raw) == 1019
    assert len(raw[0]) == 35
    rows = tan.read_table(_MIRROR / tan.TABLE_S6_FILE)
    assert len(rows) == 1018 == tan.EXPECTED_RECORDS
    assert len({row.b_number for row in rows}) == 1018
    assert all(row.mean > 0 and row.mean_err > 0 and row.sd > 0 for row in rows)
    unnamed = [row.b_number for row in rows if row.gene_name == row.b_number]
    assert len(unnamed) == 84
    assert unnamed[0] == "b0174" and "b0725" in unnamed


@requires_mirror
def test_named_records_carry_the_released_values() -> None:
    assert _MIRROR is not None
    rows = {row.gene_name: row for row in tan.read_table(_MIRROR / tan.TABLE_S6_FILE)}
    assert rows["yaaA"] == tan.StrainRow(
        gene_name="yaaA", b_number="b0006", mean=14.738, mean_err=0.156, sd=6.95
    )
    assert rows["dnaK"] == tan.StrainRow(
        gene_name="dnaK", b_number="b0014", mean=2435.911, mean_err=10.089, sd=912.887
    )
    assert rows["tufA"] == tan.StrainRow(
        gene_name="tufA", b_number="b3339", mean=3350.186, mean_err=21.275, sd=1349.99
    )
    assert rows["yojL"] == tan.StrainRow(
        gene_name="yojL", b_number="b2214", mean=1.135, mean_err=0.115, sd=2.53
    )
    assert rows["glcF"] == tan.StrainRow(
        gene_name="glcF", b_number="b4467", mean=1.413, mean_err=0.056, sd=1.96
    )
    record = tan.experiment("probe", rows["tufA"])
    assert record.phenotype.protein_fluorescence == 3350.186
    assert record.phenotype.protein_fluorescence_se == 21.275
