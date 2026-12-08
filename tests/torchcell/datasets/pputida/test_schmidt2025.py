# tests/torchcell/datasets/pputida/test_schmidt2025.py
# [[tests.torchcell.datasets.pputida.test_schmidt2025]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/pputida/test_schmidt2025.py
"""The Schmidt 2025 P. putida 3-hydroxyacid titer loader.

The values are sourced CONSTANTS rather than a parsed data file (the titer figures have
no source-data file), so the synthetic tests carry the weight: they pin the three
titers with their standard deviations and units, the genotype builder (the two chassis
deletions on every record, the AnsM8-AT LipPKS, the four ACDH deletions of the final
strain), the environment and phenotype builders with the typed gaps this paper forces,
the null-titer reference, the build oracles (and their refusals), and the not-stored
ledger.

The end-to-end build runs on a SYNTHETIC mirror written in a tmp ``DATA_ROOT`` carrying
every real quote verbatim, so ``process``/``download``/``deposit_raw_mirror`` are covered
without the real mirror. The ``@pytest.mark.data`` tests re-read the real mirror and pin
the deposited manifest's digests against the module constants.

Derived expectations for the pinned bytes: 3 records (2 in the base AnsM8-AT producer in
mM9+Ile+Gln, 1 in the four-deletion strain in mM9+Val+Gln); 22 verbatim quotes; 5
released quantities that no record holds.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import torchcell.datasets.pputida.schmidt2025 as s25
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    DeletionStrainPerturbation,
    EnvironmentPhysicalPerturbation,
    HeterologousPathwayPerturbation,
    Localization,
    PhysicalFactor,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    SampleUnit,
    SmallMoleculePerturbation,
    UncertaintyType,
)
from torchcell.literature.manifest import (
    ROLE_PAPER_PDF,
    ROLE_SI_PDF,
    ArtifactRecord,
    Manifest,
)

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_LIBRARY = Path(DATA_ROOT, "torchcell-library", s25.CITATION_KEY) if DATA_ROOT else None
_MIRROR = Path(DATA_ROOT, "torchcell-raw", s25.CITATION_KEY) if DATA_ROOT else None

requires_library = pytest.mark.skipif(
    _LIBRARY is None or not (_LIBRARY / s25.PAPER_MD).exists(),
    reason="the Schmidt 2025 OCR mirror is not present under $DATA_ROOT",
)
requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / s25.PAPER_PDF).exists(),
    reason="the Schmidt 2025 raw mirror is not present under $DATA_ROOT",
)


# --------------------------------------------------------------------------- #
# The three released titers
# --------------------------------------------------------------------------- #
def test_the_three_titers_are_the_statements_the_article_body_makes() -> None:
    """Every stored titer, its SD and its unit, pinned value by value."""
    assert s25.EXPECTED_RECORDS == 3
    assert len(s25.TITER_ROWS) == 3
    stored = {
        row.key: (row.product_name, row.titer_mg_per_l, row.sd_mg_per_l, row.bcaa)
        for row in s25.TITER_ROWS
    }
    assert stored["3h4mha_mm9_ile_base"] == (
        "3-hydroxy-4-methylhexanoic acid",
        6.4,
        0.2,
        "L-isoleucine",
    )
    assert stored["3h4mpa_mm9_ile_base"] == (
        "3-hydroxy-4-methylpentanoic acid",
        5.5,
        0.1,
        "L-isoleucine",
    )
    assert stored["3h4mha_mm9_val_quad"] == (
        "3-hydroxy-4-methylhexanoic acid",
        2.5,
        0.1,
        "L-valine",
    )


def test_every_titer_is_stored_as_ug_per_ml_without_arithmetic() -> None:
    """mg/L is stored as ug/mL (the two are equal), so no source value is scaled."""
    for row in s25.TITER_ROWS:
        ph = s25._titer_phenotype(row.product_name, row.titer_mg_per_l, row.sd_mg_per_l)
        assert ph.titer == row.titer_mg_per_l
        assert ph.titer_unit == ConcentrationUnit.ug_per_ml


def test_the_two_products_are_kept_through_the_shared_compound_layer() -> None:
    """3H4MPA and 3H4MHA resolve to name-kept compounds with a typed inchikey gap."""
    products = {row.product_name for row in s25.TITER_ROWS}
    assert products == {
        "3-hydroxy-4-methylhexanoic acid",
        "3-hydroxy-4-methylpentanoic acid",
    }
    from torchcell.datamodels.compound_identity import resolved_compound

    for name in products:
        compound = resolved_compound(name)
        assert compound.name == name
        assert compound.inchikey is None
        assert any(gap.field == "inchikey" for gap in compound.provenance_gaps)


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
def test_every_record_carries_the_two_chassis_deletions_and_the_lippks() -> None:
    """AG5577's two attB-replaced ORFs and the AnsM8-AT LipPKS ride on every record."""
    for row in s25.TITER_ROWS:
        geno = s25.strain_genotype(row.acdh_deletions)
        deletions = [
            p for p in geno.perturbations if isinstance(p, DeletionStrainPerturbation)
        ]
        chassis = {p.systematic_gene_name for p in deletions} & set(
            s25.CHASSIS_DELETIONS
        )
        assert chassis == {"PP_4740", "PP_2876"}
        lippks = [
            p
            for p in geno.perturbations
            if isinstance(p, HeterologousPathwayPerturbation)
        ]
        assert len(lippks) == 1


def test_the_base_producer_has_no_acdh_deletions_and_the_quad_has_four() -> None:
    """The media-optimization producer is the chassis + LipPKS; the final strain adds 4."""
    base = s25.strain_genotype(())
    assert len(base.perturbations) == 3  # 2 chassis + LipPKS
    quad = s25.strain_genotype(s25.ACDH_DELETIONS)
    acdh = {
        p.systematic_gene_name
        for p in quad.perturbations
        if isinstance(p, DeletionStrainPerturbation)
    } - set(s25.CHASSIS_DELETIONS)
    assert acdh == {"PP_0642", "PP_2216", "PP_3492", "PP_4064"}
    assert len(quad.perturbations) == 7  # 2 chassis + LipPKS + 4 ACDH


def test_every_deletion_is_a_locus_tag_in_the_kt2440_namespace() -> None:
    """The deletions are stored under the released locus tags, verbatim, in-namespace."""
    quad = s25.strain_genotype(s25.ACDH_DELETIONS)
    for p in quad.perturbations:
        if isinstance(p, DeletionStrainPerturbation):
            assert p.gene_namespace == "pputida_kt2440_locus_tag"
            assert p.systematic_gene_name == p.perturbed_gene_name
            assert p.systematic_gene_name.startswith("PP_")


def test_the_lippks_is_heterologous_chromosomal_and_placement_gapped() -> None:
    """The engineered LipPKS: a chromosomally integrated heterologous perturbation."""
    lippks = s25._lippks()
    assert lippks.is_heterologous is True
    assert lippks.localization == Localization.chromosomal_integration
    assert lippks.source_organism == "Streptomyces aureofaciens Tü117"
    assert lippks.construct_name == s25.LIPPKS_CONSTRUCT
    assert lippks.placement is None
    assert any(gap.field == "placement" for gap in lippks.provenance_gaps)


def test_the_chassis_deletions_record_the_attb_cassette() -> None:
    """The two chassis deletions carry the attB-replacement cassette note."""
    base = s25.strain_genotype(())
    chassis = [
        p
        for p in base.perturbations
        if isinstance(p, DeletionStrainPerturbation)
        and p.systematic_gene_name in s25.CHASSIS_DELETIONS
    ]
    assert len(chassis) == 2
    for p in chassis:
        assert p.cassette == "triple attB site (AG5577 polyAttB chassis)"


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def test_the_environment_is_mm9_at_30c_200rpm_for_48h() -> None:
    """The production culture's base medium, temperature, agitation and duration."""
    env = s25.production_environment("L-isoleucine")
    assert env.media is s25.MM9_SCHMIDT2025
    assert env.media.base_medium == "M9"
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.duration_hours == 48.0
    assert env.aerobicity == "aerobic"
    assert env.culture_format is not None
    assert env.culture_format.shaking_rpm == 200.0


def test_the_vessel_is_a_typed_gap_because_the_methods_disjoin_it() -> None:
    """Methods 4.1 names the vessel as a disjunction, so the slot stays a typed gap."""
    env = s25.production_environment("L-valine")
    fmt = env.culture_format
    assert fmt is not None
    assert fmt.vessel is None
    assert any(gap.field == "vessel" for gap in fmt.provenance_gaps)


def test_the_carbon_source_is_100mm_glucose_beside_the_feedstock_additions() -> None:
    """Glucose is the carbon source; L-glutamine and the BCAA are the two doses."""
    env = s25.production_environment("L-isoleucine")
    carbon = [
        p
        for p in env.perturbations
        if isinstance(p, EnvironmentPhysicalPerturbation)
        and p.factor == PhysicalFactor.carbon_source
    ]
    assert len(carbon) == 1
    assert carbon[0].magnitude is not None
    assert carbon[0].magnitude.value == 100.0
    assert carbon[0].magnitude.unit == ConcentrationUnit.millimolar
    doses = {
        p.compound.name: p.concentration.value
        for p in env.perturbations
        if isinstance(p, SmallMoleculePerturbation)
    }
    assert doses["L-glutamine"] == 10.0
    assert doses["L-isoleucine"] == 20.0


def test_the_branched_chain_amino_acid_is_the_only_difference_between_conditions() -> (
    None
):
    """Ile and Val conditions share mM9; only the 20 mM BCAA dose differs."""
    ile = s25.production_environment("L-isoleucine")
    val = s25.production_environment("L-valine")
    ile_bcaa = {
        p.compound.name
        for p in ile.perturbations
        if isinstance(p, SmallMoleculePerturbation)
    }
    val_bcaa = {
        p.compound.name
        for p in val.perturbations
        if isinstance(p, SmallMoleculePerturbation)
    }
    assert "L-isoleucine" in ile_bcaa and "L-valine" not in ile_bcaa
    assert "L-valine" in val_bcaa and "L-isoleucine" not in val_bcaa


def test_the_mm9_base_declares_carbon_source_as_a_dropout_role() -> None:
    """The base medium is carbon-free; the carbon-source role is a declared dropout."""
    from torchcell.datamodels.schema import MediaComponentRole

    assert MediaComponentRole.carbon_source in s25.MM9_SCHMIDT2025.dropout_roles
    assert len(s25.MM9_SCHMIDT2025.components) == 7


# --------------------------------------------------------------------------- #
# Phenotype
# --------------------------------------------------------------------------- #
def test_the_uncertainty_is_a_released_sample_sd_over_three_replicates() -> None:
    """The +- number is a sample SD over n = 3 biological replicates, with derived SE."""
    ph = s25._titer_phenotype("3-hydroxy-4-methylhexanoic acid", 6.4, 0.2)
    assert ph.titer_uncertainty == 0.2
    assert ph.titer_uncertainty_type == UncertaintyType.sample_sd
    assert ph.n_samples == 3
    assert ph.sample_unit == SampleUnit.biological_replicate
    assert ph.quantification_method == "LC-MS"
    assert ph.titer_se is not None and ph.titer_se > 0


def test_yield_and_productivity_are_typed_gaps() -> None:
    """No yield or productivity is released, so both and their units are typed gaps."""
    ph = s25._titer_phenotype("3-hydroxy-4-methylpentanoic acid", 5.5, 0.1)
    gapped = {gap.field for gap in ph.provenance_gaps}
    assert {
        "product_yield",
        "product_yield_unit",
        "productivity",
        "productivity_unit",
    } <= gapped
    assert ph.product_yield is None and ph.productivity is None


def test_the_reference_titer_is_a_typed_gap_not_a_substitute() -> None:
    """The parent reference carries no number, so its titer is a declared absence."""
    ref = s25._reference_phenotype("3-hydroxy-4-methylhexanoic acid")
    assert ref.titer is None
    assert any(gap.field == "titer" for gap in ref.provenance_gaps)
    assert ref.titer_uncertainty is None
    assert ref.titer_censoring is None


def test_the_reference_phenotype_validates_as_a_product_titer() -> None:
    """A null-titer reference is a valid ProductTiterPhenotype (declared absence)."""
    ref = s25._reference_phenotype("3-hydroxy-4-methylpentanoic acid")
    validated = ProductTiterPhenotype.model_validate(ref.model_dump())
    assert validated.titer is None


# --------------------------------------------------------------------------- #
# Oracles
# --------------------------------------------------------------------------- #
def test_the_oracles_pass_on_the_real_constants() -> None:
    """The three stored constants reproduce the relations the article states."""
    assert s25.ThreeHydroxyacidTiterSchmidt2025Dataset._assert_titer_oracles() is None


def test_a_slipped_titer_constant_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Perturbing a stored titer breaks an oracle and the build refuses."""
    rows = tuple(
        row.model_copy(update={"titer_mg_per_l": 99.0})
        if row.key == "3h4mha_mm9_ile_base"
        else row
        for row in s25.TITER_ROWS
    )
    monkeypatch.setattr(s25, "TITER_ROWS", rows)
    with pytest.raises(RuntimeError, match="is not the stated"):
        s25.ThreeHydroxyacidTiterSchmidt2025Dataset._assert_titer_oracles()


def test_a_3h4mha_below_3h4mpa_in_the_ile_condition_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The paper states 3H4MHA above 3H4MPA in mM9+Ile+Gln; a swap stops the build."""
    rows = tuple(
        row.model_copy(update={"titer_mg_per_l": 1.0})
        if row.key == "3h4mha_mm9_ile_base"
        else row
        for row in s25.TITER_ROWS
    )
    monkeypatch.setattr(s25, "TITER_ROWS", rows)
    with pytest.raises(RuntimeError, match="not the stated"):
        s25.ThreeHydroxyacidTiterSchmidt2025Dataset._assert_titer_oracles()


def test_a_wrong_final_strain_stops_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """The final-strain record must be the four-deletion strain in a valine medium."""
    rows = tuple(
        row.model_copy(update={"bcaa": "L-isoleucine"})
        if row.key == "3h4mha_mm9_val_quad"
        else row
        for row in s25.TITER_ROWS
    )
    monkeypatch.setattr(s25, "TITER_ROWS", rows)
    with pytest.raises(RuntimeError, match="final-strain record"):
        s25.ThreeHydroxyacidTiterSchmidt2025Dataset._assert_titer_oracles()


# --------------------------------------------------------------------------- #
# Not stored + accounting
# --------------------------------------------------------------------------- #
def test_the_not_stored_ledger_names_every_released_quantity_no_record_holds() -> None:
    """The combined titer, the reporters, the bars, the attB pad and the RB-TnSeq."""
    ledger = s25.not_stored()
    quantities = " ".join(item.quantity for item in ledger)
    assert "combined" in quantities
    assert "indigoidine" in quantities and "flaviolin" in quantities
    assert "RB-TnSeq" in quantities
    assert any("PP_4217" in item.quantity for item in ledger)
    assert len(ledger) == 5


def test_the_build_accounting_refuses_a_dropped_record() -> None:
    """A kept count below the candidates is a silent drop, which the accounting refuses."""
    acc = s25.BuildAccounting(
        dataset="x",
        source_statements=3,
        candidate_records=3,
        kept_records=2,
        dropped_records=0,
        quotes_verified=22,
        not_stored=s25.not_stored(),
        notes=(),
    )
    with pytest.raises(RuntimeError, match="!="):
        acc.check()


def test_the_build_accounting_refuses_a_nonzero_drop() -> None:
    """Every released single-product titer is a record, so any drop is a defect."""
    acc = s25.BuildAccounting(
        dataset="x",
        source_statements=3,
        candidate_records=3,
        kept_records=2,
        dropped_records=1,
        quotes_verified=22,
        not_stored=s25.not_stored(),
        notes=(),
    )
    with pytest.raises(RuntimeError, match="were dropped"):
        acc.check()


# --------------------------------------------------------------------------- #
# The dataset shell
# --------------------------------------------------------------------------- #
def test_the_dataset_declares_its_organism() -> None:
    """The dataset is a P. putida dataset."""
    assert s25.ThreeHydroxyacidTiterSchmidt2025Dataset.organism.name == "pputida"


def test_the_quote_inventory_is_every_quote_constant() -> None:
    """Every ``_Q_`` constant is collected, and there are 22 of them."""
    quotes = s25.every_quote()
    assert all(name.startswith("_Q_") for name in quotes)
    assert len(quotes) == 22
    assert "_Q_3H4MHA_25" in quotes
    assert "_Q_FITNESS_BROWSER" in quotes


# --------------------------------------------------------------------------- #
# A synthetic end-to-end build: the mirrors, the assembly report, the loader
# --------------------------------------------------------------------------- #
_ASSEMBLY_REPORT_MEMBER = "GCA_000007565.2_ASM756v2_assembly_report.txt"
_ASSEMBLY_REPORT = (
    "# Assembly name:  ASM756v2\n"
    "# Organism name:  Pseudomonas putida KT2440 (g-proteobacteria)\n"
    "# Infraspecific name:  strain=KT2440\n"
    "# Taxid:          160488\n"
    "# GenBank assembly accession: GCA_000007565.2\n"
    "# RefSeq assembly accession: GCF_000007565.2\n"
    "# RefSeq assembly and GenBank assemblies identical: yes\n"
    "#\n"
    "## Assembly-Units:\n"
    "AE015451.2\tassembled-molecule\tna\tChromosome\tAE015451.2\t=\tNC_002947.4\n"
)


def _sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_mirrors(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic mirror carrying every real quote verbatim, plus the raw manifest.

    The quotes are the REAL ones, concatenated, so the audit proves it finds each quote
    in the bytes it cites. The raw mirror is pre-seeded with the pipeline's paper.pdf and
    si/si1.pdf records (stub bytes) so ``deposit_raw_mirror`` can extend the manifest as
    it does against the real mirror. Each file's sha256 is then pinned to what was
    written.
    """
    library = data_root / "torchcell-library" / s25.CITATION_KEY
    paper = library / s25.PAPER_MD
    paper.parent.mkdir(parents=True, exist_ok=True)
    quotes = s25.every_quote()
    paper.write_text(
        "\n\n".join(
            quote for name, quote in quotes.items() if name not in s25._SI_ONLY_QUOTES
        ),
        encoding="utf-8",
    )
    si_md = library / s25.SI_MD
    si_md.parent.mkdir(parents=True, exist_ok=True)
    si_md.write_text(
        "\n\n".join(quotes[name] for name in sorted(s25._SI_ONLY_QUOTES)),
        encoding="utf-8",
    )
    raw = data_root / "torchcell-raw" / s25.CITATION_KEY
    paper_pdf = raw / s25.PAPER_PDF
    paper_pdf.parent.mkdir(parents=True, exist_ok=True)
    paper_pdf.write_bytes(b"%PDF-1.7\nsynthetic paper\n")
    si_pdf = raw / s25.SI_PDF
    si_pdf.parent.mkdir(parents=True, exist_ok=True)
    si_pdf.write_bytes(b"%PDF-1.7\nsynthetic si\n")
    monkeypatch.setattr(s25, "PAPER_MD_SHA256", _sha256_of(paper))
    monkeypatch.setattr(s25, "SI_MD_SHA256", _sha256_of(si_md))
    monkeypatch.setattr(s25, "PAPER_PDF_SHA256", _sha256_of(paper_pdf))
    monkeypatch.setattr(s25, "SI_PDF_SHA256", _sha256_of(si_pdf))
    manifest = Manifest(
        citation_key=s25.CITATION_KEY,
        doi=s25.DOI,
        title=s25.TITLE,
        files=[
            ArtifactRecord(
                path=s25.PAPER_PDF,
                role=ROLE_PAPER_PDF,
                bytes=paper_pdf.stat().st_size,
                sha256=_sha256_of(paper_pdf),
                source="zotero:attachment:TEST",
            ),
            ArtifactRecord(
                path=s25.SI_PDF,
                role=ROLE_SI_PDF,
                bytes=si_pdf.stat().st_size,
                sha256=_sha256_of(si_pdf),
                source="https://example.invalid/mmc1.pdf",
            ),
        ],
        provenance_complete=True,
        created_at=datetime.now(UTC).isoformat(),
    )
    (raw / "manifest.json").write_text(manifest.model_dump_json(indent=2))


def _serve_assembly_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the KT2440 assembly report so ``assembly_reference`` can pin the accession."""
    report = tmp_path / "tier" / _ASSEMBLY_REPORT_MEMBER
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(_ASSEMBLY_REPORT)

    def serve(assembly_set: str, filename: str, **_: Any) -> str:
        if filename != _ASSEMBLY_REPORT_MEMBER:
            raise FileNotFoundError(f"{assembly_set}/{filename} is not in the fixture")
        return str(report)

    import torchcell.datasets.bacteria_common as bacteria_common

    monkeypatch.setattr(bacteria_common, "resolve", serve)


@pytest.fixture
def built_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Deposit synthetic mirrors and build the loader end to end under ``tmp_path``."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    _serve_assembly_report(tmp_path, monkeypatch)
    root = str(data_root / "data/torchcell/three_hydroxyacid_titer_schmidt2025")
    s25.ThreeHydroxyacidTiterSchmidt2025Dataset(root=root)
    return root


def test_the_deposit_adds_the_ocr_and_preserves_the_pipeline_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both OCR files land in the raw mirror; paper.pdf and si1.pdf records are kept."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    raw = s25.deposit_raw_mirror()
    assert (raw / s25.PAPER_MD).exists()
    assert (raw / s25.SI_MD).exists()
    manifest = s25.load_manifest()
    paths = [record.path for record in manifest.files]
    assert paths == [s25.PAPER_PDF, s25.SI_PDF, s25.PAPER_MD, s25.SI_MD]
    ocr = [r for r in manifest.files if r.path in (s25.PAPER_MD, s25.SI_MD)]
    for record in ocr:
        assert record.processing is not None
        assert record.processing.tool == "mineru"
    assert s25.manifest_sha256(manifest, s25.PAPER_MD) == s25.PAPER_MD_SHA256
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        s25.manifest_sha256(manifest, "si/nope.pdf")


def test_the_deposit_is_idempotent_and_refuses_a_different_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching digest is left alone; a differing one raises rather than overwriting."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    raw = s25.deposit_raw_mirror()
    s25.deposit_raw_mirror()
    (raw / s25.PAPER_MD).write_text("something else", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exists with a different sha256"):
        s25.deposit_raw_mirror()


def test_a_drifted_ocr_hash_stops_the_quote_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed mirror is upstream drift, and every quote must be re-read."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    monkeypatch.setattr(s25, "PAPER_MD_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="the OCR mirror moved"):
        s25.verify_quotes()


def test_a_quote_the_mirror_no_longer_carries_stops_the_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hash alone is not enough: each quote must be a substring of its own bytes."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    paper = data_root / "torchcell-library" / s25.CITATION_KEY / s25.PAPER_MD
    paper.write_text("the OCR was replaced wholesale", encoding="utf-8")
    monkeypatch.setattr(s25, "PAPER_MD_SHA256", _sha256_of(paper))
    with pytest.raises(RuntimeError, match="are not verbatim in their pinned mirror"):
        s25.verify_quotes()


def test_the_built_store_holds_the_three_records(built_store: str) -> None:
    """The end-to-end build: its count, its products and its genotype shapes."""
    from torchcell.verification.runners import load_records

    records = load_records(built_store)
    assert len(records) == s25.EXPECTED_RECORDS == 3
    products = {
        record["experiment"]["phenotype"]["product"]["name"] for record in records
    }
    assert products == {
        "3-hydroxy-4-methylhexanoic acid",
        "3-hydroxy-4-methylpentanoic acid",
    }
    nperts = sorted(
        len(record["experiment"]["genotype"]["perturbations"]) for record in records
    )
    assert nperts == [3, 3, 7]
    for record in records:
        ProductTiterExperiment.model_validate(record["experiment"])
        ProductTiterExperimentReference.model_validate(record["reference"])


def test_the_built_store_writes_its_accounting_and_its_ledger(built_store: str) -> None:
    """The build writes the accounting (kept == 3, dropped == 0) and the row ledger."""
    accounting = json.loads(
        Path(built_store, "preprocess", "build_accounting.json").read_text()
    )
    assert accounting["kept_records"] == 3
    assert accounting["dropped_records"] == 0
    assert accounting["quotes_verified"] == 22
    ledger = pd.read_csv(Path(built_store, "preprocess", "titer_rows.csv"))
    assert len(ledger) == 3


def test_the_dataset_exposes_its_titer_classes_and_raw_files(built_store: str) -> None:
    """The dataset's experiment/reference classes and consumed raw files."""
    dataset = s25.ThreeHydroxyacidTiterSchmidt2025Dataset(root=built_store)
    assert dataset.experiment_class is ProductTiterExperiment
    assert dataset.reference_class is ProductTiterExperimentReference
    assert dataset.raw_file_names == ["paper.md", "si1.md"]
    dataset.close_lmdb()


def test_every_stored_titer_reference_is_a_null_titer_gap(built_store: str) -> None:
    """Every reference in the store carries a typed-gap titer, never a substitute."""
    from torchcell.verification.runners import load_records

    for record in load_records(built_store):
        ref = record["reference"]["phenotype_reference"]
        assert ref["titer"] is None


# --------------------------------------------------------------------------- #
# Data-gated: the real mirror
# --------------------------------------------------------------------------- #
@pytest.mark.data
@requires_library
def test_every_sourced_quote_is_verbatim_in_the_real_mirror() -> None:
    """Re-read every quote out of the real pinned OCR."""
    assert s25.verify_quotes() == 22


@pytest.mark.data
@requires_mirror
def test_the_real_raw_pdfs_match_their_pinned_digests() -> None:
    """The raw-mirror PDFs the OCR derives from match the module pins."""
    assert _MIRROR is not None
    assert _sha256_of(_MIRROR / s25.PAPER_PDF) == s25.PAPER_PDF_SHA256
    assert _sha256_of(_MIRROR / s25.SI_PDF) == s25.SI_PDF_SHA256


@pytest.mark.data
@requires_library
def test_the_real_ocr_files_match_their_pinned_digests() -> None:
    """The OCR files the quotes cite match the module pins."""
    assert _LIBRARY is not None
    assert _sha256_of(_LIBRARY / s25.PAPER_MD) == s25.PAPER_MD_SHA256
    assert _sha256_of(_LIBRARY / s25.SI_MD) == s25.SI_MD_SHA256
