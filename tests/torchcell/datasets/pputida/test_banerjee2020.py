# tests/torchcell/datasets/pputida/test_banerjee2020.py
# [[tests.torchcell.datasets.pputida.test_banerjee2020]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/pputida/test_banerjee2020.py
"""The Banerjee 2020 P. putida indigoidine titer loader.

The synthetic tests carry the weight, because this loader's titers are sourced CONSTANTS
rather than a parsed data file: they pin the six values and their units, the three build
oracles that recompute the paper's own fold-changes (and each oracle's refusal), the
genotype builder (the two integrated pathway genes on every strain, galETKM on the
galactose strains, the 14-gene CRISPRi array on the engineered strains), the environment
and phenotype builders with the typed gaps this paper forces, the reference baselines and
the Supplementary Data 1 reader.

The ``@pytest.mark.data`` tests read the real ``$DATA_ROOT``: they re-read every quote and
every gRNA spacer from the pinned mirrors and run L0 to L4 over the built store. They are
skipped unless the mirrors and the built store are present.

Derived expectations for the pinned bytes: 6 records (1 shake-flask basal, 2 glucose 2 L,
2 galactose 2 L, 1 ambr250 productivity); 29 verbatim quotes; 14 CRISPRi targets; 4
not-stored entries.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

import torchcell.datasets.pputida.banerjee2020 as b20
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    EnvironmentPhysicalPerturbation,
    PhysicalFactor,
    ProductivityUnit,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ReferenceGenome,
    SampleUnit,
    SmallMoleculePerturbation,
)

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_LIBRARY = Path(DATA_ROOT, "torchcell-library", b20.CITATION_KEY) if DATA_ROOT else None
_MIRROR = Path(DATA_ROOT, "torchcell-raw", b20.CITATION_KEY) if DATA_ROOT else None
_STORE = (
    Path(DATA_ROOT, "data/torchcell/indigoidine_titer_banerjee2020")
    if DATA_ROOT
    else None
)

requires_library = pytest.mark.skipif(
    _LIBRARY is None or not (_LIBRARY / b20.PAPER_MD).exists(),
    reason="the Banerjee 2020 OCR mirror is not present under $DATA_ROOT",
)
requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / b20.SI5_XLSX).exists(),
    reason="the Banerjee 2020 raw mirror is not present under $DATA_ROOT",
)
requires_store = pytest.mark.skipif(
    _STORE is None or not (_STORE / "processed" / "lmdb").exists(),
    reason="the Banerjee 2020 dev-tree LMDB is not built",
)


# --------------------------------------------------------------------------- #
# The six released values
# --------------------------------------------------------------------------- #
def test_the_six_values_are_the_statements_the_article_makes() -> None:
    """Every stored value, its productivity and its family, pinned one by one."""
    assert b20.EXPECTED_RECORDS == 6
    assert len(b20.TITER_ROWS) == 6
    stored = {
        (row.strain, row.condition): (row.titer, row.productivity, row.n_samples)
        for row in b20.TITER_ROWS
    }
    assert stored[("control", "shake_flask_glc")] == (2.3, None, 3)
    assert stored[("engineered", "bioreactor_glc")] == (12.5, None, 2)
    assert stored[("control", "bioreactor_glc")] == (5.0, None, 2)
    assert stored[("engineered_gal", "bioreactor_gal")] == (25.6, None, 2)
    assert stored[("control_gal", "bioreactor_gal")] == (0.9, None, 2)
    assert stored[("engineered", "ambr_glc")] == (None, 0.22, 2)


def test_the_families_and_their_counts() -> None:
    """The four condition families and their record counts."""
    counts: dict[str, int] = {}
    for row in b20.TITER_ROWS:
        counts[row.family] = counts.get(row.family, 0) + 1
    assert counts == {
        "shake_flask": 1,
        "bioreactor_glucose": 2,
        "bioreactor_galactose": 2,
        "ambr_productivity": 1,
    }


def test_only_the_ambr_record_carries_a_productivity_and_a_gap_titer() -> None:
    """A rate is released for exactly one run, which has no final titer."""
    with_rate = [row for row in b20.TITER_ROWS if row.productivity is not None]
    assert len(with_rate) == 1
    assert with_rate[0].family == "ambr_productivity"
    assert with_rate[0].titer is None
    assert all(
        row.titer is not None for row in b20.TITER_ROWS if row.productivity is None
    )


# --------------------------------------------------------------------------- #
# The references
# --------------------------------------------------------------------------- #
def test_the_four_reference_baselines_and_their_control_strains() -> None:
    """Each family's control denominator, as the paper's own fold-changes use it."""
    assert set(b20.REFERENCE_BASELINES) == {
        "shake_flask_glc",
        "bioreactor_glc",
        "bioreactor_gal",
        "ambr_glc",
    }
    assert [
        (key, baseline.strain, baseline.titer, baseline.productivity)
        for key, baseline in b20.REFERENCE_BASELINES.items()
    ] == [
        ("shake_flask_glc", "control", 2.3, None),
        ("bioreactor_glc", "control", 5.0, None),
        ("bioreactor_gal", "control_gal", 0.9, None),
        ("ambr_glc", "control", None, None),
    ]
    assert {row.reference for row in b20.TITER_ROWS} == set(b20.REFERENCE_BASELINES)


def test_the_ambr_reference_is_a_double_gap_not_a_stored_zero() -> None:
    """'accumulated no additional product' is qualitative, so both fields are gaps."""
    baseline = b20.REFERENCE_BASELINES["ambr_glc"]
    assert baseline.titer is None
    assert baseline.productivity is None
    phenotype = b20.titer_phenotype(
        baseline.titer, n_samples=baseline.n_samples, productivity=baseline.productivity
    )
    assert phenotype.titer is None
    assert phenotype.productivity is None
    fields = {gap.field for gap in phenotype.provenance_gaps}
    assert {"titer", "productivity", "productivity_unit"} <= fields


# --------------------------------------------------------------------------- #
# The build oracles, and each one's refusal
# --------------------------------------------------------------------------- #
def test_the_stored_constants_reproduce_the_papers_own_fold_changes() -> None:
    """The ratios the article states in words, recomputed here from the stored values."""

    def titer(strain: str, condition: str) -> float:
        value = next(
            row.titer
            for row in b20.TITER_ROWS
            if (row.strain, row.condition) == (strain, condition)
        )
        assert value is not None
        return value

    glucose = titer("engineered", "bioreactor_glc") / titer("control", "bioreactor_glc")
    galactose = titer("engineered_gal", "bioreactor_gal") / titer(
        "control_gal", "bioreactor_gal"
    )
    assert glucose == pytest.approx(2.5, abs=0.05)
    assert galactose == pytest.approx(28.0, abs=2.0)
    assert titer("control", "shake_flask_glc") == 2.3


@pytest.mark.parametrize(
    ("strain", "condition", "value", "expected"),
    [
        ("engineered", "bioreactor_glc", 30.0, "2.5-fold"),
        ("engineered_gal", "bioreactor_gal", 9.0, "28-fold"),
        ("control", "shake_flask_glc", 9.9, "basal"),
    ],
)
def test_a_slipped_titer_constant_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
    strain: str,
    condition: str,
    value: float,
    expected: str,
) -> None:
    """Perturb one stored constant and the oracle that covers it must refuse."""
    rows = tuple(
        row.model_copy(update={"titer": value})
        if (row.strain, row.condition) == (strain, condition)
        else row
        for row in b20.TITER_ROWS
    )
    monkeypatch.setattr(b20, "TITER_ROWS", rows)
    with pytest.raises(RuntimeError, match=expected):
        b20.IndigoidineTiterBanerjee2020Dataset._assert_titer_oracles()


def test_a_slipped_rate_stops_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """The one released productivity is 0.22 g/L/h; any other value refuses."""
    rows = tuple(
        row.model_copy(update={"productivity": 0.5})
        if row.family == "ambr_productivity"
        else row
        for row in b20.TITER_ROWS
    )
    monkeypatch.setattr(b20, "TITER_ROWS", rows)
    with pytest.raises(RuntimeError, match="0.22 g/L/h"):
        b20.IndigoidineTiterBanerjee2020Dataset._assert_titer_oracles()


def test_a_titer_on_the_rate_record_stops_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ambr250 run releases a rate and no final titer; a titer there refuses."""
    rows = tuple(
        row.model_copy(update={"titer": 5.0})
        if row.family == "ambr_productivity"
        else row
        for row in b20.TITER_ROWS
    )
    monkeypatch.setattr(b20, "TITER_ROWS", rows)
    with pytest.raises(RuntimeError, match="releases a rate and no final titer"):
        b20.IndigoidineTiterBanerjee2020Dataset._assert_titer_oracles()


# --------------------------------------------------------------------------- #
# Supplementary Data 1: the 14 CRISPRi targets
# --------------------------------------------------------------------------- #
def _write_si5(path: Path) -> None:
    """A synthetic Supplementary Data 1 carrying the module's 14 targets plus 2 essential."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["Supplementary Data 1: Gene Targets"])
    sheet.append(["Banerjee and Eng et al."])
    sheet.append(
        [
            None,
            "Gene ID",
            "Gene",
            "Gene Name",
            "Subsystem",
            "Number of Reactions",
            "Reactions",
            "Essential by RB-TnSeq Analysis?",
            "dCpf1 Targeting Sequence",
            "Strand",
            "Origin of Promoter",
        ]
    )
    for target in b20.CRISPRI_TARGETS:
        sheet.append(
            [
                float(target.order),
                target.locus_tag.replace("_", " "),
                target.gene,
                "name",
                "sub",
                1.0,
                "RXN",
                None,
                target.guide_sequence,
                target.strand,
                "promoter",
            ]
        )
    for order, (tag, gene) in zip((4.0, 16.0), b20.ESSENTIAL_EXCLUDED, strict=True):
        sheet.append(
            [
                order,
                f"{tag.replace('_', ' ')}*",
                gene,
                "name",
                "sub",
                1.0,
                "RXN",
                "YES",
                None,
                None,
                None,
            ]
        )
    sheet.append(["*Transposon mutants in indicated gene could not be recovered"])
    workbook.save(path)


def test_the_si5_reader_returns_only_the_spacer_bearing_rows(tmp_path: Path) -> None:
    """The 16 cut-set genes minus the two essential ones with no spacer = 14 targets."""
    path = tmp_path / "si5.xlsx"
    _write_si5(path)
    targets = b20.read_si5_targets(path)
    assert len(targets) == 14
    assert tuple(targets) == b20.CRISPRI_TARGETS
    assert b20.verify_targets(path) == 14


def test_the_si5_verifier_refuses_a_changed_spacer(tmp_path: Path) -> None:
    """A changed workbook, spacer or row count breaks before any record is built."""
    path = tmp_path / "si5.xlsx"
    _write_si5(path)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(
        [
            None,
            "Gene ID",
            "Gene",
            "n",
            "s",
            "r",
            "rx",
            "e",
            "dCpf1 Targeting Sequence",
            "Strand",
            "p",
        ]
    )
    sheet.append(
        [
            1.0,
            "PP 1444",
            "gcd",
            "n",
            "s",
            1.0,
            "r",
            None,
            "AAAAAAAAAAAAAAAAAAAA",
            "+",
            "p",
        ]
    )
    workbook.save(path)
    with pytest.raises(RuntimeError, match="not the module's"):
        b20.verify_targets(path)


def test_the_targets_are_fourteen_with_normalized_tags() -> None:
    """The constants: 14 targets, each with a PP_ locus tag free of footnote markers."""
    assert len(b20.CRISPRI_TARGETS) == 14
    assert all(t.locus_tag.startswith("PP_") for t in b20.CRISPRI_TARGETS)
    assert all(
        "*" not in t.locus_tag and "#" not in t.locus_tag for t in b20.CRISPRI_TARGETS
    )
    assert b20.CRISPRI_TARGETS[0].locus_tag == "PP_1444"
    assert b20.CRISPRI_TARGETS[0].guide_sequence == "CCCTTTCGGGCGTCCTGCTG"
    assert b20._normalize_tag("PP 4947#") == "PP_4947"
    assert b20._normalize_tag("PP 0751*") == "PP_0751"


# --------------------------------------------------------------------------- #
# Genotype
# --------------------------------------------------------------------------- #
def test_every_strain_carries_the_two_integrated_pathway_genes() -> None:
    """The bpsA and sfp genes are integrated in every strain, at PP_5402, two organisms."""
    for strain in b20.STRAIN_SPECS:
        perturbations = b20.strain_genotype(strain).perturbations
        integrated = {
            pert.perturbed_gene_name: pert
            for pert in perturbations
            if pert.perturbation_type == "heterologous_pathway"
        }
        assert {"bpsA", "sfp"} <= set(integrated)
        assert integrated["bpsA"].source_organism == "Streptomyces lavendulae"
        assert integrated["sfp"].source_organism == "Bacillus subtilis"
        assert integrated["bpsA"].integration_locus == "PP_5402"


def test_the_engineered_strains_carry_the_fourteen_crispri_targets() -> None:
    """The 14-gene array is on the engineered strains and absent from the controls."""
    engineered = b20.strain_genotype("engineered").perturbations
    crispri = [p for p in engineered if p.perturbation_type == "crispr_interference"]
    assert len(crispri) == 14
    assert {p.systematic_gene_name for p in crispri} == {
        t.locus_tag for t in b20.CRISPRI_TARGETS
    }
    assert all(p.crispr.effector == "dCpf1" for p in crispri)
    spacer_by_tag = {p.systematic_gene_name: p.crispr.guide_sequence for p in crispri}
    assert spacer_by_tag == {t.locus_tag: t.guide_sequence for t in b20.CRISPRI_TARGETS}
    control = b20.strain_genotype("control").perturbations
    assert not [p for p in control if p.perturbation_type == "crispr_interference"]


def test_only_the_galactose_strains_integrate_galetkm() -> None:
    """The galETKM operon is four E. coli genes at PP_0871, on the galactose strains."""
    gal = b20.strain_genotype("engineered_gal").perturbations
    galetkm = {
        p.perturbed_gene_name
        for p in gal
        if p.perturbation_type == "heterologous_pathway"
    } - {"bpsA", "sfp"}
    assert galetkm == {"galE", "galT", "galK", "galM"}
    non_gal = b20.strain_genotype("engineered").perturbations
    assert {
        p.perturbed_gene_name
        for p in non_gal
        if p.perturbation_type == "heterologous_pathway"
    } == {"bpsA", "sfp"}


def test_the_four_strain_genotype_sizes() -> None:
    """2 integrations (control), +14 CRISPRi (engineered), +4 galETKM (galactose)."""
    assert len(b20.strain_genotype("control").perturbations) == 2
    assert len(b20.strain_genotype("engineered").perturbations) == 16
    assert len(b20.strain_genotype("control_gal").perturbations) == 6
    assert len(b20.strain_genotype("engineered_gal").perturbations) == 20


# --------------------------------------------------------------------------- #
# Environment and phenotype
# --------------------------------------------------------------------------- #
def test_the_one_m9_medium_and_the_carbon_source_perturbation() -> None:
    """One base M9; the carbon source travels as a physical-factor perturbation."""
    env = b20.environment(b20.CONDITIONS["bioreactor_gal"])
    assert env.media is b20.M9_BANERJEE2020
    carbon = [
        pert
        for pert in env.perturbations
        if isinstance(pert, EnvironmentPhysicalPerturbation)
    ]
    assert len(carbon) == 1
    assert carbon[0].factor == PhysicalFactor.carbon_source
    assert carbon[0].magnitude is not None
    assert (carbon[0].magnitude.value, carbon[0].magnitude.unit) == (
        60.0,
        ConcentrationUnit.g_per_l,
    )
    agent = carbon[0].agent
    assert agent is not None
    assert agent.name == "galactose"


def test_every_environment_carries_the_arabinose_and_iptg_inducers() -> None:
    """Both inducers every experiment received, as Methods state them."""
    env = b20.environment(b20.CONDITIONS["shake_flask_glc"])
    doses = {
        (pert.compound.name, pert.concentration.value, pert.concentration.unit)
        for pert in env.perturbations
        if isinstance(pert, SmallMoleculePerturbation)
    }
    assert ("L-arabinose", 0.3, ConcentrationUnit.percent_w_v) in doses
    assert ("IPTG", 500.0, ConcentrationUnit.micromolar) in doses


def test_the_m9_medium_is_the_six_component_banerjee_recipe() -> None:
    """The paper's M9 salts, each a sourced component; the carbon source is not in it."""
    names = {c.compound.name for c in b20.M9_BANERJEE2020.components}
    assert names == {
        "ammonium sulfate",
        "disodium hydrogen phosphate",
        "potassium dihydrogen phosphate",
        "sodium chloride",
        "magnesium sulfate",
        "calcium chloride",
    }
    assert "glucose" not in {n.lower() for n in names}


def test_the_bioreactor_endpoint_is_a_typed_gap() -> None:
    """The 2 L runs report against a time-course figure, so no duration is asserted."""
    env = b20.environment(b20.CONDITIONS["bioreactor_glc"])
    assert env.duration_hours is None
    assert env.culture_format is not None
    assert env.culture_format.endpoint is None
    assert [gap.field for gap in env.provenance_gaps] == ["duration_hours"]
    assert env.temperature is not None
    assert env.temperature.value == 30.0
    assert env.culture_format.working_volume_ul == 1_000_000.0


def test_the_shake_flask_endpoint_is_fixed_at_24h() -> None:
    """The basal run states a 24 h endpoint."""
    env = b20.environment(b20.CONDITIONS["shake_flask_glc"])
    assert env.duration_hours == 24.0
    assert env.culture_format is not None
    assert env.culture_format.endpoint is not None
    assert env.culture_format.working_volume_ul == 60_000.0


def test_a_titer_phenotype_carries_the_typed_gaps_this_paper_forces() -> None:
    """No released SD and no per-record yield, so each is a typed gap with n_samples kept."""
    phenotype = b20.titer_phenotype(12.5, n_samples=2)
    assert phenotype.titer == 12.5
    assert phenotype.titer_unit == ConcentrationUnit.g_per_l
    assert phenotype.titer_uncertainty is None
    assert phenotype.n_samples == 2
    assert phenotype.sample_unit == SampleUnit.biological_replicate
    assert phenotype.quantification_method is not None
    assert {gap.field for gap in phenotype.provenance_gaps} == {
        "titer_uncertainty",
        "titer_uncertainty_type",
        "product_yield",
        "product_yield_unit",
        "productivity",
        "productivity_unit",
    }


def test_a_productivity_phenotype_sets_the_rate_and_gaps_the_titer() -> None:
    """The ambr250 phenotype: the rate, its unit, and a typed gap on the titer."""
    phenotype = b20.titer_phenotype(None, n_samples=2, productivity=0.22)
    assert phenotype.titer is None
    assert phenotype.productivity == 0.22
    assert phenotype.productivity_unit == ProductivityUnit.g_per_l_per_h
    fields = {gap.field for gap in phenotype.provenance_gaps}
    assert "titer" in fields
    assert "productivity" not in fields


def test_the_product_is_indigoidine_through_the_shared_compound_layer() -> None:
    """One compound entity, so this joins any other indigoidine record."""
    assert b20.indigoidine().name == "indigoidine"
    assert b20.PRODUCT_NAME == "indigoidine"


# --------------------------------------------------------------------------- #
# What is not stored, and why
# --------------------------------------------------------------------------- #
def test_the_not_stored_ledger_names_every_released_quantity_no_record_holds() -> None:
    """Four entries, each with its count and reason."""
    entries = b20.not_stored()
    assert [(entry.quantity, entry.values) for entry in entries] == [
        ("the three yield statements", 3),
        ("fold/percent comparisons with no released absolute", 3),
        ("the RB-TnSeq gene-essentiality list", 381),
        ("the RNAseq and SRM-proteomics knockdown series", 0),
    ]
    assert any("Price et al." in entry.reason for entry in entries)


def test_the_build_accounting_refuses_a_dropped_record() -> None:
    """A drop is a defect in this loader, so the accounting will not write one."""
    accounting = b20.BuildAccounting(
        dataset="x",
        source_statements=6,
        candidate_records=6,
        kept_records=5,
        dropped_records=1,
        quotes_verified=29,
        crispri_targets=14,
        not_stored=(),
        notes=(),
    )
    with pytest.raises(RuntimeError, match="1 records were dropped"):
        accounting.check()


def test_the_build_accounting_refuses_an_arithmetic_that_does_not_add_up() -> None:
    """Kept plus dropped must equal the candidates."""
    accounting = b20.BuildAccounting(
        dataset="x",
        source_statements=6,
        candidate_records=6,
        kept_records=4,
        dropped_records=0,
        quotes_verified=29,
        crispri_targets=14,
        not_stored=(),
        notes=(),
    )
    with pytest.raises(RuntimeError, match="!= 6 candidates"):
        accounting.check()


# --------------------------------------------------------------------------- #
# Provenance plumbing
# --------------------------------------------------------------------------- #
def test_the_dataset_declares_its_organism_and_its_experiment_classes() -> None:
    """The registry and KG mapping read these."""
    dataset_class = b20.IndigoidineTiterBanerjee2020Dataset
    assert dataset_class.organism.value == "pputida"
    assert dataset_class.experiment_class.fget is not None  # type: ignore[attr-defined]


def test_every_pmc_url_is_built_from_the_accession() -> None:
    """The retrieval record's URL is reproducible from the PMC accession."""
    assert b20.pmc_url("41467_2020_19171_MOESM5_ESM.xlsx") == (
        "https://pmc-oa-opendata.s3.amazonaws.com/PMC7584609.1/"
        "41467_2020_19171_MOESM5_ESM.xlsx"
    )


def test_the_quote_inventory_is_every_quote_constant() -> None:
    """``every_quote`` is what the audit walks, so it must find them all."""
    quotes = b20.every_quote()
    assert len(quotes) == 29
    assert all(name.startswith("_Q_") for name in quotes)
    assert "_Q_GALACTOSE_2L" in quotes
    assert "_Q_RATE" in quotes


# --------------------------------------------------------------------------- #
# A synthetic end-to-end build: the mirrors, a stub reference, the loader, the verifier
# --------------------------------------------------------------------------- #
_STUB_REFERENCE = ReferenceGenome(
    species="Pseudomonas putida",
    strain="KT2440",
    assembly_set="pputida_KT2440_ASM756v2",
    assembly_accession="GCA_000007565.2",
)


def _sha256_of(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_mirrors(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A synthetic library + raw mirror carrying every real quote and spacer verbatim."""
    library = data_root / "torchcell-library" / b20.CITATION_KEY
    (library / "si").mkdir(parents=True, exist_ok=True)
    si_only = {
        "_Q_SI_TABLE8_CONTROL",
        "_Q_SI_TABLE8_GALETKM",
        "_Q_SUPPFIG2A",
        "_Q_14_GENES",
    }
    quotes = b20.every_quote()
    paper = library / b20.PAPER_MD
    paper.write_text(
        "\n\n".join(q for name, q in quotes.items() if name not in si_only),
        encoding="utf-8",
    )
    si1 = library / b20.SI1_MD
    si1.write_text(
        "\n\n".join(quotes[name] for name in sorted(si_only)), encoding="utf-8"
    )
    si5 = library / b20.SI5_XLSX
    _write_si5(si5)
    monkeypatch.setattr(b20, "PAPER_MD_SHA256", _sha256_of(paper))
    monkeypatch.setattr(b20, "SI1_MD_SHA256", _sha256_of(si1))
    monkeypatch.setattr(b20, "SI5_XLSX_SHA256", _sha256_of(si5))
    monkeypatch.setattr(b20, "assembly_reference", lambda *a, **k: _STUB_REFERENCE)


@pytest.fixture
def built_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Deposit synthetic mirrors and build the loader end to end under ``tmp_path``."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    b20.deposit_raw_mirror()
    root = str(data_root / "data/torchcell/indigoidine_titer_banerjee2020")
    dataset = b20.IndigoidineTiterBanerjee2020Dataset(root=root)
    dataset.close_lmdb()
    return root


def test_the_deposit_records_the_retrieval_of_what_it_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Supplementary Data 1 lands in the raw mirror with a PMC retrieval record."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    raw = b20.deposit_raw_mirror()
    assert (raw / b20.SI5_XLSX).exists()
    manifest = b20.load_manifest()
    assert [record.path for record in manifest.files] == [b20.SI5_XLSX]
    record = manifest.files[0]
    assert record.retrieval is not None
    assert record.retrieval.method == "pmc_cloud"
    assert record.retrieval.retrieved_at == b20.SI_RETRIEVED_AT
    assert b20.manifest_sha256(manifest, b20.SI5_XLSX) == b20.SI5_XLSX_SHA256
    assert any("si6.xlsx" in line for line in manifest.si_expected)
    with pytest.raises(KeyError, match="not in the raw-mirror manifest"):
        b20.manifest_sha256(manifest, "si/nope.xlsx")


def test_the_deposit_is_idempotent_and_refuses_a_different_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching digest is left alone; a differing one raises rather than overwriting."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    raw = b20.deposit_raw_mirror()
    b20.deposit_raw_mirror()
    (raw / b20.SI5_XLSX).write_bytes(b"something else")
    with pytest.raises(RuntimeError, match="exists with a different sha256"):
        b20.deposit_raw_mirror()


def test_a_drifted_ocr_hash_stops_the_quote_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed mirror is upstream drift, and every quote must be re-read."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    monkeypatch.setattr(b20, "PAPER_MD_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="the OCR mirror moved"):
        b20.verify_quotes()


def test_a_quote_the_mirror_no_longer_carries_stops_the_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hash alone is not enough: each quote must be a substring of its own bytes."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    paper = data_root / "torchcell-library" / b20.CITATION_KEY / b20.PAPER_MD
    paper.write_text("the OCR was replaced wholesale", encoding="utf-8")
    monkeypatch.setattr(b20, "PAPER_MD_SHA256", _sha256_of(paper))
    with pytest.raises(RuntimeError, match="are not verbatim in their pinned mirror"):
        b20.verify_quotes()


def test_the_built_store_holds_the_six_records(built_store: str) -> None:
    """The end-to-end build: its count, its products and its ledger."""
    from torchcell.verification.runners import load_records

    records = load_records(built_store)
    assert len(records) == b20.EXPECTED_RECORDS == 6
    assert {
        record["experiment"]["phenotype"]["product"]["name"] for record in records
    } == {"indigoidine"}
    for record in records:
        ProductTiterExperiment.model_validate(record["experiment"])
        ProductTiterExperimentReference.model_validate(record["reference"])
    ledger = pd.read_csv(os.path.join(built_store, "preprocess", "titer_rows.csv"))
    assert len(ledger) == 6
    crispri = pd.read_csv(
        os.path.join(built_store, "preprocess", "crispri_targets.csv")
    )
    assert len(crispri) == 14


def test_the_built_store_writes_its_accounting_and_side_files(built_store: str) -> None:
    """Nothing is dropped, and the unstored values are auditable from the tree."""
    accounting = json.loads(
        Path(built_store, "preprocess", "build_accounting.json").read_text()
    )
    assert accounting["kept_records"] == 6
    assert accounting["dropped_records"] == 0
    assert accounting["candidate_records"] == 6
    assert accounting["quotes_verified"] == 29
    assert accounting["crispri_targets"] == 14
    assert any("galETKM" in note for note in accounting["notes"])
    conditions = json.loads(
        Path(built_store, "preprocess", "condition_provenance.json").read_text()
    )
    assert set(conditions) == set(b20.CONDITIONS)


def test_the_built_store_passes_l0_to_l4(built_store: str) -> None:
    """The module's own verifier, over the store it just built."""
    report = b20.verify_build(built_store, os.environ["DATA_ROOT"])
    assert report.passed, report.summary()
    assert {result.level.name for result in report.results} == {
        "L0",
        "L1",
        "L2",
        "L3",
        "L4",
    }
    written = json.loads(
        Path(built_store, "preprocess", "verification_report.json").read_text()
    )
    assert written["dataset_name"] == "IndigoidineTiterBanerjee2020Dataset"
    assert all(result["passed"] for result in written["results"])


def test_the_ledger_join_fails_when_a_stored_titer_leaves_its_ledger_value(
    built_store: str,
) -> None:
    """L4 compares each stored titer against the build ledger, and a drift must fail it."""
    from torchcell.verification.runners import load_records

    records = load_records(built_store)
    ledger = pd.read_csv(os.path.join(built_store, "preprocess", "titer_rows.csv"))
    assert b20._ledger_l4(records, ledger).passed
    drifted = ledger.copy()
    drifted.loc[drifted["titer"].notna().idxmax(), "titer"] = 99.0
    assert not b20._ledger_l4(records, drifted).passed


def test_the_ledger_join_refuses_a_count_mismatch(built_store: str) -> None:
    """The store and its own build ledger cannot disagree on how many rows there are."""
    from torchcell.verification.runners import load_records

    records = load_records(built_store)
    ledger = pd.read_csv(os.path.join(built_store, "preprocess", "titer_rows.csv"))
    with pytest.raises(AssertionError, match="the build ledger and the store disagree"):
        b20._ledger_l4(records, ledger.head(5))


def test_the_download_links_the_pinned_artifacts_into_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``download`` checks each file against its pin before linking it."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    b20.deposit_raw_mirror()
    root = data_root / "data/torchcell/indigoidine_titer_banerjee2020"
    dataset = b20.IndigoidineTiterBanerjee2020Dataset(root=str(root))
    assert dataset.raw_file_names == ["si5.xlsx", "paper.md", "si1.md"]
    for name in dataset.raw_file_names:
        assert Path(dataset.raw_dir, name).exists()
    dataset.close_lmdb()


def test_create_experiment_says_where_the_records_are_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base-class hook is not the write path here, and says so."""
    data_root = tmp_path / "root"
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    _write_mirrors(data_root, monkeypatch)
    b20.deposit_raw_mirror()
    root = data_root / "data/torchcell/indigoidine_titer_banerjee2020"
    dataset = b20.IndigoidineTiterBanerjee2020Dataset(root=str(root))
    with pytest.raises(NotImplementedError, match="writes its records in process"):
        dataset.create_experiment()
    assert dataset.preprocess_raw("unchanged") == "unchanged"
    dataset.close_lmdb()


# --------------------------------------------------------------------------- #
# The real mirrors and the built store
# --------------------------------------------------------------------------- #
@pytest.mark.data
@requires_library
def test_every_sourced_quote_is_verbatim_in_its_pinned_mirror() -> None:
    """Re-read the bytes: a hash pin does not make a transcription verbatim."""
    assert b20.verify_quotes() == 29


@pytest.mark.data
@requires_mirror
def test_the_fourteen_spacers_are_verbatim_in_supplementary_data_1() -> None:
    """The CRISPRi constants against the pinned Supplementary Data 1 workbook."""
    assert _MIRROR is not None
    assert b20.verify_targets(_MIRROR / b20.SI5_XLSX) == 14


@pytest.mark.data
@requires_store
def test_the_built_store_holds_the_six_records_and_passes_l0_to_l4() -> None:
    """The store, read back: its count and the full report."""
    assert _STORE is not None
    report = b20.verify_build(str(_STORE))
    assert report.passed, report.summary()
    ledger = json.loads((_STORE / "preprocess" / "build_accounting.json").read_text())
    assert ledger["kept_records"] == 6
    assert ledger["dropped_records"] == 0
