# tests/torchcell/datasets/ecoli/test_farasat2014.py
"""Tests for the Farasat 2014 neurosporene specific-productivity loader.

Two layers. The synthetic-fixture tests write small S7/S9/S11 workbooks that reproduce
the released column layout and exercise the reader and every record builder with no
``$DATA_ROOT`` and no network, plus an end-to-end build over a synthetic MG1655
assembly report. The ``@requires_mirror`` tests read the real raw mirror: they assert
the three pinned sha256 and that the released row counts and a few named records are
exactly what the loader stores.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import openpyxl
import pytest

import torchcell.datasets.bacteria_common as bacteria_common
import torchcell.datasets.ecoli.farasat2014 as far
from torchcell.datamodels.media import LB
from torchcell.datamodels.schema import (
    Genotype,
    Localization,
    RbsVariantPathwayPerturbation,
    SampleUnit,
    SmallMoleculePerturbation,
    SpecificProductivityExperiment,
    SpecificProductivityExperimentReference,
    SpecificProductivityPhenotype,
    SpecificProductivityUnit,
    UncertaintyType,
)
from torchcell.verification.sourced import ProvenanceGapReason

_UNIT = SpecificProductivityUnit.ug_per_gdcw_per_h

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = Path(DATA_ROOT, "torchcell-raw", far.CITATION_KEY) if DATA_ROOT else None

requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / "si" / "si18.xlsx").exists(),
    reason="the Farasat 2014 raw mirror is not deposited under $DATA_ROOT",
)

ASSEMBLY_REPORT = """# Assembly name:  ASM584v2
# Organism name:  Escherichia coli str. K-12 substr. MG1655 (E. coli)
# Infraspecific name:  strain=K-12 substr. MG1655
# Taxid:          511145
# GenBank assembly accession: GCA_000005845.2
# RefSeq assembly accession: GCF_000005845.2
# RefSeq assembly and GenBank assemblies identical: yes
#
## Assembly-Units:
"""
ASSEMBLY_REPORT_MEMBER = "GCA_000005845.2_ASM584v2_assembly_report.txt"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Synthetic workbooks, written the way the loader reads one
# --------------------------------------------------------------------------- #
def _write_workbook(path: Path, header_cols: int, data_rows: list[list[Any]]) -> Path:
    """Write a one-sheet xlsx: two header rows then the given data rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([None] * header_cols)
    ws.append([None, "index", "header", "CrtE", "CrtB", "CrtI", "Productivity"])
    for row in data_rows:
        ws.append(row)
    wb.save(path)
    return path


def _s7(path: Path) -> Path:
    """Three S7 rows (index + plasmid id before the productivity block)."""
    return _write_workbook(
        path,
        12,
        [
            [None, 1, "p2", 72267.69, 13608.71, 57705.62, 177.0, 23.16, 13.09, 6],
            [None, 2, "p3", 46077.84, 2064.78, 203462.28, 174.87, 6.16, 3.52, 3],
            [None, 3, "p4", 3877.09, 2064.78, 40258.40, 116.54, 20.85, 17.89, 6],
        ],
    )


def _s9(path: Path) -> Path:
    """Two S9 rows (index only), one carrying the GTG asterisk marker on CrtE."""
    return _write_workbook(
        path,
        14,
        [
            [None, None, 1, 72267.69, 126.79, 23459.24, 76.95, 43.77, 56.88, 2],
            [None, None, 2, "1,046*", 12.84, 57705.62, 11.75, 2.82, 24.02, 2],
        ],
    )


def _s11(path: Path) -> Path:
    """Two S11 rows (index only)."""
    return _write_workbook(
        path,
        12,
        [
            [None, None, 1, 48198.92, 17119.76, 145830.84, 214.2, 24.61, 11.49, 2],
            [None, None, 2, 305063.87, 17119.76, 26490.25, 213.83, 1.36, 0.64, 2],
        ],
    )


def _synthetic_specs(tmp: Path) -> tuple[far.TableSpec, ...]:
    """Three TableSpecs over freshly written synthetic workbooks under ``tmp``."""
    root = tmp / "torchcell-raw" / far.CITATION_KEY
    s7, s9, s11 = (
        _s7(root / "si" / "si18.xlsx"),
        _s9(root / "si" / "si20.xlsx"),
        _s11(root / "si" / "si22.xlsx"),
    )
    return (
        far.TableSpec(
            table="S7",
            filename="si/si18.xlsx",
            sha256=_sha256(s7),
            construct_name="pIF6",
            has_plasmid_column=True,
            n_expected=3,
        ),
        far.TableSpec(
            table="S9",
            filename="si/si20.xlsx",
            sha256=_sha256(s9),
            construct_name=None,
            has_plasmid_column=False,
            n_expected=2,
        ),
        far.TableSpec(
            table="S11",
            filename="si/si22.xlsx",
            sha256=_sha256(s11),
            construct_name="pIF7",
            has_plasmid_column=False,
            n_expected=2,
        ),
    )


# --------------------------------------------------------------------------- #
# Reader
# --------------------------------------------------------------------------- #
def test_the_reader_returns_every_row_of_a_table_in_order(tmp_path: Path) -> None:
    specs = _synthetic_specs(tmp_path)
    raw = tmp_path / "torchcell-raw" / far.CITATION_KEY
    rows = far.read_table(raw / specs[0].filename, specs[0])
    assert [r.record_id for r in rows] == ["S7:p2", "S7:p3", "S7:p4"]
    assert rows[0].tir_au == {"crtE": 72267.69, "crtB": 13608.71, "crtI": 57705.62}
    assert rows[0].productivity == 177.0
    assert rows[0].std == 23.16
    assert rows[0].n_repeats == 6


def test_the_s9_asterisk_is_the_gtg_start_tir_and_a_flag(tmp_path: Path) -> None:
    specs = _synthetic_specs(tmp_path)
    raw = tmp_path / "torchcell-raw" / far.CITATION_KEY
    rows = far.read_table(raw / specs[1].filename, specs[1])
    assert rows[1].record_id == "S9:2"
    assert rows[1].tir_au["crtE"] == 1046.0
    assert rows[1].gtg_start["crtE"] is True
    assert rows[0].gtg_start["crtE"] is False


def test_a_table_with_the_wrong_row_count_is_refused(tmp_path: Path) -> None:
    specs = _synthetic_specs(tmp_path)
    raw = tmp_path / "torchcell-raw" / far.CITATION_KEY
    wrong = far.TableSpec(
        table="S7",
        filename=specs[0].filename,
        sha256=specs[0].sha256,
        construct_name="pIF6",
        has_plasmid_column=True,
        n_expected=99,
    )
    with pytest.raises(RuntimeError, match="read 3 rows"):
        far.read_table(raw / wrong.filename, wrong)


def test_read_all_tables_concatenates_in_release_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(far, "TABLES", _synthetic_specs(tmp_path))
    rows = far.read_all_tables(tmp_path / "torchcell-raw" / far.CITATION_KEY)
    assert [r.table for r in rows] == ["S7", "S7", "S7", "S9", "S9", "S11", "S11"]
    assert len(rows) == 7


def test_parse_tir_handles_numbers_commas_and_asterisks() -> None:
    assert far._parse_tir(1046) == (1046.0, False)
    assert far._parse_tir(72267.69) == (72267.69, False)
    assert far._parse_tir("1,046*") == (1046.0, True)
    assert far._parse_tir("2,585") == (2585.0, False)


# --------------------------------------------------------------------------- #
# Record builders (no genome)
# --------------------------------------------------------------------------- #
def _one_row() -> far.VariantRow:
    return far.VariantRow(
        table="S7",
        record_id="S7:p2",
        construct_name="pIF6",
        tir_au={"crtE": 72267.69, "crtB": 13608.71, "crtI": 57705.62},
        gtg_start={"crtE": False, "crtB": False, "crtI": False},
        productivity=177.0,
        std=23.16,
        cv_percent=13.09,
        n_repeats=6,
    )


def test_the_product_is_neurosporene_with_a_typed_inchikey_gap() -> None:
    product = far.product_compound()
    assert product.name == "neurosporene"
    assert product.inchikey is None
    assert "inchikey" in {gap.field for gap in product.provenance_gaps}


def test_the_genotype_is_one_rbs_perturbation_per_crtebi_enzyme() -> None:
    gt = far.genotype(_one_row())
    assert len(gt.perturbations) == 3
    genes = {p.systematic_gene_name for p in gt.perturbations}
    assert genes == {"crtE", "crtB", "crtI"}
    for p in gt.perturbations:
        assert isinstance(p, RbsVariantPathwayPerturbation)
        assert p.perturbation_type == "rbs_variant_pathway"
        assert p.is_heterologous is True
        assert p.source_organism == "Rhodobacter sphaeroides 2.4.1"
        assert p.pathway_name == far.PATHWAY_NAME
        assert p.localization is Localization.episomal_replicon
        assert p.translation_rate_prediction_method == "RBS Calculator v1.1"
        assert p.placement is None
        assert "placement" in {g.field for g in p.provenance_gaps}
    crte = next(p for p in gt.perturbations if p.systematic_gene_name == "crtE")
    assert isinstance(crte, RbsVariantPathwayPerturbation)
    assert crte.predicted_translation_initiation_rate_au == 72267.69


def test_the_phenotype_stores_the_specific_productivity_and_derives_se() -> None:
    ph = far.phenotype(_one_row())
    assert ph.specific_productivity == 177.0
    assert ph.specific_productivity_unit.value == "ug/gDCW/h"
    assert ph.specific_productivity_uncertainty == 23.16
    assert ph.specific_productivity_uncertainty_type is UncertaintyType.sample_sd
    assert ph.n_samples == 6
    assert ph.sample_unit is SampleUnit.biological_replicate
    assert ph.specific_productivity_se == pytest.approx(23.16 / (6**0.5))
    assert ph.label_name == "specific_productivity"


def test_the_environment_is_the_single_pbad_production_condition() -> None:
    env = far.environment()
    assert env.media is LB
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.duration_hours == 7.0
    compounds = {
        p.compound.name
        for p in env.perturbations
        if isinstance(p, SmallMoleculePerturbation)
    }
    assert compounds == {"arabinose", "chloramphenicol"}
    assert env.culture_format is not None
    assert env.culture_format.shaking_rpm == 250.0
    assert env.culture_format.working_volume_ul == 5000.0
    assert env.pre_culture is not None
    assert env.pre_culture.duration_hours == 16.0
    assert env.aerobicity is None
    assert "aerobicity" in {g.field for g in env.provenance_gaps}


def test_the_reference_phenotype_is_a_typed_absence() -> None:
    ref = far.reference_phenotype()
    assert ref.specific_productivity is None
    gap = next(g for g in ref.provenance_gaps if g.field == "specific_productivity")
    assert gap.reason is ProvenanceGapReason.not_reported_by_primary


def test_the_chassis_background_is_echw2f_on_mg1655() -> None:
    bg = far.chassis_background()
    assert bg.name == "EcHW2f"
    assert bg.reference_strain == "MG1655"
    assert bg.assembly_set == "ecoli_K12_MG1655_ASM584v2"
    assert bg.alleles == []
    assert bg.provenance is not None
    assert bg.provenance[0].provenance.sha256 == far.PAPER_MD_SHA256


def test_the_experiment_pairs_genotype_environment_and_phenotype() -> None:
    exp = far.experiment("probe", _one_row())
    assert isinstance(exp, SpecificProductivityExperiment)
    assert exp.experiment_type == "specific_productivity"
    assert exp.dataset_name == "probe"
    assert isinstance(exp.genotype, Genotype)
    assert len(exp.genotype.perturbations) == 3
    assert exp.phenotype.specific_productivity == 177.0


def test_the_loader_declares_its_schema_classes_and_three_raw_files() -> None:
    ds = far.NeurosporeneProductivityFarasat2014Dataset.__new__(
        far.NeurosporeneProductivityFarasat2014Dataset
    )
    assert ds.experiment_class is SpecificProductivityExperiment
    assert ds.reference_class is SpecificProductivityExperimentReference
    assert ds.raw_file_names == ["si/si18.xlsx", "si/si20.xlsx", "si/si22.xlsx"]
    assert far.EXPECTED_RECORDS == 120


def test_build_accounting_refuses_a_ledger_that_does_not_add_up() -> None:
    acc = far.BuildAccounting(
        dataset="d",
        source_rows=120,
        kept_records=119,
        dropped_records=0,
        per_table={"S7": 73, "S9": 19, "S11": 28},
        notes=[],
    )
    with pytest.raises(RuntimeError):
        acc.check()


# --------------------------------------------------------------------------- #
# The new schema leaves' validators (error branches)
# --------------------------------------------------------------------------- #
def _tir_perturbation(**overrides: Any) -> RbsVariantPathwayPerturbation:
    kwargs: dict[str, Any] = dict(
        systematic_gene_name="crtE",
        perturbed_gene_name="crtE",
        gene_namespace="ecoli_k12_mg1655_bnumber",
        pathway_name=far.PATHWAY_NAME,
        source_organism="Rhodobacter sphaeroides 2.4.1",
        is_heterologous=True,
        localization=Localization.episomal_replicon,
        promoter_name="araC-pBAD",
        placement=None,
        predicted_translation_initiation_rate_au=1000.0,
        translation_rate_prediction_method="RBS Calculator v1.1",
        provenance_gaps=[far._placement_gap()],
    )
    kwargs.update(overrides)
    return RbsVariantPathwayPerturbation(**kwargs)


def test_a_nonpositive_translation_rate_is_refused() -> None:
    with pytest.raises(ValueError, match="positive finite"):
        _tir_perturbation(predicted_translation_initiation_rate_au=0.0)


def test_an_empty_prediction_method_is_refused() -> None:
    with pytest.raises(ValueError, match="translation_rate_prediction_method"):
        _tir_perturbation(translation_rate_prediction_method="  ")


def test_a_none_productivity_without_a_gap_is_refused() -> None:
    with pytest.raises(ValueError, match="declared absence"):
        SpecificProductivityPhenotype(
            product=far.product_compound(),
            specific_productivity=None,
            specific_productivity_unit=_UNIT,
            provenance_gaps=[],
        )


def test_a_negative_productivity_is_refused() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        SpecificProductivityPhenotype(
            product=far.product_compound(),
            specific_productivity=-1.0,
            specific_productivity_unit=_UNIT,
        )


def test_unlabelled_uncertainty_is_refused() -> None:
    with pytest.raises(ValueError, match="both be None"):
        SpecificProductivityPhenotype(
            product=far.product_compound(),
            specific_productivity=10.0,
            specific_productivity_unit=_UNIT,
            specific_productivity_uncertainty=2.0,
            specific_productivity_uncertainty_type=None,
        )


def test_sample_sd_without_n_samples_is_refused() -> None:
    with pytest.raises(ValueError, match="n_samples and sample_unit"):
        SpecificProductivityPhenotype(
            product=far.product_compound(),
            specific_productivity=10.0,
            specific_productivity_unit=_UNIT,
            specific_productivity_uncertainty=2.0,
            specific_productivity_uncertainty_type=UncertaintyType.sample_sd,
        )


def test_a_bad_n_samples_is_refused() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        SpecificProductivityPhenotype(
            product=far.product_compound(),
            specific_productivity=10.0,
            specific_productivity_unit=_UNIT,
            n_samples=0,
            sample_unit=SampleUnit.biological_replicate,
        )


# --------------------------------------------------------------------------- #
# End-to-end build over a synthetic assembly report (no real $DATA_ROOT)
# --------------------------------------------------------------------------- #
@pytest.fixture
def synthetic_mg1655(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the MG1655 assembly report so ``assembly_reference`` resolves the pin."""
    report = tmp_path / "tier" / ASSEMBLY_REPORT_MEMBER
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(ASSEMBLY_REPORT)

    def serve_report(assembly_set: str, filename: str, **_: Any) -> str:
        if filename != ASSEMBLY_REPORT_MEMBER:
            raise FileNotFoundError(f"{assembly_set}/{filename} not in the fixture")
        return str(report)

    monkeypatch.setattr(bacteria_common, "resolve", serve_report)


def test_the_chassis_reference_pins_the_genbank_mg1655_assembly(
    synthetic_mg1655: None,
) -> None:
    reference = far.chassis_reference()
    assert reference.species == "Escherichia coli"
    assert reference.strain == "EcHW2f"
    assert reference.assembly_set == "ecoli_K12_MG1655_ASM584v2"
    assert reference.assembly_accession == "GCA_000005845.2"


def test_an_end_to_end_build_stores_one_record_per_released_variant(
    synthetic_mg1655: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = _synthetic_specs(tmp_path)
    monkeypatch.setattr(far, "TABLES", specs)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    root = str(tmp_path / far.DEV_TREE_RELPATH)
    dataset = far.NeurosporeneProductivityFarasat2014Dataset(root=root)
    assert len(dataset) == 7
    dataset.close_lmdb()

    from torchcell.verification.runners import load_records

    records = load_records(root)
    assert len(records) == 7
    assert (Path(root) / "preprocess" / "build_accounting.json").exists()

    reference = SpecificProductivityExperimentReference(
        dataset_name="probe",
        genome_reference=far.chassis_reference(),
        environment_reference=far.environment(),
        phenotype_reference=far.reference_phenotype(),
    )
    dumped = reference.model_dump()
    assert dumped["genome_reference"]["background"]["name"] == "EcHW2f"
    assert dumped["phenotype_reference"]["specific_productivity"] is None


# --------------------------------------------------------------------------- #
# The real raw mirror (skipped without $DATA_ROOT)
# --------------------------------------------------------------------------- #
@requires_mirror
def test_the_three_tables_match_their_pinned_sha256() -> None:
    assert _MIRROR is not None
    for spec in far.TABLES:
        assert _sha256(_MIRROR / spec.filename) == spec.sha256


@requires_mirror
def test_the_release_holds_exactly_73_19_and_28_variants() -> None:
    assert _MIRROR is not None
    rows = far.read_all_tables(_MIRROR)
    assert len(rows) == 120
    per = {spec.table: spec.n_expected for spec in far.TABLES}
    assert per == {"S7": 73, "S9": 19, "S11": 28}
    counts: dict[str, int] = {}
    for r in rows:
        counts[r.table] = counts.get(r.table, 0) + 1
    assert counts == {"S7": 73, "S9": 19, "S11": 28}


@requires_mirror
def test_named_records_carry_the_released_values() -> None:
    assert _MIRROR is not None
    rows = {r.record_id: r for r in far.read_all_tables(_MIRROR)}
    p2 = rows["S7:p2"]
    assert p2.productivity == pytest.approx(176.99034533834907)
    assert p2.tir_au["crtE"] == pytest.approx(72267.6899422792)
    assert p2.n_repeats == 6
    # the highest Zoom-mode productivity the paper reports (286 ug/gDCW/h)
    s11_13 = rows["S11:13"]
    assert s11_13.productivity == pytest.approx(285.55772967638376)
    assert s11_13.n_repeats == 2
    # an S9 interpolation variant whose CrtE rate carries the GTG-start marker
    s9_3 = rows["S9:3"]
    assert s9_3.tir_au["crtE"] == pytest.approx(1046.0)
    assert s9_3.gtg_start["crtE"] is True
