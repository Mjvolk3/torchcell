# tests/torchcell/datasets/ecoli/test_jervis2019.py
"""Tests for the Jervis 2019 limonene fold-change loaders (pGLlib and pMVAlib).

Two layers. The synthetic-fixture tests write a small two-sheet workbook that reproduces
the released Table S2 / Table S4 column layout and exercise the reader and every record
builder with no ``$DATA_ROOT`` and no network, plus an end-to-end build over a synthetic
DH10B assembly report. The ``@requires_mirror`` tests read the real raw mirror: they
assert the pinned sha256 and that the released clone counts and a few named records are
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
import torchcell.datasets.ecoli.jervis2019 as jv
from torchcell.datamodels.media import TB_GLUCOSE
from torchcell.datamodels.schema import (
    Genotype,
    Localization,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    MetabolitePhenotype,
    RbsVariantPathwayPerturbation,
    SmallMoleculePerturbation,
)

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = Path(DATA_ROOT, "torchcell-raw", jv.CITATION_KEY) if DATA_ROOT else None

requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / "si" / "si2.xlsx").exists(),
    reason="the Jervis 2019 raw mirror is not deposited under $DATA_ROOT",
)

# The deposited DH10B GenBank assembly report, as read_assembly_report parses it.
ASSEMBLY_REPORT = """# Assembly name:  ASM1942v1
# Organism name:  Escherichia coli str. K-12 substr. DH10B (E. coli)
# Infraspecific name:  strain=K-12 substr. DH10B
# Taxid:          316385
# GenBank assembly accession: GCA_000019425.1
# RefSeq assembly accession: GCF_000019425.1
#
## Assembly-Units:
"""
ASSEMBLY_REPORT_MEMBER = "GCA_000019425.1_ASM1942v1_assembly_report.txt"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# A synthetic workbook written the way the loader reads one
# --------------------------------------------------------------------------- #
# Two S2 rows and two S4 rows, columns laid out exactly as the release prints them.
_S2_ROWS: list[list[Any]] = [
    [
        "RBS648",
        "ACGATCTTAAGTAAACGCGGAAAATAATG",
        "AAACTAAGCATCTAAGGGGGATACTAATG",
        1507,
        50418,
        1.49,
    ],
    [
        "RBS495",
        "ACGATCTTAAGTAGGCGCGGAAAATAATG",
        "AAACTAAGCATCTAAGAGCGATACTAATG",
        3096,
        668,
        0.0937811409361374,
    ],
]
_S4_ROWS: list[list[Any]] = [
    [
        "MVA2RBS041",
        "AGATCTTTTAAGGAAGGAACGTACATATG",
        "GCGACAAAAGATGAGGAGTGCAAAAAATG",
        "CCATTTAACACGAGAGGAGGCATACGATG",
        "CGAGACGCCAAATTGGGAGGTGGGCGATG",
        20496.44,
        24672.02,
        8133.89,
        12708.48,
        1.71459495856938,
    ],
    [
        "MVA2RBS026",
        "AGATCTTTTAAGGAAGAAACGTACATATG",
        "GCGACAAAAGATGAGGAGTGCAAAAAATG",
        "CCATTTAACACGTGACGAGGAATACGATG",
        "CGAGACGCCAAATTGGGAGGCGGGCGATG",
        4855.48,
        24672.02,
        2037.45,
        2513.99,
        0.663341511709324,
    ],
]


def _write_workbook(path: Path) -> Path:
    """Write a two-sheet xlsx with header rows then the synthetic data rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.Workbook()
    s2 = workbook.active
    s2.title = "Table S2"
    s2.append(["Table 3. RBS sequences of selected clones from library pGLlib"])
    s2.append(
        [
            "pGLlib clone",
            "RBS sequence",
            None,
            "Predicted TIR*",
            None,
            "Limonene production (fold change relative to pGL",
        ]
    )
    s2.append([None, "gpps", "limS", "gpps ", "limS", None])
    for row in _S2_ROWS:
        s2.append(row)
    s4 = workbook.create_sheet("Table S4")
    s4.append(
        [
            "pMVAlib clone",
            "RBS sequence",
            None,
            None,
            None,
            "Predicted TIR",
            None,
            None,
            None,
            "Limonene production FC",
        ]
    )
    s4.append(
        [None, "mvaE", "mvaS", "mvaK1", "idi", "mvaE", "mvaS", "mvaK1", "idi", None]
    )
    for row in _S4_ROWS:
        s4.append(row)
    workbook.save(path)
    return path


def _spec_with_n(spec: jv.TableSpec, n: int) -> jv.TableSpec:
    """A copy of ``spec`` expecting ``n`` rows (for the two-row synthetic workbook)."""
    return spec.model_copy(update={"n_expected": n})


# --------------------------------------------------------------------------- #
# Reader
# --------------------------------------------------------------------------- #
def test_the_reader_reads_the_pgl_table_in_order(tmp_path: Path) -> None:
    book = _write_workbook(tmp_path / "si2.xlsx")
    rows = jv.read_table(book, _spec_with_n(jv.TABLE_S2, 2))
    assert [r.clone_id for r in rows] == ["RBS648", "RBS495"]
    assert rows[0].rbs["trAg-gpps"] == ("ACGATCTTAAGTAAACGCGGAAAATAATG", 1507.0)
    assert rows[0].rbs["trMs-limS"] == ("AAACTAAGCATCTAAGGGGGATACTAATG", 50418.0)
    assert rows[0].fold_change == 1.49
    assert rows[1].fold_change == pytest.approx(0.0937811409361374)


def test_the_reader_reads_the_pmva_table_in_order(tmp_path: Path) -> None:
    book = _write_workbook(tmp_path / "si2.xlsx")
    rows = jv.read_table(book, _spec_with_n(jv.TABLE_S4, 2))
    assert [r.clone_id for r in rows] == ["MVA2RBS041", "MVA2RBS026"]
    assert rows[0].rbs["Ef-mvaE"] == ("AGATCTTTTAAGGAAGGAACGTACATATG", 20496.44)
    assert rows[0].rbs["Ec-idi"] == ("CGAGACGCCAAATTGGGAGGTGGGCGATG", 12708.48)
    assert rows[0].fold_change == pytest.approx(1.71459495856938)


def test_a_table_with_the_wrong_row_count_is_refused(tmp_path: Path) -> None:
    book = _write_workbook(tmp_path / "si2.xlsx")
    with pytest.raises(RuntimeError, match="read 2 clone rows, not the 60"):
        jv.read_table(book, jv.TABLE_S2)


def test_the_measurement_type_names_the_control_and_assay() -> None:
    assert jv.TABLE_S2.measurement_type == (
        "limonene_production_fold_change_relative_to_pGL_gc_qtof_ms"
    )
    assert jv.TABLE_S4.measurement_type == (
        "limonene_production_fold_change_relative_to_pMVA2_gc_qtof_ms"
    )


# --------------------------------------------------------------------------- #
# Record builders
# --------------------------------------------------------------------------- #
def test_the_product_is_limonene_with_a_typed_inchikey_gap() -> None:
    compound = jv.product_compound()
    assert compound.name == "limonene"
    assert compound.inchikey is None
    assert any(g.field == "inchikey" for g in compound.provenance_gaps)


def test_the_genotype_is_one_rbs_perturbation_per_varied_gene(tmp_path: Path) -> None:
    book = _write_workbook(tmp_path / "si2.xlsx")
    row = jv.read_table(book, _spec_with_n(jv.TABLE_S2, 2))[0]
    geno = jv.genotype(jv.TABLE_S2, row)
    assert len(geno.perturbations) == 2
    gpps = geno.perturbations[0]
    assert isinstance(gpps, RbsVariantPathwayPerturbation)
    assert gpps.perturbed_gene_name == "trAg-gpps"
    assert gpps.rbs_sequence == "ACGATCTTAAGTAAACGCGGAAAATAATG"
    assert gpps.predicted_translation_initiation_rate_au == 1507.0
    assert gpps.translation_rate_prediction_method == "RBS Library Calculator v2.0"
    assert gpps.gene_namespace == "ecoli_k12_dh10b_locus_tag"
    assert gpps.localization is Localization.episomal_replicon
    assert gpps.source_organism == "Abies grandis"
    assert gpps.is_heterologous is True
    assert gpps.placement is None
    assert any(g.field == "placement" for g in gpps.provenance_gaps)


def test_the_idi_gene_is_native_not_heterologous(tmp_path: Path) -> None:
    book = _write_workbook(tmp_path / "si2.xlsx")
    row = jv.read_table(book, _spec_with_n(jv.TABLE_S4, 2))[0]
    geno = jv.genotype(jv.TABLE_S4, row)
    by_gene = {p.perturbed_gene_name: p for p in geno.perturbations}
    idi = by_gene["Ec-idi"]
    assert isinstance(idi, RbsVariantPathwayPerturbation)
    assert idi.source_organism == "Escherichia coli"
    assert idi.is_heterologous is False
    mvae = by_gene["Ef-mvaE"]
    assert isinstance(mvae, RbsVariantPathwayPerturbation)
    assert mvae.source_organism == "Enterococcus faecalis"
    assert mvae.is_heterologous is True


def test_the_phenotype_stores_the_fold_change_and_one_replicate(tmp_path: Path) -> None:
    book = _write_workbook(tmp_path / "si2.xlsx")
    row = jv.read_table(book, _spec_with_n(jv.TABLE_S2, 2))[0]
    pheno = jv.phenotype(jv.TABLE_S2, row)
    assert isinstance(pheno, MetabolitePhenotype)
    assert pheno.metabolite_level == {"limonene": 1.49}
    assert pheno.n_replicates == {"limonene": 1}
    assert pheno.measurement_type == (
        "limonene_production_fold_change_relative_to_pGL_gc_qtof_ms"
    )


def test_the_reference_phenotype_is_fold_change_one() -> None:
    ref = jv.reference_phenotype(jv.TABLE_S4)
    assert ref.metabolite_level == {"limonene": 1.0}
    assert ref.measurement_type == (
        "limonene_production_fold_change_relative_to_pMVA2_gc_qtof_ms"
    )


def test_the_environment_is_the_single_dwp_production_condition() -> None:
    env = jv.environment()
    assert env.media is TB_GLUCOSE
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.culture_format is not None
    assert env.culture_format.vessel == "96-deep-well plate"
    assert env.culture_format.working_volume_ul == 1000.0
    assert env.duration_hours == 24.0
    compounds = {
        p.compound.name
        for p in env.perturbations
        if isinstance(p, SmallMoleculePerturbation)
    }
    assert compounds == {"IPTG", "anhydrotetracycline", "ampicillin", "kanamycin"}


def test_the_experiment_pairs_genotype_environment_and_phenotype(
    tmp_path: Path,
) -> None:
    book = _write_workbook(tmp_path / "si2.xlsx")
    row = jv.read_table(book, _spec_with_n(jv.TABLE_S2, 2))[0]
    exp = jv.experiment("probe", jv.TABLE_S2, row)
    assert isinstance(exp, MetaboliteExperiment)
    assert exp.dataset_name == "probe"
    assert isinstance(exp.genotype, Genotype)
    assert len(exp.genotype.perturbations) == 2
    assert exp.phenotype.metabolite_level == {"limonene": 1.49}


def test_the_loaders_declare_their_schema_classes_and_raw_file() -> None:
    for cls in (
        jv.LimoneneFoldChangePglLibJervis2019Dataset,
        jv.LimoneneFoldChangePmvaLibJervis2019Dataset,
    ):
        assert cls.organism.name == "ecoli"
        assert cls.REFERENCE_STRAIN == "DH10B"
    pgl = jv.LimoneneFoldChangePglLibJervis2019Dataset
    assert pgl.TABLE.n_expected == 60
    assert jv.LimoneneFoldChangePmvaLibJervis2019Dataset.TABLE.n_expected == 39


def test_build_accounting_refuses_a_ledger_that_does_not_add_up() -> None:
    bad = jv.BuildAccounting(
        dataset="probe",
        sheet="Table S2",
        source_rows=60,
        kept_records=59,
        dropped_records=0,
        notes=[],
    )
    with pytest.raises(RuntimeError, match="is not the"):
        bad.check()
    dropping = jv.BuildAccounting(
        dataset="probe",
        sheet="Table S2",
        source_rows=60,
        kept_records=59,
        dropped_records=1,
        notes=[],
    )
    with pytest.raises(RuntimeError, match="declines no released row"):
        dropping.check()


# --------------------------------------------------------------------------- #
# End-to-end build over a synthetic DH10B report (no real $DATA_ROOT)
# --------------------------------------------------------------------------- #
@pytest.fixture
def synthetic_dh10b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the DH10B assembly report so ``assembly_reference`` resolves the pin."""
    report = tmp_path / "tier" / ASSEMBLY_REPORT_MEMBER
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(ASSEMBLY_REPORT)

    def serve_report(assembly_set: str, filename: str, **_: Any) -> str:
        if filename != ASSEMBLY_REPORT_MEMBER:
            raise FileNotFoundError(f"{assembly_set}/{filename} not in the fixture")
        return str(report)

    monkeypatch.setattr(bacteria_common, "resolve", serve_report)


def test_the_dh10b_reference_pins_the_genbank_assembly(synthetic_dh10b: None) -> None:
    reference = jv.dh10b_reference()
    assert reference.species == "Escherichia coli"
    assert reference.strain == "DH10B"
    assert reference.assembly_set == "ecoli_K12_DH10B_ASM1942v1"
    assert reference.assembly_accession == "GCA_000019425.1"


def test_an_end_to_end_build_stores_one_record_per_released_clone(
    synthetic_dh10b: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book = _write_workbook(
        tmp_path / "torchcell-raw" / jv.CITATION_KEY / "si" / "si2.xlsx"
    )
    monkeypatch.setattr(jv, "SI_XLSX_SHA256", _sha256(book))
    monkeypatch.setattr(
        jv.LimoneneFoldChangePglLibJervis2019Dataset,
        "TABLE",
        _spec_with_n(jv.TABLE_S2, 2),
    )
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    root = str(tmp_path / "data" / "torchcell" / "pgl")
    dataset = jv.LimoneneFoldChangePglLibJervis2019Dataset(root=root)
    assert len(dataset) == 2
    dataset.close_lmdb()

    from torchcell.verification.runners import load_records

    records = load_records(root)
    assert len(records) == 2
    assert (Path(root) / "preprocess" / "build_accounting.json").exists()

    reference = MetaboliteExperimentReference(
        dataset_name="probe",
        genome_reference=jv.dh10b_reference(),
        environment_reference=jv.environment(),
        phenotype_reference=jv.reference_phenotype(jv.TABLE_S2),
    )
    dumped = reference.model_dump()
    assert dumped["genome_reference"]["strain"] == "DH10B"
    assert dumped["phenotype_reference"]["metabolite_level"] == {"limonene": 1.0}


# --------------------------------------------------------------------------- #
# The real raw mirror (skipped without $DATA_ROOT)
# --------------------------------------------------------------------------- #
@requires_mirror
def test_the_workbook_matches_its_pinned_sha256() -> None:
    assert _MIRROR is not None
    assert _sha256(_MIRROR / jv.SI_XLSX) == jv.SI_XLSX_SHA256


@requires_mirror
def test_the_release_holds_exactly_60_and_39_clones() -> None:
    assert _MIRROR is not None
    book = _MIRROR / jv.SI_XLSX
    assert len(jv.read_table(book, jv.TABLE_S2)) == 60
    assert len(jv.read_table(book, jv.TABLE_S4)) == 39


@requires_mirror
def test_named_pgl_records_carry_the_released_values() -> None:
    assert _MIRROR is not None
    rows = {r.clone_id: r for r in jv.read_table(_MIRROR / jv.SI_XLSX, jv.TABLE_S2)}
    first = rows["RBS648"]
    assert first.rbs["trAg-gpps"] == ("ACGATCTTAAGTAAACGCGGAAAATAATG", 1507.0)
    assert first.rbs["trMs-limS"] == ("AAACTAAGCATCTAAGGGGGATACTAATG", 50418.0)
    assert first.fold_change == 1.49
    last = rows["RBS495"]
    assert last.fold_change == pytest.approx(0.0937811409361374)
    assert last.rbs["trMs-limS"][1] == 668.0


@requires_mirror
def test_named_pmva_records_carry_the_released_values() -> None:
    assert _MIRROR is not None
    rows = {r.clone_id: r for r in jv.read_table(_MIRROR / jv.SI_XLSX, jv.TABLE_S4)}
    top = rows["MVA2RBS041"]
    assert top.fold_change == pytest.approx(1.71459495856938)
    assert top.rbs["Ef-mvaE"] == ("AGATCTTTTAAGGAAGGAACGTACATATG", 20496.44)
    assert top.rbs["Sp-mvaK1"][1] == 8133.89
    assert top.rbs["Ec-idi"][1] == 12708.48
    assert rows["MVA2RBS026"].fold_change == pytest.approx(0.663341511709324)


@requires_mirror
def test_an_end_to_end_build_on_the_real_mirror_stores_every_clone(
    tmp_path: Path,
) -> None:
    from torchcell.verification.runners import load_records

    pgl_root = str(tmp_path / "pgl")
    pmva_root = str(tmp_path / "pmva")
    pgl = jv.LimoneneFoldChangePglLibJervis2019Dataset(root=pgl_root)
    pmva = jv.LimoneneFoldChangePmvaLibJervis2019Dataset(root=pmva_root)
    assert len(pgl) == 60
    assert len(pmva) == 39
    pgl.close_lmdb()
    pmva.close_lmdb()
    assert len(load_records(pgl_root)) == 60
    assert len(load_records(pmva_root)) == 39
