# tests/torchcell/datasets/ecoli/test_fong2005.py
# [[tests.torchcell.datasets.ecoli.test_fong2005]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/ecoli/test_fong2005.py
"""The Fong 2005 E. coli growth-coupled lactate loader.

Pure tests run everywhere: the Table I parse out of the module's own verbatim rows, the
design-to-gene mapping (pfk -> pfkA), the three phenotype builders with the typed
uncertainty gaps this paper forces, the genotype builder, and the expected record
counts.

The hermetic build tests deposit a synthetic ``paper.md`` carrying the real Table I and
a synthetic MG1655 assembly report, then build all three datasets end to end with no
network and no real ``$DATA_ROOT``. The synthetic ``paper.md`` reproduces the released
rows exactly, because the loader parses its stored values out of them.

The ``@pytest.mark.data`` test reads the real ``$DATA_ROOT``: the raw mirror's recorded
digest against the module pin.

Derived expectations for the pinned bytes: 12 Table I rows (one unevolved wild type plus
11 evolved lineages), 23 records per dataset (22 evolved Min/Max plus the wild type's one
released Max), and wild-type references of titer 0.0 g/L, secretion 0.0 mmol/g-DW.h and
growth rate 0.48 1/h.
"""

from __future__ import annotations

import hashlib
import os
import os.path as osp
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import torchcell.datasets.bacteria_common as bacteria_common
import torchcell.datasets.ecoli.fong2005 as fong
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    Genotype,
    MeasurementType,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SpecificProductivityExperiment,
    SpecificProductivityExperimentReference,
    SpecificProductivityUnit,
)
from torchcell.verification.sourced import ProvenanceGapReason

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_MIRROR = Path(DATA_ROOT, "torchcell-raw", fong.CITATION_KEY) if DATA_ROOT else None

requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / fong.PAPER_MD).exists(),
    reason="the Fong 2005 raw mirror is not deposited under $DATA_ROOT",
)

#: A synthetic MG1655 assembly report: the real ASM584v2 accession pair, which is what
#: ``assembly_reference`` validates against ``ASSEMBLY_SET_ACCESSIONS``.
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


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _synthetic_paper_md() -> str:
    """A minimal ``paper.md`` carrying every string the loader re-reads."""
    return (
        "## Strain Construction\n\n"
        f"{fong._Q_HOST}\n\n"
        f"Prior to experimental implementation, {fong._Q_PFKA} would be deleted.\n\n"
        f"{fong._Q_CAPTION}\n\n"
        "|  | Min | Max | Minlactatetiter | Max lactate | Min lactate secretion "
        "| Max lactate secretion |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| Strain | GR (1/h) | GR (1/h) | (g/L) | titer (g/L) | rate (mmol/g-DW.h) "
        "| rate (mmol/g-DW.h) |\n" + "\n".join(fong._TABLE1_ROWS) + "\n\n"
        f"{fong._Q_UNCERTAINTY}\n"
    )


@pytest.fixture
def synthetic_tier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Serve a synthetic MG1655 assembly report through ``bacteria_common.resolve``."""
    report = tmp_path / "GCA_000005845.2_ASM584v2_assembly_report.txt"
    report.write_text(ASSEMBLY_REPORT)

    def serve(assembly_set: str, member: str, **_: Any) -> str:
        if "ASM584v2" not in member:
            raise FileNotFoundError(f"{assembly_set}/{member} not in the fixture")
        return str(report)

    monkeypatch.setattr(bacteria_common, "resolve", serve)


@pytest.fixture
def built_root(
    synthetic_tier: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Deposit a synthetic mirror and point the loader at it."""
    data_root = tmp_path / "root"
    raw = data_root / fong.RAW_DIR_REL
    raw.mkdir(parents=True)
    paper = raw / fong.PAPER_MD
    paper.write_text(_synthetic_paper_md())
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(fong, "PAPER_MD_SHA256", _sha256(paper))
    return data_root


# --------------------------------------------------------------------------- #
# Pure parse and builders
# --------------------------------------------------------------------------- #
def test_table_one_parses_to_twelve_rows() -> None:
    """One unevolved wild type and 11 evolved lineages."""
    rows = fong.parse_table1()
    assert len(rows) == 12
    assert rows[0].strain == fong.WILD_TYPE_LABEL
    assert [r.design for r in rows].count("pta-adhE") == 5
    assert [r.design for r in rows].count("pta-pfk") == 3
    assert [r.design for r in rows].count("pta-adhE-pfk-glk") == 3


def test_the_wild_type_releases_only_the_maxima() -> None:
    """Its Min cells are blank; its Max cells are 0.48, 0.0 and 0.0."""
    wt = fong.parse_table1()[0]
    assert wt.genes == ()
    assert wt.growth_rate_min is None
    assert wt.titer_min is None
    assert wt.secretion_min is None
    assert wt.growth_rate_max == 0.48
    assert wt.titer_max == 0.0
    assert wt.secretion_max == 0.0


def test_a_named_lineage_parses_to_its_released_values() -> None:
    """pta-adhE 2's six cells, verbatim."""
    row = next(r for r in fong.parse_table1() if r.strain == "pta-adhE 2")
    assert row.design == "pta-adhE"
    assert row.genes == ("pta", "adhE")
    assert (row.growth_rate_min, row.growth_rate_max) == (0.19, 0.25)
    assert (row.titer_min, row.titer_max) == (1.25, 1.75)
    assert (row.secretion_min, row.secretion_max) == (20.5, 30.0)


def test_the_pfk_designs_delete_pfka_not_pfk() -> None:
    """The Methods state only pfkA is deleted, so the stored symbol is pfkA."""
    pfk = next(r for r in fong.parse_table1() if r.strain == "pta-pfk 1")
    quad = next(r for r in fong.parse_table1() if r.strain == "pta-adhE-pfk-glk 1")
    assert pfk.genes == ("pta", "pfkA")
    assert quad.genes == ("pta", "adhE", "pfkA", "glk")


def test_each_quantity_has_twenty_three_released_cells() -> None:
    """22 evolved Min/Max cells plus the wild type's single Max, per quantity."""
    rows = fong.parse_table1()
    for quantity in fong._quantities().values():
        cells = sum(
            getattr(row, attr) is not None
            for row in rows
            for attr in (quantity.min_attr, quantity.max_attr)
        )
        assert cells == 23


def test_a_row_with_the_wrong_cell_count_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Table I row that is not seven cells stops the parse."""
    monkeypatch.setattr(fong, "_TABLE1_ROWS", ("| pta-adhE 1 | 0.19 | 0.25 |",))
    with pytest.raises(ValueError, match="expected 7"):
        fong.parse_table1()


def test_an_unknown_design_is_refused() -> None:
    """A strain whose design is not one of the three is a parse error."""
    with pytest.raises(ValueError, match="unknown Fong 2005 strain design"):
        fong._design_of("ldhA 1")


def test_the_titer_phenotype_states_the_value_and_gaps_the_uncertainty() -> None:
    """One titer in g/L; the uncertainty is a typed gap, never a guess."""
    phenotype = fong.titer_phenotype(1.66)
    assert phenotype.titer == 1.66
    assert phenotype.titer_unit == ConcentrationUnit.g_per_l
    assert phenotype.titer_uncertainty is None
    assert phenotype.product.inchikey is not None
    gaps = {g.field for g in phenotype.provenance_gaps}
    assert gaps == {
        "titer_uncertainty",
        "titer_uncertainty_type",
        "n_samples",
        "sample_unit",
    }
    assert all(
        g.reason == ProvenanceGapReason.not_reported_by_primary
        for g in phenotype.provenance_gaps
    )


def test_the_secretion_phenotype_is_the_new_molar_specific_productivity() -> None:
    """The secretion rate is a molar biomass-specific productivity."""
    phenotype = fong.secretion_phenotype(30.6)
    assert phenotype.specific_productivity == 30.6
    assert (
        phenotype.specific_productivity_unit
        == SpecificProductivityUnit.mmol_per_gdcw_per_h
    )
    assert phenotype.specific_productivity_unit.value == "mmol/gDCW/h"


def test_the_growth_rate_phenotype_is_an_absolute_rate() -> None:
    """Absolute growth rate in 1/h, with the dispersion fields gapped."""
    phenotype = fong.growth_rate_phenotype(0.25)
    assert phenotype.measurement_type == MeasurementType.growth_rate
    assert phenotype.environment_response == 0.25
    assert phenotype.units == "1/h"
    gaps = {g.field for g in phenotype.provenance_gaps}
    assert "assay_type" in gaps
    assert "environment_response_se" in gaps


def test_the_genotype_is_the_designed_deletions_as_released_symbols() -> None:
    """Each deletion is a ReleasedIdentifierPerturbation keyed by the lineage label."""
    row = next(r for r in fong.parse_table1() if r.strain == "pta-adhE 1")
    genotype = fong.genotype(row)
    assert isinstance(genotype, Genotype)
    names = {p.systematic_gene_name for p in genotype.perturbations}
    assert names == {"pta", "adhE"}
    for pert in genotype.perturbations:
        assert isinstance(pert, ReleasedIdentifierPerturbation)
        assert pert.identifier_kind == "gene symbol"
        assert pert.released_kind == ReleasedKind.deletion
        assert pert.strain_label == "pta-adhE 1"
        assert pert.gene_namespace == "ecoli_k12_mg1655_bnumber"


def test_the_wild_type_genotype_is_empty() -> None:
    """The unevolved wild type carries no perturbation."""
    wt = fong.parse_table1()[0]
    assert fong.genotype(wt).perturbations == []


def test_the_two_pfk_lineages_are_distinct_genotypes() -> None:
    """Parallel lineages of one design differ by their strain label."""
    rows = {r.strain: r for r in fong.parse_table1()}
    g1 = fong.genotype(rows["pta-pfk 1"])
    g2 = fong.genotype(rows["pta-pfk 2"])
    assert g1 != g2


# --------------------------------------------------------------------------- #
# Hermetic end-to-end build
# --------------------------------------------------------------------------- #
def _build(
    cls: type[fong._Fong2005Dataset], built_root: Path, name: str
) -> fong._Fong2005Dataset:
    return cls(root=str(built_root / "data" / "torchcell" / f"fong2005_{name}"))


def test_the_titer_store_holds_one_record_per_released_cell(built_root: Path) -> None:
    """23 titer records; pta-adhE 2's max and the wild type's 0.0 are present."""
    dataset = _build(fong.LactateTiterFong2005Dataset, built_root, "titer")
    assert len(dataset) == 23
    titers = []
    wild_type_seen = False
    for i in range(len(dataset)):
        experiment = ProductTiterExperiment.model_validate(dataset[i]["experiment"])
        assert isinstance(experiment.genotype, Genotype)
        assert experiment.phenotype.titer_unit == ConcentrationUnit.g_per_l
        titers.append(experiment.phenotype.titer)
        if not experiment.genotype.perturbations:
            wild_type_seen = True
            assert experiment.phenotype.titer == 0.0
        reference = ProductTiterExperimentReference.model_validate(
            dataset[i]["reference"]
        )
        assert reference.phenotype_reference.titer == 0.0
    assert wild_type_seen
    assert 1.75 in titers
    dataset.close_lmdb()


def test_the_secretion_store_holds_molar_rates(built_root: Path) -> None:
    """23 records, each a molar specific productivity; the wild-type reference is 0.0."""
    dataset = _build(fong.LactateSecretionRateFong2005Dataset, built_root, "secretion")
    assert len(dataset) == 23
    rates = []
    for i in range(len(dataset)):
        experiment = SpecificProductivityExperiment.model_validate(
            dataset[i]["experiment"]
        )
        assert (
            experiment.phenotype.specific_productivity_unit
            == SpecificProductivityUnit.mmol_per_gdcw_per_h
        )
        rates.append(experiment.phenotype.specific_productivity)
        reference = SpecificProductivityExperimentReference.model_validate(
            dataset[i]["reference"]
        )
        assert reference.phenotype_reference.specific_productivity == 0.0
    assert 30.6 in rates and 8.2 in rates
    dataset.close_lmdb()


def test_the_growth_rate_store_holds_absolute_rates(built_root: Path) -> None:
    """23 records; the wild-type reference growth rate is 0.48 1/h."""
    dataset = _build(fong.GrowthRateFong2005Dataset, built_root, "growth")
    assert len(dataset) == 23
    responses = []
    for i in range(len(dataset)):
        experiment = EnvironmentResponseExperiment.model_validate(
            dataset[i]["experiment"]
        )
        assert experiment.phenotype.measurement_type == MeasurementType.growth_rate
        assert experiment.phenotype.units == "1/h"
        responses.append(experiment.phenotype.environment_response)
        reference = EnvironmentResponseExperimentReference.model_validate(
            dataset[i]["reference"]
        )
        assert reference.phenotype_reference.environment_response == 0.48
    assert 0.48 in responses and 0.09 in responses
    dataset.close_lmdb()


def test_the_ledger_records_every_min_and_max(built_root: Path) -> None:
    """The preprocess ledger labels each stored value as a Min or a Max."""
    dataset = _build(fong.LactateTiterFong2005Dataset, built_root, "titer")
    ledger = pd.read_csv(osp.join(dataset.preprocess_dir, "table1_rows.csv"))
    assert len(ledger) == 23
    assert dict(ledger["extreme"].value_counts()) == {"min": 11, "max": 12}
    wild = ledger[ledger["strain"] == fong.WILD_TYPE_LABEL]
    assert list(wild["extreme"]) == ["max"]
    dataset.close_lmdb()


def test_a_drifted_ocr_hash_stops_the_build(
    synthetic_tier: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A paper.md whose sha256 does not match the pin is refused."""
    data_root = tmp_path / "root"
    raw = data_root / fong.RAW_DIR_REL
    raw.mkdir(parents=True)
    (raw / fong.PAPER_MD).write_text(_synthetic_paper_md())
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setattr(fong, "PAPER_MD_SHA256", "0" * 64)
    with pytest.raises((ValueError, RuntimeError)):
        fong.LactateTiterFong2005Dataset(
            root=str(data_root / "data" / "torchcell" / "fong2005_titer")
        )


def test_a_quote_the_ocr_no_longer_carries_stops_the_build(
    built_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row absent from the pinned bytes stops the quote audit."""
    monkeypatch.setattr(
        fong,
        "_TABLE1_ROWS",
        (*fong._TABLE1_ROWS, "| ghost 1 | 1 | 2 | 3 | 4 | 5 | 6 |"),
    )
    with pytest.raises(ValueError, match="quote not found"):
        fong.LactateTiterFong2005Dataset(
            root=str(built_root / "data" / "torchcell" / "fong2005_titer_ghost")
        )


# --------------------------------------------------------------------------- #
# Real mirror
# --------------------------------------------------------------------------- #
@pytest.mark.data
@requires_mirror
def test_the_raw_mirror_matches_the_module_pin() -> None:
    """The deposited paper.md hashes to the module's recorded sha256."""
    assert _MIRROR is not None
    assert _sha256(_MIRROR / fong.PAPER_MD) == fong.PAPER_MD_SHA256


@pytest.mark.data
@requires_mirror
def test_every_quote_is_in_the_pinned_mirror() -> None:
    """Every verbatim row and sentence is a substring of the real paper.md."""
    assert fong.verify_paper_quotes() == len(fong._TABLE1_ROWS) + 4
