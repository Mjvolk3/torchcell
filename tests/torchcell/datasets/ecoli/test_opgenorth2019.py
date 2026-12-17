# tests/torchcell/datasets/ecoli/test_opgenorth2019.py
# [[tests.torchcell.datasets.ecoli.test_opgenorth2019]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datasets/ecoli/test_opgenorth2019.py
"""The Opgenorth 2019 E. coli fatty-alcohol product-titer loader.

Pure tests run everywhere: the strain-token parser, the QC-strain holdout, the genotype
/ environment / phenotype builders and the typed gaps they force, and the derived record
arithmetic (238 released cultures x 4 = 952 cells; 17 QC cultures held out -> 221 x 4 =
884 stored records).

The ``@pytest.mark.data`` tests read the real ``$DATA_ROOT``: they pin the master file's
sha256 and the OCR mirror's digest, re-read every sourced quote, build the LMDB into a
temporary root and assert the exact record count and exact titers of named records. They
are skipped unless the mirror is present.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import torchcell.datasets.ecoli.opgenorth2019 as op
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    ConcentrationUnit,
    HeterologousPathwayPerturbation,
    Localization,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ReferenceGenome,
    ReleasedIdentifierPerturbation,
    ReleasedKind,
    SampleUnit,
)

DATA_ROOT = os.environ.get("DATA_ROOT", "")
_LIBRARY = Path(DATA_ROOT, "torchcell-library", op.CITATION_KEY) if DATA_ROOT else None
_MIRROR = Path(DATA_ROOT, "torchcell-raw", op.CITATION_KEY) if DATA_ROOT else None

_REFERENCE = ReferenceGenome(
    species="Escherichia coli",
    strain="MG1655",
    assembly_set="ecoli_K12_MG1655_ASM584v2",
    assembly_accession="GCA_000005845.2",
)


@pytest.fixture(autouse=True)
def _pinned_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve the MG1655 assembly pin without the genomes tier (absent in CI)."""
    monkeypatch.setattr(op, "assembly_reference", lambda strain, **_: _REFERENCE)


requires_mirror = pytest.mark.skipif(
    _MIRROR is None or not (_MIRROR / op.SOURCE_REL).exists(),
    reason="the Opgenorth 2019 raw mirror is not present under $DATA_ROOT",
)
requires_library = pytest.mark.skipif(
    _LIBRARY is None or not (_LIBRARY / op.PAPER_MD).exists(),
    reason="the Opgenorth 2019 OCR mirror is not present under $DATA_ROOT",
)


# --------------------------------------------------------------------------- #
# Pure arithmetic and derived constants
# --------------------------------------------------------------------------- #
def test_record_arithmetic() -> None:
    """Master releases 238x4=952 cells; 17 QC cultures held out -> 221x4=884 stored."""
    assert op.EXPECTED_CULTURES == 238
    assert op.EXPECTED_HELD_OUT_CULTURES == 17
    assert op.EXPECTED_STORED_CULTURES == 221
    assert op.FATTY_ALCOHOLS == (
        "dodecan-1-ol",
        "tetradecan-1-ol",
        "hexadecan-1-ol",
        "octadecan-1-ol",
    )
    assert op.EXPECTED_RELEASED_CELLS == 238 * 4 == 952
    assert op.EXPECTED_RECORDS == 221 * 4 == 884


def test_is_held_out() -> None:
    """The C0- QC strain is held out; every engineered C1-/C2- culture is stored."""
    assert op.is_held_out("C0-S9017-B1.1-R1") is True
    assert op.is_held_out("C1-S11-B1.1-R1") is False
    assert op.is_held_out("C2-S40-B3.1-R2") is False


def test_strain_token() -> None:
    """The strain token is the line name up to its batch suffix."""
    assert op.strain_token("C1-S11-B1.1-R1") == "C1-S11"
    assert op.strain_token("C2-S2-B2.5-R2-IPTG0.5") == "C2-S2"
    assert op.strain_token("C1-S32-B2.4-R1-delPtaelPoxB") == "C1-S32"
    assert op.strain_token("C0-S9017-B1.1-R1") == "C0-S9017"


def test_strain_token_rejects_tokenless() -> None:
    """A line with no batch suffix is a hard error, never a silent whole-name token."""
    with pytest.raises(RuntimeError):
        op.strain_token("nostrain")


# --------------------------------------------------------------------------- #
# Genotype builder
# --------------------------------------------------------------------------- #
def test_genotype_host_only() -> None:
    """A culture with no Notes carries the fadE host deletion and the pathway only."""
    genotype = op.strain_genotype("C1-S11", 15.0, None)
    by_type = sorted(p.perturbation_type for p in genotype.perturbations)
    assert by_type == ["heterologous_pathway", "released_identifier"]
    deletion = next(
        p
        for p in genotype.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    )
    assert deletion.systematic_gene_name == "fadE"
    assert deletion.released_kind == ReleasedKind.deletion
    assert deletion.gene_namespace == op.MG1655_NAMESPACE


def test_genotype_notes_deletions() -> None:
    """The delPtaelPoxB label adds both pta and poxB host deletions beside fadE."""
    genotype = op.strain_genotype("C1-S32", 30.0, "delPtaelPoxB")
    deletions = sorted(
        p.systematic_gene_name
        for p in genotype.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    )
    assert deletions == ["fadE", "poxB", "pta"]


def test_genotype_notes_single_deletion() -> None:
    """The delPta label adds exactly pta, delPoxB adds exactly poxB."""
    pta = op.strain_genotype("C1-S32", 15.0, "delPta")
    assert sorted(
        p.systematic_gene_name
        for p in pta.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    ) == ["fadE", "pta"]
    poxb = op.strain_genotype("C1-S32", 15.0, "delPoxB")
    assert sorted(
        p.systematic_gene_name
        for p in poxb.perturbations
        if isinstance(p, ReleasedIdentifierPerturbation)
    ) == ["fadE", "poxB"]


def test_genotype_unknown_notes_raises() -> None:
    """An unexpected Notes label is a hard error, never a silently dropped annotation."""
    with pytest.raises(RuntimeError):
        op.strain_genotype("C1-S1", 15.0, "delWhoKnows")


def test_pathway_perturbation_typed_gaps() -> None:
    """The pathway carries the thioesterase, the strain construct, and two typed gaps."""
    pathway = op.pathway_perturbation("C1-S11", 15.0)
    assert isinstance(pathway, HeterologousPathwayPerturbation)
    assert pathway.systematic_gene_name == "UcFatB1"
    assert pathway.construct_name == "C1-S11"
    assert pathway.copy_number == 15.0
    assert pathway.is_heterologous is True
    assert pathway.localization == Localization.episomal_replicon
    assert pathway.promoter_name == "Ptrc"
    assert pathway.source_organism is None
    assert pathway.placement is None
    gapped = {gap.field for gap in pathway.provenance_gaps}
    assert gapped == {"source_organism", "placement"}


def test_pathway_construct_name_distinguishes_strains() -> None:
    """Two different strain tokens give two different pathway perturbations."""
    a = op.pathway_perturbation("C1-S11", 15.0)
    b = op.pathway_perturbation("C1-S12", 15.0)
    assert a.construct_name != b.construct_name
    assert op.strain_genotype("C1-S11", 15.0, None) != op.strain_genotype(
        "C1-S12", 15.0, None
    )


# --------------------------------------------------------------------------- #
# Environment and phenotype builders
# --------------------------------------------------------------------------- #
def test_environment_iptg_dose() -> None:
    """The IPTG dose rides the environment; medium, temperature and duration are fixed."""
    env = op.production_environment(0.5)
    assert env.temperature is not None and env.temperature.value == 30.0
    assert env.duration_hours == 27.0
    assert env.media.base_medium == "M9-MOPS"
    doses = [p for p in env.perturbations if p.perturbation_type == "small_molecule"]
    assert len(doses) == 1
    assert doses[0].concentration.value == 0.5
    assert doses[0].concentration.unit == ConcentrationUnit.millimolar


def test_titer_phenotype_single_culture() -> None:
    """One culture: no dispersion, typed uncertainty and yield gaps, g/L verbatim."""
    product = resolved_compound("dodecan-1-ol")
    phenotype = op.titer_phenotype(product, 0.72127, "C1-S1-B1.1-R1")
    assert phenotype.titer == 0.72127
    assert phenotype.titer_unit == ConcentrationUnit.g_per_l
    assert phenotype.n_samples == 1
    assert phenotype.sample_unit == SampleUnit.biological_replicate
    assert phenotype.replicate_id == "C1-S1-B1.1-R1"
    assert phenotype.titer_uncertainty is None
    assert phenotype.titer_se is None
    gapped = {gap.field for gap in phenotype.provenance_gaps}
    assert gapped == {
        "titer_uncertainty",
        "titer_uncertainty_type",
        "product_yield",
        "product_yield_unit",
        "productivity",
        "productivity_unit",
    }


def test_titer_phenotype_zero_is_measured() -> None:
    """A measured 0.0 is stored verbatim (a value, not a censored bound)."""
    product = resolved_compound("dodecan-1-ol")
    phenotype = op.titer_phenotype(product, 0.0, "C2-S23-B2.3-R3")
    assert phenotype.titer == 0.0
    assert phenotype.titer_censoring is None


def test_reference_titer_is_gapped() -> None:
    """The host reference releases no empty-host titer: titer is a typed gap."""
    reference = op.titer_reference(resolved_compound("dodecan-1-ol"))
    assert isinstance(reference, ProductTiterExperimentReference)
    assert reference.phenotype_reference.titer is None
    assert "titer" in {
        gap.field for gap in reference.phenotype_reference.provenance_gaps
    }


def test_product_compound_identity_gap() -> None:
    """The fatty alcohols are name-only compounds with a typed inchikey gap (#1619)."""
    product = resolved_compound("dodecan-1-ol")
    assert product.name == "dodecan-1-ol"
    assert product.inchikey is None
    assert "inchikey" in {gap.field for gap in product.provenance_gaps}


# --------------------------------------------------------------------------- #
# Verification report over synthetic records
# --------------------------------------------------------------------------- #
_SYNTHETIC_TITERS = {
    "C1-S11-B1.1-R1": (0.25, 0.0, 0.03, 0.001),
    "C2-S40-B3.1-R2": (0.5, 0.125, 0.0, 0.0),
}


def _synthetic_frame() -> pd.DataFrame:
    """A two-culture frame with the master's two-row header."""
    columns = pd.MultiIndex.from_tuples(
        [op._LINE_COL, *(("GC-MS", alcohol) for alcohol in op.FATTY_ALCOHOLS)]
    )
    return pd.DataFrame(
        [[line, *titers] for line, titers in _SYNTHETIC_TITERS.items()], columns=columns
    )


def _synthetic_records() -> list[dict[str, Any]]:
    """The records the loader would store for the synthetic frame, as JSON dicts."""
    records: list[dict[str, Any]] = []
    for line, titers in _SYNTHETIC_TITERS.items():
        genotype = op.strain_genotype(op.strain_token(line), 10.0, None)
        for alcohol, titer in zip(op.FATTY_ALCOHOLS, titers, strict=True):
            product = resolved_compound(alcohol)
            experiment = ProductTiterExperiment(
                dataset_name="dodecanol_titer_opgenorth2019",
                genotype=genotype,
                environment=op.production_environment(0.1),
                phenotype=op.titer_phenotype(product, titer, line),
            )
            records.append(
                {
                    "experiment": experiment.model_dump(mode="json"),
                    "reference": op.titer_reference(product).model_dump(mode="json"),
                }
            )
    return records


def test_titer_report_passes_on_the_released_cells() -> None:
    """Every level passes when the records are exactly the frame's cells."""
    report = op.titer_report(_synthetic_records(), _synthetic_frame(), expected_count=8)
    assert report.passed, report.summary()
    by_name = {result.name: result for result in report.results}
    assert by_name["every_engineered_record_is_one_master_cell"].passed
    assert by_name["the_qc_strain_is_held_out_and_counted"].passed
    assert by_name["the_reference_titer_is_a_declared_absence"].passed
    assert by_name["stored_titer_is_the_master_cell"].passed
    assert (
        "8 overlapping entities" in by_name["stored_titer_is_the_master_cell"].message
    )


def test_titer_report_holds_out_the_qc_strain() -> None:
    """A frame with a C0- QC culture: its cells are held out and proven absent."""
    columns = pd.MultiIndex.from_tuples(
        [op._LINE_COL, *(("GC-MS", alcohol) for alcohol in op.FATTY_ALCOHOLS)]
    )
    frame = pd.DataFrame(
        [
            ["C1-S11-B1.1-R1", 0.25, 0.0, 0.03, 0.001],
            ["C0-S9017-B1.1-R1", 0.9, 0.8, 0.7, 0.6],
        ],
        columns=columns,
    )
    # Only the engineered C1 culture is stored (4 records); the QC culture is held out.
    records: list[dict[str, Any]] = []
    genotype = op.strain_genotype("C1-S11", 10.0, None)
    for alcohol, titer in zip(op.FATTY_ALCOHOLS, (0.25, 0.0, 0.03, 0.001), strict=True):
        product = resolved_compound(alcohol)
        records.append(
            {
                "experiment": ProductTiterExperiment(
                    dataset_name="dodecanol_titer_opgenorth2019",
                    genotype=genotype,
                    environment=op.production_environment(0.1),
                    phenotype=op.titer_phenotype(product, titer, "C1-S11-B1.1-R1"),
                ).model_dump(mode="json"),
                "reference": op.titer_reference(product).model_dump(mode="json"),
            }
        )
    report = op.titer_report(records, frame, expected_count=4)
    assert report.passed, report.summary()
    by_name = {result.name: result for result in report.results}
    assert (
        "4 engineered cells stored"
        in by_name["the_qc_strain_is_held_out_and_counted"].message
    )


def test_titer_report_fails_when_a_qc_cell_is_stored() -> None:
    """Storing a held-out C0- cell fails the QC-holdout rule."""
    columns = pd.MultiIndex.from_tuples(
        [op._LINE_COL, *(("GC-MS", alcohol) for alcohol in op.FATTY_ALCOHOLS)]
    )
    frame = pd.DataFrame([["C0-S9017-B1.1-R1", 0.9, 0.8, 0.7, 0.6]], columns=columns)
    product = resolved_compound("dodecan-1-ol")
    records = [
        {
            "experiment": ProductTiterExperiment(
                dataset_name="dodecanol_titer_opgenorth2019",
                genotype=op.strain_genotype("C0-S9017", 10.0, None),
                environment=op.production_environment(0.1),
                phenotype=op.titer_phenotype(product, 0.9, "C0-S9017-B1.1-R1"),
            ).model_dump(mode="json"),
            "reference": op.titer_reference(product).model_dump(mode="json"),
        }
    ]
    report = op.titer_report(records, frame, expected_count=1)
    failed = {result.name for result in report.results if not result.passed}
    assert "the_qc_strain_is_held_out_and_counted" in failed


def test_titer_report_fails_the_join_on_a_changed_value() -> None:
    """A stored titer that is not its master cell fails L4 and nothing else."""
    records = _synthetic_records()
    records[0]["experiment"]["phenotype"]["titer"] += 0.5
    report = op.titer_report(records, _synthetic_frame(), expected_count=8)
    failed = {result.name for result in report.results if not result.passed}
    assert failed == {"stored_titer_is_the_master_cell"}


def test_titer_report_fails_on_a_missing_or_duplicated_cell() -> None:
    """A dropped cell fails the count and the cell-set rule; a duplicate fails both too."""
    records = _synthetic_records()
    dropped = op.titer_report(records[:-1], _synthetic_frame(), expected_count=8)
    failed = {result.name for result in dropped.results if not result.passed}
    assert "every_engineered_record_is_one_master_cell" in failed
    doubled = op.titer_report(
        [*records[:-1], records[0]], _synthetic_frame(), expected_count=8
    )
    failed = {result.name for result in doubled.results if not result.passed}
    assert "every_engineered_record_is_one_master_cell" in failed


def test_verify_build_refuses_a_master_off_its_pin(tmp_path: Path) -> None:
    """The mirror's master is hashed before it is read; a mismatch raises."""
    master = tmp_path / op.RAW_DIR_REL / op.SOURCE_REL
    master.parent.mkdir(parents=True)
    master.write_text("not the master")
    with pytest.raises(RuntimeError, match="not the pinned"):
        op.verify_build(str(tmp_path / "store"), str(tmp_path))


# --------------------------------------------------------------------------- #
# Mirror-backed tests
# --------------------------------------------------------------------------- #
@pytest.mark.data
@requires_mirror
def test_raw_master_sha256() -> None:
    """The master this loader reads hashes to its pinned sha256."""
    assert _MIRROR is not None
    assert op._sha256(_MIRROR / op.SOURCE_REL) == op.SOURCE_SHA256


@pytest.mark.data
@requires_library
def test_quotes_verbatim() -> None:
    """Every sourced quote is verbatim in the sha256-pinned paper.md (11 of them)."""
    assert op.verify_quotes() == 11


@pytest.mark.data
@requires_mirror
def test_read_master_shape() -> None:
    """The master holds exactly 238 cultures, each with all four GC-MS alcohols."""
    assert _MIRROR is not None
    frame = op.read_master(_MIRROR / op.SOURCE_REL)
    assert len(frame) == op.EXPECTED_CULTURES
    for alcohol in op.FATTY_ALCOHOLS:
        assert int(frame[("GC-MS", alcohol)].notna().sum()) == op.EXPECTED_CULTURES


@pytest.fixture(scope="module")
def built_dataset(
    tmp_path_factory: pytest.TempPathFactory,
) -> op.DodecanolTiterOpgenorth2019Dataset:
    """Build the store once into a temporary root."""
    if _MIRROR is None or not (_MIRROR / op.SOURCE_REL).exists():
        pytest.skip("the Opgenorth 2019 raw mirror is not present under $DATA_ROOT")
    root = tmp_path_factory.mktemp("opgenorth2019")
    return op.DodecanolTiterOpgenorth2019Dataset(root=str(root))


@pytest.mark.data
@requires_mirror
def test_record_count(built_dataset: op.DodecanolTiterOpgenorth2019Dataset) -> None:
    """The store holds exactly 884 records (221 engineered cultures x 4 alcohols)."""
    assert len(built_dataset) == op.EXPECTED_RECORDS == 884


@pytest.mark.data
@requires_mirror
def test_named_record_values(
    built_dataset: op.DodecanolTiterOpgenorth2019Dataset,
) -> None:
    """Named cultures carry their exact released titers, keyed by (replicate, product)."""
    by_key: dict[tuple[str, str], float] = {}
    for i in range(len(built_dataset)):
        experiment = built_dataset[i]["experiment"]
        phenotype = (
            experiment["phenotype"]
            if isinstance(experiment, dict)
            else experiment.phenotype
        )
        if isinstance(experiment, dict):
            replicate = phenotype["replicate_id"]
            product = phenotype["product"]["name"]
            titer = phenotype["titer"]
        else:
            replicate = phenotype.replicate_id
            product = phenotype.product.name
            titer = phenotype.titer
        by_key[(replicate, product)] = titer
    assert by_key[("C1-S1-B1.1-R1", "dodecan-1-ol")] == 0.72127
    assert by_key[("C1-S1-B1.1-R1", "tetradecan-1-ol")] == 0.05971
    assert by_key[("C2-S23-B2.3-R3", "dodecan-1-ol")] == 0.0
    # The C0-S9017 QC strain is held out: no C0- culture is stored.
    assert not any(replicate.startswith("C0-") for replicate, _ in by_key)


@pytest.mark.data
@requires_mirror
def test_every_culture_four_alcohols(
    built_dataset: op.DodecanolTiterOpgenorth2019Dataset,
) -> None:
    """Every stored culture carries all four fatty-alcohol records."""
    from collections import Counter

    replicates: Counter[str] = Counter()
    products: Counter[str] = Counter()
    for i in range(len(built_dataset)):
        experiment = built_dataset[i]["experiment"]
        phenotype = (
            experiment["phenotype"]
            if isinstance(experiment, dict)
            else experiment.phenotype
        )
        if isinstance(experiment, dict):
            replicates[phenotype["replicate_id"]] += 1
            products[phenotype["product"]["name"]] += 1
        else:
            replicates[phenotype.replicate_id] += 1
            products[phenotype.product.name] += 1
    assert len(replicates) == op.EXPECTED_STORED_CULTURES == 221
    assert not any(line.startswith("C0-") for line in replicates)
    assert set(replicates.values()) == {len(op.FATTY_ALCOHOLS)}
    assert set(products) == set(op.FATTY_ALCOHOLS)
    assert set(products.values()) == {op.EXPECTED_STORED_CULTURES}
