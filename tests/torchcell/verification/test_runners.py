# tests/torchcell/verification/test_runners.py
# [[tests.torchcell.verification.test_runners]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_runners.py
"""The verification runners on tiny LMDB stores built under ``tmp_path``.

Every store is written the way the dataset loaders write theirs: ``<root>/processed/lmdb``
with keys ``"0"``, ``"1"``, ... and pickled ``{"experiment", "reference", "publication"}``
dicts from ``model_dump()``; an optional sibling ``processed/interned`` env holds
content-addressed sub-objects that the record points at with ``{"$ref": key}``. The data
root is ``tmp_path``; a runner's dataset registry is monkeypatched down to the datasets
built here (as ``scripts/verify_datasets.py`` narrows it), and the count oracles that are
module constants (Ohya 4840, Ohnuki 2018 1226, Ohnuki 2022 2731) are monkeypatched to
the built record count where a pass is wanted. ``_genome`` and ``_sgd_gene_set`` are
stubbed; nothing here loads the genome or reads the real data root.

The bacterial gene universes (2026.10.07) read a gzipped synthetic feature table and
protein FASTA through a stubbed ``resolve``; the per-reference selection is checked with
recording subclasses of the real genome classes
(``tests/torchcell/datasets/_genome_injection_fakes.py``), so a yeast reference gets an
``SCerevisiaeGenome`` and an assembly-pinned one its own strain's genome, none built. The
deposited-tier counts are data-gated.

Derived expectations: LMDB iterates keys in byte order, so eleven records written under
``"0"``..``"10"`` come back as 0, 1, 10, 2, ..., 9. An expression L4 with reference universe
{A, B, C} and other universe {A, B, C, D} has ``n_overlap`` 4 and one disagreement,
``{"entity": "D", "a": 0.0, "b": 1.0, "diff": 1.0}``. A gene containment of {A, B, D} in
Ohya's {A, B, C} is 2/3 = 0.667 against the 0.90 floor. ``run_all`` calls twenty-six family
runners in a fixed order (``RUN_ALL_ORDER``, which is the list this module stubs) and
evaluates every one before combining with ``and``.

2026.10.09 (#833): the per-dataset half of the four bioproduction families.
``verify_bacterial_dataset(name, data_root)`` verifies ONE registry entry, family L4
included, and writes only that store's report; ``bacterial_registry_names()`` is the set
``build_dataset_lmdb --verify`` resolves against. The registry-to-measured-set pairing
the family runners and that lookup share is pinned in one assertion.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import lmdb
import pytest

from tests.torchcell.datamodels._essentiality_evidence import curated_evidence
from tests.torchcell.datasets._genome_injection_fakes import (
    FakeYeastGenome,
    install_bacterial_fakes,
)
from torchcell.datamodels.calmorph_labels import CALMORPH_LABELS, CALMORPH_STATISTICS
from torchcell.datamodels.media import M9_NREL_CARRUTHERS2025, SC, YP_GALACTOSE
from torchcell.datamodels.schema import (
    CalMorphExperiment,
    CalMorphExperimentReference,
    CalMorphPhenotype,
    Compound,
    Concentration,
    ConcentrationUnit,
    CultureEnvironment,
    DeletionStrainPerturbation,
    DoseBasis,
    Environment,
    EnvironmentResponseExperiment,
    EnvironmentResponseExperimentReference,
    EnvironmentResponsePhenotype,
    FitnessExperiment,
    FitnessExperimentReference,
    FitnessPhenotype,
    Genotype,
    HeterologousPathwayPerturbation,
    KanMxDeletionPerturbation,
    Localization,
    MeasurementType,
    Media,
    MetaboliteExperiment,
    MetaboliteExperimentReference,
    MetabolitePhenotype,
    MicroarrayExpressionExperiment,
    MicroarrayExpressionExperimentReference,
    MicroarrayExpressionPhenotype,
    MorphologyExperiment,
    MorphologyExperimentReference,
    MorphologyPhenotype,
    ProductTiterExperiment,
    ProductTiterExperimentReference,
    ProductTiterPhenotype,
    ProteinAbundanceExperiment,
    ProteinAbundanceExperimentReference,
    ProteinAbundancePhenotype,
    ReferenceGenome,
    RNASeqExpressionExperiment,
    RNASeqExpressionExperimentReference,
    RNASeqExpressionPhenotype,
    SampleUnit,
    SequenceVariantPerturbation,
    SmallMoleculePerturbation,
    Temperature,
    UncertaintyType,
    VisualScoreExperiment,
    VisualScoreExperimentReference,
    VisualScorePhenotype,
)
from torchcell.sequence.genome.ecoli.k12 import MG1655_ASSEMBLY, EcoliK12MG1655Genome
from torchcell.sequence.genome.ecoli.rel606 import EcoliBREL606Genome
from torchcell.sequence.genome.pputida.kt2440 import PPutidaKT2440Genome
from torchcell.sequence.genome.registry import (
    ECOLI_B_REL606,
    ECOLI_K12_BW25113,
    ECOLI_K12_MG1655,
    PETER2018_1011,
    PPUTIDA_KT2440,
    SGD_S288C_R64,
    SGD_S288C_R64_GENBANK_ACCESSION,
)
from torchcell.sequence.genome.scerevisiae.s288c import SCerevisiaeGenome
from torchcell.verification import runners
from torchcell.verification.levels import l1_count
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

Record = dict[str, Any]
PROV = Provenance(source_uri="test://synthetic", citation_key="runnersTest2026")
GENES = ["YAL001C", "YBR085W", "YJR155W"]
HYDROQUINONE = "QIGBRXMKCJKVMJ-UHFFFAOYSA-N"

EXPRESSION_NAMES = [
    "structural",
    "count",
    "gene_completeness",
    "value_fidelity",
    "se_nonnegative",
    "n_replicates_ge_1",
    "reference_log2_zero",
    "deletion_downregulates",
]
MORPHOLOGY_NAMES = [
    "structural",
    "count",
    "record_uniqueness",
    "replicate_records",
    "calmorph_completeness",
    "reference_populated",
    "value_fidelity",
    "cv_nonnegative",
    "vocabulary_parity",
]
RUN_ALL_ORDER = [
    "run_expression",
    # #1022: the error-model microarray score family, beside the log-ratio one.
    "run_expression_score",
    # Airoldi 2016: the ratio-only two-channel family, beside the score one.
    "run_expression_ratio",
    # Brauer 2008: the environment-series microarray family, beside the score one.
    "run_environment_expression",
    # Hackett 2020 IDEA: the induction time-course family, called after expression.
    "run_induction_timecourse",
    "run_morphology",
    "run_morphology_ohnuki",
    "run_ohnuki_morphology",
    "run_visual_score",
    "run_metabolite",
    "run_protein",
    "run_rnaseq",
    "run_environment_response",
    "run_fitness",
    # #889: the three yeast families the 2026.10.10 sweep found no verifier for.
    "run_gene_interaction",
    "run_gene_essentiality",
    "run_synthetic_pairs",
    "run_segregant_growth",
    # the Peter 2018 natural-isolate growth family, called after the segregants.
    "run_natural_isolate_response",
    # Boocock 2025: the segregant single-cell expression family, after its growth twin.
    "run_segregant_expression",
    # jackson2020: the pseudobulk UMI-count family, called after the isolates.
    "run_pseudobulk_umi_count",
    # gasch2017 (#1294): the full-length single-cell family, after the UMI family.
    "run_full_length_single_cell",
    # jariani2020: the per-cell UMI-count family, called after the pseudobulk one.
    "run_single_cell_umi_count",
    # urbonaite2021: the Drop-seq single-cell family, after the 10x pseudobulk one.
    "run_dropseq_expression",
    # brettner2024: the SPLiT-seq barcode-combination family, after the Drop-seq one.
    "run_splitseq_expression",
    # Hale 2024: a CRISPRi guide on a segregant background.
    "run_segregant_perturbation",
    "run_product_titer",
    # Farasat 2014: the specific-productivity family, after the titers.
    "run_specific_productivity",
    "run_bacterial_protein_abundance",
    "run_bacterial_metabolite",
    # #770: the protein fold-change family.
    "run_bacterial_protein_fold_change",
    "run_bacterial_graded_essentiality",
    # #921: the phosphosite-intensity family.
    "run_phosphosite_intensity",
    # De Chiara 2022: the natural-isolate panel stores.
    "run_natural_isolate",
    # #991: the pooled sort-seq expression family.
    "run_pooled_sort_seq",
    # #1323: the mRNA turnover family, called after the pooled sort-seq one.
    "run_mrna_turnover",
    # #1457: the protein-fragment complementation family, called after it.
    "run_protein_fragment_complementation",
    # #1516: the protein-fluorescence family.
    "run_protein_fluorescence",
    # Duveau 2021: the yeast promoter-activity family.
    "run_promoter_activity",
    # Kofoed 2015: the assay-vocabulary morphology family.
    "run_morphology_assay",
    # Brogaard 2012: the nucleosome-position family, after the pooled sort-seq one.
    "run_nucleosome_position",
    # Kaplan 2009 (#1630): the MNase-seq nucleosome family, called after it.
    "run_mnase_nucleosome",
    # #1427: the pooled barcode-count MPRA family, after its sort-seq sibling.
    "run_pooled_barcode_mpra",
    # Handfield 2013: the per-object morphology family.
    "run_object_morphology",
    # #1292: the single-cell normalized-expression family.
    "run_single_cell_normalized_expression",
    # Nagalakshmi 2008: the transcript-boundary family.
    "run_transcript_boundary",
]


# --------------------------------------------------------------------------- #
# record builders (schema-valid by construction, dumped like the loaders do)
# --------------------------------------------------------------------------- #
def _genotype(genes: list[str]) -> Genotype:
    return Genotype(
        perturbations=[
            KanMxDeletionPerturbation(systematic_gene_name=g, perturbed_gene_name=g)
            for g in genes
        ]
    )


def _reference_genome() -> ReferenceGenome:
    return ReferenceGenome(
        species="Saccharomyces cerevisiae",
        strain="BY4741",
        assembly_set=SGD_S288C_R64,
        assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
    )


def _publication() -> dict[str, Any]:
    return {"pubmed_id": "1", "pubmed_url": "https://pubmed.ncbi.nlm.nih.gov/1/"}


def _expression_record(deleted: str, universe: list[str]) -> Record:
    """A microarray deletion record measuring ``universe`` with ``deleted`` at log2 -3."""
    log2 = {g: (-3.0 if g == deleted else 0.1) for g in universe}
    phenotype = MicroarrayExpressionPhenotype(
        expression={g: 100.0 for g in universe},
        expression_log2_ratio=log2,
        expression_log2_ratio_se={g: 0.05 for g in universe},
        expression_log2_ratio_variance={g: 0.0025 for g in universe},
        n_replicates={g: 4 for g in universe},
    )
    reference_phenotype = MicroarrayExpressionPhenotype(
        expression={g: 100.0 for g in universe},
        expression_log2_ratio={g: 0.0 for g in universe},
        expression_log2_ratio_se=None,
        expression_log2_ratio_variance=None,
        n_replicates={g: 1 for g in universe},
    )
    env = Environment(
        media=Media(name="SC", state="liquid", is_synthetic=True),
        temperature=Temperature(value=30),
    )
    experiment = MicroarrayExpressionExperiment(
        dataset_name="test",
        genotype=_genotype([deleted]),
        environment=env,
        phenotype=phenotype,
    )
    reference = MicroarrayExpressionExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=reference_phenotype,
    )
    return {
        "experiment": experiment.model_dump(),
        "reference": reference.model_dump(),
        "publication": _publication(),
    }


def _morphology_record(gene: str) -> Record:
    base = {k: 1.0 for k in CALMORPH_LABELS}
    cv = {k: 0.5 for k in CALMORPH_STATISTICS}
    env = Environment(
        media=Media(name="YEPD", state="solid", is_synthetic=False),
        temperature=Temperature(value=30),
    )
    experiment = CalMorphExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=CalMorphPhenotype(
            calmorph=base, calmorph_coefficient_of_variation=cv
        ),
    )
    reference = CalMorphExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=CalMorphPhenotype(
            calmorph=base, calmorph_coefficient_of_variation=cv
        ),
    )
    return {
        "experiment": experiment.model_dump(),
        "reference": reference.model_dump(),
        "publication": _publication(),
    }


def _visual_record(gene: str) -> Record:
    def phenotype(score: float, n: int) -> VisualScorePhenotype:
        return VisualScorePhenotype(
            visual_score=score,
            n_replicates=n,
            score_scale_min=-5,
            score_scale_max=5,
            score_semantics="higher = more orange",
            target_product="beta-carotene",
        )

    env = Environment(
        media=Media(name="SC-URA", state="solid", is_synthetic=True),
        temperature=Temperature(value=30),
    )
    experiment = VisualScoreExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=phenotype(2.0, 2),
    )
    reference = VisualScoreExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype(0.0, 1),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _metabolite_record(gene: str, level: float, ref_level: float) -> Record:
    def phenotype(value: float, *, ref: bool) -> MetabolitePhenotype:
        return MetabolitePhenotype(
            metabolite_level={"betaxanthin": value},
            metabolite_level_se=None if ref else {"betaxanthin": 0.1},
            n_replicates={"betaxanthin": 1 if ref else 8},
            measurement_type="cri_spa_corrected_hsv_yellowness_24h",
        )

    env = Environment(
        media=Media(name="SC", state="solid", is_synthetic=True),
        temperature=Temperature(value=30),
    )
    experiment = MetaboliteExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=phenotype(level, ref=False),
    )
    reference = MetaboliteExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype(ref_level, ref=True),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _protein_record(gene: str, scale: float) -> Record:
    prots = ["YAL003W", "YAL005C"]

    def phenotype(value: float) -> ProteinAbundancePhenotype:
        return ProteinAbundancePhenotype(
            protein_abundance={p: value + i for i, p in enumerate(prots)},
            protein_abundance_se={p: 0.1 for p in prots},
            n_replicates={p: 3 for p in prots},
            measurement_type="swath_ms_label_free_log_signal_sva",
        )

    env = Environment(
        media=Media(name="SM", state="liquid", is_synthetic=True),
        temperature=Temperature(value=30),
    )
    experiment = ProteinAbundanceExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=phenotype(scale),
    )
    reference = ProteinAbundanceExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype(9.0),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _rnaseq_record(strain: str, genes: list[str]) -> Record:
    env = Environment(
        media=Media(name="SC", state="liquid", is_synthetic=True),
        temperature=Temperature(value=30),
    )
    tpm = {g: 2.0 + i for i, g in enumerate(genes)}
    count = {g: 10 + i for i, g in enumerate(genes)}
    experiment = RNASeqExpressionExperiment(
        dataset_name="test",
        genotype=Genotype(
            perturbations=[
                SequenceVariantPerturbation(
                    systematic_gene_name="YAL001C",
                    perturbed_gene_name="TFC3",
                    strain_id=strain,
                )
            ]
        ),
        environment=env,
        phenotype=RNASeqExpressionPhenotype(expression_tpm=tpm, expression_count=count),
    )
    reference = RNASeqExpressionExperimentReference(
        dataset_name="test",
        genome_reference=ReferenceGenome(
            species="Saccharomyces cerevisiae",
            strain="S288C",
            assembly_set=SGD_S288C_R64,
            assembly_accession=SGD_S288C_R64_GENBANK_ACCESSION,
        ),
        environment_reference=env.model_copy(),
        phenotype_reference=RNASeqExpressionPhenotype(
            expression_tpm=tpm, expression_count=count
        ),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _env_record(gene: str, value: float) -> Record:
    def phenotype(v: float) -> EnvironmentResponsePhenotype:
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.log2_ratio,
            environment_response=v,
            units="log2(treatment/control)",
        )

    env = Environment(
        media=YP_GALACTOSE,
        temperature=Temperature(value=30),
        perturbations=[
            SmallMoleculePerturbation(
                compound=Compound(name="hydroquinone", inchikey=HYDROQUINONE),
                concentration=Concentration(basis=DoseBasis.IC30),
            )
        ],
    )
    experiment = EnvironmentResponseExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=phenotype(value),
    )
    reference = EnvironmentResponseExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype(0.0),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _fitness_record(gene: str, fitness: float) -> Record:
    def phenotype(v: float) -> FitnessPhenotype:
        return FitnessPhenotype(
            fitness=v, n_samples=2, sample_unit=SampleUnit.biological_replicate
        )

    env = Environment(media=SC, temperature=Temperature(value=30))
    experiment = FitnessExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=phenotype(fitness),
    )
    reference = FitnessExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype(1.0),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


# --------------------------------------------------------------------------- #
# store + stub helpers
# --------------------------------------------------------------------------- #
def _write_lmdb(
    abs_root: Path, records: Iterable[Record], *, interned: dict[str, Any] | None = None
) -> Path:
    """Write ``<abs_root>/processed/lmdb`` (and ``interned`` when given); return the lmdb dir."""
    lmdb_dir = abs_root / "processed" / "lmdb"
    lmdb_dir.mkdir(parents=True)
    env = lmdb.open(str(lmdb_dir), map_size=int(5e7))
    with env.begin(write=True) as txn:
        for i, record in enumerate(records):
            txn.put(f"{i}".encode(), pickle.dumps(record))
    env.close()
    if interned is not None:
        interned_dir = abs_root / "processed" / "interned"
        interned_dir.mkdir()
        ienv = lmdb.open(str(interned_dir), map_size=int(5e7))
        with ienv.begin(write=True) as itxn:
            for key, value in interned.items():
                itxn.put(key.encode(), pickle.dumps(value))
        ienv.close()
    return lmdb_dir


def _read_report(abs_root: Path) -> dict[str, Any]:
    path = abs_root / "preprocess" / "verification_report.json"
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _names(report: dict[str, Any]) -> list[str]:
    return [str(r["name"]) for r in report["results"]]


def _result(report: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [r for r in report["results"] if r["name"] == name]
    assert len(matches) == 1, _names(report)
    result: dict[str, Any] = matches[0]
    return result


class _Resolution:
    def __init__(self, status: str, systematic_name: str | None) -> None:
        self.status = status
        self.systematic_name = systematic_name


class _FakeGenome:
    """Stands in for SCerevisiaeGenome: every name is a current gene of itself."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def resolve_gene_name(self, name: str) -> _Resolution:
        return _Resolution("current", name)


def _stub_sgd(monkeypatch: pytest.MonkeyPatch, genes: set[str]) -> list[str]:
    """Replace ``_sgd_gene_set`` with a stub returning ``genes``; return its call log."""
    calls: list[str] = []

    def fake(data_root: str) -> set[str]:
        calls.append(data_root)
        return set(genes)

    monkeypatch.setattr(runners, "_sgd_gene_set", fake)
    return calls


def _stub_genome(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def fake(data_root: str) -> _FakeGenome:
        calls.append(data_root)
        return _FakeGenome()

    monkeypatch.setattr(runners, "_genome", fake)
    return calls


def _spec(root_name: str, **extra: Any) -> dict[str, Any]:
    return {"root": f"data/torchcell/{root_name}", "provenance": PROV, **extra}


def _root(tmp_path: Path, root_name: str) -> Path:
    return tmp_path / "data" / "torchcell" / root_name


# --------------------------------------------------------------------------- #
# store readers + report writer
# --------------------------------------------------------------------------- #
def test_load_interned_is_empty_without_the_dir_and_the_decoded_dict_with_it(
    tmp_path: Path,
) -> None:
    plain = tmp_path / "plain"
    _write_lmdb(plain, [{"i": 0}])
    assert runners._load_interned(str(plain)) == {}

    shared = {"h1": {"media": "SC"}, "h2": [1, 2, 3]}
    with_interned = tmp_path / "interned"
    _write_lmdb(with_interned, [{"i": 0}], interned=shared)
    assert runners._load_interned(str(with_interned)) == shared


def test_load_records_resolves_ref_pointers_in_lmdb_key_order(tmp_path: Path) -> None:
    environment = {"media": {"name": "SC"}, "temperature": {"value": 30.0}}
    records = [
        {
            "experiment": {
                "i": i,
                "environment": {"$ref": "env-hash", "name": "environment"},
            },
            "reference": {"environment_reference": {"$ref": "env-hash"}},
        }
        for i in range(11)
    ]
    root = tmp_path / "store"
    _write_lmdb(root, records, interned={"env-hash": environment})

    loaded = runners.load_records(str(root))
    assert [r["experiment"]["i"] for r in loaded] == [0, 1, 10, 2, 3, 4, 5, 6, 7, 8, 9]
    assert loaded[0] == {
        "experiment": {"i": 0, "environment": environment},
        "reference": {"environment_reference": environment},
    }
    assert all(r["experiment"]["environment"] == environment for r in loaded)


def test_stream_records_yields_load_records_and_closes_on_early_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "store"
    records = [{"i": i, "env": {"$ref": "e"}} for i in range(3)]
    _write_lmdb(root, records, interned={"e": {"name": "YPD"}})

    # record every env the runner opens (interned first, then the records env)
    opened: list[Any] = []
    real_open = lmdb.open

    def recording_open(*args: Any, **kwargs: Any) -> Any:
        env = real_open(*args, **kwargs)
        opened.append(env)
        return env

    # runners calls ``lmdb.open`` through the module object, so this patch reaches it
    monkeypatch.setattr(lmdb, "open", recording_open)

    generator = runners.stream_records(str(root))
    assert next(generator) == {"i": 0, "env": {"name": "YPD"}}
    assert len(opened) == 2
    generator.close()
    # the finally clause closed the records env: a transaction on it now fails
    with pytest.raises(lmdb.Error):
        opened[-1].begin()

    eager = runners.load_records(str(root))
    assert eager == [{"i": i, "env": {"name": "YPD"}} for i in range(3)]
    assert list(runners.stream_records(str(root))) == eager


def test_write_report_creates_the_dir_and_writes_indent2_json(tmp_path: Path) -> None:
    report = VerificationReport(dataset_name="d", provenance=Provenance(source_uri="u"))
    report.add(
        LevelResult(
            level=Level.L1, name="count", passed=True, message="m", details={"n": 1}
        )
    )
    report_dir = tmp_path / "nested" / "preprocess"
    out = runners._write_report(report, str(report_dir))
    assert out == str(report_dir / "verification_report.json")
    text = Path(out).read_text()
    assert text == report.model_dump_json(indent=2)
    assert json.loads(text) == {
        "dataset_name": "d",
        "provenance": {
            "source_uri": "u",
            "citation_key": None,
            "sha256": None,
            "method": None,
            "page": None,
            "retrieved": None,
        },
        "results": [
            {
                "level": 1,
                "name": "count",
                "passed": True,
                "message": "m",
                "details": {"n": 1},
                "finding_class": "gate",
            }
        ],
    }
    # a second write overwrites in place (exist_ok)
    assert runners._write_report(report, str(report_dir)) == out


# --------------------------------------------------------------------------- #
# L4 closed forms + genome helpers
# --------------------------------------------------------------------------- #
def test_l4_gene_containment_closed_forms() -> None:
    ohya = {"YAL001C", "YBR085W", "YJR155W"}
    partial = runners._l4_gene_containment(
        ohya, "microarray_kemmeren2014", {"YAL001C", "YBR085W", "YDR001C"}
    )
    assert partial.level is Level.L4
    assert partial.name == "gene_containment_microarray_kemmeren2014"
    assert partial.passed is False
    assert partial.message == (
        "0.667 of microarray_kemmeren2014's 3 deletion genes are in Ohya (>= 0.9)"
    )
    assert partial.details["n_other"] == 3
    assert partial.details["n_in_ohya"] == 2
    assert partial.details["overlap"] == pytest.approx(2 / 3)
    assert partial.details["missing_examples"] == ["YDR001C"]

    full = runners._l4_gene_containment(ohya, "x", {"YAL001C", "YJR155W"})
    assert full.passed is True
    assert full.details == {
        "n_other": 2,
        "n_in_ohya": 2,
        "overlap": 1.0,
        "missing_examples": [],
    }

    empty = runners._l4_gene_containment(ohya, "x", set())
    assert empty.passed is False
    assert empty.message == "0.000 of x's 0 deletion genes are in Ohya (>= 0.9)"
    assert empty.details["overlap"] == 0.0

    many = {f"YZZ{i:03d}W" for i in range(25)}
    capped = runners._l4_gene_containment(ohya, "x", many)
    assert capped.details["missing_examples"] == sorted(many)[:20]


def test_l4_rnaseq_gene_containment_closed_forms() -> None:
    sgd = {"YAL001C", "YBR085W"}
    result = runners._l4_rnaseq_gene_containment(sgd, {"YAL001C", "YBR085W", "YJR155W"})
    assert result.level is Level.L4
    assert result.name == "gene_containment_sgd"
    assert result.passed is False
    assert result.message == (
        "0.667 of 3 measured genes are S288C reference genes (>= 0.9)"
    )
    assert result.details["n_measured"] == 3
    assert result.details["n_in_sgd"] == 2
    assert result.details["overlap"] == pytest.approx(2 / 3)
    assert result.details["missing_examples"] == ["YJR155W"]

    empty = runners._l4_rnaseq_gene_containment(sgd, set())
    assert empty.passed is False
    assert empty.details == {
        "n_measured": 0,
        "n_in_sgd": 0,
        "overlap": 0.0,
        "missing_examples": [],
    }


def test_sgd_gene_set_reads_fasta_headers_through_the_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orf = tmp_path / "orf.fasta"
    orf.write_text(">YAL001C TFC3 SGDID:S000000001\nATGATG\n>YAL002W VPS8\nGGG\n")
    rna = tmp_path / "rna.fasta"
    rna.write_text(">YNCA0001W tRNA\nGGG\nnot a header > YFAKE\n>Q0010\n")
    paths = {
        "orf_coding_all_R64-4-1_20230830.fasta": orf,
        "rna_coding_R64-4-1_20230830.fasta": rna,
    }
    calls: list[tuple[str, str, str | None]] = []

    def fake_resolve(
        assembly_set: str, filename: str, *, data_root: str | None = None
    ) -> str:
        calls.append((assembly_set, filename, data_root))
        return str(paths[filename])

    monkeypatch.setattr(runners, "resolve", fake_resolve)
    assert runners._sgd_gene_set("/root") == {
        "YAL001C",
        "YAL002W",
        "YNCA0001W",
        "Q0010",
    }
    assert calls == [
        (SGD_S288C_R64, "orf_coding_all_R64-4-1_20230830.fasta", "/root"),
        (SGD_S288C_R64, "rna_coding_R64-4-1_20230830.fasta", "/root"),
    ]


def test_genome_constructs_the_s288c_genome_without_overwrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "torchcell.sequence.genome.scerevisiae.SCerevisiaeGenome", _FakeGenome
    )
    genome = runners._genome("/root")
    assert isinstance(genome, _FakeGenome)
    assert genome.kwargs == {
        "genome_root": "/root/data/sgd/genome",
        "go_root": "/root/data/go",
        "overwrite": False,
    }


# --------------------------------------------------------------------------- #
# bacterial gene universes and the per-reference selection
# --------------------------------------------------------------------------- #
FEATURE_TABLE_HEADER = (
    "# feature\tclass\tassembly\tassembly_unit\tseq_type\tchromosome\t"
    "genomic_accession\tstart\tend\tstrand\tproduct_accession\tnon-redundant_refseq\t"
    "related_accession\tname\tsymbol\tGeneID\tlocus_tag\tfeature_interval_length\t"
    "product_length\tattributes\n"
)


def _feature_row(feature: str, cls: str, accession: str, locus_tag: str) -> str:
    """One 20-column NCBI feature-table row; only the three read columns vary."""
    cells = [feature, cls, "GCA_000005845.2", "Primary Assembly", "chromosome", ""]
    cells += ["U00096.3", "1", "9", "+", accession, "", "", "", "", "", locus_tag]
    return "\t".join([*cells, "9", "", ""]) + "\n"


SYNTHETIC_TABLE = FEATURE_TABLE_HEADER + "".join(
    [
        _feature_row("gene", "protein_coding", "", "b0001"),
        _feature_row("CDS", "with_protein", "AAC73112.1", "b0001"),
        _feature_row("gene", "tRNA", "", "b0002"),
        _feature_row("tRNA", "", "", "b0002"),
        _feature_row("gene", "pseudogene", "", "b0003"),
        _feature_row("CDS", "without_protein", "", "b0003"),
    ]
)


def _serve_bacterial_members(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, table: str, proteins: str
) -> list[tuple[str, str, str | None]]:
    """Serve a gzipped feature table and protein FASTA through ``runners.resolve``."""
    paths: dict[str, Path] = {}
    for member, text in (
        ("GCA_000005845.2_ASM584v2_feature_table.txt.gz", table),
        ("GCA_000005845.2_ASM584v2_protein.faa.gz", proteins),
    ):
        paths[member] = tmp_path / member
        with gzip.open(paths[member], "wt") as handle:
            handle.write(text)
    calls: list[tuple[str, str, str | None]] = []

    def fake_resolve(
        assembly_set: str, filename: str, *, data_root: str | None = None
    ) -> str:
        calls.append((assembly_set, filename, data_root))
        return str(paths[filename])

    monkeypatch.setattr(runners, "resolve", fake_resolve)
    return calls


def test_bacterial_gene_set_is_every_gene_row_with_the_proteins_cross_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Protein-coding, tRNA and pseudogene rows are all loci; the one protein maps to
    b0001 through its CDS row; both members come from the MG1655 set.
    """
    calls = _serve_bacterial_members(
        monkeypatch, tmp_path, SYNTHETIC_TABLE, ">AAC73112.1 thr leader\nMK\n"
    )
    genes = runners._bacterial_gene_set(MG1655_ASSEMBLY, "/root")
    assert genes == {"b0001", "b0002", "b0003"}
    assert calls == [
        (ECOLI_K12_MG1655, "GCA_000005845.2_ASM584v2_feature_table.txt.gz", "/root"),
        (ECOLI_K12_MG1655, "GCA_000005845.2_ASM584v2_protein.faa.gz", "/root"),
    ]


@pytest.mark.parametrize(
    "table,proteins,message",
    [
        (
            SYNTHETIC_TABLE,
            ">AAC73112.1 a\nMK\n>AAC99999.1 b\nMK\n",
            "1 proteins have no CDS row in the feature table ['AAC99999.1']; 0 CDS locus "
            "tags are no gene row []",
        ),
        (
            SYNTHETIC_TABLE + _feature_row("CDS", "with_protein", "AAC5.1", "b0005"),
            ">AAC73112.1 a\nMK\n>AAC5.1 b\nMK\n",
            "0 proteins have no CDS row in the feature table []; 1 CDS locus tags are "
            "no gene row ['b0005']",
        ),
    ],
    ids=["protein-without-cds", "cds-without-gene"],
)
def test_bacterial_gene_set_refuses_members_that_disagree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    proteins: str,
    message: str,
) -> None:
    _serve_bacterial_members(monkeypatch, tmp_path, table, proteins)
    with pytest.raises(ValueError) as excinfo:
        runners._bacterial_gene_set(MG1655_ASSEMBLY, "/root")
    assert str(excinfo.value) == f"{ECOLI_K12_MG1655}: {message}"


def test_each_host_gene_set_reads_its_own_assembly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, str]] = []

    def fake(assembly: Any, data_root: str) -> set[str]:
        seen.append((assembly.assembly_set, data_root))
        return {assembly.genbank_assembly}

    monkeypatch.setattr(runners, "_bacterial_gene_set", fake)
    assert runners._ecoli_k12_gene_set("/r", "MG1655") == {"GCA_000005845.2_ASM584v2"}
    assert runners._ecoli_k12_gene_set("/r", "BW25113") == {
        "GCA_000750555.1_ASM75055v1"
    }
    assert runners._pputida_gene_set("/r") == {"GCA_000007565.2_ASM756v2"}
    assert seen == [
        (ECOLI_K12_MG1655, "/r"),
        (ECOLI_K12_BW25113, "/r"),
        (PPUTIDA_KT2440, "/r"),
    ]


def _assembly_reference(strain: Any, assembly_set: Any, accession: str) -> Record:
    species = "Pseudomonas putida" if strain == "KT2440" else "Escherichia coli"
    return ReferenceGenome(
        species=species,
        strain=strain,
        assembly_set=assembly_set,
        assembly_accession=accession,
    ).model_dump()


MG1655_REFERENCE = _assembly_reference(
    "MG1655", "ecoli_K12_MG1655_ASM584v2", "GCA_000005845.2"
)
KT2440_REFERENCE = _assembly_reference(
    "KT2440", "pputida_KT2440_ASM756v2", "GCA_000007565.2"
)
KT2440_REFERENCE_MODEL = ReferenceGenome.model_validate(KT2440_REFERENCE)


def test_reference_assembly_set_follows_the_record_s_own_reference() -> None:
    """The stored dump names the set (P2: every reference pins one or gaps it)."""
    assert runners._reference_assembly_set(_reference_genome().model_dump()) == (
        SGD_S288C_R64
    )
    assert runners._reference_assembly_set(MG1655_REFERENCE) == ECOLI_K12_MG1655
    assert runners._reference_assembly_set(KT2440_REFERENCE) == PPUTIDA_KT2440
    with pytest.raises(
        ValueError, match="pins no assembly set .*gapped fields: \\['assembly_set'\\]"
    ):
        runners._reference_assembly_set(
            {
                "species": "Escherichia coli",
                "strain": "BL21(DE3)",
                "assembly_set": None,
                "provenance_gaps": [{"field": "assembly_set"}],
            }
        )
    with pytest.raises(
        ValueError, match="names assembly set 'peter2018_1011_assemblies'"
    ):
        runners._reference_assembly_set({"assembly_set": PETER2018_1011})


def test_gene_set_for_reference_selects_the_universe_by_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C"})
    bacterial: list[str] = []

    def fake(assembly: Any, data_root: str) -> set[str]:
        bacterial.append(assembly.assembly_set)
        return {"b0001"}

    monkeypatch.setattr(runners, "_bacterial_gene_set", fake)
    yeast = _reference_genome().model_dump()
    assert runners._gene_set_for_reference(yeast, "/r") == {"YAL001C"}
    assert runners._gene_set_for_reference(MG1655_REFERENCE, "/r") == {"b0001"}
    assert (sgd_calls, bacterial) == (["/r"], [ECOLI_K12_MG1655])


def test_genome_for_reference_hands_each_record_its_own_host_genome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A yeast reference gets ``SCerevisiaeGenome``; MG1655 and KT2440 references get
    their own genomes from the default cache roots, read-only; S288C is never built for
    a bacterial reference.
    """
    log = install_bacterial_fakes(monkeypatch)
    monkeypatch.setattr(
        "torchcell.sequence.genome.scerevisiae.SCerevisiaeGenome", FakeYeastGenome
    )
    mg1655 = runners._genome_for_reference(MG1655_REFERENCE, "/root")
    kt2440 = runners._genome_for_reference(KT2440_REFERENCE, "/root")
    assert isinstance(mg1655, EcoliK12MG1655Genome)
    assert isinstance(kt2440, PPutidaKT2440Genome)
    yeast = runners._genome_for_reference(_reference_genome().model_dump(), "/root")
    assert isinstance(yeast, SCerevisiaeGenome)
    assert log == [
        (
            "FakeMG1655Genome",
            {"genome_root": "/root/data/ecoli/mg1655/genome", "overwrite": False},
        ),
        (
            "FakeKT2440Genome",
            {"genome_root": "/root/data/pputida/kt2440/genome", "overwrite": False},
        ),
        (
            "FakeYeastGenome",
            {
                "genome_root": "/root/data/sgd/genome",
                "go_root": "/root/data/go",
                "overwrite": False,
            },
        ),
    ]


REL606_REFERENCE = _assembly_reference(
    "REL606", "ecoli_B_REL606_ASM1798v1", "GCA_000017985.1"
)


def test_a_rel606_record_gets_the_rel606_universe_and_genome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An E. coli B REL606 reference selects its own set, its ``ECB_`` locus-tag universe
    and its own genome (read-only, default root); no K-12 universe stands in for it.
    """
    seen: list[tuple[str, str]] = []

    def fake(assembly: Any, data_root: str) -> set[str]:
        seen.append((assembly.assembly_set, data_root))
        return {"ECB_00001"}

    monkeypatch.setattr(runners, "_bacterial_gene_set", fake)
    assert runners._reference_assembly_set(REL606_REFERENCE) == ECOLI_B_REL606
    assert runners._ecoli_rel606_gene_set("/r") == {"ECB_00001"}
    assert runners._gene_set_for_reference(REL606_REFERENCE, "/r") == {"ECB_00001"}
    assert seen == [(ECOLI_B_REL606, "/r"), (ECOLI_B_REL606, "/r")]
    log = install_bacterial_fakes(monkeypatch)
    genome = runners._genome_for_reference(REL606_REFERENCE, "/root")
    assert isinstance(genome, EcoliBREL606Genome)
    assert log == [
        (
            "FakeREL606Genome",
            {"genome_root": "/root/data/ecoli/rel606/genome", "overwrite": False},
        )
    ]


@pytest.mark.data
@pytest.mark.skipif(
    not os.path.isfile(
        os.path.join(
            os.environ.get("DATA_ROOT", ""),
            "torchcell-genomes",
            ECOLI_B_REL606,
            "manifest.json",
        )
    ),
    reason="requires the REL606 assembly set",
)
def test_rel606_gene_set_on_the_deposited_tier() -> None:
    """Every GenBank gene feature of GCA_000017985.1: 4,383 ``ECB_`` loci, tRNA and rRNA
    tags and pseudogenes included, with every protein's CDS on one of them.
    """
    data_root = os.environ["DATA_ROOT"]
    rel606 = runners._ecoli_rel606_gene_set(data_root)
    assert len(rel606) == 4383
    assert {"ECB_00001", "ECB_t00001", "ECB_r00001", "ECB_00042"} <= rel606
    assert runners._gene_set_for_reference(REL606_REFERENCE, data_root) == rel606


BACTERIAL_TIER = all(
    os.path.isfile(
        os.path.join(
            os.environ.get("DATA_ROOT", ""), "torchcell-genomes", s, "manifest.json"
        )
    )
    for s in (ECOLI_K12_MG1655, ECOLI_K12_BW25113, PPUTIDA_KT2440)
)


@pytest.mark.data
@pytest.mark.skipif(not BACTERIAL_TIER, reason="requires the bacterial assembly sets")
def test_bacterial_gene_sets_on_the_deposited_tier() -> None:
    """Every GenBank gene feature: 4,651 MG1655, 4,490 BW25113, 5,786 KT2440 loci."""
    data_root = os.environ["DATA_ROOT"]
    mg1655 = runners._ecoli_k12_gene_set(data_root, "MG1655")
    bw25113 = runners._ecoli_k12_gene_set(data_root, "BW25113")
    kt2440 = runners._pputida_gene_set(data_root)
    assert (len(mg1655), len(bw25113), len(kt2440)) == (4651, 4490, 5786)
    assert {"b0001", "b4403"} <= mg1655 and "BW25113_0001" in bw25113
    assert {"PP_0001", "PP_16SA", "PP_t01"} <= kt2440
    assert runners._gene_set_for_reference(MG1655_REFERENCE, data_root) == mg1655


# --------------------------------------------------------------------------- #
# family runners
# --------------------------------------------------------------------------- #
def test_run_expression_compares_gene_universes_against_the_first_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    universe = ["YAL001C", "YBR085W", "YJR155W"]
    _write_lmdb(
        _root(tmp_path, "expr_ref"),
        [_expression_record(g, universe) for g in universe[:2]],
    )
    _write_lmdb(
        _root(tmp_path, "expr_same"), [_expression_record(universe[2], universe)]
    )
    monkeypatch.setattr(
        runners,
        "EXPRESSION_DATASETS",
        {
            "expr_ref": _spec("expr_ref", expected_count=2),
            "expr_same": _spec("expr_same", expected_count=1),
        },
    )
    assert runners.run_expression(str(tmp_path)) is True

    ref = _read_report(_root(tmp_path, "expr_ref"))
    assert ref["dataset_name"] == "expr_ref"
    assert _names(ref) == EXPRESSION_NAMES  # the reference universe gets no L4 row
    same = _read_report(_root(tmp_path, "expr_same"))
    assert _names(same) == EXPRESSION_NAMES + ["gene_universe_vs_expr_ref"]
    l4 = _result(same, "gene_universe_vs_expr_ref")
    assert l4["level"] == 4
    assert l4["passed"] is True
    assert l4["message"] == "3 overlapping entities agree within 0.0"
    assert l4["details"] == {
        "tol": 0.0,
        "n_overlap": 3,
        "n_disagreements": 0,
        "worst": [],
    }
    out = capsys.readouterr().out
    assert (
        f"  -> wrote {_root(tmp_path, 'expr_ref') / 'preprocess' / 'verification_report.json'}\n"
        in out
    )
    assert out.count("PASS") == 2


def test_run_expression_fails_on_a_gene_universe_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    universe = ["YAL001C", "YBR085W", "YJR155W"]
    _write_lmdb(_root(tmp_path, "expr_ref"), [_expression_record("YAL001C", universe)])
    _write_lmdb(
        _root(tmp_path, "expr_wide"),
        [_expression_record("YBR085W", universe + ["YDR001C"])],
    )
    monkeypatch.setattr(
        runners,
        "EXPRESSION_DATASETS",
        {
            "expr_ref": _spec("expr_ref", expected_count=1),
            "expr_wide": _spec("expr_wide", expected_count=1),
        },
    )
    assert runners.run_expression(str(tmp_path)) is False
    wide = _read_report(_root(tmp_path, "expr_wide"))
    l4 = _result(wide, "gene_universe_vs_expr_ref")
    assert l4["passed"] is False
    assert l4["message"] == "1/4 overlapping entities disagree > 0.0"
    assert l4["details"] == {
        "tol": 0.0,
        "n_overlap": 4,
        "n_disagreements": 1,
        "worst": [{"entity": "YDR001C", "a": 0.0, "b": 1.0, "diff": 1.0}],
    }
    assert [r["passed"] for r in wide["results"][:-1]] == [True] * 8


def test_run_morphology_adds_containment_for_each_built_deletion_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ohya_root = tmp_path / runners.OHYA_SOURCE_ROOT
    lmdb_dir = _write_lmdb(ohya_root, [_morphology_record(g) for g in GENES])
    # only Kemmeren is built; the two Sameith sources are skipped, not failed
    kemmeren_root = tmp_path / runners.DELETION_GENE_SOURCES["microarray_kemmeren2014"]
    _write_lmdb(kemmeren_root, [_expression_record(g, GENES) for g in GENES[:2]])
    monkeypatch.setattr(runners, "OHYA_EXPECTED_COUNT", 3)
    monkeypatch.setattr(runners, "OHYA_EXPECTED_REPLICATE_RECORDS", 0)

    assert runners.run_morphology(str(tmp_path)) is True
    report = _read_report(tmp_path / runners.OHYA_REPORT_ROOT)
    assert report["dataset_name"] == "scmd_ohya2005"
    assert (
        report["provenance"]["citation_key"]
        == "ohyaHighdimensionalLargescalePhenotyping2005a"
    )
    assert _names(report) == MORPHOLOGY_NAMES + [
        "gene_containment_microarray_kemmeren2014"
    ]
    assert _result(report, "count")["details"] == {"observed": 3, "expected": 3}
    assert _result(report, "gene_containment_microarray_kemmeren2014")["details"] == {
        "n_other": 2,
        "n_in_ohya": 2,
        "overlap": 1.0,
        "missing_examples": [],
    }
    out = capsys.readouterr().out
    report_path = (
        tmp_path / runners.OHYA_REPORT_ROOT / "preprocess" / "verification_report.json"
    )
    assert out.endswith(
        f"  -> verified LMDB: {lmdb_dir}\n  -> wrote report:  {report_path}\n\n"
    )


def test_run_morphology_pins_the_4840_record_and_122_replicate_oracles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """4718 mutants + 122 wild-type samples (#1178): three synthetic mutant records
    with no replicate_id fail both oracles.
    """
    _write_lmdb(
        tmp_path / runners.OHYA_SOURCE_ROOT, [_morphology_record(g) for g in GENES]
    )
    assert runners.run_morphology(str(tmp_path)) is False
    report = _read_report(tmp_path / runners.OHYA_REPORT_ROOT)
    assert _names(report) == MORPHOLOGY_NAMES  # no deletion source built -> no L4
    count = _result(report, "count")
    assert count["passed"] is False
    assert count["details"] == {"observed": 3, "expected": 4840}
    replicates = _result(report, "replicate_records")
    assert replicates["passed"] is False
    assert replicates["details"] == {"observed": 0, "expected": 122, "n_distinct": 0}
    assert capsys.readouterr().out.startswith("scmd_ohya2005: FAIL\n")


def test_run_morphology_ohnuki_uses_sgd_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_lmdb(
        tmp_path / runners.OHNUKI_SOURCE_ROOT, [_morphology_record(g) for g in GENES]
    )
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C", "YBR085W"})
    monkeypatch.setattr(runners, "OHNUKI_EXPECTED_COUNT", 3)
    monkeypatch.setattr(runners, "OHNUKI_EXPECTED_REPLICATE_RECORDS", 0)

    # genome-reference rows are reported, never gated (owner, 2026-10-12)
    assert runners.run_morphology_ohnuki(str(tmp_path)) is True
    assert sgd_calls == [str(tmp_path)]
    report = _read_report(tmp_path / runners.OHNUKI_REPORT_ROOT)
    assert report["dataset_name"] == "scmd_ohnuki2018"
    assert _names(report) == MORPHOLOGY_NAMES + ["gene_containment_sgd"]
    expected = runners._l4_rnaseq_gene_containment({"YAL001C", "YBR085W"}, set(GENES))
    assert _result(report, "gene_containment_sgd") == expected.model_dump(mode="json")
    assert _result(report, "gene_containment_sgd")["passed"] is False
    assert _result(report, "gene_containment_sgd")["finding_class"] == "report"
    assert [r["passed"] for r in report["results"][:-1]] == [True] * 9


def test_run_ohnuki_morphology_adds_ohya_containment_only_when_ohya_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runners, "OHNUKI2022_EXPECTED_COUNT", 2)
    monkeypatch.setattr(runners, "OHNUKI2022_EXPECTED_INCOMPLETE", 0)
    monkeypatch.setattr(runners, "OHNUKI2022_EXPECTED_REPLICATE_RECORDS", 0)
    _write_lmdb(
        tmp_path / runners.OHNUKI2022_SOURCE_ROOT,
        [_morphology_record(g) for g in ["YAL001C", "YDR001C"]],
    )
    assert runners.run_ohnuki_morphology(str(tmp_path)) is True
    without = _read_report(tmp_path / runners.OHNUKI2022_REPORT_ROOT)
    assert without["dataset_name"] == "scmd_ohnuki2022"
    assert _names(without) == MORPHOLOGY_NAMES

    _write_lmdb(
        tmp_path / runners.OHYA_SOURCE_ROOT, [_morphology_record(g) for g in GENES]
    )
    # genome-reference rows are reported, never gated (owner, 2026-10-12)
    assert runners.run_ohnuki_morphology(str(tmp_path)) is True
    with_ohya = _read_report(tmp_path / runners.OHNUKI2022_REPORT_ROOT)
    assert _names(with_ohya) == MORPHOLOGY_NAMES + ["gene_containment_scmd_ohnuki2022"]
    l4 = _result(with_ohya, "gene_containment_scmd_ohnuki2022")
    assert l4["passed"] is False
    assert l4["finding_class"] == "report"
    assert l4["details"]["n_other"] == 2
    assert l4["details"]["n_in_ohya"] == 1
    assert l4["details"]["overlap"] == 0.5
    assert l4["details"]["missing_examples"] == ["YDR001C"]
    # the dataset's own name is passed as other_name, so it reads as the gene owner
    assert l4["message"] == (
        "0.500 of scmd_ohnuki2022's 2 deletion genes are in Ohya (>= 0.9)"
    )


def test_run_visual_score_count_oracle_is_the_record_count_and_labels_l4_as_ohya(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding: ``run_visual_score`` (and the metabolite/protein runners) pass
    ``other_name="scmd_ohya2005"`` with the DATASET's own genes, so the L4 row is named
    ``gene_containment_scmd_ohya2005`` and its message reads "of scmd_ohya2005's N
    deletion genes are in Ohya" although the N genes are the visual-score dataset's.
    The count oracle is the registry's ``expected_count`` (2026.11.24; it used to be
    ``len(records)``, which could never fail), so an oracle one off fails the gate.
    """
    monkeypatch.setattr(
        runners, "VISUAL_SCORE_DATASETS", {"vis": _spec("vis", expected_count=4)}
    )
    _write_lmdb(_root(tmp_path, "vis"), [_visual_record(g) for g in GENES])
    assert runners.run_visual_score(str(tmp_path)) is False
    assert _result(_read_report(_root(tmp_path, "vis")), "count")["details"] == {
        "observed": 3,
        "expected": 4,
    }
    monkeypatch.setattr(
        runners, "VISUAL_SCORE_DATASETS", {"vis": _spec("vis", expected_count=3)}
    )
    assert runners.run_visual_score(str(tmp_path)) is True
    without = _read_report(_root(tmp_path, "vis"))
    assert _names(without) == [
        "structural",
        "count",
        "orf_uniqueness",
        "value_fidelity",
        "reference_zero",
        "target_product_set",
    ]
    assert _result(without, "count")["details"] == {"observed": 3, "expected": 3}

    _write_lmdb(
        tmp_path / runners.OHYA_SOURCE_ROOT, [_morphology_record(g) for g in GENES[:2]]
    )
    # genome-reference rows are reported, never gated (owner, 2026-10-12)
    assert runners.run_visual_score(str(tmp_path)) is True
    with_ohya = _read_report(_root(tmp_path, "vis"))
    l4 = _result(with_ohya, "gene_containment_scmd_ohya2005")
    assert (l4["passed"], l4["finding_class"]) == (False, "report")
    assert l4["message"] == (
        "0.667 of scmd_ohya2005's 3 deletion genes are in Ohya (>= 0.9)"
    )
    assert l4["details"]["missing_examples"] == ["YJR155W"]


def test_run_metabolite_forwards_spec_flags_and_writes_every_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    absolute = [_metabolite_record(g, 1.5, 1.0) for g in GENES]
    centered = [_metabolite_record(g, 0.3, 0.0) for g in GENES[:2]]
    _write_lmdb(_root(tmp_path, "meta_abs"), absolute)
    _write_lmdb(_root(tmp_path, "meta_ctr"), centered)
    monkeypatch.setattr(
        runners,
        "METABOLITE_DATASETS",
        {
            "meta_abs": _spec("meta_abs", expected_count=99, reference_centered=False),
            "meta_ctr": _spec("meta_ctr"),
        },
    )
    assert runners.run_metabolite(str(tmp_path)) is False

    abs_report = _read_report(_root(tmp_path, "meta_abs"))
    assert _names(abs_report) == [
        "structural",
        "count",
        "genotype_uniqueness",
        "value_fidelity",
        "se_nonnegative",
        "reference_finite",
        "measurement_type_consistent",
    ]
    assert _result(abs_report, "count")["details"] == {"observed": 3, "expected": 99}
    assert _result(abs_report, "reference_finite")["passed"] is True

    ctr_report = _read_report(
        _root(tmp_path, "meta_ctr")
    )  # written despite meta_abs failing
    assert _names(ctr_report)[5] == "reference_zero"
    assert _result(ctr_report, "count")["details"] == {"observed": 2, "expected": 2}
    assert all(r["passed"] for r in ctr_report["results"])

    # with Ohya built, every metabolite report gains the Ohya containment row last
    _write_lmdb(tmp_path / runners.OHYA_SOURCE_ROOT, [_morphology_record("YAL001C")])
    assert runners.run_metabolite(str(tmp_path)) is False
    ctr_l4 = _result(
        _read_report(_root(tmp_path, "meta_ctr")), "gene_containment_scmd_ohya2005"
    )
    assert ctr_l4["level"] == 4
    assert ctr_l4["passed"] is False
    assert ctr_l4["message"] == (
        "0.500 of scmd_ohya2005's 2 deletion genes are in Ohya (>= 0.9)"
    )
    assert ctr_l4["details"]["missing_examples"] == ["YBR085W"]
    assert _names(_read_report(_root(tmp_path, "meta_abs")))[-1] == (
        "gene_containment_scmd_ohya2005"
    )


def test_a_verify_build_module_spec_is_handed_to_that_modules_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``verify_build_module`` entry is verified by that module's ``verify_build``.

    Both family runners call it with the store root and the data root, write the report
    it returns into the store's ``preprocess/`` and fold its verdict into the result;
    the store itself is never read by the runner (none is built here).
    """
    from torchcell.datasets.scerevisiae import yu2021

    calls: list[tuple[str, str]] = []

    def gate(dataset_root: str, *, data_root: str | None = None) -> VerificationReport:
        assert data_root is not None
        calls.append((dataset_root, data_root))
        report = VerificationReport(dataset_name="wt", provenance=PROV)
        report.add(l1_count(2, 3))
        return report

    monkeypatch.setattr(yu2021, "verify_build", gate)
    for name in ("wt_protein", "wt_metabolite"):
        (tmp_path / "data/torchcell" / name / "preprocess").mkdir(parents=True)
    monkeypatch.setattr(
        runners,
        "PROTEIN_DATASETS",
        {"wt_protein": {**_spec("wt_protein"), "verify_build_module": yu2021.__name__}},
    )
    monkeypatch.setattr(
        runners,
        "METABOLITE_DATASETS",
        {
            "wt_metabolite": {
                **_spec("wt_metabolite"),
                "verify_build_module": yu2021.__name__,
            }
        },
    )
    assert runners.run_protein(str(tmp_path)) is False
    assert runners.run_metabolite(str(tmp_path)) is False
    assert calls == [
        (str(tmp_path / "data/torchcell/wt_protein"), str(tmp_path)),
        (str(tmp_path / "data/torchcell/wt_metabolite"), str(tmp_path)),
    ]
    for name in ("wt_protein", "wt_metabolite"):
        written = _read_report(_root(tmp_path, name))
        assert [r["name"] for r in written["results"]] == ["count"]
        assert written["results"][0]["details"] == {"observed": 2, "expected": 3}


def test_run_protein_hands_a_natural_isolate_spec_to_its_loader_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``natural_isolates`` entry is verified by ``muenzner2024.verify_build``.

    The runner calls it with the store root and the data root, writes the report it
    returns into that store's ``preprocess/``, and folds its pass/fail into the result.
    """
    from torchcell.datasets.scerevisiae import muenzner2024

    calls: list[tuple[str, str]] = []

    def gate(dataset_root: str, *, data_root: str | None = None) -> VerificationReport:
        assert data_root is not None
        calls.append((dataset_root, data_root))
        report = VerificationReport(dataset_name="iso", provenance=PROV)
        report.add(l1_count(2, 3))
        return report

    monkeypatch.setattr(muenzner2024, "verify_build", gate)
    monkeypatch.setattr(
        runners,
        "PROTEIN_DATASETS",
        {"iso": {**_spec("iso", expected_count=3), "natural_isolates": True}},
    )
    (tmp_path / "data/torchcell/iso/preprocess").mkdir(parents=True)
    assert runners.run_protein(str(tmp_path)) is False
    assert calls == [(str(tmp_path / "data/torchcell/iso"), str(tmp_path))]
    written = _read_report(_root(tmp_path, "iso"))
    assert written["dataset_name"] == "iso"
    assert [r["name"] for r in written["results"]] == ["count"]
    assert written["results"][0]["details"] == {"observed": 2, "expected": 3}


def test_run_protein_forwards_allow_duplicate_orfs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    duplicates = [_protein_record("YAL001C", 8.0), _protein_record("YAL001C", 8.5)]
    _write_lmdb(_root(tmp_path, "prot_dup"), duplicates)
    _write_lmdb(_root(tmp_path, "prot_strict"), duplicates)
    monkeypatch.setattr(
        runners,
        "PROTEIN_DATASETS",
        {
            "prot_dup": _spec("prot_dup", expected_count=2, allow_duplicate_orfs=True),
            "prot_strict": _spec("prot_strict", expected_count=2),
        },
    )
    assert runners.run_protein(str(tmp_path)) is False
    relaxed = _result(_read_report(_root(tmp_path, "prot_dup")), "orf_uniqueness")
    assert relaxed["passed"] is True
    assert relaxed["message"] == "1 ORFs, 1 with multiple strains (expected)"
    strict = _result(_read_report(_root(tmp_path, "prot_strict")), "orf_uniqueness")
    assert strict["passed"] is False
    assert strict["message"] == "1 ORFs appear in multiple records"
    assert strict["details"] == {"n_orfs": 1, "n_duplicated": 1}
    assert _names(_read_report(_root(tmp_path, "prot_dup"))) == [
        "structural",
        "count",
        "orf_uniqueness",
        "value_fidelity",
        "se_nonnegative",
        "reference_finite",
        "measurement_type_consistent",
        "replicate_id_names_one_replicate",
    ]

    # with Ohya built, the one knocked-out ORF is fully contained: the row passes
    _write_lmdb(tmp_path / runners.OHYA_SOURCE_ROOT, [_morphology_record("YAL001C")])
    assert runners.run_protein(str(tmp_path)) is False  # prot_strict still fails
    dup_l4 = _result(
        _read_report(_root(tmp_path, "prot_dup")), "gene_containment_scmd_ohya2005"
    )
    assert dup_l4["passed"] is True
    assert dup_l4["details"] == {
        "n_other": 1,
        "n_in_ohya": 1,
        "overlap": 1.0,
        "missing_examples": [],
    }


def test_run_rnaseq_appends_sgd_containment_after_the_family_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    genes = ["YAL001C", "YBR001W", "YCR001W"]
    _write_lmdb(
        _root(tmp_path, "rna"),
        [_rnaseq_record("AAA", genes), _rnaseq_record("BBB", genes[:2])],
    )
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C", "YBR001W"})
    monkeypatch.setattr(
        runners, "RNASEQ_DATASETS", {"rna": _spec("rna", expected_count=2)}
    )

    # genome-reference rows are reported, never gated (owner, 2026-10-12)
    assert runners.run_rnaseq(str(tmp_path)) is True
    assert sgd_calls == [str(tmp_path)]
    report = _read_report(_root(tmp_path, "rna"))
    assert _names(report) == [
        "structural",
        "count",
        "strain_uniqueness",
        "tpm_value_fidelity",
        "count_value_fidelity",
        "measurement_type_consistent",
        "reference_finite",
        "gene_containment_sgd",
    ]
    l4 = _result(report, "gene_containment_sgd")
    assert l4["passed"] is False
    assert l4["finding_class"] == "report"
    assert l4["details"]["n_measured"] == 3
    assert l4["details"]["n_in_sgd"] == 2
    assert l4["details"]["missing_examples"] == ["YCR001W"]
    assert [r["passed"] for r in report["results"][:-1]] == [True] * 7


def test_run_environment_response_dispatches_eager_and_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = [_env_record(g, v) for g, v in zip(GENES, [-1.2, 0.8, -0.3])]
    _write_lmdb(_root(tmp_path, "env_eager"), records)
    _write_lmdb(_root(tmp_path, "env_stream"), records)
    sgd_calls = _stub_sgd(monkeypatch, set(GENES))
    genome_calls = _stub_genome(monkeypatch)
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {
            "env_eager": _spec(
                "env_eager", expected_count=3, background_genes=frozenset()
            ),
            "env_stream": _spec("env_stream", expected_count=3, stream=True),
        },
    )
    assert runners.run_environment_response(str(tmp_path)) is True
    assert sgd_calls == [str(tmp_path)]
    assert genome_calls == [str(tmp_path)]
    expected_names = [
        "structural",
        "count",
        "pair_uniqueness",
        "value_fidelity",
        "se_nonnegative",
        "interval_orientation",
        "measurement_type_consistent",
        "reference_zero",
        "environment_perturbed",
        "provenance_gaps",
        "canonical_gene_names",
        "uncertainty_sanity",
        "compound_identity",
        "media_compound_identity",
        "media_membership",
        "gene_containment_sgd",
        "current_genome_genes",
    ]
    for name in ("env_eager", "env_stream"):
        report = _read_report(_root(tmp_path, name))
        assert report["dataset_name"] == name
        assert _names(report) == expected_names
        assert _result(report, "count")["details"] == {"observed": 3, "expected": 3}
        assert _result(report, "gene_containment_sgd")["details"]["overlap"] == 1.0
        assert _result(report, "canonical_gene_names")["message"] == (
            "3 systematic names, one canonical spelling each, each current in the genome"
        )
        assert all(r["passed"] for r in report["results"])


def _absolute_env_record(gene: str, value: float, *, stressed: bool) -> Record:
    """A growth-rate record whose reference states its own rate (an ABSOLUTE readout)."""

    def phenotype(v: float) -> EnvironmentResponsePhenotype:
        return EnvironmentResponsePhenotype(
            measurement_type=MeasurementType.growth_rate,
            environment_response=v,
            units="1/h",
        )

    env = Environment(
        media=YP_GALACTOSE,
        temperature=Temperature(value=30),
        perturbations=[
            SmallMoleculePerturbation(
                compound=Compound(name="hydroquinone", inchikey=HYDROQUINONE),
                concentration=Concentration(basis=DoseBasis.IC30),
            )
        ]
        if stressed
        else [],
    )
    experiment = EnvironmentResponseExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=phenotype(value),
    )
    reference = EnvironmentResponseExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype(0.45 if not stressed else 0.18),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


@pytest.mark.parametrize("stream", [False, True], ids=["eager", "streaming"])
def test_an_entry_declares_an_absolute_readout_and_its_base_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """``reference_centered: False`` runs the absolute reference rule and
    ``expected_unperturbed`` is the declared count of base-condition records; an entry
    that omits them is held to the relative rule, which a nonzero reference fails.
    """
    records = [
        _absolute_env_record(GENES[0], 0.44, stressed=False),
        _absolute_env_record(GENES[1], 0.17, stressed=True),
        _absolute_env_record(GENES[2], 0.16, stressed=True),
    ]
    _write_lmdb(_root(tmp_path, "env_abs"), records)
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    extra: dict[str, Any] = {"stream": True} if stream else {}
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {
            "env_abs": _spec(
                "env_abs",
                expected_count=3,
                reference_centered=False,
                expected_unperturbed=1,
                **extra,
            )
        },
    )
    report = runners.verify_environment_response_entry("env_abs", str(tmp_path))
    by_name = {r.name: r for r in report.results}
    assert by_name["reference_zero"].details["rule"] == "absolute_reference"
    assert by_name["reference_zero"].passed
    assert by_name["environment_perturbed"].details["expected_unperturbed"] == 1
    assert by_name["environment_perturbed"].passed
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {"env_abs": _spec("env_abs", expected_count=3, **extra)},
    )
    relative = runners.verify_environment_response_entry("env_abs", str(tmp_path))
    by_name = {r.name: r for r in relative.results}
    assert by_name["reference_zero"].details["rule"] == "numeric_zero"
    assert not by_name["reference_zero"].passed
    assert not by_name["environment_perturbed"].passed


def _gapped_reference_record(gene: str, value: float) -> Record:
    """An absolute record whose reference states no value, with the typed gap."""
    record = _absolute_env_record(gene, value, stressed=True)
    reference = EnvironmentResponseExperimentReference.model_validate(
        record["reference"]
    )
    gapped = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.growth_rate,
        environment_response=None,
        units="1/h",
        provenance_gaps=[
            ProvenanceGap(
                field="environment_response",
                reason=ProvenanceGapReason.not_reported_by_primary,
            )
        ],
    )
    record["reference"] = reference.model_copy(
        update={"phenotype_reference": gapped}
    ).model_dump()
    return record


def test_an_entry_declares_how_many_references_carry_a_gapped_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``expected_gapped_reference`` reaches the absolute reference rule (Kofoed 2015:
    a scrapate record has no control), and an entry that omits it declares 0.
    """
    records = [
        _absolute_env_record(GENES[0], 0.44, stressed=False),
        _absolute_env_record(GENES[1], 0.17, stressed=True),
        _gapped_reference_record(GENES[2], 0.16),
    ]
    _write_lmdb(_root(tmp_path, "env_gap"), records)
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    common: dict[str, Any] = {
        "expected_count": 3,
        "reference_centered": False,
        "expected_unperturbed": 1,
    }
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {"env_gap": _spec("env_gap", expected_gapped_reference=1, **common)},
    )
    report = runners.verify_environment_response_entry("env_gap", str(tmp_path))
    assert report.passed
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {"env_gap": _spec("env_gap", **common)},
    )
    undeclared = runners.verify_environment_response_entry("env_gap", str(tmp_path))
    by_name = {r.name: r for r in undeclared.results}
    assert not by_name["reference_zero"].passed
    assert [r.name for r in undeclared.results if not r.passed] == ["reference_zero"]


def _assay_morphology_record(gene: str, fraction: float) -> Record:
    """One P-body record: a deletion, its fraction and the wild-type reference."""

    def phenotype(value: float, n: int) -> MorphologyPhenotype:
        return MorphologyPhenotype(
            assay="kofoed2015_lsm1_gfp_pbody",
            morphology={"Percent of cells with P-bodies": value},
            n_samples=n,
            sample_unit=SampleUnit.cell,
        )

    env = Environment(media=SC, temperature=Temperature(value=37))
    experiment = MorphologyExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=phenotype(fraction, 100),
    )
    reference = MorphologyExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype(0.2, 300),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def test_run_morphology_assay_gates_the_count_and_the_assay_vocabulary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The family reads each store, verifies it against the assay its records name with
    the host's gene universe, writes the report, and fails on a count one off.
    """
    records = [_assay_morphology_record(g, v) for g, v in zip(GENES, [0.3, 0.5, 0.9])]
    _write_lmdb(_root(tmp_path, "pbody"), records)
    sgd_calls = _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    features = frozenset({"Percent of cells with P-bodies"})
    monkeypatch.setattr(
        runners,
        "MORPHOLOGY_ASSAY_DATASETS",
        {"pbody": _spec("pbody", expected_count=3, required_features=features)},
    )
    assert runners.run_morphology_assay(str(tmp_path)) is True
    assert sgd_calls == [str(tmp_path)]
    report = _read_report(_root(tmp_path, "pbody"))
    assert report["dataset_name"] == "pbody"
    assert _result(report, "count")["details"] == {"observed": 3, "expected": 3}
    assert _result(report, "assay_coverage")["passed"]
    assert _result(report, "gene_containment_sgd")["details"]["overlap"] == 1.0
    assert all(r["passed"] for r in report["results"])
    monkeypatch.setattr(
        runners,
        "MORPHOLOGY_ASSAY_DATASETS",
        {"pbody": _spec("pbody", expected_count=4, required_features=features)},
    )
    assert runners.run_morphology_assay(str(tmp_path)) is False
    assert _result(_read_report(_root(tmp_path, "pbody")), "count")["details"] == {
        "observed": 3,
        "expected": 4,
    }


@pytest.mark.parametrize("stream", [False, True], ids=["eager", "streaming"])
def test_an_absolute_entry_declares_its_gapped_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """``expected_gapped_reference`` reaches the absolute rule as an oracle (#927).

    Two of three references carry no value and a typed gap on
    ``environment_response`` (Mukherjee 2021's control strain, whose absolute value the
    release does not summarize). Declaring 2 passes; omitting the declaration fails,
    so a gapped reference is never waved through.
    """
    records = [
        _absolute_env_record(GENES[0], 0.44, stressed=True),
        _absolute_env_record(GENES[1], 0.17, stressed=True),
        _absolute_env_record(GENES[2], 0.16, stressed=True),
    ]
    for record in records[:2]:
        reference = record["reference"]["phenotype_reference"]
        reference["environment_response"] = None
        reference["provenance_gaps"] = [
            {"field": "environment_response", "reason": "not_reported_by_primary"}
        ]
    _write_lmdb(_root(tmp_path, "env_gap"), records)
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    extra: dict[str, Any] = {"stream": True} if stream else {}
    for declared, passes in ((2, True), (None, False)):
        spec = _spec("env_gap", expected_count=3, reference_centered=False, **extra)
        if declared is not None:
            spec["expected_gapped_reference"] = declared
        monkeypatch.setattr(runners, "ENVIRONMENT_RESPONSE_DATASETS", {"env_gap": spec})
        report = runners.verify_environment_response_entry("env_gap", str(tmp_path))
        row = {r.name: r for r in report.results}["reference_zero"]
        assert row.details["n_gapped_reference"] == 2
        assert row.details["expected_gapped_reference"] == (declared or 0)
        assert row.passed is passes


def _bacterial_env_record(locus: str, value: float) -> Record:
    """One KT2440 environment-response record: a locus-tag deletion under an inhibitor."""
    phenotype = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.log2_ratio,
        environment_response=value,
        units="log2(treatment/control)",
    )
    env = Environment(
        media=M9_NREL_CARRUTHERS2025,
        temperature=Temperature(value=30),
        perturbations=[
            SmallMoleculePerturbation(
                compound=Compound(name="hydroquinone", inchikey=HYDROQUINONE),
                concentration=Concentration(basis=DoseBasis.IC30),
            )
        ],
    )
    return {
        "experiment": EnvironmentResponseExperiment(
            dataset_name="env_bacterial",
            genotype=Genotype(
                perturbations=[
                    DeletionStrainPerturbation(
                        systematic_gene_name=locus,
                        perturbed_gene_name=locus,
                        gene_namespace=KT2440_NAMESPACE,
                    )
                ]
            ),
            environment=env,
            phenotype=phenotype,
        ).model_dump(),
        "reference": EnvironmentResponseExperimentReference(
            dataset_name="env_bacterial",
            genome_reference=KT2440_REFERENCE_MODEL,
            environment_reference=env.model_copy(),
            phenotype_reference=EnvironmentResponsePhenotype(
                measurement_type=MeasurementType.log2_ratio,
                environment_response=0.0,
                units="log2(treatment/control)",
            ),
        ).model_dump(),
    }


KT2440_LOCI = ["PP_0001", "PP_0002", "PP_0003"]


def _stub_genome_for_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[Any, str]]:
    """Record the (assembly set, data root) every resolver was built from.

    The recording genome fakes subclass the real classes and record kwargs only, so
    their ``resolve_gene_name`` is the real method over no index; what this test needs
    is a resolver, plus proof that the one each dataset got was built from ITS OWN
    reference. ``_genome_for_reference`` has its own tests for the selection itself.
    """
    seen: list[tuple[Any, str]] = []

    def fake(reference: Any, data_root: str) -> _FakeGenome:
        seen.append((reference.get("assembly_set"), data_root))
        return _FakeGenome()

    monkeypatch.setattr(runners, "_genome_for_reference", fake)
    return seen


def test_run_environment_response_selects_the_universe_and_resolver_per_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bacterial dataset gets the KT2440 locus universe, the KT2440 genome and a
    containment row that names KT2440; the yeast dataset beside it still gets S288C.

    Before this, every registered dataset was handed ``_sgd_gene_set`` and the S288C
    resolver, so these three ``PP_`` tags would have been off the universe and off the
    genome: containment 0.000 and three off-genome records, all for the wrong reason.
    """
    _write_lmdb(
        _root(tmp_path, "env_yeast"),
        [_env_record(g, v) for g, v in zip(GENES, [-1.2, 0.8, -0.3])],
    )
    _write_lmdb(
        _root(tmp_path, "env_bact"),
        [_bacterial_env_record(t, v) for t, v in zip(KT2440_LOCI, [-1.0, 0.5, -0.2])],
    )
    sgd_calls = _stub_sgd(monkeypatch, set(GENES))
    bacterial = _stub_bacterial_universe(monkeypatch, set(KT2440_LOCI))
    resolvers = _stub_genome_for_reference(monkeypatch)
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {
            "env_yeast": _spec("env_yeast", expected_count=3),
            "env_bact": _spec("env_bact", expected_count=3),
        },
    )
    assert runners.run_environment_response(str(tmp_path)) is True
    assert (sgd_calls, bacterial) == ([str(tmp_path)], [PPUTIDA_KT2440])
    assert resolvers == [
        (SGD_S288C_R64, str(tmp_path)),
        (PPUTIDA_KT2440, str(tmp_path)),
    ]
    yeast = _result(_read_report(_root(tmp_path, "env_yeast")), "gene_containment_sgd")
    assert yeast["message"] == (
        "1.000 of 3 measured genes are S288C reference genes (>= 0.9)"
    )
    bact = _result(_read_report(_root(tmp_path, "env_bact")), "gene_containment_sgd")
    assert bact["message"] == (
        "1.000 of 3 measured genes are pputida_KT2440_ASM756v2 locus genes (>= 0.9)"
    )
    assert (
        _result(_read_report(_root(tmp_path, "env_bact")), "current_genome_genes")[
            "passed"
        ]
        is True
    )


def test_run_environment_response_reads_a_streamed_datasets_host_from_one_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The streaming branch cannot walk the records twice, so it peeks the first one."""
    _write_lmdb(
        _root(tmp_path, "env_bact"),
        [_bacterial_env_record(t, v) for t, v in zip(KT2440_LOCI, [-1.0, 0.5, -0.2])],
    )
    sgd_calls = _stub_sgd(monkeypatch, set(GENES))
    bacterial = _stub_bacterial_universe(monkeypatch, set(KT2440_LOCI))
    resolvers = _stub_genome_for_reference(monkeypatch)
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {"env_bact": _spec("env_bact", expected_count=3, stream=True)},
    )
    assert runners.run_environment_response(str(tmp_path)) is True
    assert (sgd_calls, bacterial) == ([], [PPUTIDA_KT2440])
    assert resolvers == [(PPUTIDA_KT2440, str(tmp_path))]
    assert _result(_read_report(_root(tmp_path, "env_bact")), "gene_containment_sgd")[
        "message"
    ] == ("1.000 of 3 measured genes are pputida_KT2440_ASM756v2 locus genes (>= 0.9)")


def test_first_genome_reference_refuses_an_empty_store(tmp_path: Path) -> None:
    """A store with no records names no host, and the runner says so."""
    _write_lmdb(_root(tmp_path, "env_empty"), [])
    with pytest.raises(
        ValueError, match="holds no records, so its host cannot be read"
    ):
        runners._first_genome_reference(str(_root(tmp_path, "env_empty")))


def test_host_for_dataset_refuses_two_assembly_sets_in_one_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One resolver cannot serve two hosts, so a mixed-pin dataset is refused."""
    _stub_bacterial_universe(monkeypatch, {"b0001"})
    _stub_genome_for_reference(monkeypatch)
    with pytest.raises(ValueError, match="one resolver cannot serve two hosts"):
        runners._host_for_dataset(
            "mixed",
            (ECOLI_K12_BW25113, ECOLI_K12_MG1655),
            MG1655_REFERENCE,
            "/root",
            {},
        )


def test_gene_universe_label_names_the_host_it_was_built_from() -> None:
    """The containment row's claim: S288C for a yeast universe, the pins for a bacterial."""
    assert runners._gene_universe_label((SGD_S288C_R64,)) == "S288C reference"
    assert runners._gene_universe_label((PPUTIDA_KT2440,)) == (
        "pputida_KT2440_ASM756v2 locus"
    )
    assert runners._gene_universe_label((ECOLI_K12_BW25113, ECOLI_K12_MG1655)) == (
        "ecoli_K12_BW25113_ASM75055v1 / ecoli_K12_MG1655_ASM584v2 locus"
    )


def test_run_environment_response_streaming_spec_requires_an_expected_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding: the eager branch defaults ``expected_count`` to ``len(records)``; the
    streaming branch indexes ``spec["expected_count"]`` and raises before opening the
    store, so the two branches accept different registry specs.
    """
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_RESPONSE_DATASETS",
        {"env_stream": _spec("env_stream", stream=True)},
    )
    with pytest.raises(KeyError, match="expected_count"):
        runners.run_environment_response(str(tmp_path))


def test_run_fitness_forwards_the_rnaseq_containment_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_lmdb(
        _root(tmp_path, "fit"),
        [_fitness_record(g, f) for g, f in zip(GENES, [0.8, 1.05, 0.3])],
    )
    _stub_sgd(monkeypatch, {"YAL001C", "YBR085W"})
    genome_calls = _stub_genome(monkeypatch)
    monkeypatch.setattr(
        runners, "FITNESS_DATASETS", {"fit": _spec("fit", expected_count=3)}
    )

    # genome-reference rows are reported, never gated (owner, 2026-10-12)
    assert runners.run_fitness(str(tmp_path)) is True
    assert genome_calls == [str(tmp_path)]
    report = _read_report(_root(tmp_path, "fit"))
    assert _names(report)[-2:] == ["gene_containment_sgd", "current_genome_genes"]
    containment = _result(report, "gene_containment_sgd")
    assert containment["passed"] is False
    assert containment["finding_class"] == "report"
    assert containment["message"] == (
        "0.667 of 3 measured genes are S288C reference genes (>= 0.9)"
    )
    assert _result(report, "current_genome_genes")["details"]["missing_records"] == {
        "YJR155W": 1
    }
    assert [r["passed"] for r in report["results"][:-2]] == [True] * 12


def test_run_segregant_growth_wires_the_streaming_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    abs_root = _root(tmp_path, "seg")
    _write_lmdb(abs_root, [{"i": 0}, {"i": 1}])
    (abs_root / "preprocess").mkdir()
    (abs_root / "preprocess" / "gene_set.json").write_text(
        json.dumps(["YAL001C", "YBR001W"])
    )
    _stub_sgd(monkeypatch, {"YAL001C"})
    monkeypatch.setattr(
        "torchcell.sequence.genome.scerevisiae.SCerevisiaeGenome", _FakeGenome
    )
    resolve_calls: list[tuple[str, str, str | None]] = []

    def fake_resolve(
        assembly_set: str, filename: str, *, data_root: str | None = None
    ) -> str:
        resolve_calls.append((assembly_set, filename, data_root))
        return "/fake/idx.tsv"

    captured: dict[str, Any] = {}

    def fake_verify(records: Iterable[Record], **kwargs: Any) -> VerificationReport:
        captured.update(kwargs)
        captured["records"] = list(records)
        report = VerificationReport(
            dataset_name=kwargs["dataset_name"], provenance=kwargs["provenance"]
        )
        return report.add(
            LevelResult(
                level=Level.L1, name="count", passed=True, message="m", details={}
            )
        )

    monkeypatch.setattr(runners, "resolve", fake_resolve)
    monkeypatch.setattr(runners, "verify_segregant_growth_streaming", fake_verify)
    monkeypatch.setattr(
        runners,
        "SEGREGANT_GROWTH_DATASETS",
        {
            "seg": _spec(
                "seg",
                raw_mirror="torchcell-raw/bloomTest2019",
                assembly_index="idx.tsv",
                expected_count=5,
            )
        },
    )
    assert runners.run_segregant_growth(str(tmp_path)) is True
    assert resolve_calls == [(PETER2018_1011, "idx.tsv", str(tmp_path))]
    assert captured["records"] == [{"i": 0}, {"i": 1}]
    assert captured["dataset_name"] == "seg"
    assert captured["provenance"] is PROV
    assert captured["expected_count"] == 5
    assert captured["raw_dir"] == str(abs_root / "raw")
    assert captured["raw_mirror"] == str(tmp_path / "torchcell-raw" / "bloomTest2019")
    assert captured["assembly_index_path"] == "/fake/idx.tsv"
    assert captured["sgd_genes"] == {"YAL001C"}
    assert captured["gene_set"] == {"YAL001C", "YBR001W"}
    genome = captured["genome"]
    assert isinstance(genome, _FakeGenome)
    assert genome.kwargs == {
        "genome_root": str(tmp_path / "data" / "sgd" / "genome"),
        "go_root": str(tmp_path / "data" / "go"),
        "overwrite": False,
    }
    assert _names(_read_report(abs_root)) == ["count"]


def test_run_natural_isolate_response_wires_the_streaming_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner streams the store, builds the isolate genotypes over the release's
    isolates from the store's raw dir and preprocess cache, hands over the raw dir, raw
    mirror, library root, SGD universe and the spec's containment floor, and writes the
    report into the store's preprocess dir.
    """
    abs_root = _root(tmp_path, "iso")
    _write_lmdb(abs_root, [{"i": 0}, {"i": 1}])
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C"})
    releases: list[str] = []

    def fake_release(path: str, conditions: Any) -> Any:
        releases.append(path)
        return SimpleNamespace(index=["BBB", "AAA"])

    builders: list[tuple[Any, ...]] = []

    def fake_builder(*args: Any) -> str:
        builders.append(args)
        return f"genotypes:{len(builders)}"

    monkeypatch.setattr(
        "torchcell.datasets.scerevisiae.peter2018.read_release", fake_release
    )
    monkeypatch.setattr(
        "torchcell.sequence.natural_isolate.NaturalIsolateGenotypes", fake_builder
    )
    captured: dict[str, Any] = {}

    def fake_verify(records: Iterable[Record], **kwargs: Any) -> VerificationReport:
        captured.update(kwargs)
        captured["records"] = list(records)
        report = VerificationReport(
            dataset_name=kwargs["dataset_name"], provenance=kwargs["provenance"]
        )
        return report.add(
            LevelResult(
                level=Level.L1, name="count", passed=True, message="m", details={}
            )
        )

    monkeypatch.setattr(
        runners, "verify_natural_isolate_response_streaming", fake_verify
    )
    monkeypatch.setattr(
        runners,
        "NATURAL_ISOLATE_RESPONSE_DATASETS",
        {
            "iso": _spec(
                "iso",
                raw_mirror="torchcell-raw/peterTest2018",
                expected_count=7,
                min_s288c_containment=0.5,
            )
        },
    )
    assert runners.run_natural_isolate_response(str(tmp_path)) is True
    assert releases == [
        str(abs_root / "raw" / "phenoMatrix_35ConditionsNormalizedByYPD.tab.gz")
    ]
    assert builders == [
        (
            str(abs_root / "raw"),
            str(abs_root / "preprocess"),
            ["AAA", "BBB"],
            str(tmp_path),
        )
    ]
    assert captured["genotypes"] == "genotypes:1"
    assert sgd_calls == [str(tmp_path)]
    assert captured["records"] == [{"i": 0}, {"i": 1}]
    assert (captured["dataset_name"], captured["expected_count"]) == ("iso", 7)
    assert captured["provenance"] is PROV
    assert captured["raw_dir"] == str(abs_root / "raw")
    assert captured["raw_mirror"] == str(tmp_path / "torchcell-raw" / "peterTest2018")
    assert captured["library_root"] == str(tmp_path / "torchcell-library")
    assert captured["sgd_genes"] == {"YAL001C"}
    assert captured["min_s288c_containment"] == 0.5
    assert _names(_read_report(abs_root)) == ["count"]
    other = tmp_path / "elsewhere"
    _write_lmdb(other, [{"i": 9}])
    report = runners.verify_natural_isolate_dataset("iso", str(tmp_path), str(other))
    assert captured["records"] == [{"i": 9}]
    assert captured["raw_dir"] == str(other / "raw")
    assert report.passed is True


def test_run_pseudobulk_umi_count_wires_the_streaming_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner streams the store and hands over the raw dir, the library mirror, the
    genome, the SGD universe and the spec's floor; it writes the report into the store's
    preprocess dir, and the per-dataset entry point reads a store passed by path.
    """
    abs_root = _root(tmp_path, "pb")
    _write_lmdb(abs_root, [{"i": 0}, {"i": 1}])
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C"})
    genome_calls = _stub_genome(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_verify(records: Iterable[Record], **kwargs: Any) -> VerificationReport:
        captured.update(kwargs)
        captured["records"] = list(records)
        report = VerificationReport(
            dataset_name=kwargs["dataset_name"], provenance=kwargs["provenance"]
        )
        return report.add(
            LevelResult(
                level=Level.L1, name="count", passed=True, message="m", details={}
            )
        )

    monkeypatch.setattr(runners, "verify_pseudobulk_umi_count_streaming", fake_verify)
    monkeypatch.setattr(
        runners,
        "PSEUDOBULK_UMI_COUNT_DATASETS",
        {"pb": _spec("pb", expected_count=7, min_feature_containment=0.5)},
    )
    assert runners.run_pseudobulk_umi_count(str(tmp_path)) is True
    assert (sgd_calls, genome_calls) == ([str(tmp_path)], [str(tmp_path)])
    assert captured["records"] == [{"i": 0}, {"i": 1}]
    assert (captured["dataset_name"], captured["expected_count"]) == ("pb", 7)
    assert captured["provenance"] is PROV
    assert captured["raw_dir"] == str(abs_root / "raw")
    assert captured["library_root"] == str(tmp_path / "torchcell-library")
    assert isinstance(captured["genome"], _FakeGenome)
    assert captured["sgd_genes"] == {"YAL001C"}
    assert captured["min_feature_containment"] == 0.5
    assert _names(_read_report(abs_root)) == ["count"]
    other = tmp_path / "elsewhere"
    _write_lmdb(other, [{"i": 9}])
    report = runners.verify_pseudobulk_umi_count_dataset(
        "pb", str(tmp_path), str(other)
    )
    assert captured["records"] == [{"i": 9}]
    assert captured["raw_dir"] == str(other / "raw")
    assert report.passed is True


def test_run_full_length_single_cell_wires_the_streaming_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner streams the store and hands over the raw dir, the library mirror, the
    genome, the SGD universe and the spec's floor; it writes the report into the store's
    preprocess dir, and the per-dataset entry point reads a store passed by path.
    """
    abs_root = _root(tmp_path, "sc")
    _write_lmdb(abs_root, [{"i": 0}, {"i": 1}])
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C"})
    genome_calls = _stub_genome(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_verify(records: Iterable[Record], **kwargs: Any) -> VerificationReport:
        captured.update(kwargs)
        captured["records"] = list(records)
        report = VerificationReport(
            dataset_name=kwargs["dataset_name"], provenance=kwargs["provenance"]
        )
        return report.add(
            LevelResult(
                level=Level.L1, name="count", passed=True, message="m", details={}
            )
        )

    monkeypatch.setattr(
        runners, "verify_full_length_single_cell_streaming", fake_verify
    )
    monkeypatch.setattr(
        runners,
        "FULL_LENGTH_SINGLE_CELL_DATASETS",
        {"sc": _spec("sc", expected_count=3, min_feature_containment=0.25)},
    )
    assert runners.run_full_length_single_cell(str(tmp_path)) is True
    assert (sgd_calls, genome_calls) == ([str(tmp_path)], [str(tmp_path)])
    assert captured["records"] == [{"i": 0}, {"i": 1}]
    assert (captured["dataset_name"], captured["expected_count"]) == ("sc", 3)
    assert captured["provenance"] is PROV
    assert captured["raw_dir"] == str(abs_root / "raw")
    assert captured["library_root"] == str(tmp_path / "torchcell-library")
    assert isinstance(captured["genome"], _FakeGenome)
    assert captured["sgd_genes"] == {"YAL001C"}
    assert captured["min_feature_containment"] == 0.25
    assert _names(_read_report(abs_root)) == ["count"]
    other = tmp_path / "elsewhere"
    _write_lmdb(other, [{"i": 9}])
    report = runners.verify_full_length_single_cell_dataset(
        "sc", str(tmp_path), str(other)
    )
    assert captured["records"] == [{"i": 9}]
    assert captured["raw_dir"] == str(other / "raw")
    assert report.passed is True


def test_run_single_cell_umi_count_wires_the_streaming_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner streams the store and hands over the raw dir, the library mirror and
    the SGD name set, and constructs no genome (the family stores released names); it
    writes the report into the store's preprocess dir, and the per-dataset entry point
    reads a store passed by path.
    """
    abs_root = _root(tmp_path, "sc")
    _write_lmdb(abs_root, [{"i": 0}, {"i": 1}])
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C"})
    genome_calls = _stub_genome(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_verify(records: Iterable[Record], **kwargs: Any) -> VerificationReport:
        captured.update(kwargs)
        captured["records"] = list(records)
        report = VerificationReport(
            dataset_name=kwargs["dataset_name"], provenance=kwargs["provenance"]
        )
        return report.add(
            LevelResult(
                level=Level.L1, name="count", passed=True, message="m", details={}
            )
        )

    monkeypatch.setattr(runners, "verify_single_cell_umi_count_streaming", fake_verify)
    monkeypatch.setattr(
        runners, "SINGLE_CELL_UMI_COUNT_DATASETS", {"sc": _spec("sc", expected_count=7)}
    )
    assert runners.run_single_cell_umi_count(str(tmp_path)) is True
    assert (sgd_calls, genome_calls) == ([str(tmp_path)], [])
    assert captured["records"] == [{"i": 0}, {"i": 1}]
    assert (captured["dataset_name"], captured["expected_count"]) == ("sc", 7)
    assert captured["provenance"] is PROV
    assert captured["raw_dir"] == str(abs_root / "raw")
    assert captured["library_root"] == str(tmp_path / "torchcell-library")
    assert captured["sgd_genes"] == {"YAL001C"}
    assert set(captured) == {
        "records",
        "dataset_name",
        "provenance",
        "expected_count",
        "raw_dir",
        "library_root",
        "sgd_genes",
    }
    assert _names(_read_report(abs_root)) == ["count"]
    other = tmp_path / "elsewhere"
    _write_lmdb(other, [{"i": 9}])
    report = runners.verify_single_cell_umi_count_dataset(
        "sc", str(tmp_path), str(other)
    )
    assert captured["records"] == [{"i": 9}]
    assert captured["raw_dir"] == str(other / "raw")
    assert report.passed is True


def test_run_dropseq_expression_wires_the_streaming_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner streams the store and hands over the raw dir, the library mirror, the
    SGD universe and the spec's floor (no genome: the family resolves no name); it
    writes the report into the store's preprocess dir, and the per-dataset entry point
    reads a store passed by path.
    """
    abs_root = _root(tmp_path, "ds")
    _write_lmdb(abs_root, [{"i": 0}, {"i": 1}])
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C"})
    genome_calls = _stub_genome(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_verify(records: Iterable[Record], **kwargs: Any) -> VerificationReport:
        captured.update(kwargs)
        captured["records"] = list(records)
        report = VerificationReport(
            dataset_name=kwargs["dataset_name"], provenance=kwargs["provenance"]
        )
        return report.add(
            LevelResult(
                level=Level.L1, name="count", passed=True, message="m", details={}
            )
        )

    monkeypatch.setattr(runners, "verify_dropseq_expression_streaming", fake_verify)
    monkeypatch.setattr(
        runners,
        "DROPSEQ_EXPRESSION_DATASETS",
        {"ds": _spec("ds", expected_count=7, min_feature_containment=0.5)},
    )
    assert runners.run_dropseq_expression(str(tmp_path)) is True
    assert (sgd_calls, genome_calls) == ([str(tmp_path)], [])
    assert captured["records"] == [{"i": 0}, {"i": 1}]
    assert (captured["dataset_name"], captured["expected_count"]) == ("ds", 7)
    assert captured["provenance"] is PROV
    assert captured["raw_dir"] == str(abs_root / "raw")
    assert captured["library_root"] == str(tmp_path / "torchcell-library")
    assert captured["sgd_genes"] == {"YAL001C"}
    assert captured["min_feature_containment"] == 0.5
    assert "genome" not in captured
    assert _names(_read_report(abs_root)) == ["count"]
    other = tmp_path / "elsewhere"
    _write_lmdb(other, [{"i": 9}])
    report = runners.verify_dropseq_expression_dataset("ds", str(tmp_path), str(other))
    assert captured["records"] == [{"i": 9}]
    assert captured["raw_dir"] == str(other / "raw")
    assert report.passed is True


def test_run_splitseq_expression_wires_the_streaming_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner streams the store and hands over the raw dir, the library mirror, the
    SGD universe and the spec's floor (no genome: the family resolves no name); it
    writes the report into the store's preprocess dir, and the per-dataset entry point
    reads a store passed by path.
    """
    abs_root = _root(tmp_path, "ds")
    _write_lmdb(abs_root, [{"i": 0}, {"i": 1}])
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C"})
    genome_calls = _stub_genome(monkeypatch)
    captured: dict[str, Any] = {}

    def fake_verify(records: Iterable[Record], **kwargs: Any) -> VerificationReport:
        captured.update(kwargs)
        captured["records"] = list(records)
        report = VerificationReport(
            dataset_name=kwargs["dataset_name"], provenance=kwargs["provenance"]
        )
        return report.add(
            LevelResult(
                level=Level.L1, name="count", passed=True, message="m", details={}
            )
        )

    monkeypatch.setattr(runners, "verify_splitseq_expression_streaming", fake_verify)
    monkeypatch.setattr(
        runners,
        "SPLITSEQ_EXPRESSION_DATASETS",
        {
            "ds": _spec(
                "ds",
                expected_count=7,
                expected_released=10,
                expected_held_out={"exp1_two_species_per_well": 3},
                min_feature_containment=0.5,
            )
        },
    )
    assert runners.run_splitseq_expression(str(tmp_path)) is True
    assert (sgd_calls, genome_calls) == ([str(tmp_path)], [])
    assert captured["records"] == [{"i": 0}, {"i": 1}]
    assert (captured["dataset_name"], captured["expected_count"]) == ("ds", 7)
    assert captured["provenance"] is PROV
    assert captured["raw_dir"] == str(abs_root / "raw")
    assert captured["library_root"] == str(tmp_path / "torchcell-library")
    assert captured["sgd_genes"] == {"YAL001C"}
    assert captured["min_feature_containment"] == 0.5
    assert captured["expected_released"] == 10
    assert captured["expected_held_out"] == {"exp1_two_species_per_well": 3}
    assert "genome" not in captured
    assert _names(_read_report(abs_root)) == ["count"]
    other = tmp_path / "elsewhere"
    _write_lmdb(other, [{"i": 9}])
    report = runners.verify_splitseq_expression_dataset("ds", str(tmp_path), str(other))
    assert captured["records"] == [{"i": 9}]
    assert captured["raw_dir"] == str(other / "raw")
    assert report.passed is True


# --------------------------------------------------------------------------- #
# run_all + main
# --------------------------------------------------------------------------- #
def _patch_runners(
    monkeypatch: pytest.MonkeyPatch, failing: set[str]
) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def make(name: str) -> Callable[[str], bool]:
        def run(data_root: str) -> bool:
            calls.append((name, data_root))
            return name not in failing

        return run

    for name in RUN_ALL_ORDER:
        monkeypatch.setattr(runners, name, make(name))
    return calls


def test_run_all_calls_every_family_in_order_without_short_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _patch_runners(monkeypatch, failing={"run_morphology"})
    assert runners.run_all("/root") is False
    assert calls == [(name, "/root") for name in RUN_ALL_ORDER]

    calls = _patch_runners(monkeypatch, failing=set())
    assert runners.run_all("/root") is True
    assert [name for name, _ in calls] == RUN_ALL_ORDER

    calls = _patch_runners(monkeypatch, failing={"run_segregant_growth"})
    assert runners.run_all("/root") is False
    assert calls == [(name, "/root") for name in RUN_ALL_ORDER]

    # Each natural-isolate family carries its own verdict: neither one's result is
    # overwritten by the other's.
    for failing in ("run_natural_isolate_response", "run_natural_isolate"):
        calls = _patch_runners(monkeypatch, failing={failing})
        assert runners.run_all("/root") is False, failing
        assert calls == [(name, "/root") for name in RUN_ALL_ORDER]


def test_protein_fluorescence_family_pins_its_count_and_runs_every_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """#1516: the family holds Valenti 2025's 41,342 triplets and Taniguchi 2010's
    1,018 Table S6 strains, neither with a declared repeat, and
    ``run_protein_fluorescence`` verifies each entry once, sharing one host cache,
    writes its report under the store's ``preprocess/`` and returns the conjunction.
    """
    assert _oracles(runners.PROTEIN_FLUORESCENCE_DATASETS) == {
        "protein_copy_number_taniguchi2010": 1018,
        "protein_fluorescence_valenti2025": 41342,
    }
    for spec in runners.PROTEIN_FLUORESCENCE_DATASETS.values():
        assert spec["expected_duplicated"] == 0
    monkeypatch.setattr(
        runners,
        "PROTEIN_FLUORESCENCE_DATASETS",
        {"pf_a": _spec("pf_a"), "pf_b": _spec("pf_b")},
    )
    calls: list[tuple[str, str, int]] = []

    def verify(
        name: str, data_root: str, *, hosts: dict[Any, Any]
    ) -> VerificationReport:
        calls.append((name, data_root, id(hosts)))
        report = VerificationReport(dataset_name=name, provenance=PROV)
        report.add(
            LevelResult(
                level=Level.L1, name="count", passed=name == "pf_a", message="stub"
            )
        )
        return report

    monkeypatch.setattr(runners, "verify_protein_fluorescence_dataset", verify)
    assert runners.run_protein_fluorescence(str(tmp_path)) is False
    assert [(name, root) for name, root, _ in calls] == [
        ("pf_a", str(tmp_path)),
        ("pf_b", str(tmp_path)),
    ]
    assert calls[0][2] == calls[1][2]
    for name, passed in (("pf_a", True), ("pf_b", False)):
        assert _result(_read_report(_root(tmp_path, name)), "count")["passed"] is passed
    assert capsys.readouterr().out.count("-> wrote") == 2


def test_main_returns_the_shell_code_and_prints_the_banner(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dotenv_calls: list[bool] = []
    monkeypatch.setattr("dotenv.load_dotenv", lambda: dotenv_calls.append(True))
    monkeypatch.setenv("DATA_ROOT", "/data/root")
    seen: list[str] = []
    verdict = {"value": True}

    def fake_run_all(data_root: str) -> bool:
        seen.append(data_root)
        return verdict["value"]

    monkeypatch.setattr(runners, "run_all", fake_run_all)
    assert runners.main() == 0
    assert seen == ["/data/root"]
    assert dotenv_calls == [True]
    assert capsys.readouterr().out == "=" * 60 + "\nALL DATASETS PASS\n"

    verdict["value"] = False
    assert runners.main() == 1
    assert capsys.readouterr().out == "=" * 60 + "\nSOME DATASETS FAILED\n"


def test_main_requires_data_root_in_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.delenv("DATA_ROOT", raising=False)
    monkeypatch.setattr(runners, "run_all", lambda data_root: True)
    with pytest.raises(KeyError, match="DATA_ROOT"):
        runners.main()


# --------------------------------------------------------------------------- #
# registry oracles (the numbers a rebuild is judged against)
# --------------------------------------------------------------------------- #
def _oracles(registry: dict[str, dict[str, Any]]) -> dict[str, int | None]:
    return {name: spec.get("expected_count") for name, spec in registry.items()}


def test_registry_count_oracles_and_flags_are_pinned() -> None:
    assert _oracles(runners.EXPRESSION_DATASETS) == {
        "dm_microarray_sameith2015": 143,
        "sm_microarray_sameith2015": 144,
        "microarray_kemmeren2014": 3061,
    }
    # mutants + released wild-type samples, one record each (#1178)
    assert (runners.OHYA_EXPECTED_COUNT, runners.OHNUKI_EXPECTED_COUNT) == (4840, 1226)
    assert runners.OHNUKI2022_EXPECTED_COUNT == 2731
    assert (
        runners.OHYA_EXPECTED_REPLICATE_RECORDS,
        runners.OHNUKI_EXPECTED_REPLICATE_RECORDS,
        runners.OHNUKI2022_EXPECTED_REPLICATE_RECORDS,
    ) == (122, 114, 749)
    assert runners.OHNUKI2022_EXPECTED_INCOMPLETE == 1
    assert _oracles(runners.VISUAL_SCORE_DATASETS) == {"carotenoid_ozaydin2013": 4727}
    assert _oracles(runners.METABOLITE_DATASETS) == {
        "betaxanthin_cachera2023": 68834,
        "amino_acid_mulleder2016": 9731,
        "amino_acid_cooper2010": 4382,
        "metabolite_zelezniak2018": 192,
        "metabolite_dasilveira2014": 130,
        "organic_acid_yoshida2012": 17,
        "isobutanol_screen_lopez2024": 4805,
        "isobutanol_validated_lopez2024": 227,
        "ffa_xue2025": 519,
        # #1177: 3,806 z-score records + 7,764 raw clone records.
        "metabolome_fuhrer2017": 11570,
        # #753 + #1178: one record per culture, the 28 earlier ones plus the second
        # pfkA culture KO05x and the five 0.2 h-1 wild-type cultures RF02-RF06.
        "metabolome_ishii2007": 34,
        # #753: each gains the one record the loader used to drop, Rapp's `phnE`
        # released as `b4104`, a retired tag of the pinned strain's own namespace that
        # DerivedIdentifierRoute's new `locus_tag_synonym` member can now name.
        # #1178: one record per extract, control wells included.
        "metabolome_rapp2026": 3024,
        "targeted_metabolome_rapp2026": 482,
        "metabolite_intensity_rapp2026": 822,
        # Yu 2021 sheet 1d: one record per chemostat culture with amino acid data.
        "amino_acid_yu2021": 27,
        "metabolite_kochanowski2017": 23,
        "metabolite_relative_kochanowski2017": 23,
        "metabolome_boer2010": 136,
    }
    assert {
        name
        for name, spec in runners.METABOLITE_DATASETS.items()
        if spec.get("reference_centered", True)
    } == set()
    # The wild-type chemostat amino acids are gated by their loader's verify_build.
    assert {
        name: spec["verify_build_module"]
        for name, spec in runners.METABOLITE_DATASETS.items()
        if spec.get("verify_build_module")
    } == {"amino_acid_yu2021": "torchcell.datasets.scerevisiae.yu2021"}
    # The two bacterial metabolomes: their L4 universe comes from their own assembly
    # pin (BW25113 for Fuhrer, MG1655 for Rapp), not the Ohya yeast deletion collection.
    assert {
        name
        for name, spec in runners.METABOLITE_DATASETS.items()
        if "fuhrer" in name or "rapp" in name
    } == {
        "metabolome_fuhrer2017",
        "metabolome_rapp2026",
        "targeted_metabolome_rapp2026",
        "metabolite_intensity_rapp2026",
    }
    # Issue #595: Zelezniak releases several protocols, verified per protocol; #1178:
    # Mulleder's mM rows and its raw uM cultures are two declared measurement types;
    # #1177: Fuhrer's per-strain z-scores and its per-clone raw intensities too.
    assert {
        name
        for name, spec in runners.METABOLITE_DATASETS.items()
        if spec.get("protocol_measurement_types") is not None
    } == {
        "metabolite_zelezniak2018",
        "amino_acid_mulleder2016",
        # Boer 2010: vacuum filtration and methanol-quench pellet are two quantities.
        "metabolome_boer2010",
        "metabolome_fuhrer2017",
    }
    assert _oracles(runners.PROTEIN_DATASETS) == {
        "proteome_zelezniak2018": 364,
        "proteome_messner2023": 5087,
        "proteome_muenzner2024": 795,
        "proteome_timecourse_muenzner2024": 30,
        "gfp_abundance_yofe2016": 3197,
        "localization_chong2015": 50983,
        "protein_abundance_chong2015": 70086,
        "protein_abundance_nativepr_gfp_weill2018": 5300,
        "protein_abundance_nop1pr_gfp_weill2018": 5455,
        "protein_abundance_tef2pr_mcherry_weill2018": 5171,
        "protein_abundance_tkach2012": 12203,
        "protein_fold_change_chong2015": 56061,
        "protein_fold_change_tkach2012": 8125,
        "protein_molecules_chong2015": 52608,
        "protein_turnover_christiano2014": 1,
        "protein_turnover_lahtvee2017": 1,
        "protein_turnover_martinperez2017": 24,
        "proteome_detection30_teyssonniere2024": 941,
        "proteome_lahtvee2017": 10,
        "proteome_martinperez2017": 22,
        "proteome_messner2021": 94,
        "proteome_segregant_jakobson2025": 887,
        "proteome_teyssonniere2024": 941,
        "proteome_timecourse_martinperez2017": 12,
        "proteome_xia2022": 27,
        # Yu 2021 sheet 1b: one record per chemostat culture.
        "proteome_yu2021": 42,
    }
    # The natural-isolate proteome is verified by its loader's own gate (one record per
    # isolate, a shared euploid reference, the Caudal overlap), not the ORF gate.
    assert {
        name
        for name, spec in runners.PROTEIN_DATASETS.items()
        if spec.get("natural_isolates")
    } == {"proteome_muenzner2024", "proteome_timecourse_muenzner2024"}
    # The wild-type drug screen's gate is its loader module's verify_build, which
    # re-reads the deposited DIA-NN report and the paper's own counts; the wild-type
    # turnover record's gate re-reads Table S1 the same way.
    assert {
        name: spec["verify_build_module"]
        for name, spec in runners.PROTEIN_DATASETS.items()
        if spec.get("verify_build_module")
    } == {
        "gfp_abundance_yofe2016": "torchcell.datasets.scerevisiae.yofe2016",
        "localization_chong2015": "torchcell.datasets.scerevisiae.chong2015",
        "protein_abundance_chong2015": "torchcell.datasets.scerevisiae.chong2015",
        "protein_abundance_tkach2012": "torchcell.datasets.scerevisiae.tkach2012",
        "protein_fold_change_chong2015": "torchcell.datasets.scerevisiae.chong2015",
        "protein_fold_change_tkach2012": "torchcell.datasets.scerevisiae.tkach2012",
        "protein_molecules_chong2015": "torchcell.datasets.scerevisiae.chong2015",
        "protein_turnover_christiano2014": (
            "torchcell.datasets.scerevisiae.christiano2014"
        ),
        "protein_turnover_lahtvee2017": "torchcell.datasets.scerevisiae.lahtvee2017",
        "protein_turnover_martinperez2017": (
            "torchcell.datasets.scerevisiae.martinperez2017"
        ),
        "proteome_detection30_teyssonniere2024": (
            "torchcell.datasets.scerevisiae.teyssonniere2024"
        ),
        "proteome_lahtvee2017": "torchcell.datasets.scerevisiae.lahtvee2017",
        "proteome_martinperez2017": "torchcell.datasets.scerevisiae.martinperez2017",
        "proteome_messner2021": "torchcell.datasets.scerevisiae.messner2021",
        "proteome_segregant_jakobson2025": "torchcell.datasets.scerevisiae.jakobson2025",
        # Teyssonniere 2024: the natural-isolate gate with the release's own FY4
        # column as the reference (cells without a reference key held to the ledger).
        "proteome_teyssonniere2024": "torchcell.datasets.scerevisiae.teyssonniere2024",
        "proteome_timecourse_martinperez2017": (
            "torchcell.datasets.scerevisiae.martinperez2017"
        ),
        "proteome_yu2021": "torchcell.datasets.scerevisiae.yu2021",
    }
    assert (
        runners.PROTEIN_DATASETS["proteome_messner2023"]["allow_duplicate_orfs"] is True
    )
    assert _oracles(runners.RNASEQ_DATASETS) == {
        "caudal_pantranscriptome2024": 971,
        "nadal_ribelles_perturbseq2025": 6188,
        "rnaseq_dong2021": 12,
        "scrnaseq_su2023": 117,
        "bulk_dilution_rnaseq_su2023": 59,
        "rnaseq_lamoureux2023": 1035,
        "rnaseq_public_k12_lamoureux2023": 1675,
        "mrna_fraction_balakrishnan2022": 28,
        "putida_precise321_lim2022": 321,
        "ribosome_footprint_weinberg2016": 1,
        "rnaseq_log_expression_nagalakshmi2008": 1,
        "rnaseq_rpkm_weinberg2016": 4,
        "segregant_rnaseq_albert2018": 1012,
    }
    # The three bacterial compendia and Dong 2021 release one row per LIBRARY, so their
    # L1 is the replicate-group rule; the other yeast rows keep one record per (strain,
    # condition), except Weinberg 2016's two stores (#1519), whose records are libraries
    # of one unperturbed culture and so carry no strain id to key on, and Su 2023's two
    # stores, which are one record per library of wild-type S288C.
    assert {
        name
        for name, spec in runners.RNASEQ_DATASETS.items()
        if spec.get("replicate_aware")
    } == {
        "rnaseq_dong2021",
        "scrnaseq_su2023",
        "bulk_dilution_rnaseq_su2023",
        "rnaseq_lamoureux2023",
        "rnaseq_public_k12_lamoureux2023",
        "mrna_fraction_balakrishnan2022",
        "putida_precise321_lim2022",
        "ribosome_footprint_weinberg2016",
        # Nagalakshmi 2008: one record of the unperturbed strain, no strain id.
        "rnaseq_log_expression_nagalakshmi2008",
        "rnaseq_rpkm_weinberg2016",
    }
    # #1171: the PRECISE-1K arms name each library by the release's sample_id, and
    # Su 2023's two stores by the release's TPM column label
    assert {
        name
        for name, spec in runners.RNASEQ_DATASETS.items()
        if spec.get("replicate_id_per_library")
    } == {
        "rnaseq_dong2021",
        "scrnaseq_su2023",
        "bulk_dilution_rnaseq_su2023",
        "rnaseq_lamoureux2023",
        "rnaseq_public_k12_lamoureux2023",
    }
    # Albert 2018: the genotype is a haplotype mosaic, so L1 keys on ``segregant_id``
    assert {
        name for name, spec in runners.RNASEQ_DATASETS.items() if spec.get("segregants")
    } == {"segregant_rnaseq_albert2018"}
    assert {
        name: spec["min_containment"]
        for name, spec in runners.RNASEQ_DATASETS.items()
        if "min_containment" in spec
    } == {
        "rnaseq_lamoureux2023": 0.99,
        "rnaseq_public_k12_lamoureux2023": 0.99,
        "mrna_fraction_balakrishnan2022": 1.0,
        "putida_precise321_lim2022": 1.0,
    }
    assert _oracles(runners.ENVIRONMENT_RESPONSE_DATASETS) == {
        "yeastphenome": 524682,
        "env_chemgen_vanacloig2022": 492615,
        "env_chemgen_piotrowski2017": 3430343,
        # 1,289 scored rows less the 2 the source printed twice (acetic, butyric RNR4)
        "env_chemgen_mota2024": 1287,
        "env_chemgen_hoepfner2014": 4110955,
        "env_chemgen_wildenhain2015": 448655,
        "env_chemgen_auesukaree2009": 525,
        "env_chemgen_smith2006": 14310,
        # #1177: one record per (guide, round, biological replicate), 3x the mean build
        "crispr_magic_lian2019": 798912,
        "crispri_mormino2022": 12,
        "env_chemgen_costanzo2021": 61640,
        "env_chemgen_hillenmeyer2008_het": 4094099,
        "env_chemgen_hillenmeyer2008_hom": 1750292,
        # #1045: every released ratio (Table S7's non-blank cells), the nine name-only
        # compounds and the 14 ORFs the annotation does not call genes included
        "env_chemgen_parsons2006": 300834,
        # #1045: every released cell, the 5% ethanol columns included (4,729 x 4 x 2)
        "env_chemgen_yoshikawa2009": 37832,
        "auxotrophy_growth_rate_mulleder2012": 32,
        "barcode_intensity_kofoed2015": 2358,
        "barflex_colony_size_douglas2012": 422,
        "barflex_overexpression_douglas2012": 5256,
        "butanol_library_enrichment_reyes2011": 63716,
        "crispr_orf_smorf_guo2018": 2488,
        "crispr_sgs1_substitution_guo2018": 456,
        # Guo 2018: the targeting members of each table x its screens (381 - 144
        # controls; (132 - 18) x 4 HU doses; (660 - 38) x 4 screens)
        "crispr_sgs1_tiling_guo2018": 237,
        # #1178: 7,053 A records (one per Additional file 10 row, replicate 1) plus
        # 10,654 culture records, one per replicate culture Additional files 6 and 7
        # release (7,216 + 3,438)
        "crispri_chemgen_smith2016": 17707,
        "furfural_tolerance_xiao2014": 26,
        # Mukherjee 2021: every released Data1 colony value with a named strain
        # (147,456 cells - 1,644 at unnamed positions - 1,733 blank), one store per
        # quantity, and every Data5 culture generation time, growth lag and growth
        # yield (2,400 cells each - 120 BLANK-well cells - 265 blank)
        "generation_time_mukherjee2021": 144079,
        "cell_yield_mukherjee2021": 144079,
        "growth_rate_kochanowski2017": 199,
        "lsc_generation_time_mukherjee2021": 144079,
        "lsc_cell_yield_mukherjee2021": 144079,
        "bioscreen_generation_time_mukherjee2021": 2015,
        "bioscreen_lag_time_mukherjee2021": 2015,
        "bioscreen_yield_mukherjee2021": 2015,
        # one record per released replicate cell of Supplementary Data 5 (85,219 minus
        # the 3,767 released as the text 'nan')
        "crispri_depletion_momen_roknabadi2020": 81452,
        # Table S4's 35,248 rows minus its "Empty" (the reference) and "bad" (the
        # defective-guide aggregate) rows, one record per released guide
        "crispri_guide_fitness_mcglincy2021": 35246,
        "degron_growth_valenti2025": 15447,
        "dms_hsp90_flynn2020": 102259,
        "dms_ubiquitin_mavor2016": 7007,
        "dna_damage_sensitivity_bennett2001": 828,
        "dun1_sdl_confirmation_douglas2012": 84,
        # Table S1's 636 gene rows less 7 that print an earlier call again
        "env_chemgen_mira2010": 629,
        # 457 scored rows less the 2 PPT2 rows printed twice, plus the 12 Table 1
        # cells that reprint no sheet row (RPL13B matched to RPL13b ignoring case)
        "env_chemgen_pereira2014": 467,
        "env_chemgen_sousa2013b": 2587,
        "env_metal_depletion_effect_aulakh2025": 80833,
        # Aulakh 2025 Table S15: every released row, once per stored column
        "env_metal_depletion_fitness_aulakh2025": 80833,
        "fitness_deutschbauer2005": 41665,
        "growth_rate_fong2005": 23,
        "heat_shock_survival_gibney2013": 7217,
        "optical_density_kuroda2019": 8902,
        "overexpression_toxicity_sopko2006": 1537,
        "relative_growth_rate_mohamed2020": 10,
        # Tables 1-3 of the article: 2 + 7 + 2 released rows
        "rnai_tolerance_crook2016": 11,
        "sec14_growth_roy2018": 7476,
        "tag_fitness_deutschbauer2005": 105832,
        "tale_growth_rate_mohamed2020": 26,
        "tolerance_factor_kuroda2019": 4833,
        "trna_fitness_domingo2018": 4176,
    }
    assert {
        name
        for name, spec in runners.ENVIRONMENT_RESPONSE_DATASETS.items()
        if spec.get("stream")
    } == {
        "env_chemgen_vanacloig2022",
        "env_chemgen_piotrowski2017",
        "env_chemgen_hoepfner2014",
        "env_chemgen_wildenhain2015",
        "crispr_magic_lian2019",
        "env_chemgen_hillenmeyer2008_het",
        "env_chemgen_hillenmeyer2008_hom",
        "env_chemgen_parsons2006",
    }
    assert {
        name: set(spec["background_genes"])
        for name, spec in runners.ENVIRONMENT_RESPONSE_DATASETS.items()
        if spec["background_genes"]
    } == {
        "crispr_orf_smorf_guo2018": {"cas9"},
        "crispr_sgs1_substitution_guo2018": {"cas9"},
        # the Cas9 cassette at HO is in every Guo 2018 strain and in its control arm
        "crispr_sgs1_tiling_guo2018": {"cas9"},
        "crispri_mormino2022": {"BM3R1-HAA1-mTurquoise2", "sfpHluorin"},
    }
    assert _oracles(runners.FITNESS_DATASETS) == {
        "smf_oduibhir2014": 1312,
        "smf_baryshnikova2010": 6023,
        "growth_auc_rapp2026": 1515,  # #753: + the recovered phnE record,
        # #889: each the release's count
        # (results/no_verifier_store_release_counts.json)
        "smf_costanzo2016": 20484,
        "dmf_costanzo2016": 20705612,
        "smf_kuzmin2018": 1542,
        "dmf_kuzmin2018": 410571,
        "tmf_kuzmin2018": 91111,
        "smf_kuzmin2020": 472,
        "dmf_kuzmin2020": 632998,
        "tmf_kuzmin2020": 301798,
    }
    assert {
        name for name, spec in runners.FITNESS_DATASETS.items() if spec.get("stream")
    } == {
        "smf_costanzo2016",
        "dmf_costanzo2016",
        "smf_kuzmin2018",
        "dmf_kuzmin2018",
        "tmf_kuzmin2018",
        "smf_kuzmin2020",
        "dmf_kuzmin2020",
        "tmf_kuzmin2020",
    }
    assert _oracles(runners.GENE_INTERACTION_DATASETS) == {
        "dmi_costanzo2016": 20705612,
        "dmi_kuzmin2018": 410399,
        "tmi_kuzmin2018": 91111,
        "degron_cgi_gameiro2025": 16860,
        "dmi_kuzmin2020": 632797,
        "dmi_sharifpoor2012": 7391,
        "sdl_sharifpoor2012": 934,
        "sdl_spot_assay_sharifpoor2012": 626,
        "tmi_kuzmin2020": 301798,
    }
    assert _oracles(runners.GENE_ESSENTIALITY_DATASETS) == {
        "gene_essentiality_sgd": 1329
    }
    assert _oracles(runners.SYNTHETIC_PAIR_DATASETS) == {
        "syn_leth_db_yeast": 14000,
        "syn_rescue_db_yeast": 6948,
    }
    assert _oracles(runners.SEGREGANT_GROWTH_DATASETS) == {
        "bloom2019": 558000,
        "segregant_growth_bloom2013": 87456,
        "diploid_mosaic_growth_sadhu2016": 11134,
        "fine_mapping_mosaic_growth_sadhu2016": 6261,
        "nguyenba2022": 1760473,
        "segregant_growth_sadhu2016": 20124,
    }
    # #1323: 50 of the 53 released comparisons in each store; three are held out.
    assert _oracles(runners.MRNA_TURNOVER_DATASETS) == {
        "mrna_turnover_sun2013": 50,
        "mrna_turnover_contrast_sun2013": 50,
    }
    assert _oracles(runners.NATURAL_ISOLATE_RESPONSE_DATASETS) == {
        "isolate_growth_peter2018": 33985
    }
    assert _oracles(runners.OBJECT_MORPHOLOGY_DATASETS) == {
        "object_features_handfield2013": 1815851
    }
    assert _oracles(runners.PSEUDOBULK_UMI_COUNT_DATASETS) == {
        "tf_deletion_pseudobulk_jackson2020": 784
    }
    assert _oracles(runners.SINGLE_CELL_UMI_COUNT_DATASETS) == {
        "scrnaseq_lag_phase_jariani2020": 6118
    }
    assert _oracles(runners.MORPHOLOGY_ASSAY_DATASETS) == {"pbody_kofoed2015": 169}
    assert runners.MORPHOLOGY_ASSAY_DATASETS["pbody_kofoed2015"][
        "required_features"
    ] == frozenset({"Percent of cells with P-bodies"})
    assert {
        key: runners.ENVIRONMENT_RESPONSE_DATASETS["barcode_intensity_kofoed2015"][key]
        for key in (
            "reference_centered",
            "expected_gapped_reference",
            "expected_unperturbed",
            "expected_duplicated_pairs",
        )
    } == {
        "reference_centered": False,
        "expected_gapped_reference": 1175,
        "expected_unperturbed": 1183,
        "expected_duplicated_pairs": 8,
    }
    # Keren 2013 joins Duveau 2021's three stores in the promoter-activity family.
    assert _oracles(runners.PROMOTER_ACTIVITY_DATASETS)[
        "promoter_reporter_keren2013"
    ] == (8413)
    keren_spec = runners.PROMOTER_ACTIVITY_DATASETS["promoter_reporter_keren2013"]
    assert keren_spec["minimum"] == 0.0
    assert _oracles(runners.SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS) == {
        "single_cell_expression_nadal_ribelles2019": 175
    }
    assert runners.MIN_JACKSON_FEATURE_CONTAINMENT == 0.999
    assert _oracles(runners.FULL_LENGTH_SINGLE_CELL_DATASETS) == {
        "single_cell_nacl_gasch2017": 163
    }
    assert runners.MIN_GASCH_FEATURE_CONTAINMENT == 0.99
    assert _oracles(runners.DROPSEQ_EXPRESSION_DATASETS) == {
        "drug_treatment_dropseq_urbonaite2021": 844
    }
    assert runners.MIN_URBONAITE_FEATURE_CONTAINMENT == 0.99
    assert _oracles(runners.SPLITSEQ_EXPRESSION_DATASETS) == {
        "growth_curve_split_seq_brettner2024": 963434
    }
    brettner = runners.SPLITSEQ_EXPRESSION_DATASETS[
        "growth_curve_split_seq_brettner2024"
    ]
    assert brettner["expected_released"] == 4928695
    assert brettner["expected_held_out"] == {
        "exp1_two_species_per_well": 1934776,
        "exp2_two_species_per_well": 760541,
        "exp2_two_strains_per_well": 799972,
        "exp3_strain_not_described": 360328,
        "exp3_well_without_sample": 109644,
    }
    assert (
        brettner["expected_count"] + sum(brettner["expected_held_out"].values())
        == brettner["expected_released"]
    )
    assert runners.MIN_BRETTNER_FEATURE_CONTAINMENT == 0.93
    assert _oracles(runners.MNASE_NUCLEOSOME_DATASETS) == {
        "mnase_nucleosome_occupancy_kaplan2009": 4,
        "mnase_mapped_fragment_kaplan2009": 15,
    }
    assert (runners.MIN_GENE_OVERLAP, runners.MIN_RNASEQ_GENE_CONTAINMENT) == (
        0.90,
        0.90,
    )
    assert runners.SGD_GENE_FASTAS == [
        "orf_coding_all_R64-4-1_20230830.fasta",
        "rna_coding_R64-4-1_20230830.fasta",
    ]


def test_every_registry_root_is_the_dev_tree_path_of_its_own_name() -> None:
    registries: list[dict[str, dict[str, Any]]] = [
        runners.EXPRESSION_DATASETS,
        runners.EXPRESSION_SCORE_DATASETS,
        runners.EXPRESSION_RATIO_DATASETS,
        runners.VISUAL_SCORE_DATASETS,
        runners.METABOLITE_DATASETS,
        runners.PROTEIN_DATASETS,
        runners.RNASEQ_DATASETS,
        runners.ENVIRONMENT_RESPONSE_DATASETS,
        runners.FITNESS_DATASETS,
        runners.SEGREGANT_GROWTH_DATASETS,
        runners.SEGREGANT_EXPRESSION_DATASETS,
        runners.SEGREGANT_PERTURBATION_DATASETS,
        runners.GENE_INTERACTION_DATASETS,
        runners.GENE_ESSENTIALITY_DATASETS,
        runners.SYNTHETIC_PAIR_DATASETS,
        runners.NATURAL_ISOLATE_RESPONSE_DATASETS,
        runners.NATURAL_ISOLATE_DATASETS,
        runners.PSEUDOBULK_UMI_COUNT_DATASETS,
        runners.FULL_LENGTH_SINGLE_CELL_DATASETS,
        runners.DROPSEQ_EXPRESSION_DATASETS,
        runners.SPLITSEQ_EXPRESSION_DATASETS,
        runners.GENOME_ARCHITECTURE_DATASETS,
        runners.INDUCTION_TIMECOURSE_DATASETS,
        runners.POOLED_SORT_SEQ_DATASETS,
        runners.PHOSPHOSITE_INTENSITY_DATASETS,
        runners.MRNA_TURNOVER_DATASETS,
        runners.PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS,
        runners.PROTEIN_FLUORESCENCE_DATASETS,
        runners.PROMOTER_ACTIVITY_DATASETS,
        runners.MORPHOLOGY_ASSAY_DATASETS,
        runners.NUCLEOSOME_POSITION_DATASETS,
        runners.MNASE_NUCLEOSOME_DATASETS,
        runners.POOLED_BARCODE_MPRA_DATASETS,
        runners.OBJECT_MORPHOLOGY_DATASETS,
        runners.SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS,
        runners.TRANSCRIPT_BOUNDARY_DATASETS,
    ]
    roots = {
        name: spec["root"] for registry in registries for name, spec in registry.items()
    }
    assert roots == {name: f"data/torchcell/{name}" for name in roots}
    # One addend per registry above, in list order: each is that registry's size.
    assert len(roots) == (
        3  # EXPRESSION_DATASETS
        + 1  # EXPRESSION_SCORE_DATASETS
        + 3  # EXPRESSION_RATIO_DATASETS
        + 1  # VISUAL_SCORE_DATASETS
        + 18  # METABOLITE_DATASETS
        + 26  # PROTEIN_DATASETS
        + 13  # RNASEQ_DATASETS
        + 57  # ENVIRONMENT_RESPONSE_DATASETS
        + 11  # FITNESS_DATASETS
        + 6  # SEGREGANT_GROWTH_DATASETS
        + 2  # SEGREGANT_EXPRESSION_DATASETS
        + 2  # SEGREGANT_PERTURBATION_DATASETS
        + 9  # GENE_INTERACTION_DATASETS
        + 1  # GENE_ESSENTIALITY_DATASETS
        + 2  # SYNTHETIC_PAIR_DATASETS
        + 1  # NATURAL_ISOLATE_RESPONSE_DATASETS
        + 10  # NATURAL_ISOLATE_DATASETS
        + 1  # PSEUDOBULK_UMI_COUNT_DATASETS
        + 1  # DROPSEQ_EXPRESSION_DATASETS
        + 1  # GENOME_ARCHITECTURE_DATASETS
        + 1  # INDUCTION_TIMECOURSE_DATASETS
        + 1  # POOLED_SORT_SEQ_DATASETS
        + 1  # FULL_LENGTH_SINGLE_CELL_DATASETS
        + 2  # MRNA_TURNOVER_DATASETS
        + 1  # MORPHOLOGY_ASSAY_DATASETS
        + 1  # NUCLEOSOME_POSITION_DATASETS
        + 1  # PHOSPHOSITE_INTENSITY_DATASETS
        + 1  # PROTEIN_FRAGMENT_COMPLEMENTATION_DATASETS
        + 2  # PROTEIN_FLUORESCENCE_DATASETS
        + 4  # PROMOTER_ACTIVITY_DATASETS
        + 2  # MNASE_NUCLEOSOME_DATASETS
        + 1  # OBJECT_MORPHOLOGY_DATASETS
        + 1  # POOLED_BARCODE_MPRA_DATASETS
        + 1  # SINGLE_CELL_NORMALIZED_EXPRESSION_DATASETS
        + 1  # SPLITSEQ_EXPRESSION_DATASETS
        + 1  # TRANSCRIPT_BOUNDARY_DATASETS
    )
    assert all(
        isinstance(spec["provenance"], Provenance)
        for registry in registries
        for spec in registry.values()
    )
    assert (runners.OHYA_SOURCE_ROOT, runners.OHYA_REPORT_ROOT) == (
        "data/torchcell/scmd_ohya2005",
        "data/torchcell/scmd_ohya2005",
    )
    assert runners.OHNUKI_SOURCE_ROOT == "data/torchcell/scmd_ohnuki2018"
    assert runners.OHNUKI2022_SOURCE_ROOT == "data/torchcell/scmd_ohnuki2022"


# --------------------------------------------------------------------------- #
# Host-aware L4 and the replicate-aware RNA-seq dispatch
# --------------------------------------------------------------------------- #
BW25113_REFERENCE = _assembly_reference(
    "BW25113", "ecoli_K12_BW25113_ASM75055v1", "GCA_000750555.1"
)


def _bacterial_rnaseq_record(tpm: dict[str, float], reference: Record) -> Record:
    """One library of a bacterial compendium: no perturbation, so no strain id."""
    env = Environment(
        media=Media(name="M9", state="liquid", is_synthetic=True),
        temperature=Temperature(value=37),
    )
    count = {gene: 10 + index for index, gene in enumerate(sorted(tpm))}
    experiment = RNASeqExpressionExperiment(
        dataset_name="test",
        genotype=Genotype(perturbations=[]),
        environment=env,
        phenotype=RNASeqExpressionPhenotype(expression_tpm=tpm, expression_count=count),
    )
    ref = RNASeqExpressionExperimentReference(
        dataset_name="test",
        genome_reference=ReferenceGenome.model_validate(reference),
        environment_reference=env.model_copy(),
        phenotype_reference=RNASeqExpressionPhenotype(
            expression_tpm={gene: 1.0 for gene in tpm},
            expression_count={gene: 5 for gene in tpm},
        ),
    )
    return {"experiment": experiment.model_dump(), "reference": ref.model_dump()}


def _bacterial_metabolite_record(locus: str, level: float) -> Record:
    env = Environment(
        media=Media(name="M9", state="liquid", is_synthetic=True),
        temperature=Temperature(value=37),
    )

    def phenotype(value: float) -> MetabolitePhenotype:
        return MetabolitePhenotype(
            metabolite_level={"neg_0001": value},
            n_replicates={"neg_0001": 2},
            measurement_type="fia_tof_ms_ion_modified_z_score",
        )

    experiment = MetaboliteExperiment(
        dataset_name="test",
        genotype=Genotype(
            perturbations=[
                DeletionStrainPerturbation(
                    systematic_gene_name=locus,
                    perturbed_gene_name="thrA",
                    gene_namespace="ecoli_k12_bw25113_locus_tag",
                )
            ]
        ),
        environment=env,
        phenotype=phenotype(level),
    )
    reference = MetaboliteExperimentReference(
        dataset_name="test",
        genome_reference=ReferenceGenome.model_validate(BW25113_REFERENCE),
        environment_reference=env.model_copy(),
        phenotype_reference=phenotype(0.5),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def test_dataset_assembly_sets_is_the_union_of_the_records_own_pins() -> None:
    """A dataset pinned to two strains (Tong's Keio + sRNA library) names both, sorted."""
    mg1655 = _bacterial_rnaseq_record({"b0001": 2.0}, MG1655_REFERENCE)
    bw25113 = _bacterial_rnaseq_record({"BW25113_0001": 2.0}, BW25113_REFERENCE)
    assert runners._dataset_assembly_sets([mg1655]) == (ECOLI_K12_MG1655,)
    assert runners._dataset_assembly_sets([bw25113, mg1655]) == (
        ECOLI_K12_BW25113,
        ECOLI_K12_MG1655,
    )
    yeast = _rnaseq_record("AAA", ["YAL001C"])
    assert runners._dataset_assembly_sets([yeast]) == (SGD_S288C_R64,)


def test_dataset_gene_universe_unions_both_pins_and_reads_neither_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[str] = []

    def fake(assembly: Any, data_root: str) -> set[str]:
        reads.append(assembly.assembly_set)
        return {"b0001"} if assembly.assembly_set == ECOLI_K12_MG1655 else {"BW25113_1"}

    monkeypatch.setattr(runners, "_bacterial_gene_set", fake)
    records = [
        _bacterial_rnaseq_record({"b0001": 2.0}, MG1655_REFERENCE),
        _bacterial_rnaseq_record({"b0001": 2.1}, MG1655_REFERENCE),
        _bacterial_rnaseq_record({"BW25113_1": 2.0}, BW25113_REFERENCE),
    ]
    universe, assembly_sets = runners._dataset_gene_universe(records, "/root")
    assert universe == {"b0001", "BW25113_1"}
    assert assembly_sets == (ECOLI_K12_BW25113, ECOLI_K12_MG1655)
    assert reads == [ECOLI_K12_BW25113, ECOLI_K12_MG1655]


def test_l4_assembly_gene_containment_closed_forms() -> None:
    universe = {"b0001", "b0002"}
    partial = runners._l4_assembly_gene_containment(
        universe, (ECOLI_K12_MG1655,), {"b0001", "b0002", "b9999"}
    )
    assert partial.level is Level.L4
    assert partial.name == "gene_containment_assembly"
    assert partial.passed is False
    assert partial.message == (
        "0.667 of 3 measured genes are loci of ecoli_K12_MG1655_ASM584v2 (>= 0.9)"
    )
    assert partial.details == {
        "assembly_sets": [ECOLI_K12_MG1655],
        "n_measured": 3,
        "n_in_universe": 2,
        "n_universe": 2,
        "overlap": pytest.approx(2 / 3),
        "missing_examples": ["b9999"],
    }

    # a floor of 1.0 is what a dataset states when every id must be a locus of the pin
    strict = runners._l4_assembly_gene_containment(
        universe, (ECOLI_K12_MG1655,), {"b0001", "b9999"}, min_containment=1.0
    )
    assert strict.passed is False
    assert "(>= 1.0)" in strict.message

    both = runners._l4_assembly_gene_containment(
        {"b0001", "BW25113_1"},
        (ECOLI_K12_BW25113, ECOLI_K12_MG1655),
        {"b0001", "BW25113_1"},
    )
    assert both.passed is True
    assert both.details["assembly_sets"] == [ECOLI_K12_BW25113, ECOLI_K12_MG1655]

    # an empty measured set fails, as it does in the two sibling rules
    empty = runners._l4_assembly_gene_containment(universe, (ECOLI_K12_MG1655,), set())
    assert empty.passed is False
    assert empty.message == (
        "no measured genes, so containment in ecoli_K12_MG1655_ASM584v2 has nothing "
        "to check"
    )
    assert empty.details["n_measured"] == 0


def test_run_rnaseq_uses_the_replicate_rule_and_the_assembly_universe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bacterial compendium gets ``replicate_groups`` + the pin's universe, and the
    S288C gene set is never read for it.
    """
    records = [
        _bacterial_rnaseq_record({"b0001": 2.0, "b0002": 4.0}, MG1655_REFERENCE),
        _bacterial_rnaseq_record({"b0001": 2.1, "b0002": 3.9}, MG1655_REFERENCE),
    ]
    _write_lmdb(_root(tmp_path, "rna_bact"), records)
    sgd_calls = _stub_sgd(monkeypatch, {"YAL001C"})
    monkeypatch.setattr(runners, "_bacterial_gene_set", lambda a, r: {"b0001", "b0002"})
    monkeypatch.setattr(
        runners,
        "RNASEQ_DATASETS",
        {
            "rna_bact": _spec(
                "rna_bact", expected_count=2, replicate_aware=True, min_containment=1.0
            )
        },
    )

    assert runners.run_rnaseq(str(tmp_path)) is True
    assert sgd_calls == []  # no yeast dataset in the registry, so no SGD read
    report = _read_report(_root(tmp_path, "rna_bact"))
    assert _names(report) == [
        "structural",
        "count",
        "replicate_groups",
        "tpm_value_fidelity",
        "count_value_fidelity",
        "measurement_type_consistent",
        "reference_finite",
        "gene_containment_assembly",
    ]
    l4 = _result(report, "gene_containment_assembly")
    assert l4["details"]["assembly_sets"] == [ECOLI_K12_MG1655]
    assert l4["details"]["n_measured"] == 2
    assert _result(report, "replicate_groups")["details"]["n_groups"] == 1


def test_run_metabolite_swaps_the_ohya_rule_for_the_assembly_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bacterial metabolome is checked against its own strain, not against Ohya.

    Ohya is built here, so the yeast rule WOULD have been added; the dataset's own pin
    is what selects the other rule.
    """
    _write_lmdb(tmp_path / runners.OHYA_SOURCE_ROOT, [_morphology_record("YAL001C")])
    _write_lmdb(
        _root(tmp_path, "met_bact"),
        [
            _bacterial_metabolite_record("BW25113_0002", 1.5),
            _bacterial_metabolite_record("BW25113_0003", -0.5),
        ],
    )
    monkeypatch.setattr(
        runners, "_bacterial_gene_set", lambda a, r: {"BW25113_0002", "BW25113_0003"}
    )
    monkeypatch.setattr(
        runners,
        "METABOLITE_DATASETS",
        {"met_bact": _spec("met_bact", expected_count=2, reference_centered=False)},
    )

    assert runners.run_metabolite(str(tmp_path)) is True
    report = _read_report(_root(tmp_path, "met_bact"))
    assert "gene_containment_scmd_ohya2005" not in _names(report)
    l4 = _result(report, "gene_containment_assembly")
    assert l4["passed"] is True
    assert l4["details"]["assembly_sets"] == [ECOLI_K12_BW25113]
    assert l4["details"]["overlap"] == 1.0


def test_run_fitness_refuses_a_dataset_pinned_to_two_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One resolver cannot serve two hosts, so a two-pin dataset stops rather than
    resolving half its names against the wrong annotation.
    """
    _write_lmdb(
        _root(tmp_path, "fit_two"),
        [
            {
                **_fitness_record("YAL001C", 0.9),
                "reference": {
                    **_fitness_record("YAL001C", 0.9)["reference"],
                    "genome_reference": MG1655_REFERENCE,
                },
            },
            {
                **_fitness_record("YBR085W", 0.8),
                "reference": {
                    **_fitness_record("YBR085W", 0.8)["reference"],
                    "genome_reference": BW25113_REFERENCE,
                },
            },
        ],
    )
    monkeypatch.setattr(runners, "_bacterial_gene_set", lambda a, r: {"b0001"})
    monkeypatch.setattr(
        runners, "FITNESS_DATASETS", {"fit_two": _spec("fit_two", expected_count=2)}
    )
    with pytest.raises(ValueError, match="records name 2 assembly sets"):
        runners.run_fitness(str(tmp_path))


# --------------------------------------------------------------------------- #
# The two bioproduction runners (2026.10.07): they dispatch to each dataset's own
# entry point and add the host-aware locus containment.
# --------------------------------------------------------------------------- #
KT2440_NAMESPACE: Literal["pputida_kt2440_locus_tag"] = "pputida_kt2440_locus_tag"


#: P4: ``GeneAdditionPerturbation.placement`` is required with no default and gap-able,
#: so a fixture that points at no deposited construct states the typed absence.
def _placement_gap() -> ProvenanceGap:
    """The typed absence of a construct sequence, for a fixture's leaf."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        note="the fixture's leaf points at no deposited construct",
    )


def _pathway_perturbation(token: str, organism: str) -> HeterologousPathwayPerturbation:
    return HeterologousPathwayPerturbation(
        systematic_gene_name=token,
        perturbed_gene_name=token,
        source_organism=organism,
        is_heterologous=True,
        localization=Localization.episomal_replicon,
        gene_namespace=KT2440_NAMESPACE,
        pathway_name="isoprenol via mevalonate",
        placement=None,
        provenance_gaps=[_placement_gap()],
    )


def _kt2440_genotype(deleted: list[str], *, native_copy: str | None = None) -> Genotype:
    """A pIY670-style pathway plus host deletions, and optionally a native extra copy."""
    perturbations: list[Any] = [
        _pathway_perturbation("MvaSEf", "Enterococcus faecalis"),
        _pathway_perturbation("MKMm", "Methanosarcina mazei"),
    ]
    if native_copy is not None:
        perturbations.append(_pathway_perturbation(native_copy, "Pseudomonas putida"))
    perturbations += [
        DeletionStrainPerturbation(
            systematic_gene_name=gene,
            perturbed_gene_name=gene,
            gene_namespace=KT2440_NAMESPACE,
        )
        for gene in deleted
    ]
    return Genotype(perturbations=perturbations)


def _culture_environment() -> CultureEnvironment:
    return CultureEnvironment(
        media=M9_NREL_CARRUTHERS2025,
        temperature=Temperature(value=24.0),
        duration_hours=48.0,
    )


def _titer_phenotype(titer: float) -> ProductTiterPhenotype:
    return ProductTiterPhenotype(
        product=Compound(name="isoprenol"),
        titer=titer,
        titer_unit=ConcentrationUnit.ug_per_ml,
        titer_uncertainty=3.0,
        titer_uncertainty_type=UncertaintyType.sample_sd,
        titer_se=1.5,
        n_samples=4,
        sample_unit=SampleUnit.biological_replicate,
    )


def _titer_record(
    deleted: list[str], titer: float = 200.0, *, native_copy: str | None = None
) -> Record:
    return {
        "experiment": ProductTiterExperiment(
            dataset_name="titer",
            genotype=_kt2440_genotype(deleted, native_copy=native_copy),
            environment=_culture_environment(),
            phenotype=_titer_phenotype(titer),
        ).model_dump(),
        "reference": ProductTiterExperimentReference(
            dataset_name="titer",
            genome_reference=KT2440_REFERENCE_MODEL,
            environment_reference=_culture_environment(),
            phenotype_reference=_titer_phenotype(100.0),
        ).model_dump(),
        "publication": _publication(),
    }


def _bacterial_protein_record(deleted: list[str], proteins: list[str]) -> Record:
    phenotype = ProteinAbundancePhenotype(
        protein_abundance={tag: 10.0 for tag in proteins},
        n_replicates={tag: 3 for tag in proteins},
        measurement_type="dia_nn_top3_peptide_signal_mean",
    )
    return {
        "experiment": ProteinAbundanceExperiment(
            dataset_name="proteome",
            genotype=_kt2440_genotype(deleted),
            environment=_culture_environment(),
            phenotype=phenotype,
        ).model_dump(),
        "reference": ProteinAbundanceExperimentReference(
            dataset_name="proteome",
            genome_reference=KT2440_REFERENCE_MODEL,
            environment_reference=_culture_environment(),
            phenotype_reference=phenotype,
        ).model_dump(),
        "publication": _publication(),
    }


def _fake_family_verify(
    seen: list[tuple[str, str]], *, passing: bool = True
) -> Callable[[str, str], VerificationReport]:
    """Stand in for a loader's entry point: records the call, returns one L0 row."""

    def verify(dataset_root: str, data_root: str) -> VerificationReport:
        seen.append((dataset_root, data_root))
        return VerificationReport(dataset_name="fake", provenance=PROV).add(
            LevelResult(
                level=Level.L0, name="structural", passed=passing, message="fake gate"
            )
        )

    return verify


def _stub_bacterial_universe(
    monkeypatch: pytest.MonkeyPatch, genes: set[str]
) -> list[str]:
    """Replace ``_bacterial_gene_set`` with a stub universe; return its call log."""
    calls: list[str] = []

    def fake(assembly: Any, data_root: str) -> set[str]:
        calls.append(assembly.assembly_set)
        return set(genes)

    monkeypatch.setattr(runners, "_bacterial_gene_set", fake)
    return calls


def test_host_perturbed_gene_set_keeps_only_the_records_own_host_loci() -> None:
    """A heterologous token is not a host locus; a native extra copy is."""
    records = [
        _titer_record(["PP_5003"]),
        _titer_record(["PP_3540"], native_copy="PP_4042"),
    ]
    assert runners.host_perturbed_gene_set(records) == {"PP_5003", "PP_3540", "PP_4042"}


def test_bacterial_protein_locus_set_unions_quantified_and_perturbed_loci() -> None:
    """Both are identifiers the record claims are loci of its own pin."""
    records = [_bacterial_protein_record(["PP_0815"], ["PP_0001", "PP_0002"])]
    assert runners.bacterial_protein_locus_set(records) == {
        "PP_0815",
        "PP_0001",
        "PP_0002",
    }


def test_run_product_titer_appends_the_host_containment_to_each_loader_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loader's own gate, then the family's L4, then the report on disk."""
    _write_lmdb(_root(tmp_path, "titer_a"), [_titer_record(["PP_5003"])])
    _write_lmdb(_root(tmp_path, "titer_b"), [_titer_record(["PP_3540"], 210.0)])
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        runners,
        "PRODUCT_TITER_DATASETS",
        {
            "titer_a": {
                "root": "data/torchcell/titer_a",
                "verify": _fake_family_verify(seen),
            },
            "titer_b": {
                "root": "data/torchcell/titer_b",
                "verify": _fake_family_verify(seen),
            },
        },
    )
    universe = _stub_bacterial_universe(monkeypatch, {"PP_5003", "PP_3540"})
    assert runners.run_product_titer(str(tmp_path)) is True
    assert seen == [
        (str(_root(tmp_path, "titer_a")), str(tmp_path)),
        (str(_root(tmp_path, "titer_b")), str(tmp_path)),
    ]
    assert universe == [PPUTIDA_KT2440, PPUTIDA_KT2440]
    report = _read_report(_root(tmp_path, "titer_a"))
    assert _names(report) == ["structural", "perturbed_gene_containment_assembly"]
    containment = _result(report, "perturbed_gene_containment_assembly")
    assert containment["level"] == Level.L4
    assert containment["passed"] is True
    assert containment["details"]["assembly_sets"] == [PPUTIDA_KT2440]
    assert containment["message"] == (
        "1.000 of 1 measured genes are loci of pputida_KT2440_ASM756v2 (>= 1.0)"
    )


def test_run_product_titer_reports_a_perturbed_locus_off_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Containment is 1.0, not a floor with headroom: one stray tag is a finding.

    The row is ``report``-class (owner, 2026-10-12), so the family passes on its gate
    rules and the stray tag is listed under the verdict.
    """
    _write_lmdb(_root(tmp_path, "titer_a"), [_titer_record(["PP_5003", "PP_9999"])])
    monkeypatch.setattr(
        runners,
        "PRODUCT_TITER_DATASETS",
        {
            "titer_a": {
                "root": "data/torchcell/titer_a",
                "verify": _fake_family_verify([]),
            }
        },
    )
    _stub_bacterial_universe(monkeypatch, {"PP_5003"})
    assert runners.run_product_titer(str(tmp_path)) is True
    containment = _result(
        _read_report(_root(tmp_path, "titer_a")), "perturbed_gene_containment_assembly"
    )
    assert containment["passed"] is False
    assert containment["finding_class"] == "report"
    assert containment["details"]["missing_examples"] == ["PP_9999"]


def test_run_product_titer_fails_when_a_loader_gate_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing dataset gate fails the family even with the L4 containment passing."""
    _write_lmdb(_root(tmp_path, "titer_a"), [_titer_record(["PP_5003"])])
    monkeypatch.setattr(
        runners,
        "PRODUCT_TITER_DATASETS",
        {
            "titer_a": {
                "root": "data/torchcell/titer_a",
                "verify": _fake_family_verify([], passing=False),
            }
        },
    )
    _stub_bacterial_universe(monkeypatch, {"PP_5003"})
    assert runners.run_product_titer(str(tmp_path)) is False


def test_run_bacterial_protein_abundance_names_its_own_l4_over_the_union(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The quantified proteins and the perturbed genes are checked as one set."""
    _write_lmdb(
        _root(tmp_path, "prot_bact"),
        [_bacterial_protein_record(["PP_0815"], ["PP_0001", "PP_0002"])],
    )
    monkeypatch.setattr(
        runners,
        "BACTERIAL_PROTEIN_ABUNDANCE_DATASETS",
        {
            "prot_bact": {
                "root": "data/torchcell/prot_bact",
                "verify": _fake_family_verify([]),
            }
        },
    )
    _stub_bacterial_universe(monkeypatch, {"PP_0815", "PP_0001", "PP_0002"})
    assert runners.run_bacterial_protein_abundance(str(tmp_path)) is True
    report = _read_report(_root(tmp_path, "prot_bact"))
    assert _names(report) == [
        "structural",
        "protein_and_perturbed_locus_containment_assembly",
    ]
    containment = _result(report, "protein_and_perturbed_locus_containment_assembly")
    assert containment["details"]["n_measured"] == 3
    assert containment["passed"] is True


def test_verify_bacterial_dataset_verifies_one_store_by_registry_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One dataset of a family, with the family L4 still appended and the report written.

    What ``build_dataset_lmdb --verify`` calls after a single rebuild (#833): a family
    runner reads every store in its family, which a per-dataset build task has no
    reason to require. The lookup reads the registries out of the module on each call,
    so a replaced registry is seen here exactly as the family runner sees it.
    """
    _write_lmdb(_root(tmp_path, "titer_a"), [_titer_record(["PP_5003"])])
    _write_lmdb(_root(tmp_path, "titer_b"), [_titer_record(["PP_3540"], 210.0)])
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        runners,
        "PRODUCT_TITER_DATASETS",
        {
            "titer_a": {
                "root": "data/torchcell/titer_a",
                "verify": _fake_family_verify(seen),
            },
            "titer_b": {
                "root": "data/torchcell/titer_b",
                "verify": _fake_family_verify(seen),
            },
        },
    )
    _stub_bacterial_universe(monkeypatch, {"PP_5003", "PP_3540"})
    report = runners.verify_bacterial_dataset("titer_a", str(tmp_path))
    assert report.passed is True
    assert seen == [(str(_root(tmp_path, "titer_a")), str(tmp_path))]
    assert _names(_read_report(_root(tmp_path, "titer_a"))) == [
        "structural",
        "perturbed_gene_containment_assembly",
    ]
    assert not (
        _root(tmp_path, "titer_b") / "preprocess" / "verification_report.json"
    ).exists()
    assert {"titer_a", "titer_b"} <= runners.bacterial_registry_names()
    with pytest.raises(KeyError, match="no bioproduction registry holds 'nope'"):
        runners.verify_bacterial_dataset("nope", str(tmp_path))


def test_each_bioproduction_registry_is_paired_with_its_own_measured_set() -> None:
    """The five families, their measured set and the L4 name they add, in one place.

    Abundance and fold change share the L4 rule NAME and take DIFFERENT sets (one reads
    ``protein_abundance``, the other ``protein_fold_change``), so pairing keyed on that
    name would check a fold-change store's proteins against nothing. Pinned because the
    single-dataset lookup and the four family runners now read this one pairing.
    """
    families = runners._bacterial_families()
    assert [
        (f.datasets is reg, f.measured_set, f.l4_name)
        for f, reg in zip(
            families,
            [
                runners.PRODUCT_TITER_DATASETS,
                runners.BACTERIAL_PROTEIN_ABUNDANCE_DATASETS,
                runners.BACTERIAL_METABOLITE_DATASETS,
                runners.BACTERIAL_PROTEIN_FOLD_CHANGE_DATASETS,
                runners.BACTERIAL_GRADED_ESSENTIALITY_DATASETS,
                runners.SPECIFIC_PRODUCTIVITY_DATASETS,
            ],
            strict=True,
        )
    ] == [
        (True, runners.host_perturbed_gene_set, "perturbed_gene_containment_assembly"),
        (
            True,
            runners.bacterial_protein_locus_set,
            "protein_and_perturbed_locus_containment_assembly",
        ),
        (True, runners.host_perturbed_gene_set, "perturbed_gene_containment_assembly"),
        (
            True,
            runners.bacterial_protein_fold_change_locus_set,
            "protein_and_perturbed_locus_containment_assembly",
        ),
        # #909: the graded essentiality family, a family of its own
        (True, runners.host_perturbed_gene_set, "perturbed_gene_containment_assembly"),
        # Farasat 2014: the specific-productivity family
        (True, runners.host_perturbed_gene_set, "perturbed_gene_containment_assembly"),
    ]


def test_each_bioproduction_adapter_calls_its_own_loader_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The registry's indirection is one call per dataset, with its family selected."""
    from torchcell.datasets.ecoli import caglar2017, foo2014, niu2019
    from torchcell.datasets.pputida import (
        banerjee2025,
        carruthers2025,
        desiqueira2025,
        kang2026,
        lim2025,
        ling2022,
        menasalvas2025,
        yunus2026,
    )

    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def record(label: str) -> Callable[..., VerificationReport]:
        def fake(*args: Any, **kwargs: Any) -> VerificationReport:
            calls.append((label, args, kwargs))
            return VerificationReport(dataset_name=label, provenance=PROV)

        return fake

    monkeypatch.setattr(banerjee2025, "verify_build", record("banerjee"))
    monkeypatch.setattr(foo2014, "verify_build", record("foo"))
    monkeypatch.setattr(niu2019, "verify_pinene_build", record("niu_pinene"))
    monkeypatch.setattr(carruthers2025, "verify_build", record("carruthers"))
    monkeypatch.setattr(desiqueira2025, "verify_build", record("desiqueira"))
    monkeypatch.setattr(kang2026, "verify_build", record("kang"))
    monkeypatch.setattr(ling2022, "verify_build", record("ling"))
    monkeypatch.setattr(lim2025, "run_proteome_verification", record("lim"))
    monkeypatch.setattr(caglar2017, "run_verification", record("caglar"))
    monkeypatch.setattr(yunus2026, "verify_build", record("yunus"))
    monkeypatch.setattr(menasalvas2025, "verify_build", record("menasalvas"))

    assert runners._verify_foo_titer("/root", "/data").dataset_name == "foo"
    assert (
        runners._verify_niu_pinene_fold_change("/root", "/data").dataset_name
        == "niu_pinene"
    )
    assert (
        runners._verify_banerjee_proteome("/root", "/data").dataset_name == "banerjee"
    )
    assert (
        runners._verify_carruthers_titer("/root", "/data").dataset_name == "carruthers"
    )
    assert (
        runners._verify_carruthers_proteome("/root", "/data").dataset_name
        == "carruthers"
    )
    assert (
        runners._verify_desiqueira_titer("/root", "/data").dataset_name == "desiqueira"
    )
    assert (
        runners._verify_desiqueira_proteome("/root", "/data").dataset_name
        == "desiqueira"
    )
    assert runners._verify_kang_titer("/root", "/data").dataset_name == "kang"
    assert runners._verify_ling_muconate_titer("/root", "/data").dataset_name == "ling"
    assert runners._verify_lim_proteome("/root", "/data").dataset_name == "lim"
    assert runners._verify_caglar_proteome("/root", "/data").dataset_name == "caglar"
    assert runners._verify_yunus_titer("/root", "/data").dataset_name == "yunus"
    assert (
        runners._verify_yunus_panel_proteome("/root", "/data").dataset_name == "yunus"
    )
    assert (
        runners._verify_menasalvas_proteome("/root", "/data").dataset_name
        == "menasalvas"
    )
    assert (
        runners._verify_menasalvas_metabolite_growth("/root", "/data").dataset_name
        == "menasalvas"
    )
    assert (
        runners._verify_menasalvas_metabolite_production("/root", "/data").dataset_name
        == "menasalvas"
    )
    # #770: the two fold-change dispatchers, which forward a DIFFERENT family token
    assert (
        runners._verify_carruthers_proteome_fold_change("/root", "/data").dataset_name
        == "carruthers"
    )
    assert (
        runners._verify_caglar_protein_fold_change("/root", "/data").dataset_name
        == "caglar"
    )
    assert calls == [
        ("foo", ("/root", "/data"), {}),
        ("niu_pinene", ("/root", "/data"), {}),
        ("banerjee", ("/root", "/data"), {}),
        ("carruthers", ("/root", "/data"), {"family": "titer"}),
        ("carruthers", ("/root", "/data"), {"family": "proteome"}),
        ("desiqueira", ("/root", "/data"), {"family": "titer"}),
        ("desiqueira", ("/root", "/data"), {"family": "proteome"}),
        ("kang", ("/root", "/data"), {}),
        ("ling", ("/root", "/data"), {}),
        ("lim", ("/data",), {}),
        ("caglar", ("proteome", "/data"), {}),
        ("yunus", ("/root", "/data"), {"family": "titer"}),
        ("yunus", ("/root", "/data"), {"family": "panel_proteome"}),
        ("menasalvas", ("/root", "/data"), {"family": "proteome"}),
        ("menasalvas", ("/root", "/data"), {"family": "metabolite_growth"}),
        ("menasalvas", ("/root", "/data"), {"family": "metabolite_production"}),
        ("carruthers", ("/root", "/data"), {"family": "fold_change"}),
        ("caglar", ("protein_fold_change", "/data"), {}),
    ]


def test_the_bioproduction_registries_name_every_landed_store() -> None:
    """The three registries are the list of landed datasets of each family."""
    assert {
        name: spec["root"] for name, spec in runners.PRODUCT_TITER_DATASETS.items()
    } == {
        "lactate_titer_fong2005": "data/torchcell/lactate_titer_fong2005",
        "biofuel_titer_brunk2016": "data/torchcell/biofuel_titer_brunk2016",
        "isopentenol_titer_foo2014": "data/torchcell/isopentenol_titer_foo2014",
        "ffa_titer_fang2025": "data/torchcell/ffa_titer_fang2025",
        "pinene_fold_change_niu2019": "data/torchcell/pinene_fold_change_niu2019",
        "isoprenol_titer_carruthers2025": (
            "data/torchcell/isoprenol_titer_carruthers2025"
        ),
        "isoprenol_titer_desiqueira2025": (
            "data/torchcell/isoprenol_titer_desiqueira2025"
        ),
        "isoprenyl_acetate_titer_kang2026": (
            "data/torchcell/isoprenyl_acetate_titer_kang2026"
        ),
        "isoprenol_titer_banerjee2024": ("data/torchcell/isoprenol_titer_banerjee2024"),
        "isoprenol_titer_yunus2026": "data/torchcell/isoprenol_titer_yunus2026",
        "indigoidine_titer_banerjee2020": (
            "data/torchcell/indigoidine_titer_banerjee2020"
        ),
        "muconate_titer_ling2022": "data/torchcell/muconate_titer_ling2022",
        "valerolactam_titer_thompson2019": (
            "data/torchcell/valerolactam_titer_thompson2019"
        ),
        "beta_ketoadipate_titer_werner2023": (
            "data/torchcell/beta_ketoadipate_titer_werner2023"
        ),
        "three_hydroxyacid_titer_schmidt2025": (
            "data/torchcell/three_hydroxyacid_titer_schmidt2025"
        ),
        "free_fatty_acid_titer_valencia2022": (
            "data/torchcell/free_fatty_acid_titer_valencia2022"
        ),
        "dodecanol_titer_opgenorth2019": (
            "data/torchcell/dodecanol_titer_opgenorth2019"
        ),
    }
    assert {
        name: spec["root"]
        for name, spec in runners.BACTERIAL_PROTEIN_ABUNDANCE_DATASETS.items()
    } == {
        "proteome_brunk2016": "data/torchcell/proteome_brunk2016",
        "proteome_banerjee2025": "data/torchcell/proteome_banerjee2025",
        "campaign_proteome_carruthers2025": (
            "data/torchcell/campaign_proteome_carruthers2025"
        ),
        "proteome_carruthers2025": "data/torchcell/proteome_carruthers2025",
        "proteome_desiqueira2025": "data/torchcell/proteome_desiqueira2025",
        "proteome_percent_desiqueira2025": (
            "data/torchcell/proteome_percent_desiqueira2025"
        ),
        "proteome_log10_percent_desiqueira2025": (
            "data/torchcell/proteome_log10_percent_desiqueira2025"
        ),
        "proteome_lim2025": "data/torchcell/proteome_lim2025",
        "proteome_caglar2017": "data/torchcell/proteome_caglar2017",
        "proteome_ishii2007": "data/torchcell/proteome_ishii2007",
        "proteome_menasalvas2025": "data/torchcell/proteome_menasalvas2025",
        "crispri_panel_proteome_yunus2026": (
            "data/torchcell/crispri_panel_proteome_yunus2026"
        ),
    }
    assert {
        name: spec["root"]
        for name, spec in runners.BACTERIAL_METABOLITE_DATASETS.items()
    } == {
        "metabolome_brunk2016": "data/torchcell/metabolome_brunk2016",
        "exometabolite_brunk2016": "data/torchcell/exometabolite_brunk2016",
        "metabolite_growth_menasalvas2025": (
            "data/torchcell/metabolite_growth_menasalvas2025"
        ),
        "metabolite_production_menasalvas2025": (
            "data/torchcell/metabolite_production_menasalvas2025"
        ),
        "free_fatty_acid_degradation_valencia2022": (
            "data/torchcell/free_fatty_acid_degradation_valencia2022"
        ),
        "limonene_fold_change_pgllib_jervis2019": (
            "data/torchcell/limonene_fold_change_pgllib_jervis2019"
        ),
        "limonene_fold_change_pmvalib_jervis2019": (
            "data/torchcell/limonene_fold_change_pmvalib_jervis2019"
        ),
    }
    # #770: the relative axis, a separate family because an absolute level and a ratio
    # answer different questions and must never pool.
    assert {
        name: spec["root"]
        for name, spec in runners.BACTERIAL_PROTEIN_FOLD_CHANGE_DATASETS.items()
    } == {
        "proteome_fold_change_carruthers2025": (
            "data/torchcell/proteome_fold_change_carruthers2025"
        ),
        "protein_fold_change_caglar2017": (
            "data/torchcell/protein_fold_change_caglar2017"
        ),
        "proteome_fold_change_lim2025": ("data/torchcell/proteome_fold_change_lim2025"),
    }


# --------------------------------------------------------------------------- #
# #889: the gene-interaction, gene-essentiality and SynLethDB pair families, and the
# streaming branch of run_fitness
# --------------------------------------------------------------------------- #
def _interaction_record(genes: list[str], score: float, p_value: float) -> Record:
    from torchcell.datamodels.schema import (
        GeneInteractionExperiment,
        GeneInteractionExperimentReference,
        GeneInteractionPhenotype,
    )

    env = Environment(media=SC, temperature=Temperature(value=30))
    level = "edge" if len(genes) == 2 else "hyperedge"
    experiment = GeneInteractionExperiment(
        dataset_name="test",
        genotype=_genotype(genes),
        environment=env,
        phenotype=GeneInteractionPhenotype(
            graph_level=level, gene_interaction=score, gene_interaction_p_value=p_value
        ),
    )
    reference = GeneInteractionExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=GeneInteractionPhenotype(
            graph_level=level, gene_interaction=0.0
        ),
    )
    return {"experiment": experiment.model_dump(), "reference": reference.model_dump()}


def _double_fitness_record(genes: list[str], fitness: float) -> Record:
    record = _fitness_record(genes[0], fitness)
    record["experiment"]["genotype"] = _genotype(genes).model_dump()
    return record


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_run_gene_interaction_reads_the_release_and_the_companion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification.released import (
        KUZMIN_COMBINED_TYPE,
        KUZMIN_FINAL_SCORE,
        KUZMIN_P_VALUE,
        ReleasedFile,
    )

    pairs = [["YAL001C", "YBR085W"], ["YAL001C", "YJR155W"]]
    _write_lmdb(
        _root(tmp_path, "dmi"),
        [
            _interaction_record(pairs[0], -0.2, 0.01),
            _interaction_record(pairs[1], 0.1, 0.3),
        ],
    )
    _write_lmdb(_root(tmp_path, "dmf"), [_double_fitness_record(pairs[0], 0.5)])
    raw = _root(tmp_path, "dmi") / "raw"
    raw.mkdir()
    (raw / "s1.tsv").write_text(
        f"{KUZMIN_COMBINED_TYPE}\t{KUZMIN_FINAL_SCORE}\t{KUZMIN_P_VALUE}\n"
        "digenic\t0.1\t0.3\ntrigenic\t-0.9\t0.1\ndigenic\t-0.2\t0.01\n"
    )
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    spec = runners._interaction_spec(
        "dmi",
        expected_count=2,
        order=2,
        released_files=[ReleasedFile(name="s1.tsv", sha256=_sha256(raw / "s1.tsv"))],
        score_column=KUZMIN_FINAL_SCORE,
        combined_type="digenic",
        selection="the digenic rows",
        companion="dmf",
        quotes=[],
        provenance=PROV,
    )
    monkeypatch.setattr(runners, "GENE_INTERACTION_DATASETS", {"dmi": spec})
    assert runners.run_gene_interaction(str(tmp_path)) is False
    report = _read_report(_root(tmp_path, "dmi"))
    assert _result(report, "released_values")["passed"] is True
    assert _result(report, "released_values")["details"]["n_released"] == 2
    containment = _result(report, "fitness_companion_containment")
    assert containment["passed"] is False
    assert containment["details"]["n_missing"] == 1
    assert _names(report)[-1] == "fitness_companion_containment"
    assert [r["name"] for r in report["results"] if not r["passed"]] == [
        "fitness_companion_containment"
    ]

    (raw / "s1.tsv").write_text("changed\n")
    assert runners.run_gene_interaction(str(tmp_path)) is False
    drift = _result(_read_report(_root(tmp_path, "dmi")), "released_values")
    assert drift["message"] == "sha256 drift in ['s1.tsv']: the release was not read"


def test_interaction_spec_picks_the_p_value_column_of_its_release() -> None:
    from torchcell.verification.released import COSTANZO2016_P_VALUE, KUZMIN_P_VALUE

    costanzo = runners.GENE_INTERACTION_DATASETS["dmi_costanzo2016"]
    assert costanzo["p_value_column"] == COSTANZO2016_P_VALUE
    assert costanzo["combined_type"] is None
    assert runners.GENE_INTERACTION_DATASETS["tmi_kuzmin2020"]["p_value_column"] == (
        KUZMIN_P_VALUE
    )
    assert {
        name: (spec["order"], spec["companion"])
        for name, spec in runners.GENE_INTERACTION_DATASETS.items()
    } == {
        "dmi_costanzo2016": (2, "dmf_costanzo2016"),
        "dmi_kuzmin2018": (2, "dmf_kuzmin2018"),
        "tmi_kuzmin2018": (3, "tmf_kuzmin2018"),
        "dmi_kuzmin2020": (2, "dmf_kuzmin2020"),
        "tmi_kuzmin2020": (3, "tmf_kuzmin2020"),
        # a chemical-genetic interaction: one gene against a compound, no companion
        "degron_cgi_gameiro2025": (1, None),
        # Sharifpoor 2012: the release prints interaction scores only, no companion
        "dmi_sharifpoor2012": (2, None),
        "sdl_sharifpoor2012": (2, None),
        "sdl_spot_assay_sharifpoor2012": (2, None),
    }
    gameiro = runners.GENE_INTERACTION_DATASETS["degron_cgi_gameiro2025"]
    assert gameiro["graph_level"] == "hyperedge"
    assert gameiro["workbook_columns"].column_pairs == ((9, 10), (14, 15), (19, 20))
    assert [f.name for f in gameiro["released_files"]] == ["si5.xlsx"]


def test_gene_interaction_entry_reads_a_workbook_and_needs_no_companion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-gene (chemical-genetic) entry: workbook values, no companion row."""
    import sys
    import types

    import openpyxl

    from torchcell.verification.released import ReleasedFile, WorkbookInteractionColumns

    _write_lmdb(
        _root(tmp_path, "cgi"),
        [
            _interaction_record(["YAL001C"], -0.2, 0.01),
            _interaction_record(["YBR085W"], 0.1, 0.3),
        ],
    )
    raw = _root(tmp_path, "cgi") / "raw"
    raw.mkdir()
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append(["a legend line"])
    sheet.append(["orf", "CGI.score", "p.value"])
    sheet.append(["YBR085W", 0.1, 0.3])
    sheet.append(["YAL001C", -0.2, 0.01])
    workbook.save(raw / "s4.xlsx")
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    loader = types.ModuleType("fake_cgi_loader")
    loader.SOURCED_VALUES = ()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_cgi_loader", loader)
    spec = {
        "root": "data/torchcell/cgi",
        "expected_count": 2,
        "order": 1,
        "graph_level": "hyperedge",
        "released_files": [
            ReleasedFile(name="s4.xlsx", sha256=_sha256(raw / "s4.xlsx"))
        ],
        "workbook_columns": WorkbookInteractionColumns(
            header_row=1,
            column_pairs=((1, 2),),
            score_header="CGI.score",
            p_value_header="p.value",
        ),
        "selection": "the CGI column pair",
        "companion": None,
        "sourced_values_module": "fake_cgi_loader",
        "provenance": PROV,
    }
    monkeypatch.setattr(runners, "GENE_INTERACTION_DATASETS", {"cgi": spec})
    report = runners.verify_gene_interaction_entry("cgi", str(tmp_path))
    by_name = {r.name: r for r in report.results}
    assert by_name["released_values"].passed is True
    assert by_name["released_values"].details["n_released"] == 2
    assert by_name["interaction_order"].passed is True
    assert by_name["interaction_order"].details["order"] == 1
    assert by_name["interaction_order"].details["graph_level"] == "hyperedge"
    assert "fitness_companion_containment" not in by_name
    assert "provenance_audit" not in by_name

    # the same store declared at the wrong graph level fails the order rule only
    monkeypatch.setattr(
        runners, "GENE_INTERACTION_DATASETS", {"cgi": {**spec, "graph_level": "edge"}}
    )
    wrong = runners.verify_gene_interaction_entry("cgi", str(tmp_path))
    order = next(r for r in wrong.results if r.name == "interaction_order")
    assert order.passed is False
    assert order.details["by_problem"] == {"graph_level 'hyperedge'": 2}


def test_companion_pair_keys_match_the_interaction_store_keys(tmp_path: Path) -> None:
    from torchcell.verification.gene_interaction import pair_key

    pair = ["YAL001C", "YBR085W"]
    _write_lmdb(_root(tmp_path, "dmf"), [_double_fitness_record(pair, 0.5)])
    keys = runners.companion_pair_keys(str(_root(tmp_path, "dmf")))
    assert keys == {pair_key(_interaction_record(pair, 0.1, 0.2)["experiment"])}


def _essentiality_record(
    gene: str, pubmed_id: str, *, condition: bool = False
) -> Record:
    """An SGD-shaped record: a medium whose labels are typed gaps and no temperature
    (a typed gap), unless ``condition``, which stands for an annotation SGD qualifies
    (here SC at 30 C).
    """
    from torchcell.datamodels.schema import (
        GeneEssentialityExperiment,
        GeneEssentialityExperimentReference,
        GeneEssentialityPhenotype,
    )
    from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason

    def gap(field: str) -> ProvenanceGap:
        return ProvenanceGap(
            field=field, reason=ProvenanceGapReason.not_carried_by_curation
        )

    env = (
        Environment(media=SC, temperature=Temperature(value=30))
        if condition
        else Environment(
            media=Media(
                name=None,
                state=None,
                is_synthetic=None,
                provenance_gaps=[gap(f) for f in ("name", "state", "is_synthetic")],
            ),
            temperature=None,
            provenance_gaps=[gap("temperature")],
        )
    )
    experiment = GeneEssentialityExperiment(
        dataset_name="test",
        genotype=_genotype([gene]),
        environment=env,
        phenotype=GeneEssentialityPhenotype(
            is_essential=True, evidence=curated_evidence("classical genetics")
        ),
    )
    reference = GeneEssentialityExperimentReference(
        dataset_name="test",
        genome_reference=_reference_genome(),
        environment_reference=env.model_copy(),
        phenotype_reference=GeneEssentialityPhenotype(
            is_essential=False, evidence=curated_evidence()
        ),
    )
    return {
        "experiment": experiment.model_dump(),
        "reference": reference.model_dump(),
        "publication": {"pubmed_id": pubmed_id},
    }


def test_run_gene_essentiality_reads_sgd_and_the_viable_deletion_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.verification.released import sgd_json_digest

    _write_lmdb(
        _root(tmp_path, "ess"),
        [
            _essentiality_record("YAL001C", "7"),
            _essentiality_record("YBR085W", "8"),
            _essentiality_record("YJR155W", "9", condition=True),
        ],
    )
    # the loader's ledger: one more YAL001C annotation (PubMed 7), another allele
    (_root(tmp_path, "ess") / "preprocess").mkdir(parents=True, exist_ok=True)
    (_root(tmp_path, "ess") / "preprocess" / "dropped_records.json").write_text(
        json.dumps({"rows": [{"systematic_name": "YAL001C", "pubmed_id": "7"}]})
    )
    smf_records = []
    for gene in ("YBR085W", "YJR155W"):
        smf = _fitness_record(gene, 0.9)
        perturbation = smf["experiment"]["genotype"]["perturbations"][0]
        perturbation["perturbation_type"] = "sga_kanmx_deletion"
        perturbation["strain_id"] = f"{gene}_dma1"
        smf_records.append(smf)
    _write_lmdb(_root(tmp_path, "smf"), smf_records)
    genes = tmp_path / "data" / "sgd" / "genome" / "genes"
    genes.mkdir(parents=True)
    for gene, pubmeds in (("YAL001C", (7, 7)), ("YBR085W", (8,)), ("YJR155W", (9,))):
        (genes / f"{gene}.json").write_text(
            json.dumps(
                {
                    "phenotype_details": [
                        {
                            "mutant_type": "null",
                            "strain": {"display_name": "S288C"},
                            "phenotype": {"display_name": "inviable"},
                            "reference": {"pubmed_id": pubmed},
                        }
                        for pubmed in pubmeds
                    ]
                }
            )
        )
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    spec = {
        "root": "data/torchcell/ess",
        "expected_count": 3,
        "sgd_genes_dir": "data/sgd/genome/genes",
        "sgd_genes_digest": sgd_json_digest(str(genes)),
        "viable_deletion_store": "smf",
        "provenance": PROV,
    }
    monkeypatch.setattr(runners, "GENE_ESSENTIALITY_DATASETS", {"ess": spec})
    # the cross-release contradiction is reported, never gated (owner, 2026-10-12)
    assert runners.run_gene_essentiality(str(tmp_path)) is True
    report = _read_report(_root(tmp_path, "ess"))
    released = _result(report, "released_annotations")
    assert released["passed"] is True
    assert released["message"] == (
        "the 3 stored (gene, PubMed id) records are the 4 inviable null S288C "
        "annotations SGD releases, less the 1 the loader ledgers"
    )
    # #901: the conditional YJR155W record is not compared; YBR085W, unconditional, is
    cross = _result(report, "no_viable_deletion_in_smf")
    assert (cross["passed"], cross["finding_class"]) == (False, "report")
    assert cross["details"]["contradicted"] == {"YBR085W": "YBR085W_dma1"}
    assert cross["details"]["n_essential"] == 2
    assert cross["message"].startswith(
        "1 of 2 unconditionally essential genes are viable full-deletion strains"
    )

    monkeypatch.setitem(spec, "sgd_genes_digest", "0" * 64)
    # a release that drifted from its pin is a gate failure
    assert runners.run_gene_essentiality(str(tmp_path)) is False
    drift = _result(_read_report(_root(tmp_path, "ess")), "released_annotations")
    assert drift["passed"] is False
    assert drift["details"]["pinned_digest"] == "0" * 64


def test_viable_deletion_genes_keeps_single_full_deletions_with_positive_fitness(
    tmp_path: Path,
) -> None:
    def record(gene: str, fitness: float, kind: str) -> Record:
        built = _fitness_record(gene, fitness)
        perturbation = built["experiment"]["genotype"]["perturbations"][0]
        perturbation["perturbation_type"] = kind
        perturbation["strain_id"] = f"{gene}_x"
        return built

    double = _double_fitness_record(["YAL001C", "YBR085W"], 0.4)
    dead = record("YJR155W", 0.9, "sga_kanmx_deletion")
    dead["experiment"]["phenotype"]["fitness"] = 0.0
    _write_lmdb(
        _root(tmp_path, "smf"),
        [
            record("YAL001C", 0.9, "sga_natmx_deletion"),
            record("YBR085W", 0.8, "damp"),
            dead,
            double,
            record("YAL001C", 0.7, "sga_kanmx_deletion"),
        ],
    )
    assert runners.viable_deletion_genes(str(_root(tmp_path, "smf"))) == {
        "YAL001C": "YAL001C_x"
    }


def _write_synlethdb(raw: Path) -> Path:
    path = raw / "Yeast_SL.csv"
    path.write_text(
        "n1.name,n1.identifier,n2.name,n2.identifier,r.cell_line,r.pubmed_id,"
        "r.source,r.statistic_score\n"
        "YAL001C,1,YBR085W,2,null,11,s,0.9\n"
        "YAL001C,1,YAL001C,1,null,12,s,0.5\n"
        "YBR085W,2,YKL001C,9,null,13,s,null\n"
        "YJR155W,3,YBR085W,2,null,14,s,null\n"
    )
    return path


def _ledger() -> dict[str, Any]:
    """An older ledger with two drops; since #1045 the loader's ledger lists none."""
    return {
        "dropped_records": 2,
        "rules": [
            {
                "rule": "entrez_id_not_in_ncbi_gff",
                "rows": [{"source_row": 2, "n1_entrez": 2, "n2_entrez": 9}],
            },
            {"rule": "gene_name_disagrees_with_entrez_id", "rows": []},
            {
                "rule": "same_gene_on_both_sides",
                "rows": [{"source_row": 1, "n1_entrez": 1, "n2_entrez": 1}],
            },
        ],
    }


def _empty_ledger() -> dict[str, Any]:
    """The #1045 ledger: every released row is a record."""
    return {"dropped_records": 0, "rules": []}


def test_released_synlethdb_pairs_skip_ledgered_rows_and_key_by_released_name(
    tmp_path: Path,
) -> None:
    from torchcell.verification.synthetic_lethality import pair_row_key

    path = _write_synlethdb(tmp_path)
    rows, n_rows = runners.released_synlethdb_pairs(str(path), _ledger())
    assert n_rows == 4
    assert rows == {
        pair_row_key("YAL001C", "YBR085W", 0.9, "11"): 1,
        pair_row_key("YJR155W", "YBR085W", None, "14"): 1,
    }
    rows, n_rows = runners.released_synlethdb_pairs(str(path), _empty_ledger())
    assert n_rows == 4 and sum(rows.values()) == 4
    assert rows[pair_row_key("YAL001C", "YAL001C", 0.5, "12")] == 1
    assert rows[pair_row_key("YBR085W", "YKL001C", None, "13")] == 1


def test_released_synlethdb_pairs_read_no_score_where_the_source_defines_none(
    tmp_path: Path,
) -> None:
    """#903: with ``keep_scores`` False a released score reads None, as the store holds
    it (a typed gap) for a file whose score no source defines.
    """
    from torchcell.verification.synthetic_lethality import pair_row_key

    path = _write_synlethdb(tmp_path)
    rows, n_rows = runners.released_synlethdb_pairs(
        str(path), _ledger(), keep_scores=False
    )
    assert n_rows == 4
    assert rows == {
        pair_row_key("YAL001C", "YBR085W", None, "11"): 1,
        pair_row_key("YJR155W", "YBR085W", None, "14"): 1,
    }


def test_drop_ledger_checks_each_rule_on_the_released_row(tmp_path: Path) -> None:
    path = _write_synlethdb(tmp_path)
    empty = runners.drop_ledger_result(str(path), _empty_ledger())
    assert empty.passed is True
    assert empty.message == (
        "each of the 0 ledgered drops meets its rule on the released row"
    )
    ok = runners.drop_ledger_result(str(path), _ledger())
    assert ok.passed is True
    assert ok.message == (
        "each of the 2 ledgered drops meets its rule on the released row (1 checked "
        "by count only)"
    )
    wrong = _ledger()
    wrong["rules"][2]["rows"] = [{"source_row": 3, "n1_entrez": 3, "n2_entrez": 2}]
    wrong["rules"][1]["rows"] = [{"source_row": 2, "n1_entrez": 5, "n2_entrez": 9}]
    bad = runners.drop_ledger_result(str(path), wrong)
    assert bad.passed is False
    assert bad.details["wrong"] == [
        "row 2: ledger ids (2, 9) differ",
        "row 3: two different genes",
    ]


def test_run_synthetic_pairs_wires_release_ledger_and_quotes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchcell.datamodels.schema import (
        SgaKanMxDeletionPerturbation,
        SyntheticLethalityExperiment,
        SyntheticLethalityExperimentReference,
        SyntheticLethalityPhenotype,
    )
    from torchcell.verification.released import ReleasedFile
    from torchcell.verification.sourced import SourcedValue
    from torchcell.verification.synthetic_lethality import SYNTHETIC_LETHALITY

    def record(genes: tuple[str, str], score: float | None, pubmed: str) -> Record:
        env = Environment(media=SC, temperature=Temperature(value=30))
        genotype = Genotype(
            perturbations=[
                SgaKanMxDeletionPerturbation(
                    systematic_gene_name=g, perturbed_gene_name=g, strain_id="S288C"
                )
                for g in genes
            ]
        )
        experiment = SyntheticLethalityExperiment(
            dataset_name="test",
            genotype=genotype,
            environment=env,
            phenotype=SyntheticLethalityPhenotype(
                synthetic_lethality_statistic_score=score
            ),
        )
        reference = SyntheticLethalityExperimentReference(
            dataset_name="test",
            genome_reference=_reference_genome(),
            environment_reference=env.model_copy(),
            phenotype_reference=SyntheticLethalityPhenotype(is_synthetic_lethal=False),
        )
        return {
            "experiment": experiment.model_dump(),
            "reference": reference.model_dump(),
            "publication": {"pubmed_id": pubmed},
        }

    abs_root = _root(tmp_path, "sl")
    _write_lmdb(
        abs_root,
        [
            record(("YAL001C", "YBR085W"), 0.9, "11"),
            record(("YJR155W", "YBR085W"), None, "14"),
        ],
    )
    (abs_root / "raw").mkdir()
    path = _write_synlethdb(abs_root / "raw")
    (abs_root / "preprocess").mkdir()
    (abs_root / "preprocess" / "dropped_records.json").write_text(json.dumps(_ledger()))
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    audits: list[str] = []

    def fake_audit(quote: SourcedValue, root: str) -> LevelResult:
        audits.append(quote.quote)
        return LevelResult(
            level=Level.L3, name="provenance_audit", passed=True, message="m"
        )

    monkeypatch.setattr(runners, "audit_sourced_value", fake_audit)
    stated = SourcedValue(
        value=4,
        provenance=Provenance(source_uri="paper.md", citation_key="k", sha256="s"),
        quote="4 of yeast",
    )
    spec = {
        "root": "data/torchcell/sl",
        "expected_count": 2,
        "kind": SYNTHETIC_LETHALITY,
        "released_file": ReleasedFile(name="Yeast_SL.csv", sha256=_sha256(path)),
        "score_definition": "normalized confidence",
        "stated_count": stated,
        "quotes": [],
        "provenance": PROV,
    }
    monkeypatch.setattr(runners, "SYNTHETIC_PAIR_DATASETS", {"sl": spec})
    assert runners.run_synthetic_pairs(str(tmp_path)) is True
    report = _read_report(abs_root)
    assert audits == ["4 of yeast"]
    assert _result(report, "release_accounting")["message"] == (
        "4 released rows = 2 stored + 2 ledgered drops; the release paper states 4"
    )
    assert _result(report, "drop_ledger")["passed"] is True

    monkeypatch.setitem(
        spec, "released_file", ReleasedFile(name="Yeast_SL.csv", sha256="0" * 64)
    )
    assert runners.run_synthetic_pairs(str(tmp_path)) is False
    drifted = _read_report(abs_root)
    assert "drop_ledger" not in _names(drifted)
    assert _result(drifted, "released_rows")["passed"] is False


def test_run_fitness_streams_a_spec_marked_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_lmdb(
        _root(tmp_path, "fit_stream"),
        [_fitness_record(g, f) for g, f in zip(GENES, [0.8, 1.05, 0.3])],
    )
    _stub_sgd(monkeypatch, set(GENES))
    _stub_genome(monkeypatch)
    monkeypatch.setattr(
        runners,
        "FITNESS_DATASETS",
        {
            "fit_stream": _spec(
                "fit_stream",
                expected_count=3,
                stream=True,
                experiment_class="FitnessExperiment",
            )
        },
    )
    monkeypatch.setattr(
        runners,
        "load_records",
        lambda root: pytest.fail("a streamed spec must not be materialized"),
    )
    assert runners.run_fitness(str(tmp_path)) is True
    report = _read_report(_root(tmp_path, "fit_stream"))
    assert _result(report, "structural")["details"]["validated_as"] == (
        "FitnessExperiment"
    )
    assert _result(report, "pair_uniqueness")["details"]["n_extra_records"] == 0


# --------------------------------------------------------------------------- #
# Natural-isolate panels (De Chiara 2022)
# --------------------------------------------------------------------------- #
def _count_report(observed: int) -> VerificationReport:
    report = VerificationReport(
        dataset_name="life_cycle_dechiara2022",
        provenance=Provenance(source_uri="x", citation_key="k"),
    )
    report.add(
        LevelResult(
            level=Level.L1,
            name="count",
            passed=True,
            message="",
            details={"observed": observed, "expected": observed},
        )
    )
    return report


def test_registry_count_compares_the_store_with_the_pinned_count() -> None:
    ok = runners.registry_count_result(_count_report(4039), 4039)
    assert (ok.level, ok.name, ok.passed, ok.message) == (
        Level.L1,
        "registry_count",
        True,
        "observed 4039, registry pins 4039",
    )
    drift = runners.registry_count_result(_count_report(4038), 4039)
    assert (drift.passed, drift.details) == (
        False,
        {"observed": 4038, "expected": 4039},
    )


def test_run_natural_isolate_runs_each_store_and_writes_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each registered store is verified by its own entry and its report written."""
    seen: list[str] = []

    def verify(dataset_root: str, data_root: str) -> VerificationReport:
        seen.append(dataset_root)
        return _count_report(7)

    monkeypatch.setattr(
        runners,
        "NATURAL_ISOLATE_DATASETS",
        {
            "a_store": {
                "root": "data/torchcell/a_store",
                "expected_count": 7,
                "verify": verify,
            },
            "b_store": {
                "root": "data/torchcell/b_store",
                "expected_count": 8,
                "verify": verify,
            },
        },
    )
    for name in ("a_store", "b_store"):
        (tmp_path / "data" / "torchcell" / name / "preprocess").mkdir(parents=True)
    assert runners.run_natural_isolate(str(tmp_path)) is False
    assert seen == [
        str(tmp_path / "data/torchcell/a_store"),
        str(tmp_path / "data/torchcell/b_store"),
    ]
    written = json.loads(
        (
            tmp_path / "data/torchcell/b_store/preprocess/verification_report.json"
        ).read_text()
    )
    assert [r["name"] for r in written["results"]] == ["count", "registry_count"]
    assert [r["passed"] for r in written["results"]] == [True, False]


def test_the_dechiara_entries_route_to_the_loader_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.datasets.scerevisiae import dechiara2022

    calls: list[tuple[str, str]] = []

    def fake(dataset_root: str, *, data_root: str) -> VerificationReport:
        calls.append((dataset_root, data_root))
        return _count_report(1)

    monkeypatch.setattr(dechiara2022, "verify_build", fake)
    spec = runners.NATURAL_ISOLATE_DATASETS["cell_yield_dechiara2022"]
    report = spec["verify"]("/root/x", "/root")
    assert calls == [("/root/x", "/root")]
    assert report.dataset_name == "life_cycle_dechiara2022"
    assert spec["provenance"].sha256 == (
        "b2eb2e28cdd2c3037ce14bb1eb8f58ee84609157dd592b3904595b24daf8c99e"
    )


def test_the_dutta_entry_routes_to_the_loader_verifier_under_the_loader_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.datasets.scerevisiae import dutta2026

    calls: list[tuple[str, str]] = []

    def fake(dataset_root: str, *, data_root: str) -> VerificationReport:
        calls.append((dataset_root, data_root))
        return _count_report(1)

    monkeypatch.setattr(dutta2026, "verify_build", fake)
    spec = runners.NATURAL_ISOLATE_DATASETS["isolate_barseq_dutta2026"]
    spec["verify"]("/root/x", "/root")
    assert calls == [("/root/x", "/root")]
    assert spec["expected_count"] == dutta2026.EXPECTED_RECORDS == 62062
    assert spec["provenance"].sha256 == dutta2026.XLSX_SHA256
    assert spec["provenance"].citation_key == dutta2026.CITATION_KEY


# --------------------------------------------------------------------------- #
# #1022: the error-model microarray score family
# --------------------------------------------------------------------------- #
def test_run_expression_score_dispatches_to_each_loader_and_writes_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each registry entry's ``verify`` gets ``(<data root>/<root>, <data root>)``; its
    report lands in that store's ``preprocess/``, and the family passes only if all do.
    """
    calls: list[tuple[str, str]] = []

    def verify(passed: bool) -> Callable[[str, str], VerificationReport]:
        def run(dataset_root: str, data_root: str) -> VerificationReport:
            calls.append((dataset_root, data_root))
            report = VerificationReport(
                dataset_name=Path(dataset_root).name,
                provenance=Provenance(source_uri="synthetic"),
            )
            report.add(
                LevelResult(level=Level.L1, name="count", passed=passed, message="m")
            )
            return report

        return run

    monkeypatch.setattr(
        runners,
        "EXPRESSION_SCORE_DATASETS",
        {
            "a": {"root": "data/torchcell/a", "verify": verify(True)},
            "b": {"root": "data/torchcell/b", "verify": verify(False)},
        },
    )
    assert runners.run_expression_score(str(tmp_path)) is False
    assert calls == [
        (str(tmp_path / "data/torchcell/a"), str(tmp_path)),
        (str(tmp_path / "data/torchcell/b"), str(tmp_path)),
    ]
    written = json.loads(
        (tmp_path / "data/torchcell/a/preprocess/verification_report.json").read_text()
    )
    assert (written["dataset_name"], written["results"][0]["passed"]) == ("a", True)
    assert "wrote" in capsys.readouterr().out


def test_the_hu_score_entry_dispatches_to_the_loader_verify_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.datasets.scerevisiae import hu2007

    seen: list[tuple[str, str]] = []
    sentinel = VerificationReport(
        dataset_name="microarray_score_hu2007",
        provenance=Provenance(source_uri="synthetic"),
    )

    def fake(dataset_root: str, data_root: str) -> VerificationReport:
        seen.append((dataset_root, data_root))
        return sentinel

    monkeypatch.setattr(hu2007, "verify_build", fake)
    spec = runners.EXPRESSION_SCORE_DATASETS["microarray_score_hu2007"]
    assert spec["root"] == "data/torchcell/microarray_score_hu2007"
    assert spec["verify"]("/store", "/root") is sentinel
    assert seen == [("/store", "/root")]


def test_run_expression_ratio_dispatches_to_each_loader_and_writes_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each registry entry's ``verify`` gets ``(<data root>/<root>, <data root>)``; its
    report lands in that store's ``preprocess/``, and the family passes only if all do.
    """
    calls: list[tuple[str, str]] = []

    def verify(passed: bool) -> Callable[[str, str], VerificationReport]:
        def run(dataset_root: str, data_root: str) -> VerificationReport:
            calls.append((dataset_root, data_root))
            report = VerificationReport(
                dataset_name=Path(dataset_root).name,
                provenance=Provenance(source_uri="synthetic"),
            )
            report.add(
                LevelResult(level=Level.L1, name="count", passed=passed, message="m")
            )
            return report

        return run

    monkeypatch.setattr(
        runners,
        "EXPRESSION_RATIO_DATASETS",
        {
            "a": {"root": "data/torchcell/a", "verify": verify(False)},
            "b": {"root": "data/torchcell/b", "verify": verify(True)},
        },
    )
    assert runners.run_expression_ratio(str(tmp_path)) is False
    assert calls == [
        (str(tmp_path / "data/torchcell/a"), str(tmp_path)),
        (str(tmp_path / "data/torchcell/b"), str(tmp_path)),
    ]
    written = json.loads(
        (tmp_path / "data/torchcell/b/preprocess/verification_report.json").read_text()
    )
    assert (written["dataset_name"], written["results"][0]["passed"]) == ("b", True)
    assert "wrote" in capsys.readouterr().out
    monkeypatch.setattr(
        runners,
        "EXPRESSION_RATIO_DATASETS",
        {"b": {"root": "data/torchcell/b", "verify": verify(True)}},
    )
    assert runners.run_expression_ratio(str(tmp_path)) is True


def test_the_airoldi_ratio_entry_dispatches_to_the_loader_verify_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.datasets.scerevisiae import airoldi2016

    seen: list[tuple[str, str]] = []
    sentinel = VerificationReport(
        dataset_name="microarray_ratio_airoldi2016",
        provenance=Provenance(source_uri="synthetic"),
    )

    def fake(dataset_root: str, data_root: str) -> VerificationReport:
        seen.append((dataset_root, data_root))
        return sentinel

    monkeypatch.setattr(airoldi2016, "verify_build", fake)
    assert "microarray_ratio_airoldi2016" in runners.EXPRESSION_RATIO_DATASETS
    assert "microarray_ratio_spellman1998" in runners.EXPRESSION_RATIO_DATASETS
    spec = runners.EXPRESSION_RATIO_DATASETS["microarray_ratio_airoldi2016"]
    assert spec["root"] == "data/torchcell/microarray_ratio_airoldi2016"
    assert spec["provenance"].citation_key == airoldi2016.CITATION_KEY
    assert spec["verify"]("/store", "/root") is sentinel
    assert seen == [("/store", "/root")]


def test_the_spellman_ratio_entry_dispatches_to_the_loader_verify_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.datasets.scerevisiae import spellman1998

    seen: list[tuple[str, str]] = []
    sentinel = VerificationReport(
        dataset_name="microarray_ratio_spellman1998",
        provenance=Provenance(source_uri="synthetic"),
    )

    def fake(dataset_root: str, data_root: str) -> VerificationReport:
        seen.append((dataset_root, data_root))
        return sentinel

    monkeypatch.setattr(spellman1998, "verify_build", fake)
    spec = runners.EXPRESSION_RATIO_DATASETS["microarray_ratio_spellman1998"]
    assert spec["root"] == f"data/torchcell/{spellman1998.DATASET_NAME}"
    assert spec["root"] == spellman1998.DATASET_ROOT
    assert spec["expected_count"] == spellman1998.N_STORED == 57
    assert spec["provenance"] == spellman1998.VERIFICATION_PROVENANCE
    assert spec["verify"]("/store", "/root") is sentinel
    assert seen == [("/store", "/root")]


def test_run_environment_expression_dispatches_to_each_loader_and_writes_its_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each registry entry's ``verify`` gets ``(<data root>/<root>, <data root>)``; its
    report lands in that store's ``preprocess/``, and the family passes only if all do.
    """
    calls: list[tuple[str, str]] = []

    def verify(passed: bool) -> Callable[[str, str], VerificationReport]:
        def run(dataset_root: str, data_root: str) -> VerificationReport:
            calls.append((dataset_root, data_root))
            report = VerificationReport(
                dataset_name=Path(dataset_root).name,
                provenance=Provenance(source_uri="synthetic"),
            )
            report.add(
                LevelResult(level=Level.L1, name="count", passed=passed, message="m")
            )
            return report

        return run

    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_EXPRESSION_DATASETS",
        {
            "a": {"root": "data/torchcell/a", "verify": verify(False)},
            "b": {"root": "data/torchcell/b", "verify": verify(True)},
        },
    )
    assert runners.run_environment_expression(str(tmp_path)) is False
    assert calls == [
        (str(tmp_path / "data/torchcell/a"), str(tmp_path)),
        (str(tmp_path / "data/torchcell/b"), str(tmp_path)),
    ]
    written = json.loads(
        (tmp_path / "data/torchcell/b/preprocess/verification_report.json").read_text()
    )
    assert (written["dataset_name"], written["results"][0]["passed"]) == ("b", True)
    assert "wrote" in capsys.readouterr().out

    monkeypatch.setattr(
        runners,
        "ENVIRONMENT_EXPRESSION_DATASETS",
        {"b": {"root": "data/torchcell/b", "verify": verify(True)}},
    )
    assert runners.run_environment_expression(str(tmp_path)) is True


def test_the_brauer_entry_dispatches_to_the_loader_verify_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchcell.datasets.scerevisiae import brauer2008

    seen: list[tuple[str, str]] = []
    sentinel = VerificationReport(
        dataset_name="microarray_brauer2008",
        provenance=Provenance(source_uri="synthetic"),
    )

    def fake(dataset_root: str, data_root: str) -> VerificationReport:
        seen.append((dataset_root, data_root))
        return sentinel

    monkeypatch.setattr(brauer2008, "verify_build", fake)
    assert list(runners.ENVIRONMENT_EXPRESSION_DATASETS) == [
        "microarray_brauer2008",
        "single_channel_microarray_causton2001",
    ]
    spec = runners.ENVIRONMENT_EXPRESSION_DATASETS["microarray_brauer2008"]
    assert (
        spec["root"]
        == brauer2008.DATASET_ROOT
        == "data/torchcell/microarray_brauer2008"
    )
    assert spec["provenance"].citation_key == brauer2008.CITATION_KEY
    assert spec["verify"]("/store", "/root") is sentinel
    assert seen == [("/store", "/root")]


def test_the_graded_essentiality_family_holds_the_two_graded_stores() -> None:
    """#909: Goodall 2018's unclear calls and Royet 2025's Table S4, each under its own
    dev-tree root and verified by its loader's graded entry point.
    """
    assert {
        name: spec["root"]
        for name, spec in runners.BACTERIAL_GRADED_ESSENTIALITY_DATASETS.items()
    } == {
        "graded_gene_essentiality_goodall2018": (
            "data/torchcell/graded_gene_essentiality_goodall2018"
        ),
        "graded_gene_essentiality_royet2025": (
            "data/torchcell/graded_gene_essentiality_royet2025"
        ),
    }
    assert {
        "graded_gene_essentiality_goodall2018",
        "graded_gene_essentiality_royet2025",
    } <= runners.bacterial_registry_names()
