# tests/torchcell/verification/test_specific_productivity.py
# [[tests.torchcell.verification.test_specific_productivity]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_specific_productivity.py
"""The shared specific-productivity family verifier, on synthetic records.

Every record here is a real ``SpecificProductivityExperiment`` dump: a three-gene
heterologous crtEBI pathway on an MG1655 assembly pin, one culture of neurosporene whose
biomass-specific productivity is measured in ``ug/gDCW/h``. The baseline pair carries a
released sample SD with a derived ``specific_productivity_se`` and the gapped pair has
the replicate design sourced or typed with no uncertainty number, so one battery covers
both. With SD 3.0 over n=4 the derived SE is exactly 1.5, so the L2 identity holds at any
tolerance and fails by 0.2 when the stored SE is nudged to 1.7.
"""

from __future__ import annotations

from typing import Any, Literal

import pytest

from torchcell.datamodels.media import LB
from torchcell.datamodels.schema import (
    Compound,
    CultureEnvironment,
    Genotype,
    Localization,
    RbsVariantPathwayPerturbation,
    ReferenceGenome,
    SampleUnit,
    SpecificProductivityExperiment,
    SpecificProductivityExperimentReference,
    SpecificProductivityPhenotype,
    SpecificProductivityUnit,
    Temperature,
    UncertaintyType,
)
from torchcell.verification.report import Level, Provenance
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason
from torchcell.verification.specific_productivity import (
    verify_specific_productivity_dataset,
)

Record = dict[str, Any]
PROV = Provenance(
    source_uri="test://synthetic", citation_key="specificProductivityTest2026"
)
PRODUCT = "neurosporene"
PATHWAY_GENES = ("crtE", "crtB", "crtI")
NAMESPACE: Literal["ecoli_k12_mg1655_bnumber"] = "ecoli_k12_mg1655_bnumber"
UNIT_ENUM = SpecificProductivityUnit.ug_per_gdcw_per_h
UNIT = UNIT_ENUM.value
REFERENCE = ReferenceGenome(
    species="Escherichia coli",
    strain="MG1655",
    assembly_set="ecoli_K12_MG1655_ASM584v2",
    assembly_accession="GCA_000005845.2",
)


def _environment() -> CultureEnvironment:
    return CultureEnvironment(
        media=LB, temperature=Temperature(value=30.0), duration_hours=7.0
    )


def _placement_gap() -> ProvenanceGap:
    """The typed absence of a per-variant RBS sequence, for a fixture's leaf."""
    return ProvenanceGap(
        field="placement",
        reason=ProvenanceGapReason.not_released_by_primary,
        note="the fixture's leaf points at no deposited construct sequence",
    )


def _genotype(tir_au: float = 12345.0) -> Genotype:
    return Genotype(
        perturbations=[
            RbsVariantPathwayPerturbation(
                systematic_gene_name=gene,
                perturbed_gene_name=gene,
                gene_namespace=NAMESPACE,
                source_organism="Rhodobacter sphaeroides 2.4.1",
                is_heterologous=True,
                localization=Localization.episomal_replicon,
                pathway_name="neurosporene biosynthesis (crtEBI)",
                promoter_name="araC-pBAD",
                copy_number=1.0,
                placement=None,
                predicted_translation_initiation_rate_au=tir_au * (i + 1),
                translation_rate_prediction_method="RBS Calculator v1.1",
                provenance_gaps=[_placement_gap()],
            )
            for i, gene in enumerate(PATHWAY_GENES)
        ]
    )


def _phenotype(
    rate: float, *, uncertainty: float | None, n_samples: int | None
) -> SpecificProductivityPhenotype:
    """A released-SD phenotype, or the all-gapped one a design-only source gives."""
    if uncertainty is None:
        return SpecificProductivityPhenotype(
            product=Compound(name=PRODUCT),
            specific_productivity=rate,
            specific_productivity_unit=UNIT_ENUM,
            n_samples=None,
            sample_unit=None,
            provenance_gaps=[
                ProvenanceGap(
                    field=field, reason=ProvenanceGapReason.not_reported_by_primary
                )
                for field in (
                    "specific_productivity_uncertainty",
                    "specific_productivity_uncertainty_type",
                    "n_samples",
                    "sample_unit",
                )
            ],
        )
    assert n_samples is not None
    return SpecificProductivityPhenotype(
        product=Compound(name=PRODUCT),
        specific_productivity=rate,
        specific_productivity_unit=UNIT_ENUM,
        specific_productivity_uncertainty=uncertainty,
        specific_productivity_uncertainty_type=UncertaintyType.sample_sd,
        specific_productivity_se=uncertainty / n_samples**0.5,
        n_samples=n_samples,
        sample_unit=SampleUnit.biological_replicate,
    )


def _record(
    rate: float, *, uncertainty: float | None = 3.0, n_samples: int | None = 4
) -> Record:
    phenotype = _phenotype(rate, uncertainty=uncertainty, n_samples=n_samples)
    return {
        "experiment": SpecificProductivityExperiment(
            dataset_name="synthetic_specific_productivity",
            genotype=_genotype(),
            environment=_environment(),
            phenotype=phenotype,
        ).model_dump(),
        "reference": SpecificProductivityExperimentReference(
            dataset_name="synthetic_specific_productivity",
            genome_reference=REFERENCE,
            environment_reference=_environment(),
            phenotype_reference=_phenotype(100.0, uncertainty=1.0, n_samples=4),
        ).model_dump(),
    }


def _verify(records: list[Record], **overrides: Any) -> Any:
    kwargs: dict[str, Any] = {
        "dataset_name": "synthetic_specific_productivity",
        "provenance": PROV,
        "expected_count": len(records),
        "productivity_unit": UNIT,
        "productivity_unit_detail": "ug of neurosporene per gDCW per hour",
        "se_tol": 1e-9,
        "pathway_gene_counts": (len(PATHWAY_GENES),),
        "product_names": (PRODUCT,),
    }
    kwargs.update(overrides)
    return verify_specific_productivity_dataset(records, **kwargs)


RULE_NAMES = [
    "structural",
    "count",
    "value_fidelity",
    "uncertainty_nonnegative",
    "se_is_the_uncertainty_over_sqrt_n",
    "unit_is_the_pinned_unit",
    "uncertainty_is_typed_or_gapped",
    "replicate_design_is_sourced_or_gapped",
    "heterologous_pathway_gene_counts",
    "replicate_id_names_one_replicate",
    "product_is_the_declared_one",
]


def test_the_gate_names_every_rule_once_and_covers_l0_to_l3() -> None:
    """Eleven rules in a fixed order; L4 is the caller's."""
    report = _verify([_record(200.0), _record(150.0, uncertainty=None, n_samples=None)])
    assert [result.name for result in report.results] == RULE_NAMES
    assert report.levels_covered == {Level.L0, Level.L1, Level.L2, Level.L3}
    assert report.passed


def test_the_se_identity_counts_released_pairs_and_gapped_records_apart() -> None:
    """Three released SDs are checked value by value; one gapped record derives none."""
    records = [
        _record(200.0),
        _record(210.0),
        _record(220.0),
        _record(150.0, uncertainty=None, n_samples=None),
    ]
    result = next(
        r
        for r in _verify(records).results
        if r.name == "se_is_the_uncertainty_over_sqrt_n"
    )
    assert result.passed
    assert result.details["n_pairs"] == 3
    assert result.details["n_without_uncertainty"] == 1
    assert result.details["worst_abs_diff"] == 0.0
    assert "3 pairs agree within 1e-09" in result.message


def test_the_se_identity_fails_a_stored_se_that_is_not_sd_over_sqrt_n() -> None:
    """1.7 against the 1.5 that SD 3.0 over n=4 implies: a 0.2 disagreement, named."""
    records = [_record(200.0), _record(210.0)]
    records[1]["experiment"]["phenotype"]["specific_productivity_se"] = 1.7
    result = next(
        r
        for r in _verify(records).results
        if r.name == "se_is_the_uncertainty_over_sqrt_n"
    )
    assert not result.passed
    assert result.message == "1 of 2 records break the derivation"
    assert result.details["worst"] == [
        {"index": 1, "se": 1.7, "expected": 1.5, "diff": pytest.approx(0.2)}
    ]
    assert result.details["worst_abs_diff"] == pytest.approx(0.2)


def test_the_se_identity_fails_an_se_derived_from_no_uncertainty() -> None:
    """A gapped record that still carries an se is a fabricated precision."""
    records = [_record(150.0, uncertainty=None, n_samples=None)]
    records[0]["experiment"]["phenotype"]["specific_productivity_se"] = 0.9
    result = next(
        r
        for r in _verify(records).results
        if r.name == "se_is_the_uncertainty_over_sqrt_n"
    )
    assert not result.passed
    assert result.details["worst"] == [
        {"index": 0, "reason": "se without an uncertainty"}
    ]


def test_a_rate_below_zero_and_a_count_off_the_oracle_both_fail() -> None:
    """L2 fidelity is floored at zero and L1 is the loader's own oracle."""
    records = [_record(200.0)]
    records[0]["experiment"]["phenotype"]["specific_productivity"] = -1.0
    report = _verify(records, expected_count=2)
    failed = {result.name for result in report.results if not result.passed}
    assert failed == {"structural", "count", "value_fidelity"}


def test_a_negative_released_uncertainty_fails_its_own_rule() -> None:
    """The uncertainty rule is separate so a gapped record never dilutes it."""
    records = [_record(200.0), _record(150.0, uncertainty=None, n_samples=None)]
    records[0]["experiment"]["phenotype"]["specific_productivity_uncertainty"] = -3.0
    report = _verify(records)
    uncertainty = next(r for r in report.results if r.name == "uncertainty_nonnegative")
    assert not uncertainty.passed
    assert uncertainty.details["n_values"] == 1


def test_the_unit_rule_pins_the_dataset_s_own_decision() -> None:
    """A store in a wrong unit fails, and the detail names both."""
    records = [_record(200.0)]
    records[0]["experiment"]["phenotype"]["specific_productivity_unit"] = "mg/gDCW/h"
    result = next(
        r for r in _verify(records).results if r.name == "unit_is_the_pinned_unit"
    )
    assert not result.passed
    assert "mg/gDCW/h" in result.message


def test_an_uncertainty_number_without_its_type_is_refused() -> None:
    """Both halves are stored or both are gapped; a bare number is unreadable."""
    records = [_record(200.0)]
    records[0]["experiment"]["phenotype"]["specific_productivity_uncertainty_type"] = (
        None
    )
    report = _verify(records)
    assert not next(
        r for r in report.results if r.name == "uncertainty_is_typed_or_gapped"
    ).passed


def test_an_unsourced_replicate_count_without_a_gap_is_refused() -> None:
    """A silent None is indistinguishable from 'not applicable', so it fails."""
    records = [_record(150.0, uncertainty=None, n_samples=None)]
    records[0]["experiment"]["phenotype"]["provenance_gaps"] = [
        gap
        for gap in records[0]["experiment"]["phenotype"]["provenance_gaps"]
        if gap["field"] not in {"n_samples", "sample_unit"}
    ]
    report = _verify(records)
    failed = {result.name for result in report.results if not result.passed}
    assert failed == {"replicate_design_is_sourced_or_gapped"}


def test_a_lost_pathway_gene_and_a_second_product_both_fail() -> None:
    """A variant missing its pathway, and two products under one label."""
    records = [_record(200.0), _record(210.0)]
    perturbations = records[0]["experiment"]["genotype"]["perturbations"]
    records[0]["experiment"]["genotype"]["perturbations"] = perturbations[:1]
    records[1]["experiment"]["phenotype"]["product"]["name"] = "lycopene"
    report = _verify(records)
    failed = {result.name for result in report.results if not result.passed}
    assert failed == {"heterologous_pathway_gene_counts", "product_is_the_declared_one"}


def test_a_record_that_does_not_validate_fails_l0_only() -> None:
    """L0 reports the schema failure as data; the value rules still read the dump."""
    records = [_record(200.0)]
    records[0]["experiment"]["phenotype"]["specific_productivity_unit"] = "furlongs"
    report = _verify(records)
    structural = next(r for r in report.results if r.name == "structural")
    assert not structural.passed
    assert structural.details["n_failures"] == 1
