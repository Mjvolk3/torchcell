# torchcell/verification/specific_productivity
# [[torchcell.verification.specific_productivity]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/specific_productivity
"""L0-L3 record-level verifier for specific-productivity datasets (Farasat 2014).

A biomass-specific product formation rate (``SpecificProductivityPhenotype``) is a
different physical quantity from a titer, so it has its own phenotype class and its own
family verifier, modeled on :mod:`torchcell.verification.product_titer`.
:func:`torchcell.verification.runners.run_specific_productivity` adds the L4
gene-universe containment on top of it (the universe belongs to the host a record's own
``genome_reference`` names, which is runner plumbing, not family plumbing; for an
all-heterologous pathway there is no host locus to contain and the set is empty).

What it checks, and why each rule is the same rule for every dataset of the family:

1. L0 ``structural`` -- every record validates against ``ExperimentType``.
2. L1 ``count`` -- the record count against the loader's own oracle.
3. L2 ``value_fidelity`` -- every stored rate is finite and non-negative.
4. L2 ``uncertainty_nonnegative`` -- every RELEASED uncertainty is finite and
   non-negative. Records that release none are not counted.
5. L2 ``se_is_the_uncertainty_over_sqrt_n`` -- the derived
   ``specific_productivity_se`` is exactly
   ``specific_productivity_uncertainty / sqrt(n_samples)`` within the dataset's own
   tolerance, and a record that releases no uncertainty stores no se.
6. L3 ``unit_is_the_pinned_unit`` -- the unit decision the dataset's note records.
7. L3 ``uncertainty_is_typed_or_gapped`` -- an uncertainty NUMBER and its TYPE are
   either both stored or both named in ``provenance_gaps``.
8. L3 ``replicate_design_is_sourced_or_gapped`` -- the same rule for ``n_samples`` and
   ``sample_unit``.
9. L3 ``heterologous_pathway_gene_counts`` -- the per-record count of heterologous
   pathway genes is one the dataset declares (3 for the crtEBI pathway), so a variant
   that lost its pathway fails.
10. L3 ``product_is_the_declared_one`` -- the measured product is the one the dataset
    is named for.
11. L3 ``replicate_id_names_one_replicate`` -- a record that carries a ``replicate_id``
    is ONE replicate (``n_samples`` 1) with no uncertainty, and a record that states an
    aggregate carries no ``replicate_id``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Sequence
from typing import Any

from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l2_value_fidelity,
    l3_convention,
)
from torchcell.verification.perturbation_families import (
    pathway_member_perturbation_types,
)
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]


def _phenotypes(records: Sequence[Record]) -> list[dict[str, Any]]:
    """The stored phenotype of every record, in record order."""
    return [record["experiment"]["phenotype"] for record in records]


def _gapped_fields(phenotype: dict[str, Any]) -> set[str]:
    """The field names this phenotype's typed ``ProvenanceGap`` entries name."""
    return {str(gap["field"]) for gap in phenotype["provenance_gaps"]}


def _l2_se_identity(records: Sequence[Record], tol: float) -> LevelResult:
    """L2: ``se == uncertainty / sqrt(n_samples)``, and nothing from nothing."""
    derived: list[dict[str, Any]] = []
    n_pairs = 0
    n_without = 0
    worst = 0.0
    for index, phenotype in enumerate(_phenotypes(records)):
        uncertainty = phenotype["specific_productivity_uncertainty"]
        se = phenotype["specific_productivity_se"]
        if uncertainty is None:
            n_without += 1
            if se is not None:
                derived.append({"index": index, "reason": "se without an uncertainty"})
            continue
        n_pairs += 1
        expected = float(uncertainty) / math.sqrt(float(phenotype["n_samples"]))
        difference = abs(float(se) - expected)
        worst = max(worst, difference)
        if difference > tol:
            derived.append(
                {"index": index, "se": se, "expected": expected, "diff": difference}
            )
    passed = not derived
    return LevelResult(
        level=Level.L2,
        name="se_is_the_uncertainty_over_sqrt_n",
        passed=passed,
        message=(
            f"{n_pairs} pairs agree within {tol} "
            "(specific_productivity_se == specific_productivity_uncertainty / "
            f"sqrt(n_samples)); {n_without} records release no uncertainty and store "
            "no se"
            if passed
            else f"{len(derived)} of {len(records)} records break the derivation"
        ),
        details={
            "tol": tol,
            "n_pairs": n_pairs,
            "n_without_uncertainty": n_without,
            "worst_abs_diff": worst,
            "worst": derived[:20],
        },
    )


def _l3_replicate_id_names_one_replicate(
    phenotypes: Sequence[dict[str, Any]],
) -> LevelResult:
    """L3: a labeled record is one replicate; an aggregate carries no label."""
    labeled = [
        phenotype
        for phenotype in phenotypes
        if phenotype.get("replicate_id") is not None
    ]
    bad_labeled = [
        phenotype
        for phenotype in labeled
        if phenotype["n_samples"] != 1
        or phenotype["specific_productivity_uncertainty"] is not None
        or phenotype["specific_productivity_se"] is not None
    ]
    bad_aggregates = [
        phenotype
        for phenotype in phenotypes
        if phenotype.get("replicate_id") is None
        and phenotype["n_samples"] == 1
        and phenotype["specific_productivity_uncertainty"] is not None
    ]
    passed = not bad_labeled and not bad_aggregates
    return l3_convention(
        "replicate_id_names_one_replicate",
        passed,
        detail=(
            f"{len(labeled)} of {len(phenotypes)} records carry a replicate_id; each "
            "one must be a single replicate (n_samples 1) with no uncertainty, and an "
            f"aggregate must carry none. {len(bad_labeled)} labeled records break it "
            f"and {len(bad_aggregates)} single-sample records carry an uncertainty with "
            "no label"
        ),
    )


def verify_specific_productivity_dataset(
    records: Sequence[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    productivity_unit: str,
    productivity_unit_detail: str,
    se_tol: float,
    pathway_gene_counts: Collection[int],
    product_names: Collection[str],
) -> VerificationReport:
    """Run the family's L0-L3 gate over a built specific-productivity store.

    ``productivity_unit_detail``, ``se_tol``, ``pathway_gene_counts`` and
    ``product_names`` come from the dataset's own note. L4 is the caller's.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    phenotypes = _phenotypes(records)

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural((record["experiment"] for record in records), validate))
    report.add(l1_count(len(records), expected_count))
    report.add(
        l2_value_fidelity(
            [float(phenotype["specific_productivity"]) for phenotype in phenotypes],
            minimum=0.0,
        )
    )
    uncertainties = [
        float(phenotype["specific_productivity_uncertainty"])
        for phenotype in phenotypes
        if phenotype["specific_productivity_uncertainty"] is not None
    ]
    report.add(
        l2_value_fidelity(uncertainties, minimum=0.0).model_copy(
            update={"name": "uncertainty_nonnegative"}
        )
    )
    report.add(_l2_se_identity(records, se_tol))

    units = {str(phenotype["specific_productivity_unit"]) for phenotype in phenotypes}
    report.add(
        l3_convention(
            "unit_is_the_pinned_unit",
            units == {productivity_unit},
            detail=f"stored units {sorted(units)}; {productivity_unit_detail}",
        )
    )
    report.add(
        l3_convention(
            "uncertainty_is_typed_or_gapped",
            all(
                (
                    phenotype["specific_productivity_uncertainty"] is not None
                    and phenotype["specific_productivity_uncertainty_type"] is not None
                )
                or (
                    phenotype["specific_productivity_uncertainty"] is None
                    and phenotype["specific_productivity_uncertainty_type"] is None
                    and {
                        "specific_productivity_uncertainty",
                        "specific_productivity_uncertainty_type",
                    }
                    <= _gapped_fields(phenotype)
                )
                for phenotype in phenotypes
            ),
            detail=(
                "an uncertainty number and its type are both stored, or both named in "
                "provenance_gaps; a number without its type is unreadable"
            ),
        )
    )
    report.add(
        l3_convention(
            "replicate_design_is_sourced_or_gapped",
            all(
                (
                    phenotype["n_samples"] is not None
                    and phenotype["sample_unit"] is not None
                )
                or (
                    phenotype["n_samples"] is None
                    and phenotype["sample_unit"] is None
                    and {"n_samples", "sample_unit"} <= _gapped_fields(phenotype)
                )
                for phenotype in phenotypes
            ),
            detail=(
                "a replicate count and what one replicate IS are both stored, or both "
                "named in provenance_gaps"
            ),
        )
    )
    pathway_members = pathway_member_perturbation_types()
    counts = {
        sum(
            1
            for perturbation in record["experiment"]["genotype"]["perturbations"]
            if perturbation["perturbation_type"] in pathway_members
        )
        for record in records
    }
    report.add(
        l3_convention(
            "heterologous_pathway_gene_counts",
            counts <= set(pathway_gene_counts),
            detail=(
                f"per-record heterologous pathway gene counts {sorted(counts)}; the "
                f"dataset declares {sorted(pathway_gene_counts)}"
            ),
        )
    )
    report.add(_l3_replicate_id_names_one_replicate(phenotypes))
    products = {str(phenotype["product"]["name"]) for phenotype in phenotypes}
    report.add(
        l3_convention(
            "product_is_the_declared_one",
            products <= set(product_names),
            detail=(
                f"stored products {sorted(products)}; the dataset measures "
                f"{sorted(product_names)}"
            ),
        )
    )
    return report


__all__ = ["Record", "verify_specific_productivity_dataset"]
