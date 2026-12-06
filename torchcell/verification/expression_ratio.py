# torchcell/verification/expression_ratio
# [[torchcell.verification.expression_ratio]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/expression_ratio
# Test file: tests/torchcell/verification/test_expression_ratio.py
"""L0-L3 record-level verifier for ratio-only two-channel microarray datasets.

The family is ``MicroarrayExpressionRatioPhenotype``: a per-identifier log2 ratio of a
culture against a reference the release names, with no channel intensities, no
dispersion and no score (Airoldi 2016, GEO GSE57293). The checks reuse
:mod:`torchcell.verification.levels` and assert the family's own conventions:

1. ``ratio_finite`` -- every stored log2 ratio is a finite number.
2. ``reference_keys_match_experiment`` -- a record's reference carries exactly the
   identifiers its experiment carries.
3. ``reference_ratio_zero`` -- a reference is not hybridized against itself, so its
   ratio is the neutral 0 for every identifier.

:func:`l2_released_ratio_fidelity` is the exact comparison with the release: every
released array's value column is stored once, under its released identifiers and with
its released values. A record carries no array accession, so the comparison is between
the two multisets of columns and does not depend on the store's key order.

The identifiers are the release's own (a platform ``ID_REF``, an ORF, a gene symbol);
nothing here consults a genome, so the family has no deletion-orientation rule and no
gene-universe rule.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l2_value_fidelity,
    l3_convention,
)
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

# One LMDB entry: {"experiment": {...}, "reference": {...}, "publication": {...}}.
Record = Mapping[str, Any]
Column = tuple[tuple[str, float], ...]


def column_key(values: Mapping[str, float]) -> Column:
    """One array's value column as an order-free, exactly comparable key."""
    return tuple(sorted((str(k), float(v)) for k, v in values.items()))


def _l2_reference_keys(records: Sequence[Record]) -> LevelResult:
    """L2: every reference is keyed by exactly its experiment's identifiers."""
    bad = [
        i
        for i, rec in enumerate(records)
        if set(rec["reference"]["phenotype_reference"]["expression_log2_ratio"])
        != set(rec["experiment"]["phenotype"]["expression_log2_ratio"])
    ]
    return LevelResult(
        level=Level.L2,
        name="reference_keys_match_experiment",
        passed=not bad,
        message=(
            f"all {len(records)} references carry their experiment's identifiers"
            if not bad
            else f"{len(bad)}/{len(records)} references are keyed unlike their record"
        ),
        details={"n_records": len(records), "bad_indices": bad[:20]},
    )


def _l3_reference_zero(records: Sequence[Record]) -> LevelResult:
    """L3: every reference log2 ratio is exactly 0."""
    worst = 0.0
    n = 0
    for rec in records:
        reference = rec["reference"]["phenotype_reference"]
        for value in reference["expression_log2_ratio"].values():
            n += 1
            worst = max(worst, abs(float(value)))
    return l3_convention(
        "reference_ratio_zero",
        worst == 0.0,
        detail=(
            f"reference log2 ratio == 0 for all {n} values"
            if worst == 0.0
            else f"max|reference log2 ratio|={worst:.3g} over {n} values"
        ),
    )


def l2_released_ratio_fidelity(
    records: Sequence[Record], released: Sequence[Mapping[str, float]]
) -> LevelResult:
    """L2: the stored value columns are exactly the released ones, each stored once.

    ``released`` is one identifier -> value mapping per released array. Both sides are
    compared as multisets of whole columns, so two arrays that happen to carry
    identical columns must both be stored.
    """
    stored = Counter(
        column_key(rec["experiment"]["phenotype"]["expression_log2_ratio"])
        for rec in records
    )
    source = Counter(column_key(column) for column in released)
    not_stored = sum((source - stored).values())
    not_released = sum((stored - source).values())
    n_values = sum(len(column) for column in released)
    passed = not_stored == 0 and not_released == 0
    return LevelResult(
        level=Level.L2,
        name="released_ratio_fidelity",
        passed=passed,
        message=(
            f"all {len(released)} released arrays ({n_values} values) are stored "
            "exactly, each once"
            if passed
            else f"{not_stored} released arrays are not stored as released; "
            f"{not_released} stored records match no released array"
        ),
        details={
            "n_released_arrays": len(released),
            "n_released_values": n_values,
            "n_stored_records": len(records),
            "released_not_stored": not_stored,
            "stored_not_released": not_released,
        },
    )


def verify_expression_ratio_dataset(
    records: Sequence[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
) -> VerificationReport:
    """Run the family's L0-L3 gate for one ratio-only microarray dataset.

    Args:
        records: the per-LMDB-entry dicts (experiment/reference/publication).
        dataset_name: dataset identity for the report.
        provenance: where the records came from.
        expected_count: the record-count oracle.

    Returns:
        A :class:`VerificationReport`; the caller adds the released-value comparison
        and any dataset-specific rule.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural((rec["experiment"] for rec in records), validate))
    report.add(l1_count(len(records), expected_count))
    ratios = [
        float(v)
        for rec in records
        for v in rec["experiment"]["phenotype"]["expression_log2_ratio"].values()
    ]
    report.add(
        l2_value_fidelity(ratios, allow_nan=False).model_copy(
            update={"name": "ratio_finite"}
        )
    )
    report.add(_l2_reference_keys(records))
    report.add(_l3_reference_zero(records))
    return report
