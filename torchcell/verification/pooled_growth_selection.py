# torchcell/verification/pooled_growth_selection
# [[torchcell.verification.pooled_growth_selection]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/pooled_growth_selection
# Test file: tests/torchcell/verification/test_pooled_growth_selection.py
"""L0-L4 record-level verifier for pooled growth-selection reporter datasets (#1454).

For ``PooledGrowthSelectionReporterPhenotype`` datasets: a pooled reporter library whose
selectable reporter drives growth under selection, read as each sequence's log2 read
enrichment after the selection over before it. As in the sort-seq sibling
(:mod:`torchcell.verification.pooled_sort_seq`) the identity of a record is the SEQUENCE
rather than a well. The schema validator already rejects a non-finite enrichment, a
negative read count, an unlabeled uncertainty and an empty identifier at instantiation,
so L0 subsumes those. What this verifier adds is about the SET of records and the
genotype beside each one:

1. L1 ``sequence_uniqueness`` -- one record per ``sequence_id`` (the sibling's rule).
2. L1 ``count`` -- the record count against the caller's oracle.
3. L2 ``value_fidelity`` -- every enrichment finite. No range is imposed: a log2
   enrichment is unbounded on both sides and is not normalized to a reference sequence.
4. L2 ``released_values`` (caller) -- the stored enrichment and both read counts equal
   the released table's own, the bit-for-bit check that the loader transformed nothing.
5. L3 ``units_declared`` -- every record names its ``selection_units``, its
   ``reporter_gene`` and its ``readout``, and the readout is the growth-selection member.
6. L3 ``sequence_is_the_genotype`` -- each record's genotype carries exactly one
   UTR-bearing perturbation, its ``utr_variant_id`` equals the phenotype's
   ``sequence_id``, and its ``utr_sequence`` is non-empty unambiguous DNA.
7. L3 ``uncertainty_is_typed_or_gapped`` -- a record with no stored uncertainty carries
   the typed ``ProvenanceGap`` that says so.
8. L4 ``read_depth`` (caller) -- the smallest and median released read counts, reported
   rather than required: a thinly read sequence is still a released record.

The verifier is STREAMING over a factory of records: the random library runs to several
hundred thousand records and nothing here needs them all in memory at once.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Iterable
from typing import Any

from torchcell.verification.levels import l1_count, l2_value_fidelity
from torchcell.verification.pooled_sort_seq import _l1_sequence_uniqueness
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]

#: The ``ReporterReadout`` members a growth-selection assay may carry.
GROWTH_SELECTION_READOUTS: frozenset[str] = frozenset({"growth_selection"})

_DNA = frozenset("ACGT")
_UNCERTAINTY_FIELDS = frozenset(
    {"log2_growth_rate_uncertainty", "log2_growth_rate_uncertainty_type"}
)


def _l3_units_declared(records: Iterable[Record]) -> LevelResult:
    """L3: every record names its units, reporter and the growth-selection readout."""
    missing = 0
    not_selection: dict[str, int] = {}
    readouts: dict[str, int] = {}
    n = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        readout = str(phenotype.get("readout") or "")
        readouts[readout] = readouts.get(readout, 0) + 1
        if not (
            str(phenotype.get("selection_units") or "").strip()
            and str(phenotype.get("reporter_gene") or "").strip()
            and readout
        ):
            missing += 1
        elif readout not in GROWTH_SELECTION_READOUTS:
            not_selection[readout] = not_selection.get(readout, 0) + 1
    passed = missing == 0 and not not_selection
    return LevelResult(
        level=Level.L3,
        name="units_declared",
        passed=passed,
        message=(
            f"all {n} records name units, reporter and a growth-selection readout"
            if passed
            else f"{missing} records leave one unset and "
            f"{sum(not_selection.values())} name a readout that is not a growth "
            "selection"
        ),
        details={
            "n_records": n,
            "n_missing": missing,
            "readouts": readouts,
            "not_growth_selection": not_selection,
        },
    )


def _l3_sequence_is_the_genotype(records: Iterable[Record]) -> LevelResult:
    """L3: the genotype carries the record's own UTR sequence under its own id."""
    problems: list[dict[str, Any]] = []
    n_problems = 0
    n = 0
    lengths: dict[int, int] = {}
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        perturbations = record["experiment"]["genotype"]["perturbations"]
        with_utr = [p for p in perturbations if p.get("utr_sequence")]
        why = None
        if len(with_utr) != 1:
            why = f"{len(with_utr)} UTR-bearing perturbations"
        else:
            sequence = str(with_utr[0]["utr_sequence"])
            lengths[len(sequence)] = lengths.get(len(sequence), 0) + 1
            if with_utr[0].get("utr_variant_id") != phenotype.get("sequence_id"):
                why = "the genotype's variant id is not the phenotype's sequence id"
            elif set(sequence) - _DNA:
                why = "the UTR sequence is not unambiguous ACGT"
        if why is not None:
            n_problems += 1
            if len(problems) < 20:
                problems.append(
                    {"sequence_id": phenotype.get("sequence_id"), "why": why}
                )
    return LevelResult(
        level=Level.L3,
        name="sequence_is_the_genotype",
        passed=n_problems == 0,
        message=(
            f"all {n} records carry their own sequence on the genotype"
            if n_problems == 0
            else f"{n_problems} of {n} records do not"
        ),
        details={
            "n_records": n,
            "sequence_lengths": lengths,
            "n_problems": n_problems,
            "problems": problems,
        },
    )


def _l3_uncertainty_is_typed_or_gapped(records: Iterable[Record]) -> LevelResult:
    """L3: an absent uncertainty carries the typed gap that explains it."""
    silent: list[str] = []
    n_silent = 0
    n = 0
    n_typed = 0
    n_gapped = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        if phenotype.get("log2_growth_rate_uncertainty_type") is not None:
            n_typed += 1
            continue
        gapped = {
            str(gap.get("field")) for gap in phenotype.get("provenance_gaps") or []
        }
        if _UNCERTAINTY_FIELDS <= gapped:
            n_gapped += 1
            continue
        n_silent += 1
        if len(silent) < 20:
            silent.append(str(phenotype.get("sequence_id")))
    return LevelResult(
        level=Level.L3,
        name="uncertainty_is_typed_or_gapped",
        passed=n_silent == 0,
        message=(
            f"{n_typed} records carry a typed uncertainty and {n_gapped} a typed gap"
            if n_silent == 0
            else f"{n_silent} of {n} records leave the uncertainty a silent None"
        ),
        details={
            "n_records": n,
            "n_typed": n_typed,
            "n_gapped": n_gapped,
            "n_silent": n_silent,
            "silent": silent,
        },
    )


def l2_released_values(
    records: Iterable[Record],
    released: dict[str, tuple[float, int, int]],
    tolerance: float = 0.0,
) -> LevelResult:
    """L2: every record's enrichment and read counts are the release's own.

    ``released`` maps the release's sequence identifier to its
    ``(log2 growth rate, input reads, selection reads)``. A record keyed to a sequence
    the release does not list fails, and so does a released sequence no record carries:
    the store holds exactly what the release holds.
    """
    missing: list[str] = []
    drifted: list[dict[str, Any]] = []
    n_missing = 0
    n_drifted = 0
    n = 0
    worst = 0.0
    seen: set[str] = set()
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        sequence_id = str(phenotype["sequence_id"])
        if sequence_id not in released:
            n_missing += 1
            if len(missing) < 20:
                missing.append(sequence_id)
            continue
        seen.add(sequence_id)
        level, input_reads, selection_reads = released[sequence_id]
        delta = abs(float(phenotype["log2_growth_rate"]) - level)
        worst = max(worst, delta)
        if (
            delta > tolerance
            or int(phenotype["input_reads"]) != input_reads
            or int(phenotype["selection_reads"]) != selection_reads
        ):
            n_drifted += 1
            if len(drifted) < 20:
                drifted.append({"sequence_id": sequence_id, "delta": delta})
    n_unstored = len(released) - len(seen)
    passed = n_missing == 0 and n_drifted == 0 and n_unstored == 0
    return LevelResult(
        level=Level.L2,
        name="released_values",
        passed=passed,
        message=(
            f"all {n} records match the release's {len(released)} rows "
            f"(max |delta| {worst})"
            if passed
            else f"{n_missing} sequences are not in the release, {n_drifted} records "
            f"differ from it and {n_unstored} released rows are not stored"
        ),
        details={
            "n_records": n,
            "n_released": len(released),
            "max_abs_delta": worst,
            "n_not_in_release": n_missing,
            "n_drifted": n_drifted,
            "n_released_not_stored": n_unstored,
            "not_in_release": missing,
            "drifted": drifted,
        },
    )


def l4_read_depth(records: Iterable[Record]) -> LevelResult:
    """L4: the released read depth behind the enrichments (reported, not required)."""
    inputs: list[int] = []
    selections: list[int] = []
    for record in records:
        phenotype = record["experiment"]["phenotype"]
        inputs.append(int(phenotype["input_reads"]))
        selections.append(int(phenotype["selection_reads"]))
    n = len(inputs)
    details: dict[str, Any] = {"n_records": n}
    if n:
        details.update(
            {
                "min_input_reads": min(inputs),
                "median_input_reads": statistics.median(inputs),
                "min_selection_reads": min(selections),
                "median_selection_reads": statistics.median(selections),
                "n_zero_selection_reads": sum(1 for value in selections if value == 0),
            }
        )
    return LevelResult(
        level=Level.L4,
        name="read_depth",
        passed=True,
        message=(
            f"{n} records; smallest input read count {details['min_input_reads']}, "
            f"smallest selection read count {details['min_selection_reads']}"
            if n
            else "no records"
        ),
        details=details,
    )


def verify_pooled_growth_selection_dataset_streaming(
    records: Callable[[], Iterable[Record]],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
) -> VerificationReport:
    """Run the L0-L3 record-level gate for a pooled growth-selection dataset.

    ``records`` is a FACTORY, called once per pass, so a store larger than memory is
    never materialized. L2 ``released_values`` and L4 are added by the caller, which is
    the only side that knows the released file.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType
    from torchcell.verification.promoter_activity import l0_structural_streaming

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural_streaming(records(), validate))
    count = 0
    for _ in records():
        count += 1
    report.add(l1_count(count, expected_count))
    report.add(
        _l1_sequence_uniqueness(
            str(record["experiment"]["phenotype"]["sequence_id"])
            for record in records()
        )
    )
    report.add(
        l2_value_fidelity(
            (
                float(record["experiment"]["phenotype"]["log2_growth_rate"])
                for record in records()
            ),
            allow_nan=False,
        )
    )
    report.add(_l3_units_declared(records()))
    report.add(_l3_sequence_is_the_genotype(records()))
    report.add(_l3_uncertainty_is_typed_or_gapped(records()))
    return report
