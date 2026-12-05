# torchcell/verification/protein_interaction_score
# [[torchcell.verification.protein_interaction_score]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/protein_interaction_score
# Test file: tests/torchcell/verification/test_protein_interaction_score.py
"""L0-L4 record-level verifier for pooled protein-interaction score datasets (#1401).

For ``ProteinInteractionScorePhenotype`` datasets: a pooled protein-fragment
complementation selection read by sequencing (Diss 2018 deepPCA), in which one record is
one variant combination of the two interacting proteins in one replicate selection. The
schema validator already rejects a non-finite score, a blank assay name, a negative
count and a count with no unit at instantiation, so L0 subsumes those. What this
verifier adds is about the SET of records and the genotype beside each one:

1. L1 ``count`` -- the record count against the caller's oracle.
2. L1 ``variant_replicate_uniqueness`` -- one record per (variant combination, library,
   replicate). A pooled library has no well, so the genotype's own variant statement is
   the identity, and two records sharing it within one replicate would be one
   measurement stored twice.
3. L2 ``value_fidelity`` -- every stated score finite.
4. L2 ``released_values`` (caller) -- the stored score and the two counts behind it
   equal the released table's own, record for record, and every released measurement is
   stored: the bit-for-bit check that the loader transformed and dropped nothing.
5. L3 ``units_declared`` -- every record names its assay, its score definition and the
   two proteins, and one ``measurement_type`` and one interactor pair hold across the
   store, so two complementation systems never share a scale.
6. L3 ``interactors_are_on_the_genotype`` -- each interactor the phenotype names is a
   gene the record's genotype carries a perturbation of, so the pair the score reads is
   the pair the strain holds.
7. L3 ``replicate_design_is_stated`` -- every record says which ONE replicate it is
   (``replicate_id``) or how many it aggregates (``n_samples``); a score that states
   neither does not say what it is a measurement of.
8. L3 ``score_is_stated_or_gapped`` -- an absent score carries its typed gap, and a
   stated one carries none.
9. L4 ``count_coverage`` (caller) -- how many records carry the release's input and
   output counts, and how many scores rest on zero output observations: reported, not
   required, because a thin count is the release's own statement about a score.

The verifier is STREAMING over a factory of records: a variant library runs to hundreds
of thousands of records and nothing here needs them all in memory at once.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from torchcell.verification.levels import l1_count, l2_value_fidelity
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]

#: The identity of one record: its (gene, variant) statements in genotype order, the
#: library it was selected in and the replicate it is. A wild-type gene has variant "".
RecordKey = tuple[tuple[tuple[str, str], ...], str, str]

#: What the release prints for one record: the score, the input and the output count.
Released = tuple[float, int | None, int | None]


def record_key(record: Record) -> RecordKey:
    """The identity key of one stored record, read from its genotype and phenotype."""
    experiment = record["experiment"]
    phenotype = experiment["phenotype"]
    return (
        tuple(
            (str(p.get("perturbed_gene_name") or ""), str(p.get("variant") or ""))
            for p in experiment["genotype"]["perturbations"]
        ),
        str(phenotype.get("library_id") or ""),
        str(phenotype.get("replicate_id") or ""),
    )


def _l1_variant_replicate_uniqueness(keys: Iterable[RecordKey]) -> LevelResult:
    """L1: one record per (variant combination, library, replicate)."""
    seen: set[RecordKey] = set()
    duplicates: list[str] = []
    n = 0
    for key in keys:
        n += 1
        if key in seen:
            if len(duplicates) < 20:
                duplicates.append(repr(key))
            continue
        seen.add(key)
    return LevelResult(
        level=Level.L1,
        name="variant_replicate_uniqueness",
        passed=n == len(seen),
        message=(
            f"{n} records over {len(seen)} distinct (variants, library, replicate) keys"
            if n == len(seen)
            else f"{n - len(seen)} of {n} records repeat a key"
        ),
        details={"n_records": n, "n_keys": len(seen), "duplicates": duplicates},
    )


def _l3_units_declared(records: Iterable[Record]) -> LevelResult:
    """L3: every record names assay, score definition and proteins; one of each."""
    missing = 0
    measurement_types: dict[str, int] = {}
    pairs: dict[str, int] = {}
    n = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        measurement_type = str(phenotype.get("measurement_type") or "").strip()
        interactor_a = str(phenotype.get("interactor_a") or "").strip()
        interactor_b = str(phenotype.get("interactor_b") or "").strip()
        if not (
            measurement_type
            and str(phenotype.get("score_units") or "").strip()
            and interactor_a
            and interactor_b
        ):
            missing += 1
        measurement_types[measurement_type] = (
            measurement_types.get(measurement_type, 0) + 1
        )
        pair = f"{interactor_a} x {interactor_b}"
        pairs[pair] = pairs.get(pair, 0) + 1
    passed = missing == 0 and len(measurement_types) <= 1 and len(pairs) <= 1
    return LevelResult(
        level=Level.L3,
        name="units_declared",
        passed=passed,
        message=(
            f"all {n} records name one assay, its score definition and one protein pair"
            if passed
            else f"{missing} records leave a name unset; {len(measurement_types)} "
            f"measurement types and {len(pairs)} protein pairs in one store"
        ),
        details={
            "n_records": n,
            "n_missing": missing,
            "measurement_types": measurement_types,
            "interactor_pairs": pairs,
        },
    )


def _l3_interactors_are_on_the_genotype(records: Iterable[Record]) -> LevelResult:
    """L3: each named interactor is a gene the genotype carries a perturbation of.

    Names are compared case-insensitively: the phenotype names the proteins as the
    source's prose does (``Fos``), the genotype names the genes (``FOS``).
    """
    problems: list[dict[str, Any]] = []
    n_problems = 0
    n = 0
    for record in records:
        n += 1
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        carried = {
            str(p.get("perturbed_gene_name") or "").casefold()
            for p in experiment["genotype"]["perturbations"]
        }
        absent = [
            name
            for name in (phenotype.get("interactor_a"), phenotype.get("interactor_b"))
            if str(name or "").casefold() not in carried
        ]
        if absent:
            n_problems += 1
            if len(problems) < 20:
                problems.append({"key": repr(record_key(record)), "absent": absent})
    return LevelResult(
        level=Level.L3,
        name="interactors_are_on_the_genotype",
        passed=n_problems == 0,
        message=(
            f"all {n} records carry both interactors on the genotype"
            if n_problems == 0
            else f"{n_problems} of {n} records name an interactor the genotype lacks"
        ),
        details={"n_records": n, "n_problems": n_problems, "problems": problems},
    )


def _l3_replicate_design_is_stated(records: Iterable[Record]) -> LevelResult:
    """L3: a record is one replicate (``replicate_id``) or an aggregate (``n_samples``)."""
    n = 0
    n_replicate = 0
    n_aggregate = 0
    replicates: dict[str, int] = {}
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        replicate_id = phenotype.get("replicate_id")
        if replicate_id is not None:
            n_replicate += 1
            replicates[str(replicate_id)] = replicates.get(str(replicate_id), 0) + 1
        elif phenotype.get("n_samples") is not None:
            n_aggregate += 1
    n_neither = n - n_replicate - n_aggregate
    return LevelResult(
        level=Level.L3,
        name="replicate_design_is_stated",
        passed=n_neither == 0,
        message=(
            f"{n_replicate} per-replicate records and {n_aggregate} aggregates"
            if n_neither == 0
            else f"{n_neither} of {n} records state neither a replicate nor an n"
        ),
        details={
            "n_records": n,
            "n_per_replicate": n_replicate,
            "n_aggregate": n_aggregate,
            "n_neither": n_neither,
            "records_per_replicate": replicates,
        },
    )


def _l3_score_is_stated_or_gapped(records: Iterable[Record]) -> LevelResult:
    """L3: an absent score carries its typed gap, and a stated one carries none."""
    n = 0
    n_stated = 0
    n_gapped = 0
    problems: list[dict[str, Any]] = []
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        gapped = "interaction_score" in {
            str(gap.get("field")) for gap in phenotype.get("provenance_gaps") or []
        }
        stated = phenotype.get("interaction_score") is not None
        if stated and not gapped:
            n_stated += 1
        elif not stated and gapped:
            n_gapped += 1
        elif len(problems) < 20:
            problems.append(
                {
                    "key": repr(record_key(record)),
                    "why": (
                        "a stated score also carries a gap"
                        if stated
                        else "an absent score carries no gap"
                    ),
                }
            )
    n_problems = n - n_stated - n_gapped
    return LevelResult(
        level=Level.L3,
        name="score_is_stated_or_gapped",
        passed=n_problems == 0,
        message=(
            f"{n_stated} records state a score and {n_gapped} carry a typed gap"
            if n_problems == 0
            else f"{n_problems} of {n} records are neither stated nor gapped"
        ),
        details={
            "n_records": n,
            "n_stated": n_stated,
            "n_gapped": n_gapped,
            "problems": problems,
        },
    )


def l2_released_values(
    records: Iterable[Record],
    released: dict[RecordKey, Released],
    tolerance: float = 0.0,
) -> LevelResult:
    """L2: the store and the release hold the same measurements with the same numbers.

    ``released`` maps each released measurement's key to its score and its two counts.
    A stored record whose key the release does not list fails, a released measurement no
    record holds fails, and so does a score or a count that differs.
    """
    not_in_release: list[str] = []
    drifted: list[dict[str, Any]] = []
    n_not_in_release = 0
    n_drifted = 0
    seen: set[RecordKey] = set()
    n = 0
    worst = 0.0
    for record in records:
        n += 1
        key = record_key(record)
        if key not in released:
            n_not_in_release += 1
            if len(not_in_release) < 20:
                not_in_release.append(repr(key))
            continue
        seen.add(key)
        phenotype = record["experiment"]["phenotype"]
        score, input_count, output_count = released[key]
        stored = phenotype.get("interaction_score")
        delta = float("inf") if stored is None else abs(float(stored) - score)
        worst = max(worst, delta)
        counts_agree = (
            phenotype.get("input_count") == input_count
            and phenotype.get("output_count") == output_count
        )
        if delta > tolerance or not counts_agree:
            n_drifted += 1
            if len(drifted) < 20:
                drifted.append(
                    {"key": repr(key), "delta": delta, "counts_agree": counts_agree}
                )
    n_missing = len(released) - len(seen)
    missing = (
        [repr(key) for key in released if key not in seen][:20] if n_missing else []
    )
    passed = n_not_in_release == 0 and n_drifted == 0 and n_missing == 0
    return LevelResult(
        level=Level.L2,
        name="released_values",
        passed=passed,
        message=(
            f"all {n} records match the {len(released)} released measurements "
            f"(max |delta| {worst}; counts equal)"
            if passed
            else f"{n_not_in_release} records are not in the release, {n_drifted} "
            f"differ from it and {n_missing} released measurements are not stored"
        ),
        details={
            "n_records": n,
            "n_released": len(released),
            "max_abs_delta": worst,
            "n_not_in_release": n_not_in_release,
            "n_drifted": n_drifted,
            "n_not_stored": n_missing,
            "not_in_release": not_in_release,
            "drifted": drifted,
            "not_stored": missing,
        },
    )


def l4_count_coverage(records: Iterable[Record]) -> LevelResult:
    """L4: how many records carry the released counts (reported, not required)."""
    n = 0
    n_with = 0
    n_zero_output = 0
    smallest_input: int | None = None
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        input_count = phenotype.get("input_count")
        output_count = phenotype.get("output_count")
        if input_count is None or output_count is None:
            continue
        n_with += 1
        if int(output_count) == 0:
            n_zero_output += 1
        value = int(input_count)
        smallest_input = value if smallest_input is None else min(smallest_input, value)
    return LevelResult(
        level=Level.L4,
        name="count_coverage",
        passed=True,
        message=(
            f"{n_with} of {n} records carry the release's input and output counts; "
            f"{n_zero_output} scores rest on zero output observations"
            + (
                f" (smallest input {smallest_input})"
                if smallest_input is not None
                else ""
            )
        ),
        details={
            "n_records": n,
            "n_with_counts": n_with,
            "n_zero_output": n_zero_output,
            "smallest_input": smallest_input,
        },
    )


def verify_protein_interaction_score_dataset_streaming(
    records: Callable[[], Iterable[Record]],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
) -> VerificationReport:
    """Run the L0-L3 record-level gate for a pooled protein-interaction score dataset.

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
        _l1_variant_replicate_uniqueness(record_key(record) for record in records())
    )
    report.add(
        l2_value_fidelity(
            (
                record["experiment"]["phenotype"]["interaction_score"]
                for record in records()
                if record["experiment"]["phenotype"]["interaction_score"] is not None
            ),
            allow_nan=False,
        )
    )
    report.add(_l3_units_declared(records()))
    report.add(_l3_interactors_are_on_the_genotype(records()))
    report.add(_l3_replicate_design_is_stated(records()))
    report.add(_l3_score_is_stated_or_gapped(records()))
    return report
