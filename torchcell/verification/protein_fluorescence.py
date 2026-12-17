# torchcell/verification/protein_fluorescence
# [[torchcell.verification.protein_fluorescence]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/protein_fluorescence
# Test file: tests/torchcell/verification/test_protein_fluorescence.py
"""L0-L4 record-level verifier for protein-fluorescence (tagged-protein) datasets.

For ``ProteinFluorescencePhenotype`` datasets: a library where each strain carries one
ORF fused to a fluorescent protein, and the stored number summarizes that fusion's
signal over the strain's imaged cells in one imaging session. The schema validator
already rejects a non-finite signal, an unlabelled uncertainty and a blank reporter,
so what is left to verify is what a single record cannot show:

1. L0 structural -- every record validates against the experiment union.
2. L1 ``count`` -- the store holds the released number of measurements; and
   ``reading_uniqueness`` -- one record per (tagged ORF, per-cell quantity, signal
   units, imaging environment). A library that lists one ORF twice released two rows, and the count
   of such repeats is DECLARED by the registry entry rather than merged away.
3. L2 ``value_fidelity`` -- every signal finite and non-negative (an image intensity
   with no background subtracted cannot be negative); ``uncertainty_over_cells`` --
   a record that states a spread states what it is over (a positive ``n_samples`` and
   a ``sample_unit``); and ``released_values`` -- every stored (center, spread, n)
   equals the released cells, which the caller supplies re-read from the pinned file.
4. L3 ``units_declared`` -- every record names its ``signal_units``, its
   ``reporter_gene``, its ``readout`` and its ``quantity``, so two sessions' numbers
   are never compared without knowing the instrument settings; and
   ``reference_is_the_untagged_control`` -- the reference carries no fusion
   (``tagged_protein`` None) and reads the same quantity, reporter channel and readout as
   the record, which is what makes it the autofluorescence floor of that session.
5. The shared record rules (:class:`torchcell.verification.common.SharedRecordRules`):
   media, compound identity and gap census, plus the genome-reference rules (gene
   containment, name currency), which are report-class findings and never gate a store.

The verifier is STREAMING over a factory of records, so a proteome-wide library times
several sessions is never materialized.
"""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from torchcell.verification.common import SharedRecordRules
from torchcell.verification.levels import l1_count, l2_value_fidelity
from torchcell.verification.promoter_activity import l0_structural_streaming
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]
#: (tagged ORF, per-cell quantity, signal units, imaging-environment signature)
ReadingKey = tuple[str, str, str, str]
#: The released (center, spread, cell count) of one reading.
Triplet = tuple[float, float | None, int | None]


def environment_signature(environment: Mapping[str, Any]) -> str:
    """A stable string for one imaging environment (medium, edits, time, temperature)."""
    return json.dumps(environment, sort_keys=True, default=str)


def reading_key(record: Record) -> ReadingKey:
    """The identity of one reading: which fusion, which quantity, which session.

    ``signal_units`` is part of the identity because it states the instrument settings:
    two sessions that image the same strain in the same medium at different exposures
    (Valenti 2025's two before-induction sessions) are two readings, not a repeat.
    """
    experiment = record["experiment"]
    phenotype = experiment["phenotype"]
    return (
        str(phenotype["tagged_protein"]),
        str(phenotype["quantity"]),
        str(phenotype["signal_units"]),
        environment_signature(experiment["environment"]),
    )


def l1_reading_uniqueness(
    keys: Iterable[ReadingKey], expected_duplicated: int = 0
) -> LevelResult:
    """L1: one record per (tagged ORF, quantity, units, environment), repeats declared.

    ``expected_duplicated`` counts REDUNDANT records (every record after the first with
    a given key); the row passes when the observed count equals the declared one, so a
    library that releases one ORF on two rows is stored as released and an undeclared
    repeat still fails.
    """
    seen: set[ReadingKey] = set()
    duplicates: list[str] = []
    n = 0
    for key in keys:
        n += 1
        if key in seen:
            if len(duplicates) < 20:
                duplicates.append(f"{key[0]} / {key[1]}")
            continue
        seen.add(key)
    n_duplicated = n - len(seen)
    return LevelResult(
        level=Level.L1,
        name="reading_uniqueness",
        passed=n_duplicated == expected_duplicated,
        message=(
            f"{n} records over {len(seen)} distinct (tagged gene, quantity, units, "
            f"environment) keys; {n_duplicated} repeats, {expected_duplicated} declared"
        ),
        details={
            "n_records": n,
            "n_keys": len(seen),
            "n_duplicated": n_duplicated,
            "expected_duplicated": expected_duplicated,
            "duplicates": duplicates,
        },
    )


def l2_uncertainty_over_cells(records: Iterable[Record]) -> LevelResult:
    """L2: a stated spread is non-negative and names the samples it is over.

    The count of samples is a positive ``n_samples``, or, for a release that prints
    the spread and not the number of cells behind it (Taniguchi 2010's Table S6), a
    typed ``ProvenanceGap`` on ``n_samples``. A bare None is still incomplete.
    """
    n = 0
    n_with = 0
    n_count_gap = 0
    bad: list[str] = []
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        spread = phenotype.get("protein_fluorescence_uncertainty")
        if spread is None:
            continue
        n_with += 1
        count = phenotype.get("n_samples")
        counted = isinstance(count, int) and count >= 1
        if count is None and "n_samples" in _gapped_fields(phenotype):
            n_count_gap += 1
            counted = True
        complete = (
            spread >= 0
            and phenotype.get("protein_fluorescence_uncertainty_type") is not None
            and counted
            and phenotype.get("sample_unit") is not None
        )
        if not complete and len(bad) < 20:
            bad.append(str(phenotype.get("tagged_protein")))
    return LevelResult(
        level=Level.L2,
        name="uncertainty_over_cells",
        passed=not bad,
        message=(
            f"{n_with} of {n} records state a spread, each with its type, a positive "
            f"n_samples ({n_count_gap} a typed gap instead) and a sample_unit"
            if not bad
            else f"{len(bad)}+ records state a spread without what it is over"
        ),
        details={
            "n_records": n,
            "n_with_uncertainty": n_with,
            "n_samples_typed_gap": n_count_gap,
            "incomplete": bad,
        },
    )


def _gapped_fields(carrier: Mapping[str, Any]) -> set[str]:
    """The fields a stored carrier declares a typed provenance gap on."""
    return {str(gap["field"]) for gap in carrier.get("provenance_gaps") or []}


def l2_released_values(
    records: Iterable[Record],
    released: Mapping[ReadingKey, Sequence[Triplet]],
    tolerance: float = 0.0,
) -> LevelResult:
    """L2: the stored (center, spread, n) of every reading are the released cells.

    ``released`` maps a reading key to the triplets the release states for it, in
    release order (more than one only where the release lists the ORF twice). Each
    stored record must consume one released triplet of its key, and every released
    triplet must be consumed: the store holds exactly what the release holds.
    """
    remaining = {key: list(triplets) for key, triplets in released.items()}
    n = 0
    unknown: list[str] = []
    drifted: list[dict[str, Any]] = []
    for record in records:
        n += 1
        key = reading_key(record)
        phenotype = record["experiment"]["phenotype"]
        stored: Triplet = (
            phenotype["protein_fluorescence"],
            phenotype.get("protein_fluorescence_uncertainty"),
            phenotype.get("n_samples"),
        )
        candidates = remaining.get(key)
        if not candidates:
            if len(unknown) < 20:
                unknown.append(f"{key[0]} / {key[1]}")
            continue
        match = next(
            (i for i, c in enumerate(candidates) if _same(stored, c, tolerance)), None
        )
        if match is None:
            if len(drifted) < 20:
                drifted.append(
                    {
                        "tagged_protein": key[0],
                        "stored": stored,
                        "released": candidates[0],
                    }
                )
            continue
        candidates.pop(match)
    n_unconsumed = sum(len(v) for v in remaining.values())
    passed = not unknown and not drifted and n_unconsumed == 0
    return LevelResult(
        level=Level.L2,
        name="released_values",
        passed=passed,
        message=(
            f"all {n} records equal a released (center, spread, n) triplet and every "
            "released triplet is stored"
            if passed
            else f"{len(unknown)}+ records outside the release, {len(drifted)}+ "
            f"drifted, {n_unconsumed} released triplets not stored"
        ),
        details={
            "n_records": n,
            "n_released": sum(len(v) for v in released.values()),
            "unknown": unknown,
            "drifted": drifted,
            "n_unconsumed": n_unconsumed,
        },
    )


def _same(stored: Triplet, released: Triplet, tolerance: float) -> bool:
    """Whether a stored triplet is the released one (absence must match absence)."""
    for own, theirs in zip(stored[:2], released[:2], strict=True):
        if (own is None) != (theirs is None):
            return False
        if own is not None and theirs is not None and abs(own - theirs) > tolerance:
            return False
    return stored[2] == released[2]


def l3_units_declared(records: Iterable[Record]) -> LevelResult:
    """L3: every record names its units, reporter, readout and per-cell quantity."""
    missing = 0
    n = 0
    census: dict[str, int] = {}
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        readout = str(phenotype.get("readout") or "")
        quantity = str(phenotype.get("quantity") or "")
        label = f"{readout} / {quantity}"
        census[label] = census.get(label, 0) + 1
        if not (
            str(phenotype.get("signal_units") or "").strip()
            and str(phenotype.get("reporter_gene") or "").strip()
            and readout
            and quantity
        ):
            missing += 1
    return LevelResult(
        level=Level.L3,
        name="units_declared",
        passed=missing == 0,
        message=(
            f"all {n} records name units, reporter, readout and quantity"
            if missing == 0
            else f"{missing} of {n} records leave one of them unset"
        ),
        details={"n_records": n, "n_missing": missing, "readout_quantity": census},
    )


def l3_reference_is_the_untagged_control(records: Iterable[Record]) -> LevelResult:
    """L3: the reference carries no fusion and reads what the record reads."""
    mismatched: list[dict[str, Any]] = []
    n = 0
    for record in records:
        n += 1
        own = record["experiment"]["phenotype"]
        control = record["reference"]["phenotype_reference"]
        same = all(
            own[name] == control[name]
            for name in ("quantity", "reporter_gene", "readout")
        )
        if (
            not (same and control["tagged_protein"] is None and own["tagged_protein"])
            and len(mismatched) < 20
        ):
            mismatched.append(
                {
                    "index": n - 1,
                    "tagged_protein": own["tagged_protein"],
                    "reference_tagged_protein": control["tagged_protein"],
                    "quantity": own["quantity"],
                    "reference_quantity": control["quantity"],
                }
            )
    return LevelResult(
        level=Level.L3,
        name="reference_is_the_untagged_control",
        passed=not mismatched,
        message=(
            f"all {n} references carry no fusion and read the record's quantity, "
            "reporter and readout"
            if not mismatched
            else f"{len(mismatched)}+ of {n} references are not the untagged control "
            "of the record's reading"
        ),
        details={"n_records": n, "mismatched": mismatched},
    )


def verify_protein_fluorescence_dataset_streaming(
    records: Callable[[], Iterable[Record]],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    expected_duplicated: int = 0,
    resolve_gene_name: Callable[[str], Any] | None = None,
    sgd_genes: set[str] | None = None,
    gene_universe_label: str = "reference",
    min_containment: float = 0.90,
) -> VerificationReport:
    """Run the L0-L4 record-level gate for a protein-fluorescence dataset.

    ``records`` is a FACTORY, called once per pass. ``sgd_genes`` and
    ``resolve_gene_name`` turn on the shared genome-reference rules, which are reported
    under the verdict and never fail it. ``released_values`` is added by the caller,
    which owns the reading of the pinned release.
    """
    from torchcell.verification.common import declared_first_union_validator

    validate: Callable[[Any], object] = declared_first_union_validator()

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural_streaming(records(), validate))
    count = 0
    for _ in records():
        count += 1
    report.add(l1_count(count, expected_count))
    report.add(
        l1_reading_uniqueness(
            (reading_key(record) for record in records()), expected_duplicated
        )
    )
    report.add(
        l2_value_fidelity(
            (
                record["experiment"]["phenotype"]["protein_fluorescence"]
                for record in records()
            ),
            allow_nan=False,
            minimum=0.0,
        )
    )
    report.add(l2_uncertainty_over_cells(records()))
    report.add(l3_units_declared(records()))
    report.add(l3_reference_is_the_untagged_control(records()))
    shared = SharedRecordRules(
        resolve_gene_name=resolve_gene_name,
        sgd_genes=sgd_genes,
        gene_universe_label=gene_universe_label,
        min_containment=min_containment,
    )
    for record in records():
        shared.add(record)
    for result in shared.results():
        report.add(result)
    return report
