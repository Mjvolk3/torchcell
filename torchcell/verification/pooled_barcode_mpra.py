# torchcell/verification/pooled_barcode_mpra
# [[torchcell.verification.pooled_barcode_mpra]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/pooled_barcode_mpra
# Test file: tests/torchcell/verification/test_pooled_barcode_mpra.py
"""L0-L4 record-level verifier for pooled barcode-count MPRA datasets (#1427).

For ``PooledBarcodeMpraPhenotype`` datasets: a massively parallel reporter assay whose
release is two raw barcode counts (RNA and DNA) per library sequence per sample. The
schema validator already rejects a negative count, a count that is absent without a
typed gap and an empty identifier at instantiation, so L0 subsumes those. What this
verifier adds is about the SET of records and the genotype beside each one:

1. L1 ``count`` -- the record count against the caller's oracle.
2. L1 ``sample_key_uniqueness`` -- one record per (``library_id``, ``sequence_id``,
   ``replicate_id``). A pooled library has no well and replicates are stored one record
   per released sample, so this triple is the identity rule; two records sharing it
   would be one released cell pair stored twice.
3. L2 ``value_fidelity`` -- every STATED count is a non-negative integer. A count the
   release leaves empty is skipped here and counted by ``count_is_stated_or_gapped``.
4. L2 ``released_counts`` (caller) -- the stored counts equal the released file's own,
   absence included, and the store holds every released cell pair and no other.
5. L3 ``units_declared`` -- every record names its ``count_units`` and its
   ``reporter_gene``.
6. L3 ``sequence_is_the_genotype`` -- each record's genotype carries exactly one
   promoter-bearing perturbation whose ``promoter_variant_id`` equals the phenotype's
   ``sequence_id`` and whose ``promoter_sequence`` is not empty. The released bases are
   stored as released, so the alphabet is counted in the details and never gates.
7. L3 ``count_is_stated_or_gapped`` -- a record whose ``rna_count`` or ``dna_count`` is
   absent carries a ``ProvenanceGap`` on that field, and a stated count is never also
   gapped. The number of each is reported, so the release's own empty cells are visible.
8. L4 ``sample_coverage`` (caller) -- per library, the samples the release carries and
   how many of them state each count, reported rather than required.

The verifier is STREAMING over a factory of records: the store runs to over a hundred
thousand records and nothing here needs them all in memory at once.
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

#: ``(library_id, sequence_id, replicate_id)``: one released cell pair.
SampleKey = tuple[str, str, str]

#: The two count fields of the phenotype, RNA first (the label).
COUNT_FIELDS: tuple[str, str] = ("rna_count", "dna_count")

_DNA = frozenset("ACGT")


def sample_key(phenotype: Record) -> SampleKey:
    """The identity of one record: its library, its sequence and its sample."""
    return (
        str(phenotype.get("library_id")),
        str(phenotype["sequence_id"]),
        str(phenotype.get("replicate_id")),
    )


def _l1_sample_key_uniqueness(keys: Iterable[SampleKey]) -> LevelResult:
    """L1: one record per (library, sequence, sample)."""
    seen: set[SampleKey] = set()
    duplicates: list[list[str]] = []
    n = 0
    for key in keys:
        n += 1
        if key in seen:
            if len(duplicates) < 20:
                duplicates.append(list(key))
            continue
        seen.add(key)
    return LevelResult(
        level=Level.L1,
        name="sample_key_uniqueness",
        passed=n == len(seen),
        message=(
            f"{n} records over {len(seen)} distinct (library, sequence, sample) keys"
            if n == len(seen)
            else f"{n - len(seen)} of {n} records repeat a (library, sequence, sample)"
        ),
        details={"n_records": n, "n_keys": len(seen), "duplicates": duplicates},
    )


def _l3_units_declared(records: Iterable[Record]) -> LevelResult:
    """L3: every record names what one count is and the reporter it counts."""
    missing = 0
    reporters: dict[str, int] = {}
    n = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        reporter = str(phenotype.get("reporter_gene") or "").strip()
        reporters[reporter] = reporters.get(reporter, 0) + 1
        if not (str(phenotype.get("count_units") or "").strip() and reporter):
            missing += 1
    return LevelResult(
        level=Level.L3,
        name="units_declared",
        passed=missing == 0,
        message=(
            f"all {n} records name their count units and reporter"
            if missing == 0
            else f"{missing} of {n} records leave the count units or reporter unset"
        ),
        details={"n_records": n, "n_missing": missing, "reporters": reporters},
    )


def _l3_sequence_is_the_genotype(records: Iterable[Record]) -> LevelResult:
    """L3: the genotype carries the record's own sequence under its own identifier."""
    problems: list[dict[str, Any]] = []
    n = 0
    n_problems = 0
    n_not_acgt = 0
    lengths: dict[int, int] = {}
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        perturbations = record["experiment"]["genotype"]["perturbations"]
        with_promoter = [p for p in perturbations if p.get("promoter_sequence")]
        why = None
        if len(with_promoter) != 1:
            why = f"{len(with_promoter)} promoter-bearing perturbations"
        else:
            perturbation = with_promoter[0]
            sequence = str(perturbation["promoter_sequence"])
            lengths[len(sequence)] = lengths.get(len(sequence), 0) + 1
            if set(sequence) - _DNA:
                n_not_acgt += 1
            if perturbation.get("promoter_variant_id") != phenotype.get("sequence_id"):
                why = "the genotype's variant id is not the phenotype's sequence id"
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
            "n_not_acgt": n_not_acgt,
            "problems": problems,
        },
    )


def _l3_count_is_stated_or_gapped(records: Iterable[Record]) -> LevelResult:
    """L3: an absent count carries its typed gap, and a stated one carries none."""
    problems: list[dict[str, Any]] = []
    n = 0
    n_problems = 0
    stated = dict.fromkeys(COUNT_FIELDS, 0)
    gapped = dict.fromkeys(COUNT_FIELDS, 0)
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        gap_fields = {
            str(gap.get("field")) for gap in phenotype.get("provenance_gaps") or []
        }
        for field in COUNT_FIELDS:
            is_stated = phenotype.get(field) is not None
            is_gapped = field in gap_fields
            if is_stated and not is_gapped:
                stated[field] += 1
            elif not is_stated and is_gapped:
                gapped[field] += 1
            else:
                n_problems += 1
                if len(problems) < 20:
                    problems.append(
                        {
                            "key": list(sample_key(phenotype)),
                            "field": field,
                            "why": (
                                "a stated count also carries a gap"
                                if is_stated
                                else "an absent count carries no gap"
                            ),
                        }
                    )
    return LevelResult(
        level=Level.L3,
        name="count_is_stated_or_gapped",
        passed=n_problems == 0,
        message=(
            f"of {n} records, rna_count is stated on {stated['rna_count']} and gapped "
            f"on {gapped['rna_count']}; dna_count is stated on {stated['dna_count']} "
            f"and gapped on {gapped['dna_count']}"
            if n_problems == 0
            else f"{n_problems} counts over {n} records are neither stated nor gapped"
        ),
        details={
            "n_records": n,
            "n_stated": stated,
            "n_gapped": gapped,
            "problems": problems,
        },
    )


def l2_released_counts(
    records: Iterable[Record], released: dict[SampleKey, tuple[int | None, int | None]]
) -> LevelResult:
    """L2: every record's two counts are the release's own, absence included.

    ``released`` maps one released cell pair to its ``(rna_count, dna_count)``, with
    ``None`` for a cell the release leaves empty. A record keyed to a cell pair the
    release does not carry fails, and so does a released cell pair no record holds: the
    store holds what the release holds, no less and no more.
    """
    not_in_release: list[list[str]] = []
    drifted: list[dict[str, Any]] = []
    seen: set[SampleKey] = set()
    n = 0
    n_bad = 0
    n_absent = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        key = sample_key(phenotype)
        if key not in released:
            n_bad += 1
            if len(not_in_release) < 20:
                not_in_release.append(list(key))
            continue
        seen.add(key)
        stored = (phenotype.get("rna_count"), phenotype.get("dna_count"))
        expected = released[key]
        n_absent += sum(
            1 for s, e in zip(stored, expected, strict=True) if s is None and e is None
        )
        if stored != expected:
            n_bad += 1
            if len(drifted) < 20:
                drifted.append(
                    {
                        "key": list(key),
                        "stored": list(stored),
                        "released": list(expected),
                    }
                )
    n_unstored = len(released) - len(seen)
    passed = n_bad == 0 and n_unstored == 0
    return LevelResult(
        level=Level.L2,
        name="released_counts",
        passed=passed,
        message=(
            f"all {n} records match the release's {len(released)} cell pairs "
            f"({n_absent} empty cells agree)"
            if passed
            else f"{n_bad} records differ from the release or are not in it, and "
            f"{n_unstored} released cell pairs have no record"
        ),
        details={
            "n_records": n,
            "n_released": len(released),
            "n_absent_agree": n_absent,
            "n_released_without_record": n_unstored,
            "not_in_release": not_in_release,
            "drifted": drifted,
        },
    )


def l4_sample_coverage(records: Iterable[Record]) -> LevelResult:
    """L4: per library, its samples and how many records state each count (reported)."""
    n = 0
    coverage: dict[str, dict[str, dict[str, int]]] = {}
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        library, _, sample = sample_key(phenotype)
        cell = coverage.setdefault(library, {}).setdefault(
            sample, {"n_records": 0, "rna_count": 0, "dna_count": 0}
        )
        cell["n_records"] += 1
        for field in COUNT_FIELDS:
            if phenotype.get(field) is not None:
                cell[field] += 1
    n_samples = sum(len(samples) for samples in coverage.values())
    n_without_dna = sum(
        1
        for samples in coverage.values()
        for cell in samples.values()
        if cell["dna_count"] == 0
    )
    return LevelResult(
        level=Level.L4,
        name="sample_coverage",
        passed=True,
        message=(
            f"{n} records over {len(coverage)} libraries and {n_samples} samples; "
            f"{n_without_dna} samples state no DNA count"
        ),
        details={
            "n_records": n,
            "n_libraries": len(coverage),
            "n_samples": n_samples,
            "n_samples_without_dna": n_without_dna,
            "coverage": coverage,
        },
    )


def verify_pooled_barcode_mpra_dataset_streaming(
    records: Callable[[], Iterable[Record]],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
) -> VerificationReport:
    """Run the L0-L3 record-level gate for a pooled barcode-count MPRA dataset.

    ``records`` is a FACTORY, called once per pass, so a store larger than memory is
    never materialized. L2 ``released_counts`` and L4 are added by the caller, which is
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
        _l1_sample_key_uniqueness(
            sample_key(record["experiment"]["phenotype"]) for record in records()
        )
    )
    report.add(
        l2_value_fidelity(
            (
                value
                for record in records()
                for field in COUNT_FIELDS
                if (value := record["experiment"]["phenotype"][field]) is not None
            ),
            allow_nan=False,
            minimum=0.0,
        )
    )
    report.add(_l3_units_declared(records()))
    report.add(_l3_sequence_is_the_genotype(records()))
    report.add(_l3_count_is_stated_or_gapped(records()))
    return report
