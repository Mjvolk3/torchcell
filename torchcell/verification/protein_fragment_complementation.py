# torchcell/verification/protein_fragment_complementation
# [[torchcell.verification.protein_fragment_complementation]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/protein_fragment_complementation
# Test file: tests/torchcell/verification/test_protein_fragment_complementation.py
"""L0-L3 record-level verifier for protein-fragment complementation datasets (#1457).

For ``ProteinFragmentComplementationPhenotype`` datasets: a pooled library of protein
variants whose binding or abundance is coupled to growth through a split reporter and
read by sequencing, so the identity of a record is the VARIANT SEQUENCE in one library
and one assay. The schema validator already rejects a non-finite estimate at
instantiation, so L0 subsumes that. What this verifier adds is about the SET of records
and the genotype beside each one, which no single record can check:

1. L1 ``count`` -- the record count against the caller's oracle.
2. L1 ``variant_uniqueness`` -- one record per (released protein name, assay, variant
   sequence). A pooled library has no well, so this is the identity rule in its place.
3. L2 ``value_fidelity`` -- every stated fitness is finite. The fitness is a signed log
   ratio, so no range is imposed.
4. L2 ``released_values`` (caller) -- the stored fitness, its error, the growth rate,
   its error and the mutation order equal the released row's own, and every released
   row is stored: the bit-for-bit check that the loader transformed and lost nothing.
5. L3 ``assay_fields_declared`` -- every record names its ``score_units``,
   ``reporter_enzyme``, ``score_scale`` and ``interactor_a``; a ``binding_pca`` record names its partner and an
   ``abundance_pca`` record names none; ``growth_rate_units`` is set exactly when a
   growth rate is.
6. L3 ``variant_is_the_genotype`` -- each record's genotype carries exactly one
   perturbation with a released ``variant`` sequence, so the store is a sequence-level
   genotype store rather than a table of numbers keyed by a label.
7. L3 ``hamming_distance_matches_sequence`` -- each library has exactly one record at
   distance 0 (its wild type), and every record's released
   ``variant_hamming_distance`` equals the number of positions at which its sequence
   differs from that wild type. Two released columns agree, which a row shifted
   against its own sequence would break.
8. L3 ``uncertainty_is_typed_or_gapped`` -- a stated uncertainty names its type, and an
   absent one carries the typed ``ProvenanceGap`` that says so.
9. L3 ``sample_size_is_stated_or_gapped`` -- the same rule on ``n_samples`` and
   ``sample_unit``: never a silent ``None``.

The verifier is STREAMING over a factory of records: a variant library runs to hundreds
of thousands of records. ``audit_quote_in_text`` is the provenance audit for a quote
whose artifact is not plain text (a ``.docx`` or a workbook sheet): the caller renders
the pinned bytes to text and this checks the hash and the quote.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from torchcell.literature.manifest import sha256_file
from torchcell.verification.levels import l1_count, l2_value_fidelity
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import SourcedValue

Record = dict[str, Any]
#: (released protein name, assay, variant sequence): the identity of one record.
VariantKey = tuple[str, str, str]
#: (fitness, fitness error, growth rate, growth-rate error, mutation order), released.
ReleasedValues = tuple[
    float | None, float | None, float | None, float | None, int | None
]

_VALUE_FIELDS = (
    "pca_score",
    "pca_score_uncertainty",
    "growth_rate",
    "growth_rate_uncertainty",
    "variant_hamming_distance",
)


def _variant_perturbations(record: Record) -> list[dict[str, Any]]:
    """The perturbations of a record's genotype that carry a variant sequence."""
    return [
        p for p in record["experiment"]["genotype"]["perturbations"] if p.get("variant")
    ]


def variant_key(record: Record) -> VariantKey:
    """The record's identity: released protein name, assay and variant sequence."""
    perturbation = _variant_perturbations(record)[0]
    return (
        str(perturbation["systematic_gene_name"]),
        str(record["experiment"]["phenotype"]["assay"]),
        str(perturbation["variant"]),
    )


def _gapped_fields(phenotype: dict[str, Any]) -> set[str]:
    return {str(gap.get("field")) for gap in phenotype.get("provenance_gaps") or []}


def _l1_variant_uniqueness(keys: Iterable[VariantKey]) -> LevelResult:
    """L1: one record per (protein, assay, variant sequence)."""
    seen: set[VariantKey] = set()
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
        name="variant_uniqueness",
        passed=n == len(seen),
        message=(
            f"{n} records over {len(seen)} distinct (protein, assay, variant) keys"
            if n == len(seen)
            else f"{n - len(seen)} of {n} records repeat a (protein, assay, variant) key"
        ),
        details={"n_records": n, "n_variants": len(seen), "duplicates": duplicates},
    )


def _l3_assay_fields_declared(records: Iterable[Record]) -> LevelResult:
    """L3: units and reporter named; partner and rate units set exactly when due."""
    problems: dict[str, int] = {}
    assays: dict[str, int] = {}
    n = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        assay = str(phenotype.get("assay") or "")
        assays[assay] = assays.get(assay, 0) + 1
        why = None
        if not str(phenotype.get("score_units") or "").strip():
            why = "score_units unset"
        elif not str(phenotype.get("reporter_enzyme") or "").strip():
            why = "reporter_enzyme unset"
        elif not str(phenotype.get("score_scale") or "").strip():
            why = "score_scale unset"
        elif not str(phenotype.get("interactor_a") or "").strip():
            why = "interactor_a unset"
        elif (assay == "binding_pca") != bool(phenotype.get("interactor_b")):
            why = "interactor_b does not follow the assay"
        elif (phenotype.get("growth_rate") is not None) != bool(
            phenotype.get("growth_rate_units")
        ):
            why = "growth_rate_units does not follow growth_rate"
        if why is not None:
            problems[why] = problems.get(why, 0) + 1
    return LevelResult(
        level=Level.L3,
        name="assay_fields_declared",
        passed=not problems,
        message=(
            f"all {n} records name units, reporter and the partner their assay needs"
            if not problems
            else f"{sum(problems.values())} of {n} records do not"
        ),
        details={"n_records": n, "assays": assays, "problems": problems},
    )


def _l3_variant_is_the_genotype(records: Iterable[Record]) -> LevelResult:
    """L3: the genotype carries exactly one perturbation with the variant sequence."""
    problems: list[dict[str, Any]] = []
    lengths: dict[int, int] = {}
    n = 0
    n_bad = 0
    for index, record in enumerate(records):
        n += 1
        carrying = _variant_perturbations(record)
        if len(carrying) != 1:
            n_bad += 1
            if len(problems) < 20:
                problems.append({"index": index, "n_with_variant": len(carrying)})
            continue
        length = len(str(carrying[0]["variant"]))
        lengths[length] = lengths.get(length, 0) + 1
    return LevelResult(
        level=Level.L3,
        name="variant_is_the_genotype",
        passed=n_bad == 0,
        message=(
            f"all {n} records carry their variant sequence on the genotype"
            if n_bad == 0
            else f"{n_bad} of {n} records do not carry exactly one variant sequence"
        ),
        details={"n_records": n, "sequence_lengths": lengths, "problems": problems},
    )


def _l3_hamming_distance_matches_sequence(
    records: Callable[[], Iterable[Record]],
) -> LevelResult:
    """L3: the released mutation order is the distance from the library's wild type."""
    wild_types: dict[tuple[str, str], list[str]] = {}
    for record in records():
        if record["experiment"]["phenotype"].get("variant_hamming_distance") == 0:
            protein, assay, variant = variant_key(record)
            wild_types.setdefault((protein, assay), []).append(variant)
    problems: list[dict[str, Any]] = []
    by_distance: dict[int, int] = {}
    libraries: set[tuple[str, str]] = set()
    n = 0
    n_bad = 0
    for record in records():
        n += 1
        protein, assay, variant = variant_key(record)
        libraries.add((protein, assay))
        released = record["experiment"]["phenotype"].get("variant_hamming_distance")
        reference = wild_types.get((protein, assay), [])
        why = None
        if len(reference) != 1:
            why = f"{len(reference)} wild-type records in the library"
        elif released is None:
            why = "no released distance"
        elif len(variant) != len(reference[0]):
            why = "the variant and the wild type differ in length"
        else:
            distance = sum(a != b for a, b in zip(variant, reference[0], strict=True))
            by_distance[distance] = by_distance.get(distance, 0) + 1
            if distance != int(released):
                why = f"released {released}, sequence gives {distance}"
        if why is not None:
            n_bad += 1
            if len(problems) < 20:
                problems.append({"library": [protein, assay], "why": why})
    return LevelResult(
        level=Level.L3,
        name="hamming_distance_matches_sequence",
        passed=n_bad == 0,
        message=(
            f"all {n} records over {len(libraries)} libraries state the distance their "
            "sequence has from the library's wild type"
            if n_bad == 0
            else f"{n_bad} of {n} records do not"
        ),
        details={
            "n_records": n,
            "n_libraries": len(libraries),
            "by_distance": by_distance,
            "problems": problems,
        },
    )


def _l3_uncertainty_is_typed_or_gapped(records: Iterable[Record]) -> LevelResult:
    """L3: a stated uncertainty names its type; an absent one carries a typed gap."""
    n = 0
    n_typed = 0
    n_gapped = 0
    n_silent = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        stated = phenotype.get("pca_score_uncertainty") is not None
        typed = phenotype.get("pca_score_uncertainty_type") is not None
        if stated and typed:
            n_typed += 1
        elif not stated and "pca_score_uncertainty" in _gapped_fields(phenotype):
            n_gapped += 1
        else:
            n_silent += 1
    return LevelResult(
        level=Level.L3,
        name="uncertainty_is_typed_or_gapped",
        passed=n_silent == 0,
        message=(
            f"{n_typed} records carry a typed uncertainty and {n_gapped} a typed gap"
            if n_silent == 0
            else f"{n_silent} of {n} records leave the uncertainty untyped or silent"
        ),
        details={
            "n_records": n,
            "n_typed": n_typed,
            "n_gapped": n_gapped,
            "n_silent": n_silent,
        },
    )


def _l3_sample_size_is_stated_or_gapped(records: Iterable[Record]) -> LevelResult:
    """L3: ``n_samples`` and ``sample_unit`` are each stated or carry a typed gap."""
    n = 0
    n_stated = 0
    n_gapped = 0
    n_silent = 0
    for record in records:
        n += 1
        phenotype = record["experiment"]["phenotype"]
        gapped = _gapped_fields(phenotype)
        states = [
            phenotype.get(field) is not None for field in ("n_samples", "sample_unit")
        ]
        gaps = [field in gapped for field in ("n_samples", "sample_unit")]
        if all(states) and not any(gaps):
            n_stated += 1
        elif all(s != g for s, g in zip(states, gaps, strict=True)):
            n_gapped += 1
        else:
            n_silent += 1
    return LevelResult(
        level=Level.L3,
        name="sample_size_is_stated_or_gapped",
        passed=n_silent == 0,
        message=(
            f"{n_stated} records state a replicate count and its unit and {n_gapped} "
            "carry a typed gap"
            if n_silent == 0
            else f"{n_silent} of {n} records leave the replicate count a silent None"
        ),
        details={
            "n_records": n,
            "n_stated": n_stated,
            "n_gapped": n_gapped,
            "n_silent": n_silent,
        },
    )


def l2_released_values(
    records: Iterable[Record], released: dict[VariantKey, ReleasedValues]
) -> LevelResult:
    """L2: every record's five released numbers are the release's own, exactly.

    ``released`` maps (protein, assay, variant) to the released row's fitness, fitness
    error, growth rate, growth-rate error and mutation order, with ``None`` where the
    release states none. A record the release does not list fails, and so does a
    released row no record holds: the store is the release, no more and no less.
    """
    not_in_release: list[list[str]] = []
    drifted: list[dict[str, Any]] = []
    matched: set[VariantKey] = set()
    n = 0
    n_missing = 0
    n_drifted = 0
    for record in records:
        n += 1
        key = variant_key(record)
        if key not in released:
            n_missing += 1
            if len(not_in_release) < 20:
                not_in_release.append(list(key))
            continue
        matched.add(key)
        phenotype = record["experiment"]["phenotype"]
        stored = tuple(phenotype.get(field) for field in _VALUE_FIELDS)
        if stored != released[key]:
            n_drifted += 1
            if len(drifted) < 20:
                drifted.append(
                    {
                        "key": list(key),
                        "stored": list(stored),
                        "released": list(released[key]),
                    }
                )
    n_unstored = len(released) - len(matched)
    passed = n_missing == 0 and n_drifted == 0 and n_unstored == 0
    return LevelResult(
        level=Level.L2,
        name="released_values",
        passed=passed,
        message=(
            f"all {n} records equal their released row and all {len(released)} "
            "released rows are stored"
            if passed
            else f"{n_missing} records are not in the release, {n_drifted} differ "
            f"from it and {n_unstored} released rows are not stored"
        ),
        details={
            "n_records": n,
            "n_released": len(released),
            "n_not_in_release": n_missing,
            "n_drifted": n_drifted,
            "n_released_not_stored": n_unstored,
            "not_in_release": not_in_release,
            "drifted": drifted,
        },
    )


def audit_quote_in_text(
    value: SourcedValue, library_root: str | Path, render: Callable[[Path], list[str]]
) -> LevelResult:
    """L3 provenance audit of a quote whose artifact is not plain text.

    ``render`` turns the pinned artifact into its text units (the paragraphs of a
    ``.docx``, the cells of a workbook sheet). The artifact's hash must equal the pin,
    and the quote must lie inside one unit. Raises ``FileNotFoundError`` when the
    artifact is absent, as ``audit_sourced_value`` does.
    """
    path = value.source_path(library_root)
    if not path.exists():
        raise FileNotFoundError(f"source artifact not found: {path}")
    integrity = sha256_file(path) == value.provenance.sha256
    quote_present = integrity and any(value.quote in unit for unit in render(path))
    if not integrity:
        message = f"sha256 drift: source replaced or edited ({path.name})"
    elif not quote_present:
        message = f"quote no longer found in {path.name}"
    else:
        message = f"value backed by verbatim quote in {path.name}"
    return LevelResult(
        level=Level.L3,
        name="provenance_audit",
        passed=integrity and quote_present,
        message=message,
        details={
            "citation_key": value.provenance.citation_key,
            "source": value.provenance.source_uri,
            "value": repr(value.value),
            "sha256_ok": integrity,
            "quote_present": quote_present,
        },
    )


def verify_protein_fragment_complementation_dataset_streaming(
    records: Callable[[], Iterable[Record]],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
) -> VerificationReport:
    """Run the L0-L3 record-level gate for a protein-fragment complementation dataset.

    ``records`` is a FACTORY, called once per pass, so the store is never
    materialized. L2 ``released_values`` and the provenance audits are added by the
    caller, the only side that knows the released file.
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
    genotype = _l3_variant_is_the_genotype(records())
    if genotype.passed:
        report.add(_l1_variant_uniqueness(variant_key(r) for r in records()))
    report.add(
        l2_value_fidelity(
            (
                float(fitness)
                for record in records()
                if (fitness := record["experiment"]["phenotype"]["pca_score"])
                is not None
            ),
            allow_nan=False,
        )
    )
    report.add(_l3_assay_fields_declared(records()))
    report.add(genotype)
    if genotype.passed:
        report.add(_l3_hamming_distance_matches_sequence(records))
    report.add(_l3_uncertainty_is_typed_or_gapped(records()))
    report.add(_l3_sample_size_is_stated_or_gapped(records()))
    return report
