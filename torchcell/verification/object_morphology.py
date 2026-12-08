# torchcell/verification/object_morphology
# [[torchcell.verification.object_morphology]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/object_morphology
# Test file: tests/torchcell/verification/test_object_morphology.py
"""L0-L4 streaming verifier for a per-object ``MorphologyPhenotype`` dataset.

A per-object store holds one record per object an image pipeline identified (a cell, a
bud, an artifact), not one per strain, so it is two to three orders of magnitude larger
than a per-strain morphology store and its reference is unmeasured.
:mod:`torchcell.verification.bacterial_morphology` cannot serve it: that verifier
indexes a materialized ``Sequence`` of records several times, requires a set of
features in every record (an object carries only the features the pipeline determined
for it) and requires a populated reference profile.

This verifier reads the records once and keeps counters, never the records:

1. L0 ``schema_validation``: every experiment validates as ``ExperimentType``.
2. L1 ``count``: the exact record-count oracle.
3. L1 ``object_identity_unique``: no two records share a ``replicate_id``, the
   source's own label of one object.
4. L1 ``assay_coverage``: one assay vocabulary for the whole store, every record with
   at least one feature and none outside the vocabulary; the coverage strata are
   censused.
5. L2 ``object_values_are_numbers``: no stored value is NaN (a value the pipeline did
   not determine is absent, never stored); the infinities a release carries are
   counted, since they are released numbers.
6. L2 ``object_counts_match_release``: the stored objects of every released group (a
   well, a field) by object class equal the counts the release's own summary states.
7. L3 ``object_class_declared``: every record names one of the assay's object classes
   and describes one object (``n_samples`` 1).
8. L3 ``reference_unmeasured``: every reference phenotype is the typed gap, no profile.

The family-agnostic rules (gap census, released gene names, uncertainty sanity and the
L4 gene universe, which reports and never gates) come from
:class:`~torchcell.verification.common.SharedRecordRules`.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from torchcell.datamodels.morphology_features import morphology_assay
from torchcell.verification.common import GeneNameResolver, SharedRecordRules
from torchcell.verification.levels import l0_structural, l1_count
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]

#: ``(group, object class)``: the key of one count of the release's summary.
GroupClass = tuple[str, str]


class ObjectCensus:
    """Counters over a stream of per-object records; holds no record."""

    def __init__(self, group_of: Callable[[str], str]) -> None:
        """``group_of`` maps a record's ``replicate_id`` to its released group."""
        self.group_of = group_of
        self.n_records = 0
        self.assays: Counter[str] = Counter()
        self.classes: Counter[str | None] = Counter()
        self.by_group: Counter[GroupClass] = Counter()
        self.seen: set[str] = set()
        self.repeated: list[str] = []
        self.n_repeated = 0
        self.n_unlabeled = 0
        self.strata: Counter[int] = Counter()
        self.features: set[str] = set()
        self.n_empty = 0
        self.n_values = 0
        self.n_nan = 0
        self.n_infinite = 0
        self.n_not_one_object = 0
        self.n_reference_measured = 0
        self.n_reference_without_gap = 0

    def add(self, record: Record) -> None:
        """Fold one stored record in."""
        self.n_records += 1
        phenotype = record["experiment"]["phenotype"]
        self.assays[phenotype["assay"]] += 1
        self.classes[phenotype.get("object_class")] += 1
        label = phenotype.get("replicate_id")
        if label is None:
            self.n_unlabeled += 1
        else:
            if label in self.seen:
                self.n_repeated += 1
                if len(self.repeated) < 20:
                    self.repeated.append(label)
            self.seen.add(label)
            self.by_group[(self.group_of(label), phenotype.get("object_class"))] += 1
        values = phenotype.get("morphology") or {}
        self.strata[len(values)] += 1
        self.features.update(values)
        if not values:
            self.n_empty += 1
        for value in values.values():
            self.n_values += 1
            if math.isnan(value):
                self.n_nan += 1
            elif math.isinf(value):
                self.n_infinite += 1
        if phenotype.get("n_samples") != 1:
            self.n_not_one_object += 1
        reference = record["reference"]["phenotype_reference"]
        if reference.get("morphology") is not None:
            self.n_reference_measured += 1
        if not reference.get("provenance_gaps"):
            self.n_reference_without_gap += 1

    def observed(self, records: Iterable[Record]) -> Iterator[Record]:
        """Yield each record's experiment after folding the record in."""
        for record in records:
            self.add(record)
            yield record["experiment"]


def _l1_identity(census: ObjectCensus) -> LevelResult:
    passed = not census.n_repeated and not census.n_unlabeled
    return LevelResult(
        level=Level.L1,
        name="object_identity_unique",
        passed=passed,
        message=(
            f"all {census.n_records} records carry a distinct replicate_id"
            if passed
            else f"{census.n_repeated} records repeat a replicate_id and "
            f"{census.n_unlabeled} carry none"
        ),
        details={
            "n_records": census.n_records,
            "n_distinct": len(census.seen),
            "n_repeated": census.n_repeated,
            "n_unlabeled": census.n_unlabeled,
            "repeated": census.repeated,
        },
    )


def _l1_assay_coverage(census: ObjectCensus) -> LevelResult:
    """L1: one assay, no feature outside it, no record without a feature."""
    if len(census.assays) != 1:
        return LevelResult(
            level=Level.L1,
            name="assay_coverage",
            passed=False,
            message=f"a store carries one assay; found {sorted(census.assays)}",
            details={"assays": dict(census.assays)},
        )
    assay = morphology_assay(next(iter(census.assays)))
    symbols = frozenset(assay.by_symbol)
    outside = sorted(census.features - symbols)
    passed = not outside and not census.n_empty
    return LevelResult(
        level=Level.L1,
        name="assay_coverage",
        passed=passed,
        message=(
            f"all {census.n_records} records carry between {min(census.strata)} and "
            f"{max(census.strata)} of the {len(symbols)} features of assay "
            f"{assay.name} and nothing outside it"
            if passed
            else f"{len(outside)} stored features are outside assay {assay.name} and "
            f"{census.n_empty} records carry no feature"
        ),
        details={
            "assay": assay.name,
            "n_assay_features": len(symbols),
            "n_features_stored": len(census.features),
            "features_never_stored": sorted(symbols - census.features),
            "outside_the_assay": outside,
            "n_records_without_a_feature": census.n_empty,
            "coverage_strata": {str(k): v for k, v in sorted(census.strata.items())},
        },
    )


def _l2_values(census: ObjectCensus) -> LevelResult:
    passed = census.n_nan == 0
    return LevelResult(
        level=Level.L2,
        name="object_values_are_numbers",
        passed=passed,
        message=(
            f"none of the {census.n_values} stored values is NaN "
            f"({census.n_infinite} are a released infinity)"
            if passed
            else f"{census.n_nan} of {census.n_values} stored values are NaN"
        ),
        details={
            "n_values": census.n_values,
            "n_nan": census.n_nan,
            "n_infinite": census.n_infinite,
        },
    )


def _l2_release_counts(
    census: ObjectCensus, released: Mapping[GroupClass, int]
) -> LevelResult:
    """L2: stored objects per (group, class) equal the release's summary counts."""
    expected = {key: n for key, n in released.items() if n}
    stored = dict(census.by_group)
    wrong = [
        {
            "group": key[0],
            "object_class": key[1],
            "released": expected.get(key, 0),
            "stored": stored.get(key, 0),
        }
        for key in sorted(set(expected) | set(stored), key=str)
        if expected.get(key, 0) != stored.get(key, 0)
    ]
    by_class: Counter[str] = Counter()
    for (_, object_class), n in expected.items():
        by_class[object_class] += n
    return LevelResult(
        level=Level.L2,
        name="object_counts_match_release",
        passed=not wrong,
        message=(
            f"the stored objects of all {len({g for g, _ in expected})} released "
            f"groups equal the release's per-class counts ({sum(expected.values())} "
            "objects)"
            if not wrong
            else f"{len(wrong)} (group, class) counts differ from the release"
        ),
        details={
            "n_groups_released": len({g for g, _ in expected}),
            "n_groups_stored": len({g for g, _ in stored}),
            "released_objects_by_class": dict(sorted(by_class.items())),
            "n_wrong": len(wrong),
            "wrong": wrong[:20],
        },
    )


def _l3_object_class(census: ObjectCensus) -> LevelResult:
    declared: frozenset[str] = frozenset()
    if len(census.assays) == 1:
        declared = frozenset(morphology_assay(next(iter(census.assays))).object_classes)
    undeclared = {
        str(name): n for name, n in census.classes.items() if name not in declared
    }
    passed = not undeclared and not census.n_not_one_object
    return LevelResult(
        level=Level.L3,
        name="object_class_declared",
        passed=passed,
        message=(
            f"every record is one object of a declared class {sorted(declared)}"
            if passed
            else f"{sum(undeclared.values())} records name no declared object class "
            f"and {census.n_not_one_object} do not describe one object"
        ),
        details={
            "declared": sorted(declared),
            "records_by_class": {
                str(name): n for name, n in sorted(census.classes.items(), key=str)
            },
            "undeclared": undeclared,
            "n_not_one_object": census.n_not_one_object,
        },
    )


def _l3_reference(census: ObjectCensus) -> LevelResult:
    passed = not census.n_reference_measured and not census.n_reference_without_gap
    return LevelResult(
        level=Level.L3,
        name="reference_unmeasured",
        passed=passed,
        message=(
            f"the reference phenotype of all {census.n_records} records is a typed gap"
            if passed
            else f"{census.n_reference_measured} references carry a profile and "
            f"{census.n_reference_without_gap} carry no gap"
        ),
        details={
            "n_reference_measured": census.n_reference_measured,
            "n_reference_without_gap": census.n_reference_without_gap,
        },
    )


def verify_object_morphology_records(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    released_objects: Mapping[GroupClass, int],
    group_of: Callable[[str], str],
    sgd_genes: set[str] | None = None,
    gene_universe_label: str = "reference",
    resolve_gene_name: GeneNameResolver | None = None,
    min_containment: float = 0.90,
) -> VerificationReport:
    """Run the L0-L4 gate over a stream of per-object morphology records.

    Args:
        records: the per-LMDB-entry dicts, read once.
        dataset_name: dataset identity for the report.
        provenance: where the records came from.
        expected_count: the record-count oracle.
        released_objects: ``{(group, object class): objects}`` from the release's own
            summary, for the groups the store holds.
        group_of: the released group of a ``replicate_id``.
        sgd_genes: the L4 gene universe. When given, the shared gene rules are emitted.
        gene_universe_label: what that universe is, for the L4 message.
        resolve_gene_name: the host's canonical-name resolver, for the L1 name rule.
        min_containment: the L4 containment floor (a finding, never a gate).

    Returns:
        A :class:`VerificationReport` carrying the L0-L4 results.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    census = ObjectCensus(group_of)
    shared = SharedRecordRules(
        resolve_gene_name=resolve_gene_name,
        sgd_genes=sgd_genes,
        gene_universe_label=gene_universe_label,
        min_containment=min_containment,
    )

    def both(stream: Iterable[Record]) -> Iterator[Record]:
        for record in stream:
            shared.add(record)
            yield record

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural(census.observed(both(records)), validate))
    report.add(l1_count(census.n_records, expected_count))
    report.add(_l1_identity(census))
    report.add(_l1_assay_coverage(census))
    report.add(_l2_values(census))
    report.add(_l2_release_counts(census, released_objects))
    report.add(_l3_object_class(census))
    report.add(_l3_reference(census))
    for result in shared.results():
        report.add(result)
    return report
