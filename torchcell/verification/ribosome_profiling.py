# torchcell/verification/ribosome_profiling
# [[torchcell.verification.ribosome_profiling]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/ribosome_profiling
# Test file: tests/torchcell/verification/test_ribosome_profiling.py
"""L0-L3 record-level gate for ribosome-profiling translation datasets (#1318).

For ``RibosomeProfilingTranslationPhenotype`` stores: one record per profiled sample,
each carrying the per-gene ribosome-protected-fragment (RPF) read counts and the read
counts of the matched mRNA library. The schema already refuses an empty footprint
dict, a negative count, an mRNA dict keyed on other genes and a silent ``None`` mRNA
dict, so L0 subsumes those. The family rules:

1. L1 ``one_record_per_sample``: no two records share genotype, environment and
   ``replicate_id``, so a replicate is stored once.
2. L1 ``reference_gene_keys_match``: every reference profile is keyed on the genes of
   its record's profile.
3. L2 ``counts_are_integers``: every stored count is an ``int`` (a read count is not a
   float and not a bool).
4. L3 ``measurement_type_consistent``: one measurement_type across the store.

``l2_released_counts`` is the release-fidelity rule a runner adds once it has re-read
the released table: every stored count equals the released cell, and no released gene
is missing from the store.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from torchcell.verification.levels import l0_structural, l1_count
from torchcell.verification.protein import _l3_measurement_type_consistent
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]

#: The two count dicts of the phenotype, in the order every rule reads them.
COUNT_FIELDS = ("ribosome_footprint_count", "mrna_count")

#: ``replicate_id -> count field -> released gene identifier -> released count``.
ReleasedCounts = Mapping[str | None, Mapping[str, Mapping[str, int]]]


def _l1_one_record_per_sample(records: Sequence[Record]) -> LevelResult:
    """L1: (genotype, environment, replicate_id) names exactly one record."""
    samples = Counter(
        json.dumps(
            [
                rec["experiment"]["genotype"],
                rec["experiment"]["environment"],
                rec["experiment"]["phenotype"]["replicate_id"],
            ],
            sort_keys=True,
            default=str,
        )
        for rec in records
    )
    repeated = sum(1 for n in samples.values() if n > 1)
    return LevelResult(
        level=Level.L1,
        name="one_record_per_sample",
        passed=bool(samples) and repeated == 0,
        message=f"{len(samples)} samples; {repeated} stored more than once",
        details={"n_samples": len(samples), "n_repeated": repeated},
    )


def _l1_reference_gene_keys_match(records: Sequence[Record]) -> LevelResult:
    """L1: the reference profile is keyed on the genes of the record's profile."""
    differing = [
        index
        for index, rec in enumerate(records)
        if set(rec["reference"]["phenotype_reference"]["ribosome_footprint_count"])
        != set(rec["experiment"]["phenotype"]["ribosome_footprint_count"])
    ]
    return LevelResult(
        level=Level.L1,
        name="reference_gene_keys_match",
        passed=not differing,
        message=f"{len(records)} records; {len(differing)} with other reference genes",
        details={"differing_records": differing[:20]},
    )


def _l2_counts_are_integers(records: Sequence[Record]) -> LevelResult:
    """L2: every stored RPF and mRNA count is an ``int`` and not a ``bool``."""
    n = 0
    bad: list[str] = []
    for rec in records:
        phenotype = rec["experiment"]["phenotype"]
        for field in COUNT_FIELDS:
            for gene, value in (phenotype[field] or {}).items():
                n += 1
                if type(value) is not int:
                    bad.append(f"{field}:{gene}")
    return LevelResult(
        level=Level.L2,
        name="counts_are_integers",
        passed=n > 0 and not bad,
        message=f"{n} counts; {len(bad)} not an integer",
        details={"n_values": n, "bad": bad[:20]},
    )


def l2_released_counts(
    records: Sequence[Record], released: ReleasedCounts
) -> LevelResult:
    """L2: every stored count equals the released cell, gene for gene.

    ``released`` maps a record's ``replicate_id`` to its released counts per field.
    A record whose replicate the release does not name, a released gene the store
    lacks, a stored gene the release lacks and a differing count are all mismatches.
    """
    n = 0
    mismatches: list[str] = []
    for rec in records:
        phenotype = rec["experiment"]["phenotype"]
        replicate = phenotype["replicate_id"]
        if replicate not in released:
            mismatches.append(f"replicate {replicate!r} is not released")
            continue
        for field in COUNT_FIELDS:
            stored = phenotype[field] or {}
            expected = released[replicate][field]
            for gene in sorted(set(stored) | set(expected)):
                n += 1
                if stored.get(gene) != expected.get(gene):
                    mismatches.append(f"{replicate}:{field}:{gene}")
    return LevelResult(
        level=Level.L2,
        name="released_counts",
        passed=n > 0 and not mismatches,
        message=f"{n} released cells compared; {len(mismatches)} differ",
        details={"n_values": n, "mismatches": mismatches[:20]},
    )


def verify_ribosome_profiling_dataset(
    records: Sequence[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
) -> VerificationReport:
    """Run the L0-L3 family gate for a ribosome-profiling translation dataset."""
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural((rec["experiment"] for rec in records), validate))
    report.add(l1_count(len(records), expected_count))
    report.add(_l1_one_record_per_sample(records))
    report.add(_l1_reference_gene_keys_match(records))
    report.add(_l2_counts_are_integers(records))
    report.add(_l3_measurement_type_consistent(records))
    return report
