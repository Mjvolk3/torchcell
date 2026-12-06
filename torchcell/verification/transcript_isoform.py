# torchcell/verification/transcript_isoform
# [[torchcell.verification.transcript_isoform]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/transcript_isoform
# Test file: tests/torchcell/verification/test_transcript_isoform.py
"""L0-L4 record-level gate for transcript-isoform datasets (#1481).

For ``TranscriptIsoformPhenotype`` stores: one record per released isoform list in one
sample, every record carrying the whole list as calls (both ends, a read count and the
source's own annotation). The schema already refuses a negative coordinate or count, an
unnamed chromosome and an unnamed genome build, so L0 subsumes those. One record can
hold more than a million calls, so the records are read as a stream, one at a time.

1. L0 ``structural``: every experiment validates as the class its type tag names.
2. L1 ``count``: the store holds the registry's pinned number of records.
3. L1 ``one_record_per_list_and_medium``: no two records are the same list kind in the
   same medium.
4. L2 ``calls_match_release``: every record's calls are the released rows, in release
   order, field for field (the caller supplies the release re-read from the raw bytes).
5. L3 ``lists_agree_across_samples``: records of one list kind carry the same isoforms
   in the same order, so they differ only in the read counts.
6. L3 ``one_genome_build``: one genome build name across the store.
7. L4 ``isoforms_with_min_reads``: the number of isoforms of one list whose reads,
   summed over the samples, reach a stated minimum is the number the paper prints.

Every rule is a gate: each compares the store with its own release or the paper. No
rule reads a genome annotation, since a call's coordinates are stored as released.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from torchcell.verification.levels import (
    l0_structural,
    l1_count,
    l3_convention,
    validate_by_type_tag,
)
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]
#: One call as the release prints it: chromosome, strand, 5' end, 3' end, read count,
#: annotation class, annotated feature.
ReleasedCall = tuple[str, str, int, int, int, str | None, str | None]

CALL_FIELDS: tuple[str, ...] = (
    "chromosome",
    "strand",
    "five_prime_end",
    "three_prime_end",
    "read_count",
    "annotation_class",
    "annotated_feature",
)
_READ_COUNT = CALL_FIELDS.index("read_count")


class MinReadsStatistic(BaseModel):
    """A paper count of the isoforms of one list supported by at least ``min_reads``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isoform_set_kind: str
    min_reads: int
    expected: int


def call_tuple(call: dict[str, Any]) -> ReleasedCall:
    """One stored call as a tuple in ``CALL_FIELDS`` order."""
    return (
        call["chromosome"],
        call["strand"],
        call["five_prime_end"],
        call["three_prime_end"],
        call["read_count"],
        call["annotation_class"],
        call["annotated_feature"],
    )


def _identity_digest(calls: Iterable[ReleasedCall]) -> str:
    """sha256 over every call's fields except its read count, in order."""
    digest = hashlib.sha256()
    for call in calls:
        identity = call[:_READ_COUNT] + call[_READ_COUNT + 1 :]
        digest.update(repr(identity).encode("utf-8"))
    return digest.hexdigest()


class _Observed:
    """What one pass over the record stream collects for the L1-L4 rules."""

    def __init__(self, released_calls: Callable[[Record], Sequence[ReleasedCall]]):
        self.released_calls = released_calls
        self.n_records = 0
        self.n_calls = 0
        self.keys: Counter[tuple[str, str]] = Counter()
        self.mismatched: list[dict[str, Any]] = []
        self.digests: dict[str, set[str]] = {}
        self.builds: set[str] = set()
        self.summed_reads: dict[str, list[int]] = {}

    def observe(self, index: int, record: Record) -> None:
        """Fold one record into the collected statistics."""
        experiment = record["experiment"]
        phenotype = experiment["phenotype"]
        kind = str(phenotype["isoform_set_kind"])
        self.n_records += 1
        self.keys[(kind, str(experiment["environment"]["media"]["name"]))] += 1
        self.builds.add(str(phenotype["genome_build"]))
        stored = [call_tuple(call) for call in phenotype["isoforms"]]
        self.n_calls += len(stored)
        released = self.released_calls(record)
        n_differing = sum(a != b for a, b in zip(stored, released, strict=False))
        if len(stored) != len(released) or n_differing:
            self.mismatched.append(
                {
                    "index": index,
                    "n_stored": len(stored),
                    "n_released": len(released),
                    "n_differing": n_differing,
                }
            )
        self.digests.setdefault(kind, set()).add(_identity_digest(stored))
        counts = [reads for _, _, _, _, reads, _, _ in stored]
        summed = self.summed_reads.get(kind)
        if summed is None or len(summed) != len(counts):
            # A length disagreement is reported by lists_agree_across_samples; the sum
            # restarts so the L4 row still reads a well-formed list.
            self.summed_reads[kind] = counts
        else:
            self.summed_reads[kind] = [a + b for a, b in zip(summed, counts)]

    def experiments(self, records: Iterable[Record]) -> Iterator[dict[str, Any]]:
        """Yield each record's experiment after observing the record."""
        for index, record in enumerate(records):
            self.observe(index, record)
            yield record["experiment"]


def _l1_one_record_per_list_and_medium(seen: _Observed) -> LevelResult:
    repeated = sorted(key for key, n in seen.keys.items() if n > 1)
    return LevelResult(
        level=Level.L1,
        name="one_record_per_list_and_medium",
        passed=bool(seen.keys) and not repeated,
        message=f"{len(seen.keys)} (list kind, medium) pairs; {len(repeated)} repeated",
        details={
            "pairs": [list(key) for key in sorted(seen.keys)],
            "repeated": [list(key) for key in repeated],
        },
    )


def _l2_calls_match_release(seen: _Observed) -> LevelResult:
    return LevelResult(
        level=Level.L2,
        name="calls_match_release",
        passed=seen.n_calls > 0 and not seen.mismatched,
        message=(
            f"{seen.n_calls} calls in {seen.n_records} records; "
            f"{len(seen.mismatched)} records differ from the release"
        ),
        details={"n_calls": seen.n_calls, "mismatched": seen.mismatched},
    )


def _l3_lists_agree_across_samples(seen: _Observed) -> LevelResult:
    differing = sorted(
        kind for kind, digests in seen.digests.items() if len(digests) > 1
    )
    return LevelResult(
        level=Level.L3,
        name="lists_agree_across_samples",
        passed=bool(seen.digests) and not differing,
        message=(
            f"{len(seen.digests)} list kinds; {len(differing)} carry different "
            f"isoforms across their records {differing}"
        ),
        details={"kinds": sorted(seen.digests), "differing": differing},
    )


def _l4_isoforms_with_min_reads(
    seen: _Observed, statistic: MinReadsStatistic
) -> LevelResult:
    summed = seen.summed_reads.get(statistic.isoform_set_kind, [])
    observed = sum(reads >= statistic.min_reads for reads in summed)
    return LevelResult(
        level=Level.L4,
        name="isoforms_with_min_reads",
        passed=observed == statistic.expected,
        message=(
            f"{observed} {statistic.isoform_set_kind} isoforms with at least "
            f"{statistic.min_reads} reads over the samples; the paper prints "
            f"{statistic.expected}"
        ),
        details={
            "isoform_set_kind": statistic.isoform_set_kind,
            "min_reads": statistic.min_reads,
            "observed": observed,
            "expected": statistic.expected,
        },
    )


def verify_transcript_isoform_records(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    released_calls: Callable[[Record], Sequence[ReleasedCall]],
    min_reads_statistic: MinReadsStatistic | None = None,
) -> VerificationReport:
    """Run the L0-L4 family gate over a stream of transcript-isoform records.

    ``released_calls`` returns, for one record, the released rows that record must
    hold, in release order with that record's sample's read count. ``records`` is
    consumed once and may be a generator.
    """
    seen = _Observed(released_calls)
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural(seen.experiments(records), validate_by_type_tag))
    report.add(l1_count(seen.n_records, expected_count))
    report.add(_l1_one_record_per_list_and_medium(seen))
    report.add(_l2_calls_match_release(seen))
    report.add(_l3_lists_agree_across_samples(seen))
    report.add(
        l3_convention(
            "one_genome_build",
            len(seen.builds) == 1,
            detail=f"genome builds named: {sorted(seen.builds)}",
        )
    )
    if min_reads_statistic is not None:
        report.add(_l4_isoforms_with_min_reads(seen, min_reads_statistic))
    return report
