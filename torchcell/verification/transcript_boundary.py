# torchcell/verification/transcript_boundary
# [[torchcell.verification.transcript_boundary]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/transcript_boundary
# Test file: tests/torchcell/verification/test_transcript_boundary.py
"""L0-L4 record-level verifier for transcript-boundary datasets (Nagalakshmi 2008).

For ``TranscriptBoundaryPhenotype`` datasets: one record is one released table of
called transcript ends, named by the phenotype's ``call_ref``, and the phenotype
carries every row of that table that prints an end as a ``TranscriptBoundaryCall``
(the gene, its annotated interval and strand, the 5' end, the 3' end, the two
untranslated-region lengths and the token printed in place of a 5' length). The schema
validator already refuses a call with no end, a negative coordinate, a length or flag
beside an end that is not stated, and a flag beside a length, so L0 subsumes those.
What this verifier adds is about the call set as a whole and about the release it was
read from:

1. L0 ``structural`` -- every stored experiment validates against the schema.
2. L1 ``count`` -- the record count against the caller's oracle (one per released table).
3. L1 ``one_record_per_released_table`` -- every record names its released table in
   ``call_ref`` and no two records name the same one.
4. L1 ``call_count`` -- each table's stored call count against the row count the
   caller pins for it, so no released row with an end is missing from the record.
5. L1 ``end_counts`` -- how many calls of each table state a 5' end, a 3' end, a 5'
   length, a 3' length and a 5' flag, against the counts the caller pins.
6. L1 ``provenance_gaps`` -- the census of typed gaps on the stored phenotypes.
7. L2 ``released_calls`` -- every stored call equals the released table's row at the
   same index, all ten columns, in release order. This is the bit-for-bit check that
   the loader filtered, reordered and transformed nothing.
8. L3 ``map_is_described`` -- every record names its genome build and the coordinate
   convention its positions count in.
9. L3 ``reference_map_is_gapped`` -- the reference phenotype holds no calls and no
   table and carries the typed gap on ``boundaries``.
10. L3 ``one_call_per_gene`` -- within a table no gene name is called twice.
11. L3 ``utr_lengths_agree_with_ends`` -- every printed length is the distance from
    the annotated interval to the called end on the call's strand: the 5' length from
    the start codon's coordinate out to the 5' end, the 3' length from the other
    annotation coordinate out to the 3' end. The release prints both the end and the
    length, so this reads one against the other.
12. L3 ``flagged_five_prime_ends_lie_inside_the_released_orf`` -- for the flags the
    caller names as meaning it, every flagged 5' end lies inside the annotated
    interval, which is why the release prints no length for it.
13. L4 ``paper_three_prime_gene_count`` -- the number of calls with a 3' end against
    the number of genes the paper says it defined a 3' boundary for.
14. the caller's ``SourcedValue`` audits, each a re-read of a verbatim quote from the
    sha256-pinned OCR text in the library mirror.

No rule here consults a genome: gene names, chromosome names and positions are
compared only with the release's own bytes.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from torchcell.verification.levels import l0_structural, l1_count
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import (
    SourcedValue,
    audit_sourced_value,
    l1_provenance_gaps,
    library_available,
)

Record = dict[str, Any]
#: One released row, in the column order of ``CALL_COLUMNS``.
ReleasedRow = tuple[
    str, str, int, int, str, int | None, int | None, int | None, int | None, str | None
]

#: The ``TranscriptBoundaryCall`` fields a released row is compared on, in order.
CALL_COLUMNS: tuple[str, ...] = (
    "gene",
    "chromosome",
    "start",
    "end",
    "strand",
    "five_prime_end",
    "three_prime_end",
    "five_prime_utr_length",
    "three_prime_utr_length",
    "five_prime_utr_flag",
)
#: The optional columns whose stated-value counts ``l1_end_counts`` pins.
COUNTED_COLUMNS: tuple[str, ...] = CALL_COLUMNS[5:]


def _phenotype(record: Record) -> dict[str, Any]:
    phenotype: dict[str, Any] = record["experiment"]["phenotype"]
    return phenotype


def _calls(record: Record) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] | None = _phenotype(record)["boundaries"]
    return calls or []


def _row(call: dict[str, Any]) -> ReleasedRow:
    return (
        str(call["gene"]),
        str(call["chromosome"]),
        int(call["start"]),
        int(call["end"]),
        str(call["strand"]),
        call["five_prime_end"],
        call["three_prime_end"],
        call["five_prime_utr_length"],
        call["three_prime_utr_length"],
        call["five_prime_utr_flag"],
    )


def table_id(call_ref: dict[str, Any] | None) -> str:
    """The released table a ``call_ref`` names: its path, and its member in an archive."""
    if call_ref is None:
        return ""
    member = call_ref.get("member")
    return f"{call_ref['path']}::{member}" if member else str(call_ref["path"])


def _table(record: Record) -> str:
    return table_id(_phenotype(record)["call_ref"])


def _by_table(records: Sequence[Record]) -> dict[str, list[dict[str, Any]]]:
    """The stored calls of each named table (the last record wins a repeated name)."""
    return {_table(record): _calls(record) for record in records if _table(record)}


def l1_one_record_per_released_table(records: Sequence[Record]) -> LevelResult:
    """L1: every record names its released table and no two name the same one."""
    tables = [_table(record) for record in records]
    unnamed = sum(1 for table in tables if not table)
    repeated = sorted(table for table, n in Counter(tables).items() if table and n > 1)
    return LevelResult(
        level=Level.L1,
        name="one_record_per_released_table",
        passed=unnamed == 0 and not repeated,
        message=(
            f"{len(records)} records over {len(set(tables) - {''})} released tables; "
            f"{unnamed} name no table; {len(repeated)} tables stored more than once"
        ),
        details={"tables": sorted(set(tables)), "repeated": repeated},
    )


def l1_call_count(
    records: Sequence[Record], expected_calls: dict[str, int]
) -> LevelResult:
    """L1: each table's stored call count is the released row count pinned for it."""
    observed = {table: len(calls) for table, calls in _by_table(records).items()}
    return LevelResult(
        level=Level.L1,
        name="call_count",
        passed=observed == expected_calls,
        message="; ".join(
            f"{table}: {observed.get(table)} calls (expected {expected})"
            for table, expected in sorted(expected_calls.items())
        ),
        details={"observed": observed, "expected": expected_calls},
    )


def l1_end_counts(
    records: Sequence[Record], expected_ends: dict[str, dict[str, int]]
) -> LevelResult:
    """L1: per table, how many calls state each optional column, against the pins."""
    observed = {
        table: {
            column: sum(1 for call in calls if call[column] is not None)
            for column in COUNTED_COLUMNS
        }
        for table, calls in _by_table(records).items()
    }
    return LevelResult(
        level=Level.L1,
        name="end_counts",
        passed=observed == expected_ends,
        message="; ".join(
            f"{table}: " + ", ".join(f"{n} {column}" for column, n in counts.items())
            for table, counts in sorted(observed.items())
        )
        or "no table with calls",
        details={"observed": observed, "expected": expected_ends},
    )


def l2_released_calls(
    records: Sequence[Record], released: dict[str, list[ReleasedRow]]
) -> LevelResult:
    """L2: every stored call equals the released row at its index, in release order."""
    n_compared = 0
    mismatched: list[dict[str, Any]] = []
    length_differs: dict[str, dict[str, int]] = {}
    tables = _by_table(records)
    for table, calls in tables.items():
        rows = released.get(table, [])
        if len(rows) != len(calls):
            length_differs[table] = {"stored": len(calls), "released": len(rows)}
        for index, (call, row) in enumerate(zip(calls, rows, strict=False)):
            n_compared += 1
            if _row(call) != row and len(mismatched) < 20:
                mismatched.append(
                    {
                        "table": table,
                        "index": index,
                        "stored": list(_row(call)),
                        "released": list(row),
                    }
                )
    n_mismatched = sum(
        1
        for table, calls in tables.items()
        for call, row in zip(calls, released.get(table, []), strict=False)
        if _row(call) != row
    )
    unread = sorted(set(released) - set(tables))
    passed = bool(tables) and not length_differs and n_mismatched == 0 and not unread
    return LevelResult(
        level=Level.L2,
        name="released_calls",
        passed=passed,
        message=(
            f"{n_compared} stored calls compared with their released rows on "
            f"{len(CALL_COLUMNS)} columns; {n_mismatched} differ; "
            f"{len(length_differs)} tables differ in length; "
            f"{len(unread)} released tables have no record"
        ),
        details={
            "n_compared": n_compared,
            "n_mismatched": n_mismatched,
            "mismatched": mismatched,
            "length_differs": length_differs,
            "released_tables_without_record": unread,
        },
    )


def l3_map_is_described(records: Sequence[Record]) -> LevelResult:
    """L3: every record names its genome build and its coordinate convention."""
    undescribed = [
        index
        for index, record in enumerate(records)
        if not (_phenotype(record)["genome_build"] or {}).get("name")
        or not (_phenotype(record)["genome_build"] or {}).get("coordinate_convention")
    ]
    builds = sorted(
        {
            str((_phenotype(record)["genome_build"] or {}).get("name"))
            for record in records
        }
    )
    return LevelResult(
        level=Level.L3,
        name="map_is_described",
        passed=not undescribed,
        message=(
            f"{len(records)} records name a genome build and a coordinate "
            f"convention; {len(undescribed)} do not"
        ),
        details={"undescribed": undescribed, "genome_builds": builds},
    )


def l3_reference_map_is_gapped(records: Sequence[Record]) -> LevelResult:
    """L3: the reference phenotype holds no calls, no table and the typed gap."""
    offending: list[int] = []
    for index, record in enumerate(records):
        reference = record["reference"]["phenotype_reference"]
        gapped = {gap["field"] for gap in reference.get("provenance_gaps") or []}
        if (
            reference["boundaries"] is not None
            or reference["call_ref"] is not None
            or "boundaries" not in gapped
        ):
            offending.append(index)
    return LevelResult(
        level=Level.L3,
        name="reference_map_is_gapped",
        passed=not offending,
        message=(
            f"{len(records)} reference phenotypes; {len(offending)} hold calls, a "
            "table or no typed gap on boundaries"
        ),
        details={"offending": offending},
    )


def l3_one_call_per_gene(records: Sequence[Record]) -> LevelResult:
    """L3: within a table no gene name is called twice."""
    repeated = {
        table: sorted(
            gene for gene, n in Counter(call["gene"] for call in calls).items() if n > 1
        )
        for table, calls in _by_table(records).items()
    }
    n_repeated = sum(len(genes) for genes in repeated.values())
    return LevelResult(
        level=Level.L3,
        name="one_call_per_gene",
        passed=n_repeated == 0,
        message=(
            f"{sum(len(calls) for calls in _by_table(records).values())} calls; "
            f"{n_repeated} gene names called more than once"
        ),
        details={"repeated": {table: genes[:20] for table, genes in repeated.items()}},
    )


def five_prime_distance(call: dict[str, Any]) -> int:
    """How far the 5' end lies outside the annotated interval; negative when inside.

    On ``'+'`` the start codon's coordinate is ``start`` and the transcript begins
    below it; on ``'-'`` it is ``end`` and the transcript begins above it.
    """
    if call["strand"] == "+":
        return int(call["start"]) - int(call["five_prime_end"])
    return int(call["five_prime_end"]) - int(call["end"])


def three_prime_distance(call: dict[str, Any]) -> int:
    """How far the 3' end lies outside the annotated interval; negative when inside."""
    if call["strand"] == "+":
        return int(call["three_prime_end"]) - int(call["end"])
    return int(call["start"]) - int(call["three_prime_end"])


def l3_utr_lengths_agree_with_ends(records: Sequence[Record]) -> LevelResult:
    """L3: each printed length is the distance from the annotation to the called end."""
    n_five = n_three = 0
    differing: list[dict[str, Any]] = []
    for table, calls in _by_table(records).items():
        for call in calls:
            for side, length, distance in (
                ("five_prime", call["five_prime_utr_length"], five_prime_distance),
                ("three_prime", call["three_prime_utr_length"], three_prime_distance),
            ):
                if length is None:
                    continue
                if side == "five_prime":
                    n_five += 1
                else:
                    n_three += 1
                if distance(call) != length:
                    differing.append(
                        {
                            "table": table,
                            "gene": call["gene"],
                            "side": side,
                            "length": length,
                            "distance": distance(call),
                        }
                    )
    return LevelResult(
        level=Level.L3,
        name="utr_lengths_agree_with_ends",
        passed=not differing,
        message=(
            f"{n_five} 5' lengths and {n_three} 3' lengths compared with the "
            f"distance from the annotation to the called end; {len(differing)} differ"
        ),
        details={
            "n_five_prime_lengths": n_five,
            "n_three_prime_lengths": n_three,
            "n_differing": len(differing),
            "differing": differing[:20],
        },
    )


def l3_flagged_five_prime_ends_lie_inside_the_released_orf(
    records: Sequence[Record], inside_flags: frozenset[str]
) -> LevelResult:
    """L3: a 5' end flagged with one of ``inside_flags`` lies inside the annotation."""
    flags: Counter[str] = Counter()
    outside: list[dict[str, Any]] = []
    for table, calls in _by_table(records).items():
        for call in calls:
            flag = call["five_prime_utr_flag"]
            if flag is None:
                continue
            flags[flag] += 1
            if flag in inside_flags and five_prime_distance(call) >= 0:
                outside.append({"table": table, "gene": call["gene"], "flag": flag})
    unknown = sorted(set(flags) - inside_flags)
    return LevelResult(
        level=Level.L3,
        name="flagged_five_prime_ends_lie_inside_the_released_orf",
        passed=not outside and not unknown,
        message=(
            f"{sum(flags.values())} flagged 5' ends; {len(outside)} lie outside the "
            f"annotated interval; {len(unknown)} flags the caller does not name"
        ),
        details={
            "flags": dict(sorted(flags.items())),
            "n_outside": len(outside),
            "outside": outside[:20],
            "unknown_flags": unknown,
        },
    )


def l4_paper_three_prime_gene_count(
    records: Sequence[Record], paper_three_prime_genes: int
) -> LevelResult:
    """L4: the calls with a 3' end number what the paper says it defined."""
    observed = sum(
        1
        for calls in _by_table(records).values()
        for call in calls
        if call["three_prime_end"] is not None
    )
    return LevelResult(
        level=Level.L4,
        name="paper_three_prime_gene_count",
        passed=observed == paper_three_prime_genes,
        message=(
            f"{observed} calls state a 3' end; the paper states "
            f"{paper_three_prime_genes} genes with a defined 3' boundary"
        ),
        details={"observed": observed, "paper": paper_three_prime_genes},
    )


def verify_transcript_boundary_records(
    records: Sequence[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    expected_calls: dict[str, int],
    expected_ends: dict[str, dict[str, int]],
    released: dict[str, list[ReleasedRow]],
    inside_flags: frozenset[str],
    paper_three_prime_genes: int,
    sourced_values: Sequence[SourcedValue] = (),
    library_root: str | Path | None = None,
) -> VerificationReport:
    """Run the L0-L4 gate over a transcript-boundary store's records.

    ``records`` are the stored ``{"experiment", "reference", ...}`` dumps, one per
    released table. ``released`` maps a table (:func:`table_id` of the ``call_ref``
    the loader writes) to its rows with an end, ``expected_calls`` to the row count
    pinned for it and ``expected_ends`` to the per-column counts. ``inside_flags``
    are the 5' tokens that mean the called end lies inside the annotation, and
    ``paper_three_prime_genes`` is the paper's own count. The ``SourcedValue`` audits
    run only when the library mirror is present.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural((record["experiment"] for record in records), validate))
    report.add(l1_count(len(records), expected_count))
    report.add(l1_one_record_per_released_table(records))
    report.add(l1_call_count(records, expected_calls))
    report.add(l1_end_counts(records, expected_ends))
    report.add(l1_provenance_gaps(_phenotype(record) for record in records))
    report.add(l2_released_calls(records, released))
    report.add(l3_map_is_described(records))
    report.add(l3_reference_map_is_gapped(records))
    report.add(l3_one_call_per_gene(records))
    report.add(l3_utr_lengths_agree_with_ends(records))
    report.add(
        l3_flagged_five_prime_ends_lie_inside_the_released_orf(records, inside_flags)
    )
    report.add(l4_paper_three_prime_gene_count(records, paper_three_prime_genes))
    if library_root is not None and library_available(library_root):
        for value in sourced_values:
            report.add(audit_sourced_value(value, library_root))
    return report


__all__ = [
    "CALL_COLUMNS",
    "COUNTED_COLUMNS",
    "Record",
    "ReleasedRow",
    "five_prime_distance",
    "table_id",
    "three_prime_distance",
    "verify_transcript_boundary_records",
]
