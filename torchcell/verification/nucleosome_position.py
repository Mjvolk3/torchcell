# torchcell/verification/nucleosome_position
# [[torchcell.verification.nucleosome_position]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/nucleosome_position
# Test file: tests/torchcell/verification/test_nucleosome_position.py
"""L0-L4 record-level verifier for nucleosome-position datasets (Brogaard 2012).

For ``NucleosomePositionPhenotype`` datasets: one record is one released table of a
map, named by the phenotype's ``call_ref`` (a source can deposit the same map more than
once with different rows, as Brogaard 2012 did on PMC and at Nature), and the
phenotype carries every called nucleosome center of that table as a ``NucleosomeCall``
(chromosome, position, NCP score, NCP score/noise ratio). The schema validator already
refuses a blank chromosome name, a negative position and a non-finite or negative score,
so L0 subsumes those. What this verifier adds is about the map as a whole and about the
release it was read from:

1. L0 ``structural`` -- every stored experiment validates against the schema.
2. L1 ``count`` -- the record count against the caller's oracle (one per released table).
3. L1 ``one_record_per_released_table`` -- every record names its released table in
   ``call_ref`` and no two records name the same one; two would be one released table
   stored twice.
4. L1 ``call_count`` -- each table's stored call count against the released row count
   the caller pins for it, so no released row is missing from the record.
5. L1 ``provenance_gaps`` -- the census of typed gaps on the stored phenotypes.
6. L2 ``value_fidelity`` -- both scores of every call finite and non-negative.
7. L2 ``released_calls`` -- every stored call equals the released table's row at the
   same index, all four columns, in release order. This is the bit-for-bit check that
   the loader filtered, reordered and transformed nothing.
8. L3 ``map_is_described`` -- every record names its genome build, the number of mapping
   experiments combined into it and the harvest growth phase.
9. L3 ``reference_map_is_gapped`` -- the reference phenotype holds no calls and carries
   the typed gap on ``nucleosomes``, since the untagged parent cannot be mapped by a
   method that needs the engineered cysteine.
10. L3 ``calls_ascend_within_chromosome`` -- within a map, the calls of one chromosome
    are contiguous and strictly ascending in position, the order the release prints.
11. L4 ``unique_map_neighbor_spacing`` -- the closest two neighbors of every unique
    map are no closer than the caller's bound, which is the paper's own selection rule
    (a maximum overlap between neighboring nucleosomes) read back from the calls.
12. L4 ``redundant_map_ratio_threshold`` -- no call of any redundant map has a
    score/noise ratio below the threshold the paper states for admission to it.
13. L4 ``unique_map_is_in_redundant_map`` -- for each unique table and the redundant
    table the caller pairs it with, how many unique-map calls the redundant table
    prints with the same two scores, against the caller's oracle.
14. the caller's ``SourcedValue`` audits, each a re-read of a verbatim quote from the
    sha256-pinned OCR text in the library mirror.

No rule here consults a genome: chromosome names and positions are compared only with
the release's own bytes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from torchcell.verification.levels import l0_structural, l1_count, l2_value_fidelity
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
#: One released row: chromosome, position, NCP score, NCP score/noise ratio.
ReleasedRow = tuple[str, int, float, float]

UNIQUE = "unique"
REDUNDANT = "redundant"


def read_released_rows(path: str | Path) -> list[ReleasedRow]:
    """Every row of a released map table, in file order, parsed independently.

    The table is whitespace-separated with no header and four columns. This reader is
    the verifier's own, not the loader's, so L2 compares the store with a second reading
    of the same bytes.
    """
    rows: list[ReleasedRow] = []
    with open(path, encoding="ascii") as handle:
        for line in handle:
            chromosome, position, score, ratio = line.split()
            rows.append((chromosome, int(position), float(score), float(ratio)))
    return rows


def _phenotype(record: Record) -> dict[str, Any]:
    phenotype: dict[str, Any] = record["experiment"]["phenotype"]
    return phenotype


def _calls(record: Record) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = _phenotype(record)["nucleosomes"] or []
    return calls


def _row(call: dict[str, Any]) -> ReleasedRow:
    return (
        str(call["chromosome"]),
        int(call["start"]),
        float(call["ncp_score"]),
        float(call["ncp_score_noise_ratio"]),
    )


def _table(record: Record) -> str:
    """The released table a record's calls are read from (``call_ref.path``)."""
    call_ref = _phenotype(record).get("call_ref") or {}
    return str(call_ref.get("path") or "")


def _kind(record: Record) -> str:
    return str(_phenotype(record)["map_kind"])


def _by_table(records: Sequence[Record]) -> dict[str, list[dict[str, Any]]]:
    """The calls of each released table (the first record of a table, if one repeats)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        out.setdefault(_table(record), _calls(record))
    return out


def _tables_of_kind(records: Sequence[Record], kind: str) -> dict[str, list[Any]]:
    """The calls of each released table of one map kind."""
    out: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if _kind(record) == kind:
            out.setdefault(_table(record), _calls(record))
    return out


def l1_one_record_per_released_table(records: Sequence[Record]) -> LevelResult:
    """L1: every record names its released table, and no table is stored twice."""
    tables: dict[str, int] = {}
    for record in records:
        table = _table(record)
        tables[table] = tables.get(table, 0) + 1
    repeated = sorted(table for table, n in tables.items() if n > 1 and table)
    unnamed = tables.get("", 0)
    passed = not repeated and not unnamed
    return LevelResult(
        level=Level.L1,
        name="one_record_per_released_table",
        passed=passed,
        message=(
            f"{len(records)} records over {len(tables)} released tables"
            if passed
            else f"tables stored more than once: {repeated}; records naming no "
            f"table: {unnamed}"
        ),
        details={"tables": tables, "repeated": repeated, "unnamed": unnamed},
    )


def l1_call_count(
    records: Sequence[Record], expected_calls: dict[str, int]
) -> LevelResult:
    """L1: each table holds exactly the released row count pinned for it."""
    observed = {table: len(calls) for table, calls in _by_table(records).items()}
    passed = observed == expected_calls
    return LevelResult(
        level=Level.L1,
        name="call_count",
        passed=passed,
        message=(
            f"{sum(observed.values())} calls over {len(observed)} maps, as released"
            if passed
            else f"stored {observed}, released {expected_calls}"
        ),
        details={
            "observed": observed,
            "expected": expected_calls,
            "n_calls": sum(observed.values()),
        },
    )


def l2_released_calls(
    records: Sequence[Record], released: dict[str, list[ReleasedRow]]
) -> LevelResult:
    """L2: every stored call is the released row at its index, column for column."""
    problems: list[dict[str, Any]] = []
    n_compared = 0
    n_mismatched = 0
    stored = _by_table(records)
    for table in sorted(set(stored) | set(released)):
        if table not in stored or table not in released:
            problems.append(
                {
                    "table": table,
                    "why": (
                        "the release has this table and the store does not"
                        if table in released
                        else "the store has this table and the release does not"
                    ),
                }
            )
            continue
        calls, rows = stored[table], released[table]
        if len(calls) != len(rows):
            problems.append(
                {
                    "table": table,
                    "why": f"{len(calls)} stored calls, {len(rows)} released rows",
                }
            )
        for index, (call, row) in enumerate(zip(calls, rows, strict=False)):
            n_compared += 1
            if _row(call) != row:
                n_mismatched += 1
                if len(problems) < 20:
                    problems.append(
                        {
                            "table": table,
                            "index": index,
                            "stored": list(_row(call)),
                            "released": list(row),
                        }
                    )
    passed = not problems
    return LevelResult(
        level=Level.L2,
        name="released_calls",
        passed=passed,
        message=(
            f"all {n_compared} stored calls equal the released rows, in release order"
            if passed
            else f"{n_mismatched} of {n_compared} calls differ from the release "
            f"({len(problems)} problems listed)"
        ),
        details={
            "n_compared": n_compared,
            "n_mismatched": n_mismatched,
            "problems": problems,
        },
    )


def l3_map_is_described(records: Sequence[Record]) -> LevelResult:
    """L3: every record names its build, its experiment count and its harvest phase."""
    missing: list[dict[str, Any]] = []
    builds: dict[str, int] = {}
    for record in records:
        phenotype = _phenotype(record)
        build = str((phenotype.get("genome_build") or {}).get("name") or "")
        builds[build] = builds.get(build, 0) + 1
        unset = [name for name in ("n_samples",) if phenotype.get(name) is None]
        if not build:
            unset.append("genome_build")
        if record["experiment"]["environment"].get("growth_phase") is None:
            unset.append("environment.growth_phase")
        if unset:
            missing.append({"table": _table(record), "unset": unset})
    return LevelResult(
        level=Level.L3,
        name="map_is_described",
        passed=not missing,
        message=(
            f"all {len(records)} maps name a genome build, an experiment count and "
            "a growth phase"
            if not missing
            else f"{len(missing)} of {len(records)} maps leave a field unset"
        ),
        details={"genome_builds": builds, "missing": missing},
    )


def l3_reference_map_is_gapped(records: Sequence[Record]) -> LevelResult:
    """L3: the reference phenotype has no calls and says so with a typed gap."""
    problems: list[dict[str, Any]] = []
    for record in records:
        reference = record["reference"]["phenotype_reference"]
        gapped = "nucleosomes" in {
            str(gap.get("field")) for gap in reference.get("provenance_gaps") or []
        }
        if reference.get("nucleosomes") is not None:
            problems.append(
                {"map_kind": str(reference["map_kind"]), "why": "reference has calls"}
            )
        elif not gapped:
            problems.append(
                {"map_kind": str(reference["map_kind"]), "why": "no typed gap"}
            )
    return LevelResult(
        level=Level.L3,
        name="reference_map_is_gapped",
        passed=not problems,
        message=(
            f"all {len(records)} reference maps are a typed gap on the calls"
            if not problems
            else f"{len(problems)} of {len(records)} reference maps are not"
        ),
        details={"problems": problems},
    )


def _neighbor_gaps(calls: Iterable[dict[str, Any]]) -> tuple[list[int], list[str]]:
    """Neighbor gaps and chromosome runs of one call list.

    The gaps are position differences between consecutive same-chromosome calls; the
    runs are the chromosomes in order of appearance, repeated on each re-entry.
    """
    gaps: list[int] = []
    runs: list[str] = []
    previous: tuple[str, int] | None = None
    for call in calls:
        chromosome, position = str(call["chromosome"]), int(call["start"])
        if previous is None or previous[0] != chromosome:
            runs.append(chromosome)
        else:
            gaps.append(position - previous[1])
        previous = (chromosome, position)
    return gaps, runs


def l3_calls_ascend_within_chromosome(records: Sequence[Record]) -> LevelResult:
    """L3: one contiguous block per chromosome, strictly ascending in position."""
    problems: list[dict[str, Any]] = []
    chromosomes: dict[str, int] = {}
    for table, calls in _by_table(records).items():
        gaps, runs = _neighbor_gaps(calls)
        chromosomes[table] = len(set(runs))
        if len(runs) != len(set(runs)):
            problems.append({"table": table, "why": "a chromosome is not contiguous"})
        n_descending = sum(gap <= 0 for gap in gaps)
        if n_descending:
            problems.append(
                {"table": table, "why": f"{n_descending} calls do not ascend"}
            )
    return LevelResult(
        level=Level.L3,
        name="calls_ascend_within_chromosome",
        passed=not problems,
        message=(
            "every map lists each chromosome once, positions strictly ascending"
            if not problems
            else f"{len(problems)} order problems"
        ),
        details={"n_chromosomes": chromosomes, "problems": problems},
    )


def l4_unique_map_neighbor_spacing(
    records: Sequence[Record], min_spacing_bp: int
) -> LevelResult:
    """L4: every unique map's closest neighbors are at least ``min_spacing_bp`` apart."""
    closest_by_table: dict[str, int | None] = {}
    gaps: list[int] = []
    for table, calls in _tables_of_kind(records, UNIQUE).items():
        table_gaps, _ = _neighbor_gaps(calls)
        closest_by_table[table] = min(table_gaps) if table_gaps else None
        gaps.extend(table_gaps)
    closest = min(gaps) if gaps else None
    passed = closest is not None and closest >= min_spacing_bp
    return LevelResult(
        level=Level.L4,
        name="unique_map_neighbor_spacing",
        passed=passed,
        message=(
            f"closest unique-map neighbors are {closest} bp apart "
            f"(bound {min_spacing_bp} bp)"
        ),
        details={
            "closest_bp": closest,
            "closest_bp_by_table": closest_by_table,
            "min_spacing_bp": min_spacing_bp,
            "n_neighbor_pairs": len(gaps),
            "n_below_bound": sum(gap < min_spacing_bp for gap in gaps),
        },
    )


def l4_redundant_map_ratio_threshold(
    records: Sequence[Record], min_ratio: float
) -> LevelResult:
    """L4: no redundant-map call has a score/noise ratio below ``min_ratio``."""
    by_table = {
        table: [float(call["ncp_score_noise_ratio"]) for call in calls]
        for table, calls in _tables_of_kind(records, REDUNDANT).items()
    }
    ratios = [ratio for table_ratios in by_table.values() for ratio in table_ratios]
    smallest = min(ratios) if ratios else None
    passed = smallest is not None and smallest >= min_ratio
    return LevelResult(
        level=Level.L4,
        name="redundant_map_ratio_threshold",
        passed=passed,
        message=(
            f"smallest redundant-map score/noise ratio is {smallest} "
            f"(threshold {min_ratio})"
        ),
        details={
            "smallest_ratio": smallest,
            "smallest_ratio_by_table": {
                table: min(table_ratios, default=None)
                for table, table_ratios in by_table.items()
            },
            "min_ratio": min_ratio,
            "n_calls": len(ratios),
            "n_below_threshold": sum(ratio < min_ratio for ratio in ratios),
        },
    )


def l4_unique_map_is_in_redundant_map(
    records: Sequence[Record], expected_shared: dict[str, tuple[str, int]]
) -> LevelResult:
    """L4: per unique table, its calls the paired redundant table prints alike.

    ``expected_shared`` maps a unique table to the redundant table released beside it
    and the number of unique-map calls that table prints with the same two scores.
    """
    by_table = _by_table(records)
    observed: dict[str, dict[str, Any]] = {}
    for unique_table, (redundant_table, _) in sorted(expected_shared.items()):
        printed = {
            (row[0], row[1]): (row[2], row[3])
            for row in map(_row, by_table.get(redundant_table, []))
        }
        unique = [_row(call) for call in by_table.get(unique_table, [])]
        observed[unique_table] = {
            "redundant_table": redundant_table,
            "n_shared": sum(
                printed.get((row[0], row[1])) == (row[2], row[3]) for row in unique
            ),
            "n_unique": len(unique),
        }
    passed = bool(expected_shared) and all(
        observed[table]["n_shared"] == n for table, (_, n) in expected_shared.items()
    )
    return LevelResult(
        level=Level.L4,
        name="unique_map_is_in_redundant_map",
        passed=passed,
        message="; ".join(
            f"{entry['n_shared']} of {entry['n_unique']} calls of {table} are printed "
            f"alike in {entry['redundant_table']} "
            f"(expected {expected_shared[table][1]})"
            for table, entry in observed.items()
        ),
        details={
            "observed": observed,
            "expected_shared": {
                table: {"redundant_table": pair[0], "n_shared": pair[1]}
                for table, pair in expected_shared.items()
            },
        },
    )


def verify_nucleosome_position_records(
    records: Sequence[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    expected_calls: dict[str, int],
    released: dict[str, list[ReleasedRow]],
    unique_min_spacing_bp: int,
    redundant_min_ratio: float,
    expected_shared: dict[str, tuple[str, int]],
    sourced_values: Sequence[SourcedValue] = (),
    library_root: str | Path | None = None,
) -> VerificationReport:
    """Run the L0-L4 gate over a nucleosome-position store's records.

    ``records`` are the stored ``{"experiment", "reference", ...}`` dumps, one per
    released table. ``released`` maps a table (the ``call_ref.path`` the loader
    writes) to its rows (:func:`read_released_rows`), and ``expected_calls`` to the
    row count pinned for it. The three L4 arguments are the paper's own statements about its maps. The
    ``SourcedValue`` audits run only when the library mirror is present.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural((record["experiment"] for record in records), validate))
    report.add(l1_count(len(records), expected_count))
    report.add(l1_one_record_per_released_table(records))
    report.add(l1_call_count(records, expected_calls))
    report.add(l1_provenance_gaps(_phenotype(record) for record in records))
    report.add(
        l2_value_fidelity(
            (
                float(call[name])
                for record in records
                for call in _calls(record)
                for name in ("ncp_score", "ncp_score_noise_ratio")
            ),
            allow_nan=False,
            minimum=0.0,
        )
    )
    report.add(l2_released_calls(records, released))
    report.add(l3_map_is_described(records))
    report.add(l3_reference_map_is_gapped(records))
    report.add(l3_calls_ascend_within_chromosome(records))
    report.add(l4_unique_map_neighbor_spacing(records, unique_min_spacing_bp))
    report.add(l4_redundant_map_ratio_threshold(records, redundant_min_ratio))
    report.add(l4_unique_map_is_in_redundant_map(records, expected_shared))
    if library_root is not None and library_available(library_root):
        for value in sourced_values:
            report.add(audit_sourced_value(value, library_root))
    return report
