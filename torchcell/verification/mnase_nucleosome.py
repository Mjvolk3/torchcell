# torchcell/verification/mnase_nucleosome
# [[torchcell.verification.mnase_nucleosome]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/mnase_nucleosome
# Test file: tests/torchcell/verification/test_mnase_nucleosome.py
"""L0-L4 record-level verifier for the two MNase-seq nucleosome leaves (Kaplan 2009).

One record is one released table, named by the phenotype's ``ArtifactRef``:

- ``MnaseNucleosomeOccupancyPhenotype`` holds a per-base-pair track as runs of
  consecutive positions (``track_ref``, about 10.8 million rows a track);
- ``MnaseMappedFragmentPhenotype`` holds a replicate's mapped-read table as one
  block of three columns per chromosome (``fragment_ref``, 2 to 3 million rows).

A record is hundreds of megabytes as a Python object, so the verifier never holds
two: it reads the records as a stream, reduces each to a :class:`TableSummary` while
the schema validates it, and every rule after L0 runs on the summaries.

1. L0 ``structural`` -- every stored experiment validates against the schema.
2. L1 ``count`` -- the record count against the caller's oracle (one per table).
3. L1 ``one_record_per_released_table`` -- every record names its released table and
   no two records name the same one.
4. L1 ``row_count`` -- each table's stored row count against the released row count
   the caller pins for it, so no released row is missing from a record.
5. L1 ``provenance_gaps`` -- the census of typed gaps on the stored phenotypes.
6. L2 ``value_fidelity`` -- every occupancy value finite; every fragment count at
   least 1 and no coordinate negative.
7. L2 ``released_rows`` -- every stored row equals the released table's row at the
   same index, every column, in release order, against the verifier's own reading of
   the released bytes. This is the bit-for-bit check that the loader filtered,
   reordered and transformed nothing.
8. L3 ``table_is_described`` -- every record names its genome build and its chromatin
   preparation, a track its replicate count, a replicate its released label.
9. L3 ``reference_is_gapped`` -- the reference phenotype holds no rows and carries the
   typed gap on them, since the mapped strain is its own reference.
10. L3 ``runs_are_maximal_and_ascending`` (tracks) -- each chromosome is one
    contiguous stretch of strictly ascending positions and no run abuts the next, so
    the runs are the one layout of the released rows and not a choice.
11. L4 ``track_is_centered_on_zero`` (tracks) -- the mean of each track is within the
    caller's bound of zero, the paper's own normalization read back from the values.
12. L4 ``fragment_span_is_constant`` (replicates) -- every row's two coordinates
    differ by the one span the caller pins, inside the fragment-length range the
    release states.
13. the caller's ``SourcedValue`` audits, each a re-read of a verbatim quote from the
    sha256-pinned OCR text in the library mirror.

No rule here consults a genome: chromosome names and positions are compared only with
the release's own bytes.
"""

from __future__ import annotations

import gzip
from array import array
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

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
Leaf = Literal["occupancy", "fragments"]

OCCUPANCY: Leaf = "occupancy"
FRAGMENTS: Leaf = "fragments"
#: ``experiment_type`` of each leaf's experiment class.
EXPERIMENT_TYPE: dict[Leaf, str] = {
    OCCUPANCY: "mnase_nucleosome_occupancy",
    FRAGMENTS: "mnase_mapped_fragment",
}
#: The phenotype field holding the rows, and the one naming the released file.
PAYLOAD_FIELD: dict[Leaf, str] = {OCCUPANCY: "occupancy", FRAGMENTS: "fragments"}
REF_FIELD: dict[Leaf, str] = {OCCUPANCY: "track_ref", FRAGMENTS: "fragment_ref"}
#: The header each leaf's released table prints.
RELEASED_COLUMNS: dict[Leaf, tuple[str, ...]] = {
    OCCUPANCY: ("Chromosome", "Position", "Normalized_Nucleosome_Occupancy"),
    FRAGMENTS: ("Chromosome", "Start", "End", "Amount"),
}
MAX_LISTED = 20


class Rows(NamedTuple):
    """The rows of one table, column by column, in row order.

    ``chromosomes`` is the name printed on each row; ``columns`` are the remaining
    columns in header order (position and value for a track; start, end and amount
    for a replicate table).
    """

    chromosomes: np.ndarray[Any, Any]
    columns: tuple[np.ndarray[Any, Any], ...]

    @property
    def n_rows(self) -> int:
        """How many rows the table holds."""
        return len(self.chromosomes)


#: A released table by the path its record names; ``None`` when the release has none.
ReleasedLookup = Callable[[str], Rows | None]


def read_released_rows(path: str | Path, leaf: Leaf) -> Rows:
    """Every row of a released table, in file order, parsed independently.

    The table is gzip-compressed, tab-separated, with the header of its leaf
    (``RELEASED_COLUMNS``). This reader is the verifier's own (line by line, the
    built-in ``int`` and ``float``), not the loader's, so L2 compares the store with
    a second reading of the same bytes. A header other than the leaf's raises.
    """
    expected = RELEASED_COLUMNS[leaf]
    names: list[str] = []
    numeric: list[array[Any]] = [
        array("d" if leaf == OCCUPANCY and i == len(expected) - 2 else "q")
        for i in range(len(expected) - 1)
    ]
    parsers: list[Callable[[str], float]] = [
        float if column.typecode == "d" else int for column in numeric
    ]
    with gzip.open(path, "rt", encoding="ascii") as handle:
        header = tuple(handle.readline().rstrip("\n").split("\t"))
        if header != expected:
            raise ValueError(f"{path} has header {header}, expected {expected}")
        for line in handle:
            cells = line.rstrip("\n").split("\t")
            if len(cells) != len(expected):
                raise ValueError(f"{path}: a row of {len(cells)} cells: {line!r}")
            names.append(cells[0])
            for column, parse, cell in zip(numeric, parsers, cells[1:], strict=True):
                column.append(parse(cell))
    return Rows(
        np.array(names, dtype=str),
        tuple(
            np.frombuffer(
                column, dtype="float64" if column.typecode == "d" else "int64"
            )
            for column in numeric
        ),
    )


def _phenotype(record: Record) -> dict[str, Any]:
    phenotype: dict[str, Any] = record["experiment"]["phenotype"]
    return phenotype


def _empty(leaf: Leaf) -> Rows:
    value_dtype = "float64" if leaf == OCCUPANCY else "int64"
    dtypes = ["int64"] * (len(RELEASED_COLUMNS[leaf]) - 2) + [value_dtype]
    return Rows(np.array([], dtype=str), tuple(np.array([], dtype=d) for d in dtypes))


def stored_rows(record: Record, leaf: Leaf) -> Rows:
    """A record's rows expanded back to the released table's columns, in order.

    A track's runs become one row per position (``start + i`` beside ``values[i]``);
    a replicate's blocks become their three columns end to end.
    """
    payload = _phenotype(record).get(PAYLOAD_FIELD[leaf]) or []
    if not payload:
        return _empty(leaf)
    if leaf == OCCUPANCY:
        lengths = [len(run["values"]) for run in payload]
        return Rows(
            np.repeat(np.array([str(run["chromosome"]) for run in payload]), lengths),
            (
                np.concatenate(
                    [
                        np.arange(
                            int(run["start"]), int(run["start"]) + n, dtype="int64"
                        )
                        for run, n in zip(payload, lengths, strict=True)
                    ]
                ),
                np.concatenate(
                    [np.asarray(run["values"], dtype="float64") for run in payload]
                ),
            ),
        )
    lengths = [len(block["starts"]) for block in payload]
    return Rows(
        np.repeat(np.array([str(block["chromosome"]) for block in payload]), lengths),
        tuple(
            np.concatenate(
                [np.asarray(block[name], dtype="int64") for block in payload]
            )
            for name in ("starts", "ends", "amounts")
        ),
    )


class TableSummary(BaseModel):
    """What the rules need of one record, small enough to keep for every record."""

    model_config = ConfigDict(extra="forbid")

    leaf: Leaf
    table: str = Field(description="the released table the record names; '' if none")
    n_rows: int = Field(description="stored rows")
    n_blocks: int = Field(description="stored runs (track) or blocks (replicate)")
    n_chromosomes: int
    n_bad_values: int = Field(
        description="non-finite occupancy values; fragment counts below 1 or "
        "negative coordinates"
    )
    released_n_rows: int | None = Field(
        description="rows of the released table; None when the release has no such table"
    )
    n_mismatched: int = Field(description="stored rows differing from the release")
    mismatches: list[dict[str, Any]] = Field(default_factory=list)
    unset: list[str] = Field(description="descriptive fields the record leaves unset")
    reference_problem: str | None
    provenance_gaps: list[dict[str, Any]] = Field(default_factory=list)
    # tracks
    mean: float | None = None
    n_split_chromosomes: int = 0
    n_not_ascending: int = 0
    n_abutting_runs: int = 0
    # replicate tables
    spans: list[int] = Field(default_factory=list)


def _row(rows: Rows, index: int) -> list[Any]:
    return [str(rows.chromosomes[index]), *(c[index].item() for c in rows.columns)]


def _compare(stored: Rows, released: Rows) -> tuple[int, list[dict[str, Any]]]:
    """Rows that differ over the shared length, and the first few of them."""
    n = min(stored.n_rows, released.n_rows)
    differs = stored.chromosomes[:n] != released.chromosomes[:n]
    for mine, theirs in zip(stored.columns, released.columns, strict=True):
        differs = differs | (mine[:n] != theirs[:n])
    indices = np.flatnonzero(differs)
    return len(indices), [
        {
            "index": int(index),
            "stored": _row(stored, int(index)),
            "released": _row(released, int(index)),
        }
        for index in indices[:MAX_LISTED]
    ]


def _unset(record: Record, leaf: Leaf) -> list[str]:
    phenotype = _phenotype(record)
    unset = []
    if not (phenotype.get("genome_build") or {}).get("name"):
        unset.append("genome_build")
    names = (
        ("chromatin_preparations", "n_samples")
        if leaf == OCCUPANCY
        else ("chromatin_preparation", "replicate_id")
    )
    unset.extend(name for name in names if not phenotype.get(name))
    return unset


def _reference_problem(record: Record, leaf: Leaf) -> str | None:
    reference = record["reference"]["phenotype_reference"]
    field = PAYLOAD_FIELD[leaf]
    if reference.get(field) is not None:
        return "reference has rows"
    gapped = {str(gap.get("field")) for gap in reference.get("provenance_gaps") or []}
    return None if field in gapped else "no typed gap"


def summarize_record(
    record: Record, leaf: Leaf, released: ReleasedLookup
) -> TableSummary:
    """Reduce one record to its :class:`TableSummary` against the released table."""
    phenotype = _phenotype(record)
    table = str((phenotype.get(REF_FIELD[leaf]) or {}).get("path") or "")
    stored = stored_rows(record, leaf)
    payload = phenotype.get(PAYLOAD_FIELD[leaf]) or []
    names = [str(block["chromosome"]) for block in payload]
    theirs = released(table) if table else None
    n_mismatched, mismatches = (0, []) if theirs is None else _compare(stored, theirs)
    summary = TableSummary(
        leaf=leaf,
        table=table,
        n_rows=stored.n_rows,
        n_blocks=len(payload),
        n_chromosomes=len(set(names)),
        n_bad_values=0,
        released_n_rows=None if theirs is None else theirs.n_rows,
        n_mismatched=n_mismatched,
        mismatches=mismatches,
        unset=_unset(record, leaf),
        reference_problem=_reference_problem(record, leaf),
        provenance_gaps=list(phenotype.get("provenance_gaps") or []),
    )
    if leaf == OCCUPANCY:
        positions, values = stored.columns
        summary.n_bad_values = int((~np.isfinite(values)).sum())
        summary.mean = float(values.mean()) if len(values) else None
        entered = [n for i, n in enumerate(names) if i == 0 or names[i - 1] != n]
        summary.n_split_chromosomes = len(entered) - len(set(entered))
        same = stored.chromosomes[1:] == stored.chromosomes[:-1]
        summary.n_not_ascending = int((same & (positions[1:] <= positions[:-1])).sum())
        summary.n_abutting_runs = sum(
            previous["chromosome"] == run["chromosome"]
            and int(run["start"]) == int(previous["end"]) + 1
            for previous, run in zip(payload[:-1], payload[1:], strict=True)
        )
    else:
        starts, ends, amounts = stored.columns
        summary.n_bad_values = int(((amounts < 1) | (starts < 0) | (ends < 0)).sum())
        summary.spans = sorted(np.unique(np.abs(ends - starts)).tolist())
    return summary


def l1_one_record_per_released_table(summaries: Sequence[TableSummary]) -> LevelResult:
    """L1: every record names its released table, and no table is stored twice."""
    tables: dict[str, int] = {}
    for summary in summaries:
        tables[summary.table] = tables.get(summary.table, 0) + 1
    repeated = sorted(table for table, n in tables.items() if n > 1 and table)
    unnamed = tables.get("", 0)
    passed = not repeated and not unnamed
    return LevelResult(
        level=Level.L1,
        name="one_record_per_released_table",
        passed=passed,
        message=(
            f"{len(summaries)} records over {len(tables)} released tables"
            if passed
            else f"tables stored more than once: {repeated}; records naming no "
            f"table: {unnamed}"
        ),
        details={"tables": tables, "repeated": repeated, "unnamed": unnamed},
    )


def l1_row_count(
    summaries: Sequence[TableSummary], expected_rows: dict[str, int]
) -> LevelResult:
    """L1: each table holds exactly the released row count pinned for it."""
    observed: dict[str, int] = {}
    for summary in summaries:
        observed.setdefault(summary.table, summary.n_rows)
    passed = observed == expected_rows
    return LevelResult(
        level=Level.L1,
        name="row_count",
        passed=passed,
        message=(
            f"{sum(observed.values())} rows over {len(observed)} tables, as released"
            if passed
            else f"stored {observed}, released {expected_rows}"
        ),
        details={
            "observed": observed,
            "expected": expected_rows,
            "n_rows": sum(observed.values()),
        },
    )


def l2_value_fidelity(summaries: Sequence[TableSummary]) -> LevelResult:
    """L2: occupancy finite; fragment counts at least 1, no negative coordinate."""
    bad = {s.table: s.n_bad_values for s in summaries if s.n_bad_values}
    n_rows = sum(s.n_rows for s in summaries)
    return LevelResult(
        level=Level.L2,
        name="value_fidelity",
        passed=not bad,
        message=(
            f"all {n_rows} stored rows carry sane values"
            if not bad
            else f"{sum(bad.values())} of {n_rows} stored rows carry a bad value"
        ),
        details={"n_rows": n_rows, "n_bad_by_table": bad},
    )


def l2_released_rows(summaries: Sequence[TableSummary]) -> LevelResult:
    """L2: every stored row is the released row at its index, column for column."""
    problems: list[dict[str, Any]] = []
    n_compared = 0
    n_mismatched = 0
    for summary in summaries:
        if summary.released_n_rows is None:
            problems.append(
                {
                    "table": summary.table,
                    "why": "the store has this table and the release does not",
                }
            )
            continue
        n_compared += min(summary.n_rows, summary.released_n_rows)
        n_mismatched += summary.n_mismatched
        if summary.n_rows != summary.released_n_rows:
            problems.append(
                {
                    "table": summary.table,
                    "why": f"{summary.n_rows} stored rows, "
                    f"{summary.released_n_rows} released rows",
                }
            )
        problems.extend(
            {"table": summary.table, **mismatch} for mismatch in summary.mismatches
        )
    passed = not problems
    return LevelResult(
        level=Level.L2,
        name="released_rows",
        passed=passed,
        message=(
            f"all {n_compared} stored rows equal the released rows, in release order"
            if passed
            else f"{n_mismatched} of {n_compared} rows differ from the release "
            f"({len(problems)} problems listed)"
        ),
        details={
            "n_compared": n_compared,
            "n_mismatched": n_mismatched,
            "problems": problems[:MAX_LISTED],
        },
    )


def l3_table_is_described(summaries: Sequence[TableSummary]) -> LevelResult:
    """L3: every record names its build, its preparation and its replicates."""
    missing = [
        {"table": summary.table, "unset": summary.unset}
        for summary in summaries
        if summary.unset
    ]
    return LevelResult(
        level=Level.L3,
        name="table_is_described",
        passed=not missing,
        message=(
            f"all {len(summaries)} tables name a genome build, a chromatin "
            "preparation and their replicates"
            if not missing
            else f"{len(missing)} of {len(summaries)} tables leave a field unset"
        ),
        details={"missing": missing},
    )


def l3_reference_is_gapped(summaries: Sequence[TableSummary]) -> LevelResult:
    """L3: the reference phenotype has no rows and says so with a typed gap."""
    problems = [
        {"table": summary.table, "why": summary.reference_problem}
        for summary in summaries
        if summary.reference_problem
    ]
    return LevelResult(
        level=Level.L3,
        name="reference_is_gapped",
        passed=not problems,
        message=(
            f"all {len(summaries)} references are a typed gap on the rows"
            if not problems
            else f"{len(problems)} of {len(summaries)} references are not"
        ),
        details={"problems": problems},
    )


def l3_runs_are_maximal_and_ascending(summaries: Sequence[TableSummary]) -> LevelResult:
    """L3: one ascending stretch per chromosome and no run that abuts the next."""
    problems = [
        {
            "table": s.table,
            "n_split_chromosomes": s.n_split_chromosomes,
            "n_not_ascending": s.n_not_ascending,
            "n_abutting_runs": s.n_abutting_runs,
        }
        for s in summaries
        if s.n_split_chromosomes or s.n_not_ascending or s.n_abutting_runs
    ]
    return LevelResult(
        level=Level.L3,
        name="runs_are_maximal_and_ascending",
        passed=not problems,
        message=(
            f"{sum(s.n_blocks for s in summaries)} runs over {len(summaries)} "
            "tracks: every chromosome contiguous, positions strictly ascending, no "
            "two runs abutting"
            if not problems
            else f"{len(problems)} of {len(summaries)} tracks break the run layout"
        ),
        details={
            "n_runs": {s.table: s.n_blocks for s in summaries},
            "n_chromosomes": {s.table: s.n_chromosomes for s in summaries},
            "problems": problems,
        },
    )


def l4_track_is_centered_on_zero(
    summaries: Sequence[TableSummary], max_abs_mean: float
) -> LevelResult:
    """L4: every track's mean lies within ``max_abs_mean`` of zero."""
    means = {s.table: s.mean for s in summaries}
    passed = bool(means) and all(
        mean is not None and abs(mean) <= max_abs_mean for mean in means.values()
    )
    stated = [abs(mean) for mean in means.values() if mean is not None]
    return LevelResult(
        level=Level.L4,
        name="track_is_centered_on_zero",
        passed=passed,
        message=(
            f"largest absolute track mean is {max(stated, default=None)} "
            f"(bound {max_abs_mean})"
        ),
        details={"mean_by_table": means, "max_abs_mean": max_abs_mean},
    )


def l4_fragment_span_is_constant(
    summaries: Sequence[TableSummary],
    expected_span_bp: int,
    stated_length_bp: tuple[int, int],
) -> LevelResult:
    """L4: every row spans ``expected_span_bp``, inside the stated length range."""
    spans = {s.table: s.spans for s in summaries}
    low, high = stated_length_bp
    passed = (
        bool(spans)
        and low <= expected_span_bp <= high
        and all(found == [expected_span_bp] for found in spans.values())
    )
    return LevelResult(
        level=Level.L4,
        name="fragment_span_is_constant",
        passed=passed,
        message=(
            f"every row of all {len(spans)} replicate tables spans "
            f"{expected_span_bp} bp (stated fragment length {low} to {high} bp)"
            if passed
            else f"spans other than {expected_span_bp} bp: "
            f"{ {t: f for t, f in spans.items() if f != [expected_span_bp]} }"
        ),
        details={
            "spans_by_table": spans,
            "expected_span_bp": expected_span_bp,
            "stated_length_bp": [low, high],
        },
    )


def _summarized(
    records: Iterable[Record],
    leaf: Leaf,
    released: ReleasedLookup,
    into: list[TableSummary],
) -> Iterator[dict[str, Any]]:
    """Yield each record's experiment for L0 while its summary is appended."""
    for record in records:
        into.append(summarize_record(record, leaf, released))
        yield record["experiment"]


def verify_mnase_nucleosome_records(
    records: Iterable[Record],
    *,
    leaf: Leaf,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    expected_rows: dict[str, int],
    released: ReleasedLookup,
    max_abs_track_mean: float | None = None,
    expected_span_bp: int | None = None,
    stated_fragment_length_bp: tuple[int, int] | None = None,
    sourced_values: Sequence[SourcedValue] = (),
    library_root: str | Path | None = None,
) -> VerificationReport:
    """Run the L0-L4 gate over one MNase store's records, read as a stream.

    ``records`` are the stored ``{"experiment", "reference", ...}`` dumps, one per
    released table; they are consumed once and never held together. ``released``
    returns the rows of a table (:func:`read_released_rows`) by the path the
    record's ``ArtifactRef`` names, and ``expected_rows`` the row count pinned for
    each. A track store passes ``max_abs_track_mean``; a replicate store passes
    ``expected_span_bp`` and ``stated_fragment_length_bp``. The ``SourcedValue``
    audits run only when the library mirror is present.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    summaries: list[TableSummary] = []
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural(_summarized(records, leaf, released, summaries), validate))
    report.add(l1_count(len(summaries), expected_count))
    report.add(l1_one_record_per_released_table(summaries))
    report.add(l1_row_count(summaries, expected_rows))
    report.add(
        l1_provenance_gaps({"provenance_gaps": s.provenance_gaps} for s in summaries)
    )
    report.add(l2_value_fidelity(summaries))
    report.add(l2_released_rows(summaries))
    report.add(l3_table_is_described(summaries))
    report.add(l3_reference_is_gapped(summaries))
    if leaf == OCCUPANCY:
        if max_abs_track_mean is None:
            raise ValueError("an occupancy store needs max_abs_track_mean")
        report.add(l3_runs_are_maximal_and_ascending(summaries))
        report.add(l4_track_is_centered_on_zero(summaries, max_abs_track_mean))
    else:
        if expected_span_bp is None or stated_fragment_length_bp is None:
            raise ValueError(
                "a mapped-fragment store needs expected_span_bp and "
                "stated_fragment_length_bp"
            )
        report.add(
            l4_fragment_span_is_constant(
                summaries, expected_span_bp, stated_fragment_length_bp
            )
        )
    if library_root is not None and library_available(library_root):
        for value in sourced_values:
            report.add(audit_sourced_value(value, library_root))
    return report
