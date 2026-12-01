# torchcell/verification/single_cell_normalized_expression
# [[torchcell.verification.single_cell_normalized_expression]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/single_cell_normalized_expression
# Test file: tests/torchcell/verification/test_single_cell_normalized_expression.py
"""L0-L3 record-level verifier for single-cell normalized-expression datasets (#1292).

For ``SingleCellNormalizedExpressionPhenotype`` datasets: one record per released
single cell, storing the cell's column of the release verbatim. The schema validator
already rejects a non-finite or negative value, an empty row list and a cell list that
disagrees with ``n_cells`` at instantiation, so L0 subsumes those. What this verifier
adds is about the SET of records and their agreement with the released bytes:

1. L1 ``count`` -- the record count against the caller's oracle.
2. L1 ``cell_uniqueness`` -- every record is ONE cell and no cell label repeats. A
   plate-sorted assay has one library per well, so the cell label is the identity.
3. L2 ``value_fidelity`` -- every stored value finite and non-negative.
4. L2 ``released_values`` -- every released cell is a record and every record's values
   equal the release's own, row for row and bit for bit, the repeated feature names
   included. This is the check that nothing was filtered, summed or renamed.
5. L2 ``cell_unit_lattice`` -- within each cell every value is an integer multiple of
   the cell's smallest positive value. It is what a UMI count divided by one cell-wise
   size factor looks like, so it is the released evidence for ``normalization``.
6. L3 ``normalization_declared`` -- every record names the expected normalization and
   assay tag.
7. L3 ``reference_is_the_mean_of_its_cells`` -- each record's reference lists cells
   that are all records, and its values are the per-row mean of those records.
8. L3 ``unstated_conditions_are_typed_gaps`` -- an environment with no temperature or
   no oxygen regime carries the typed gap that says so.

The caller (``torchcell.verification.runners``) adds the provenance audits and the L4
rows, which need the library mirror, the paper's own statistic and the annotation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from torchcell.verification.levels import l0_structural, l1_count, l2_value_fidelity
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]
#: ``{cell label: {released feature name: [value of each released row of that name]}}``
Released = Mapping[str, Mapping[str, list[float]]]

#: Largest allowed distance of ``value / smallest positive value`` from an integer.
LATTICE_ATOL = 1e-9
#: Largest allowed distance of a reference value from the mean of its cells.
REFERENCE_MEAN_ATOL = 1e-9


def _phenotype(record: Record) -> dict[str, Any]:
    phenotype: dict[str, Any] = record["experiment"]["phenotype"]
    return phenotype


def _values(expression: Mapping[str, list[float]]) -> Iterable[float]:
    for rows in expression.values():
        yield from rows


def l1_cell_uniqueness(records: Iterable[Record]) -> LevelResult:
    """L1: every record is one cell and no cell label is stored twice."""
    seen: set[str] = set()
    repeated: list[str] = []
    not_single: list[str] = []
    n = 0
    for record in records:
        n += 1
        phenotype = _phenotype(record)
        cell_ids = [str(cell) for cell in phenotype["cell_ids"]]
        if phenotype["n_cells"] != 1 or len(cell_ids) != 1:
            if len(not_single) < 20:
                not_single.append(",".join(cell_ids))
            continue
        if cell_ids[0] in seen:
            if len(repeated) < 20:
                repeated.append(cell_ids[0])
            continue
        seen.add(cell_ids[0])
    passed = not repeated and not not_single
    return LevelResult(
        level=Level.L1,
        name="cell_uniqueness",
        passed=passed,
        message=(
            f"{n} records over {len(seen)} distinct single cells"
            if passed
            else f"{len(repeated)} repeated cell labels and {len(not_single)} records "
            "that are not one cell"
        ),
        details={
            "n_records": n,
            "n_cells": len(seen),
            "repeated": repeated,
            "not_single": not_single,
        },
    )


def l2_released_values(records: Iterable[Record], released: Released) -> LevelResult:
    """L2: the store holds every released cell, with the release's own values.

    A record of a cell the release does not list fails, a released cell with no record
    fails, and a record whose feature names or values differ from its released column
    in any row fails. Equality is exact: the loader parses the released text and
    stores the parsed number.
    """
    stored: set[str] = set()
    not_in_release: list[str] = []
    drifted: list[dict[str, Any]] = []
    n = 0
    n_values = 0
    for record in records:
        n += 1
        phenotype = _phenotype(record)
        (cell_id,) = [str(cell) for cell in phenotype["cell_ids"]][:1] or [""]
        if cell_id not in released:
            if len(not_in_release) < 20:
                not_in_release.append(cell_id)
            continue
        stored.add(cell_id)
        expression = phenotype["normalized_expression"]
        expected = released[cell_id]
        n_values += sum(len(rows) for rows in expression.values())
        if set(expression) != set(expected):
            if len(drifted) < 20:
                drifted.append({"cell_id": cell_id, "why": "feature names differ"})
            continue
        n_rows = sum(1 for name in expected if list(expression[name]) != expected[name])
        if n_rows and len(drifted) < 20:
            drifted.append({"cell_id": cell_id, "n_features_differing": n_rows})
    missing = sorted(set(released) - stored)
    n_released = sum(len(rows) for cell in released.values() for rows in cell.values())
    passed = not not_in_release and not drifted and not missing
    return LevelResult(
        level=Level.L2,
        name="released_values",
        passed=passed,
        message=(
            f"all {n} records equal their released columns ({n_values} stored values "
            f"for {n_released} released)"
            if passed
            else f"{len(missing)} released cells have no record, {len(not_in_release)} "
            f"records are not released cells and {len(drifted)} records differ"
        ),
        details={
            "n_records": n,
            "n_values_stored": n_values,
            "n_values_released": n_released,
            "released_cells_without_a_record": missing[:20],
            "not_in_release": not_in_release,
            "drifted": drifted,
        },
    )


def l2_cell_unit_lattice(
    records: Iterable[Record], atol: float = LATTICE_ATOL
) -> LevelResult:
    """L2: each cell's values are integer multiples of its smallest positive value."""
    off: list[dict[str, Any]] = []
    worst = 0.0
    n = 0
    for record in records:
        n += 1
        phenotype = _phenotype(record)
        values = list(_values(phenotype["normalized_expression"]))
        positive = [v for v in values if v > 0.0]
        if not positive:
            # a cell with no positive value is on every lattice
            continue
        unit = min(positive)
        deviation = max(abs(v / unit - round(v / unit)) for v in values)
        worst = max(worst, deviation)
        if deviation > atol and len(off) < 20:
            off.append({"cell_ids": phenotype["cell_ids"], "deviation": deviation})
    return LevelResult(
        level=Level.L2,
        name="cell_unit_lattice",
        passed=not off,
        message=(
            f"all {n} cells hold integer multiples of one cell-wise unit (max "
            f"deviation {worst:.3g})"
            if not off
            else f"{len(off)} of {n} cells are off a cell-wise unit lattice"
        ),
        details={"n_records": n, "max_deviation": worst, "atol": atol, "off": off},
    )


def l3_normalization_declared(
    records: Iterable[Record], *, normalization: str, measurement_type: str
) -> LevelResult:
    """L3: every record names the expected normalization and assay tag."""
    seen: dict[str, int] = {}
    n = 0
    for record in records:
        n += 1
        phenotype = _phenotype(record)
        key = f"{phenotype.get('normalization')} / {phenotype.get('measurement_type')}"
        seen[key] = seen.get(key, 0) + 1
    expected = f"{normalization} / {measurement_type}"
    passed = bool(seen) and set(seen) == {expected}
    return LevelResult(
        level=Level.L3,
        name="normalization_declared",
        passed=passed,
        message=(
            f"all {n} records declare {expected}"
            if passed
            else f"records declare {sorted(seen)}, expected only {expected}"
        ),
        details={"n_records": n, "declared": seen, "expected": expected},
    )


def l3_reference_is_the_mean_of_its_cells(
    records: Iterable[Record], atol: float = REFERENCE_MEAN_ATOL
) -> LevelResult:
    """L3: a reference's values are the per-row mean of the records of its cells.

    Every record must be one of its own reference's cells, every cell a reference
    lists must be a record that points at that reference, and each reference value
    must equal the mean over those records within ``atol``.
    """
    references: dict[tuple[str, ...], dict[str, list[float]]] = {}
    sums: dict[tuple[str, ...], dict[str, list[float]]] = {}
    members: dict[tuple[str, ...], list[str]] = {}
    orphans: list[str] = []
    for record in records:
        phenotype = _phenotype(record)
        reference = record["reference"]["phenotype_reference"]
        key = tuple(str(cell) for cell in reference["cell_ids"])
        cell_id = str(phenotype["cell_ids"][0])
        if cell_id not in key:
            if len(orphans) < 20:
                orphans.append(cell_id)
            continue
        references[key] = reference["normalized_expression"]
        members.setdefault(key, []).append(cell_id)
        total = sums.setdefault(key, {})
        for name, rows in phenotype["normalized_expression"].items():
            running = total.setdefault(name, [0.0] * len(rows))
            for index, value in enumerate(rows):
                running[index] += float(value)
    problems: list[dict[str, Any]] = []
    worst = 0.0
    for key, reference_values in references.items():
        if sorted(members[key]) != sorted(key):
            problems.append(
                {"reference_cells": len(key), "member_records": len(members[key])}
            )
            continue
        n = len(key)
        if set(reference_values) != set(sums[key]):
            problems.append({"reference_cells": n, "why": "feature names differ"})
            continue
        delta = max(
            abs(float(value) - sums[key][name][index] / n)
            for name, rows in reference_values.items()
            for index, value in enumerate(rows)
        )
        worst = max(worst, delta)
        if delta > atol:
            problems.append({"reference_cells": n, "max_abs_delta": delta})
    passed = bool(references) and not problems and not orphans
    return LevelResult(
        level=Level.L3,
        name="reference_is_the_mean_of_its_cells",
        passed=passed,
        message=(
            f"{len(references)} references are the per-row mean of their "
            f"{sorted(len(k) for k in references)} cells (max |delta| {worst:.3g})"
            if passed
            else f"{len(problems)} references and {len(orphans)} records disagree"
        ),
        details={
            "n_references": len(references),
            "cells_per_reference": sorted(len(k) for k in references),
            "max_abs_delta": worst,
            "problems": problems,
            "orphans": orphans,
        },
    )


def l3_unstated_conditions_are_typed_gaps(records: Iterable[Record]) -> LevelResult:
    """L3: an absent temperature or oxygen regime carries its typed gap."""
    silent: list[dict[str, Any]] = []
    gapped: dict[str, int] = {}
    n = 0
    for record in records:
        n += 1
        environment = record["experiment"]["environment"]
        gaps = {str(g.get("field")) for g in environment.get("provenance_gaps") or []}
        for field in ("temperature", "aerobicity"):
            if environment.get(field) is not None:
                continue
            if field in gaps:
                gapped[field] = gapped.get(field, 0) + 1
            elif len(silent) < 20:
                silent.append({"record": n - 1, "field": field})
    return LevelResult(
        level=Level.L3,
        name="unstated_conditions_are_typed_gaps",
        passed=not silent,
        message=(
            f"{n} environments; typed gaps: {gapped}"
            if not silent
            else f"{len(silent)} unstated environment fields carry no gap"
        ),
        details={"n_records": n, "gapped": gapped, "silent": silent},
    )


def verify_single_cell_normalized_expression_streaming(
    records: Callable[[], Iterable[Record]],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    released: Released,
    normalization: str,
    measurement_type: str,
) -> VerificationReport:
    """Run the L0-L3 record-level gate for a single-cell normalized-expression store.

    ``records`` is a FACTORY, called once per pass. ``released`` is the release
    re-read by the caller, one entry per released cell.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural((r["experiment"] for r in records()), validate))
    report.add(l1_count(sum(1 for _ in records()), expected_count))
    report.add(l1_cell_uniqueness(records()))
    report.add(
        l2_value_fidelity(
            (
                float(value)
                for record in records()
                for value in _values(_phenotype(record)["normalized_expression"])
            ),
            allow_nan=False,
            minimum=0.0,
        )
    )
    report.add(l2_released_values(records(), released))
    report.add(l2_cell_unit_lattice(records()))
    report.add(
        l3_normalization_declared(
            records(), normalization=normalization, measurement_type=measurement_type
        )
    )
    report.add(l3_reference_is_the_mean_of_its_cells(records()))
    report.add(l3_unstated_conditions_are_typed_gaps(records()))
    return report


__all__ = [
    "LATTICE_ATOL",
    "REFERENCE_MEAN_ATOL",
    "l1_cell_uniqueness",
    "l2_cell_unit_lattice",
    "l2_released_values",
    "l3_normalization_declared",
    "l3_reference_is_the_mean_of_its_cells",
    "l3_unstated_conditions_are_typed_gaps",
    "verify_single_cell_normalized_expression_streaming",
]
