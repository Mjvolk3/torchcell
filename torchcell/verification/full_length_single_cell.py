# torchcell/verification/full_length_single_cell
# [[torchcell.verification.full_length_single_cell]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/full_length_single_cell
# Test file: tests/torchcell/verification/test_full_length_single_cell.py
"""L0-L4 verifier for full-length single-cell read-count datasets (Gasch 2017).

A record is one released cell column, so the strongest check there is is to re-read
the released matrix and compare every stored number. The rules:

- L0 ``structural``: every experiment validates as
  ``FullLengthSingleCellExpressionExperiment`` and every distinct reference as
  ``FullLengthSingleCellExpressionExperimentReference``.
- L1 ``count``, ``cell_uniqueness`` (one record per released cell column, every
  released column stored, each record one cell), ``wild_type_genotype`` (no record
  carries a perturbation), plus the shared census, canonical spellings, uncertainty,
  compound and media rules of
  :class:`~torchcell.verification.common.SharedRecordRules`.
- L2 ``release_fidelity``: every record's gene values, spike-in values, cell id,
  normalization, gapped raw counts, S1 Table genes-detected count and unreleased
  per-cell statistics equal the released column; ``reference_fidelity``: each culture's
  reference equals the exact decimal sum of that culture's released columns;
  ``release_totals``: the values and the zeros the records hold are the release's
  rows times cells and its zero count, and the cells per culture are the paper's.
- L3 ``measurement_type_consistent``, ``conditions_documented`` (two environments,
  each the loader's environment of the condition its cell column names),
  ``sourced_values`` (every paper quote in its pinned OCR).
- L4 ``feature_containment``: the share of the released gene ids that are SGD
  systematic names, a report-class finding that never gates the store.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from decimal import Decimal
from pathlib import Path
from typing import Any

from torchcell.datasets.scerevisiae import gasch2017 as g
from torchcell.verification.common import SharedRecordRules, declared_member_validator
from torchcell.verification.environment_response import _measurement_type_result
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

Record = dict[str, Any]

_COMPARED_FIELDS = (
    "label_name",
    "read_count",
    "normalized_read_count",
    "normalization",
    "spike_in_normalized_read_count",
    "n_cells",
    "cell_ids",
    "total_reads",
    "spike_in_reads",
    "n_genes_detected",
    "measurement_type",
)


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def _environment_key(environment: dict[str, Any]) -> str:
    return json.dumps(environment, sort_keys=True, default=str)


def expected_environments() -> dict[str, str]:
    """Canonical JSON of each loader condition's environment -> its release token."""
    return {
        _environment_key(g.condition_environment(condition).model_dump()): condition
        for condition in g.CONDITIONS
    }


def _plain(value: Any) -> Any:
    """A stored field as plain python (dict order and enum members do not matter)."""
    if isinstance(value, dict):
        return dict(value)
    return getattr(value, "value", value)


def _phenotype_mismatch(stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Fields whose stored value differs from the one re-read from the release."""
    return [
        name
        for name in _COMPARED_FIELDS
        if _plain(stored[name]) != _plain(expected[name])
    ]


def _l3_sourced_values(library_root: Path) -> LevelResult:
    """Every paper quote the loader relies on is in its pinned OCR."""
    failed: list[str] = []
    for quote in g.PAPER_QUOTES:
        audit = audit_sourced_value(
            SourcedValue(
                value="quote",
                provenance=Provenance(
                    source_uri=g.PAPER_MD,
                    citation_key=g.CITATION_KEY,
                    sha256=g.PAPER_MD_SHA256,
                ),
                quote=quote,
            ),
            library_root,
        )
        if not audit.passed:
            failed.append(f"{quote[:50]!r}: {audit.message}")
    n_audited = len(g.PAPER_QUOTES)
    return _result(
        Level.L3,
        "sourced_values",
        not failed,
        f"{n_audited} sourced values audited against the library mirror"
        if not failed
        else f"{len(failed)}/{n_audited} sourced values failed audit",
        n_audited=n_audited,
        failures=failed[:20],
    )


def verify_full_length_single_cell_streaming(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    raw_dir: str | Path,
    library_root: str | Path,
    genome: Any,
    sgd_genes: set[str],
    min_feature_containment: float,
) -> VerificationReport:
    """One streaming pass over the store against a fresh read of the release."""
    validate_experiment: Callable[[Any], object] = declared_member_validator(
        "FullLengthSingleCellExpressionExperiment"
    )
    validate_reference: Callable[[Any], object] = declared_member_validator(
        "FullLengthSingleCellExpressionExperimentReference",
        union="ExperimentReferenceType",
    )
    release = g.read_release(Path(raw_dir) / g.MATRIX_NAME)
    genes_detected = g.read_genes_detected(Path(raw_dir) / g.S1_NAME, release)
    column_of = {cell: j for j, cell in enumerate(release.cell_ids)}
    environment_of = expected_environments()
    shared = SharedRecordRules(resolve_gene_name=genome.resolve_gene_name)

    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    references: dict[str, dict[str, Any]] = {}
    cells: Counter[str] = Counter()
    n_multi_cell = 0
    n_perturbed = 0
    per_condition: Counter[str] = Counter()
    n_unmatched = 0
    release_mismatches: list[str] = []
    n_release_mismatch = 0
    measurement_types: set[str] = set()
    n_values = 0
    n_zero = 0

    for i, rec in enumerate(records):
        n_records += 1
        exp = rec["experiment"]
        try:
            validate_experiment(exp)
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": i, "error": str(err)[:500]})
        shared.add(rec)
        n_perturbed += bool(exp["genotype"]["perturbations"])
        phenotype = exp["phenotype"]
        measurement_types.add(str(phenotype["measurement_type"]))
        cell_ids = list(phenotype["cell_ids"])
        n_multi_cell += len(cell_ids) != 1
        cell = cell_ids[0] if cell_ids else f"missing:{i}"
        cells[cell] += 1
        stored_values = [
            *(phenotype["normalized_read_count"] or {}).values(),
            *(phenotype["spike_in_normalized_read_count"] or {}).values(),
        ]
        n_values += len(stored_values)
        n_zero += sum(value == 0 for value in stored_values)

        condition = environment_of.get(_environment_key(exp["environment"]))
        named = g.cell_condition(cell) if cell in column_of else None
        if condition is None or condition != named:
            n_unmatched += 1
            condition = f"unmatched:{i}"
        per_condition[condition] += 1
        references.setdefault(condition, rec["reference"])

        if cell not in column_of:
            diff = ["absent from the release"]
        else:
            diff = _phenotype_mismatch(
                phenotype,
                g.cell_phenotype(release, column_of[cell], genes_detected).model_dump(),
            )
        if diff:
            n_release_mismatch += 1
            if len(release_mismatches) < 20:
                release_mismatches.append(f"{cell}: {diff}")

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    l0_reference_failures: list[str] = []
    for condition, reference in references.items():
        try:
            validate_reference(reference)
        except (ValueError, TypeError) as err:
            l0_reference_failures.append(f"{condition}: {str(err)[:300]}")
    l0_ok = not l0_failures and not l0_reference_failures
    report.add(
        _result(
            Level.L0,
            "structural",
            l0_ok,
            f"{n_records} records and {len(references)} references validated"
            if l0_ok
            else f"{len(l0_failures)}/{n_records} records and "
            f"{len(l0_reference_failures)} references failed schema validation",
            n_records=n_records,
            n_references=len(references),
            failures=l0_failures[:10],
            reference_failures=l0_reference_failures[:10],
        )
    )
    report.add(
        _result(
            Level.L1,
            "count",
            n_records == expected_count,
            f"observed {n_records}, expected {expected_count}",
            observed=n_records,
            expected=expected_count,
        )
    )
    duplicated = sorted(cell for cell, n in cells.items() if n > 1)
    missing = sorted(set(column_of) - set(cells))
    extra = sorted(set(cells) - set(column_of))
    unique_ok = not duplicated and not missing and not extra and n_multi_cell == 0
    report.add(
        _result(
            Level.L1,
            "cell_uniqueness",
            unique_ok,
            f"{len(cells)} records, one per released cell column, exactly the "
            f"{len(column_of)} columns of the release"
            if unique_ok
            else f"{len(duplicated)} cells stored twice, {len(missing)} released cells "
            f"not stored, {len(extra)} stored cells not released, {n_multi_cell} "
            "records holding other than one cell",
            n_cells=len(cells),
            duplicated=duplicated[:10],
            missing=missing[:10],
            extra=extra[:10],
            n_multi_cell=n_multi_cell,
        )
    )
    report.add(
        _result(
            Level.L1,
            "wild_type_genotype",
            n_perturbed == 0,
            f"{n_records} records carry no perturbation: every cell is the "
            f"{g.STRAIN} background"
            if n_perturbed == 0
            else f"{n_perturbed} records carry a perturbation the release does not "
            "state",
            n_perturbed=n_perturbed,
        )
    )
    release_ok = n_release_mismatch == 0 and unique_ok
    report.add(
        _result(
            Level.L2,
            "release_fidelity",
            release_ok,
            f"{n_records} records equal their released cell column (gene values, "
            "spike-in values, cell id, normalization)"
            if release_ok
            else f"{n_release_mismatch} records differ from the released matrix",
            n_mismatched=n_release_mismatch,
            mismatches=release_mismatches,
        )
    )
    reference_mismatches: list[str] = []
    for condition in g.CONDITIONS:
        stored = references.get(condition)
        if stored is None:
            reference_mismatches.append(f"{condition}: no reference")
            continue
        diff = _phenotype_mismatch(
            stored["phenotype_reference"],
            g.pooled_phenotype(release, release.columns_of(condition)).model_dump(),
        )
        if diff:
            reference_mismatches.append(f"{condition}: {diff}")
    report.add(
        _result(
            Level.L2,
            "reference_fidelity",
            not reference_mismatches,
            f"{len(g.CONDITIONS)} references, each the exact sum of its culture's "
            "released cell columns"
            if not reference_mismatches
            else f"{len(reference_mismatches)} references differ from the summed "
            "release",
            mismatches=reference_mismatches[:20],
        )
    )
    flat = [value for row in release.values for value in row]
    released_zero = sum(Decimal(value) == 0 for value in flat)
    cells_per_condition = {c: per_condition.get(c, 0) for c in g.CONDITIONS}
    totals_ok = (
        n_values == len(flat) == g.N_MATRIX_VALUES
        and n_zero == released_zero == g.N_ZERO_VALUES
        and cells_per_condition == g.PAPER_CELLS
    )
    report.add(
        _result(
            Level.L2,
            "release_totals",
            totals_ok,
            f"records hold {n_values} values ({n_zero} zeros), the release's "
            f"{len(release.feature_ids)} rows x {len(release.cell_ids)} cells; cells "
            f"per culture {cells_per_condition} are the paper's"
            if totals_ok
            else f"records hold {n_values} values / {n_zero} zeros; release "
            f"{len(flat)} / {released_zero}; cells per culture {cells_per_condition}, "
            f"paper {g.PAPER_CELLS}",
            stored_values=n_values,
            stored_zeros=n_zero,
            released_values=len(flat),
            released_zeros=released_zero,
            cells_per_condition=cells_per_condition,
        )
    )
    report.add(_measurement_type_result(measurement_types))
    conditions_ok = n_unmatched == 0 and set(per_condition) == set(g.CONDITIONS)
    report.add(
        _result(
            Level.L3,
            "conditions_documented",
            conditions_ok,
            f"{len(per_condition)} environments, each the loader's environment of the "
            "condition its cell column names"
            if conditions_ok
            else f"{n_unmatched} records on an environment that is not their "
            "column's condition",
            records_per_condition=dict(sorted(per_condition.items())),
            n_unmatched_records=n_unmatched,
        )
    )
    report.add(_l3_sourced_values(Path(library_root)))
    for result in shared.results():
        report.add(result)

    gene_ids = [release.feature_ids[i] for i in release.gene_rows]
    outside = sorted(k for k in gene_ids if k not in sgd_genes)
    overlap = 1.0 - len(outside) / len(gene_ids) if gene_ids else 0.0
    report.add(
        _result(
            Level.L4,
            "feature_containment",
            bool(gene_ids) and overlap >= min_feature_containment,
            f"{overlap:.5f} of {len(gene_ids)} released gene ids are SGD systematic "
            f"names (>= {min_feature_containment}); {len(outside)} are not",
            n_features=len(gene_ids),
            n_outside=len(outside),
            outside=outside[:50],
        )
    )
    return report


__all__ = ["expected_environments", "verify_full_length_single_cell_streaming"]
