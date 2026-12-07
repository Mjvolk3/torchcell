# torchcell/verification/single_cell_read_count
# [[torchcell.verification.single_cell_read_count]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/single_cell_read_count
# Test file: tests/torchcell/verification/test_single_cell_read_count.py
"""L0-L4 verifier for single-cell read-count datasets (Wang 2022).

A record is one released cell: its full-length (Smart-seq2) read count per gene, the
release's own log2 normalized value of the same counts, and the cell's summary totals.
The strongest check there is is to re-read the release and compare every number, so the
verifier re-reads each cell's numbers from the pinned raw files with the loader's own
readers and compares them with the stored ones. The rules:

- L0 ``structural``: every experiment validates as ``SingleCellReadCountExperiment``
  and every distinct reference as ``SingleCellReadCountExperimentReference``.
- L1 ``count``; ``cell_uniqueness`` (one record per released cell label, the stored
  labels exactly the cells of the count matrix, each record one cell with no
  perturbation), plus the shared census, canonical spellings, uncertainty, compound and
  media rules of :class:`~torchcell.verification.common.SharedRecordRules`.
- L2 ``release_fidelity``: every record's counts, normalized values and totals equal
  the release's, and its environment carries the cell's own age in hours and its own
  generation; ``reference_fidelity``: the one reference is the summed counts of the
  2 h group; ``release_totals``: the summary sheet's cells are the stored ones plus the
  ones the authors filtered, and the stored reads sum to the count matrix.
- L3 ``measurement_type_consistent``; ``normalization_reproduced`` (one size factor per
  cell reproduces every released log2 value from the released counts, which a row or a
  column shifted between the two files cannot pass); ``sourced_values`` (every paper
  quote in its pinned OCR).
- L4 ``gene_containment_sgd`` (the released feature ids that are SGD systematic names):
  a genome-reference row, reported with its statistic and never a gate.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from torchcell.datasets.scerevisiae import wang2022 as w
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

#: The phenotype fields compared with a fresh read of the release (every data field).
PHENOTYPE_FIELDS: tuple[str, ...] = (
    "read_count",
    "log2_normalized_count",
    "n_cells",
    "total_reads",
    "spike_in_reads",
    "n_genes_detected",
    "replicate_id",
    "measurement_type",
)


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def expected_cell_phenotype(
    summary: w.CellSummary,
    genes: list[str],
    counts: Any,
    normalized_genes: list[str],
    normalized: Any,
) -> dict[str, Any]:
    """One cell's data fields as the release states them, read without the schema.

    Built as a plain mapping so that a release whose two files disagree (a normalized
    feature the count matrix lacks) is reported by the rules and does not raise here.
    """
    return {
        "read_count": {g: int(n) for g, n in zip(genes, counts, strict=True)},
        "log2_normalized_count": {
            g: float(x) for g, x in zip(normalized_genes, normalized, strict=True)
        },
        "n_cells": 1,
        "total_reads": summary.total_reads,
        "spike_in_reads": summary.spike_in_reads,
        "n_genes_detected": summary.n_genes_detected,
        "replicate_id": summary.cell,
        "measurement_type": "scrnaseq_read_count",
    }


def phenotype_mismatch(stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """The data fields on which a stored phenotype differs from the release's."""
    return [f for f in PHENOTYPE_FIELDS if stored.get(f) != expected[f]]


def _l3_sourced_values(library_root: Path) -> LevelResult:
    """Every paper quote the loader pins is in the pinned OCR text."""
    failed: list[str] = []
    for quote in w.PAPER_QUOTES:
        audit = audit_sourced_value(
            SourcedValue(
                value="quote",
                provenance=Provenance(
                    source_uri=w.PAPER_MD,
                    citation_key=w.CITATION_KEY,
                    sha256=w.PAPER_MD_SHA256,
                ),
                quote=quote,
            ),
            library_root,
        )
        if not audit.passed:
            failed.append(f"{quote[:50]!r}: {audit.message}")
    n_audited = len(w.PAPER_QUOTES)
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


def _l3_normalization(
    counts: Any, values: Any, genes: list[str], geo_genes: list[str]
) -> LevelResult:
    """One size factor per cell reproduces every released log2 normalized value."""
    row_of = {gene: i for i, gene in enumerate(genes)}
    unknown = [gene for gene in geo_genes if gene not in row_of]
    message = ""
    factors: list[float] = []
    if unknown:
        message = f"{len(unknown)} normalized features are not in the count matrix"
    else:
        try:
            factors = w.size_factors(
                counts[np.array([row_of[gene] for gene in geo_genes])], values
            )
        except w.ReleaseShapeError as err:
            message = str(err)
    passed = not message
    return _result(
        Level.L3,
        "normalization_reproduced",
        passed,
        f"{int(values.size)} released values equal log2(count / size factor + 1) of "
        f"the released counts within {w.NORMALIZATION_TOLERANCE:g}, one factor per cell "
        f"({min(factors):.6g} to {max(factors):.6g})"
        if passed
        else message,
        n_values=int(values.size),
        n_normalized_features=len(geo_genes),
        unknown_features=unknown[:20],
        tolerance=w.NORMALIZATION_TOLERANCE,
    )


def verify_single_cell_read_count_streaming(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    raw_dir: str | Path,
    library_root: str | Path,
    sgd_genes: set[str],
) -> VerificationReport:
    """One streaming pass over the store against a fresh read of the release."""
    validate_experiment: Callable[[Any], object] = declared_member_validator(
        "SingleCellReadCountExperiment"
    )
    validate_reference: Callable[[Any], object] = declared_member_validator(
        "SingleCellReadCountExperimentReference", union="ExperimentReferenceType"
    )
    raw = Path(raw_dir)
    summaries = w.read_cell_summary(raw / w.TABLE_S1_NAME)
    cells, genes, counts = w.read_count_matrix(raw / w.TABLE_S1_NAME)
    geo_cells, geo_genes, values = w.read_normalized_matrix(raw / w.GEO_NAME)
    by_cell = {s.cell: s for s in summaries}
    column_of = {cell: i for i, cell in enumerate(cells)}
    geo_column_of = {cell: i for i, cell in enumerate(geo_cells)}
    shared = SharedRecordRules()

    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    labels: Counter[str] = Counter()
    n_not_one_cell = 0
    n_perturbed = 0
    mismatches: list[str] = []
    n_mismatch = 0
    measurement_types: set[str] = set()
    reads_stored = 0

    for i, rec in enumerate(records):
        n_records += 1
        exp = rec["experiment"]
        try:
            validate_experiment(exp)
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": i, "error": str(err)[:500]})
        shared.add(rec)
        if rec["reference"] not in references:
            references.append(rec["reference"])
        phenotype = exp["phenotype"]
        label = str(phenotype.get("replicate_id"))
        labels[label] += 1
        n_not_one_cell += phenotype["n_cells"] != 1
        n_perturbed += bool(exp["genotype"]["perturbations"])
        measurement_types.add(str(phenotype["measurement_type"]))
        reads_stored += sum(phenotype["read_count"].values())
        if label not in column_of or label not in geo_column_of:
            continue
        summary = by_cell[label]
        expected = expected_cell_phenotype(
            summary,
            genes,
            counts[:, column_of[label]],
            geo_genes,
            values[:, geo_column_of[label]],
        )
        diff = phenotype_mismatch(phenotype, expected)
        environment = exp["environment"]
        if environment.get("duration_hours") != summary.hours:
            diff.append("duration_hours")
        if environment.get("duration_generations") != float(summary.generation):
            diff.append("duration_generations")
        if diff:
            n_mismatch += 1
            if len(mismatches) < 20:
                mismatches.append(f"{label}: {diff}")

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    l0_reference_failures: list[str] = []
    for n, reference in enumerate(references):
        try:
            validate_reference(reference)
        except (ValueError, TypeError) as err:
            l0_reference_failures.append(f"reference {n}: {str(err)[:300]}")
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
    duplicated = sorted(label for label, n in labels.items() if n > 1)
    missing = sorted(set(cells) - set(labels))
    extra = sorted(set(labels) - set(cells))
    unique_ok = not (duplicated or missing or extra or n_not_one_cell or n_perturbed)
    report.add(
        _result(
            Level.L1,
            "cell_uniqueness",
            unique_ok,
            f"one record per released cell: {len(labels)} cell labels, each of the "
            f"{len(cells)} count-matrix cells stored once, no perturbation"
            if unique_ok
            else f"{len(duplicated)} duplicated, {len(missing)} missing and "
            f"{len(extra)} unreleased cell labels; {n_not_one_cell} records not one "
            f"cell; {n_perturbed} records with a perturbation",
            duplicated=duplicated[:20],
            missing=missing[:20],
            extra=extra[:20],
            n_not_one_cell=n_not_one_cell,
            n_perturbed=n_perturbed,
        )
    )
    report.add(
        _result(
            Level.L2,
            "release_fidelity",
            n_mismatch == 0 and not missing and not extra,
            f"{n_records} records equal the release: {len(genes)} read counts, "
            f"{len(geo_genes)} log2 normalized values, the summary totals, the age in "
            "hours and the generation of each cell"
            if n_mismatch == 0 and not missing and not extra
            else f"{n_mismatch}/{n_records} records differ from the release; "
            f"{len(missing)} released cells not stored, {len(extra)} stored cells not "
            "released",
            n_mismatch=n_mismatch,
            mismatches=mismatches,
            n_read_count_features=len(genes),
            n_normalized_features=len(geo_genes),
        )
    )
    reference_columns = [
        i for i, cell in enumerate(cells) if by_cell[cell].group == w.REFERENCE_GROUP
    ]
    reference_cells = [by_cell[cells[i]] for i in reference_columns]
    expected_reference = w.group_phenotype(
        reference_cells, genes, counts[:, reference_columns]
    ).model_dump()
    reference_diffs = [
        phenotype_mismatch(r["phenotype_reference"], expected_reference)
        for r in references
    ]
    reference_ok = len(references) == 1 and not reference_diffs[0]
    report.add(
        _result(
            Level.L2,
            "reference_fidelity",
            reference_ok,
            f"the one reference is the summed counts of the {len(reference_cells)} "
            f"cells of the {w.REFERENCE_GROUP} group"
            if reference_ok
            else f"{len(references)} references; fields differing from the "
            f"{w.REFERENCE_GROUP} group sum: {reference_diffs[:5]}",
            n_references=len(references),
            n_reference_cells=len(reference_cells),
            differing_fields=reference_diffs[:5],
        )
    )
    filtered = sorted(s.cell for s in summaries if s.is_filtered)
    kept = {s.cell for s in summaries if not s.is_filtered}
    reads_released = int(counts.sum())
    totals_ok = (
        kept == set(cells) == set(labels)
        and geo_cells == cells
        and reads_stored == reads_released
    )
    report.add(
        _result(
            Level.L2,
            "release_totals",
            totals_ok,
            f"{len(summaries)} sequenced cells in the summary sheet = {len(labels)} "
            f"stored + {len(filtered)} the authors filtered (no per-gene value "
            f"released); the records sum to the count matrix's {reads_released} reads"
            if totals_ok
            else f"{len(summaries)} summary cells, {len(kept)} unfiltered, "
            f"{len(cells)} in the count matrix, {len(labels)} stored; records sum to "
            f"{reads_stored} reads, the count matrix to {reads_released}",
            n_summary_cells=len(summaries),
            n_filtered_cells=len(filtered),
            filtered_cells=filtered,
            n_released_cells=len(cells),
            n_stored_cells=len(labels),
            reads_stored=reads_stored,
            reads_released=reads_released,
        )
    )
    report.add(_measurement_type_result(measurement_types))
    report.add(_l3_normalization(counts, values, genes, geo_genes))
    report.add(_l3_sourced_values(Path(library_root)))
    for result in shared.results():
        report.add(result)

    outside = sorted(gene for gene in genes if gene not in sgd_genes)
    overlap = 1.0 - len(outside) / len(genes) if genes else 0.0
    report.add(
        _result(
            Level.L4,
            "gene_containment_sgd",
            bool(genes),
            f"{overlap:.5f} of the {len(genes)} released feature ids are SGD "
            f"systematic names; {len(outside)} are not",
            n_features=len(genes),
            n_outside=len(outside),
            outside=outside[:20],
        )
    )
    return report


__all__ = [
    "expected_cell_phenotype",
    "phenotype_mismatch",
    "verify_single_cell_read_count_streaming",
]
