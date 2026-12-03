# torchcell/verification/dropseq_expression
# [[torchcell.verification.dropseq_expression]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/dropseq_expression
# Test file: tests/torchcell/verification/test_dropseq_expression.py
"""L0-L4 verifier for Drop-seq single-cell expression datasets (Urbonaite 2021).

A record is one released cell, so the strongest check there is is to re-read the
released matrix and compare every stored number with it. The rules:

- L0 ``structural``: every experiment validates as ``DropSeqExpressionExperiment`` and
  every distinct reference as ``DropSeqExpressionExperimentReference``.
- L1 ``count``, ``cell_uniqueness`` (one record per released (library, barcode) cell,
  each record one cell, every released cell stored and no other), plus the shared
  census, uncertainty, compound and media rules of
  :class:`~torchcell.verification.common.SharedRecordRules`.
- L2 ``release_fidelity``: every record's counts, total, feature-universe pin, barcode,
  library and per-cell total equal the released cell's, and its environment is its
  sample's; ``reference_fidelity``: the one reference is the control sample's cells
  summed, in the control culture; ``release_totals``: the cells, nonzero entries and
  UMIs the records sum to are the release's (and the paper's 844 cells).
- L3 ``measurement_type_consistent``, ``feature_universe`` (one universe pin shared by
  every record and the reference, equal to the released feature list, every key inside
  it), ``conditions_documented`` (four environments, each a loader condition, the
  paper's bytes at their pin) and ``sourced_values`` (every paper quote in its pinned
  OCR, every environment and background ``SourcedValue`` audited).
- L4 ``paper_statistics``: the per-sample cell counts and the per-sample means the
  paper prints, re-derived from the STORED records; and ``feature_containment``, the
  share of released feature names that are SGD systematic names, a ``report``-class
  finding (the release mixes gene symbols, tRNA names and ORF names, stored as
  released) that never gates the store.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from torchcell.datasets.scerevisiae import urbonaite2021 as u
from torchcell.verification.common import SharedRecordRules, declared_member_validator
from torchcell.verification.environment_response import _measurement_type_result
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
    sha256_file,
)
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

Record = dict[str, Any]

_COMPARED_FIELDS = (
    "dropseq_umi_count",
    "total_umis",
    "n_features",
    "feature_universe_sha256",
    "n_cells",
    "library_cell_counts",
    "cell_barcodes",
    "cell_libraries",
    "cell_total_umis",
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
    """Canonical JSON of each loader condition's environment -> release sample label."""
    return {
        _environment_key(u.condition_environment(spec).model_dump()): sample
        for sample, spec in u.CONDITIONS.items()
    }


def _plain(value: Any) -> Any:
    return dict(value) if isinstance(value, dict) else value


def _phenotype_mismatch(stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Fields whose stored value differs from the re-derived one."""
    return [
        name
        for name in _COMPARED_FIELDS
        if _plain(stored[name]) != _plain(expected[name])
    ]


def _environment_sourced_values() -> list[SourcedValue]:
    """Every paper-keyed SourcedValue the loader's environments and background state."""
    values: list[SourcedValue] = list(u.by4741_background().provenance or [])
    for allele in u.by4741_background().alleles:
        values.extend(allele.provenance or [])
    for spec in u.CONDITIONS.values():
        environment = u.condition_environment(spec)
        values.extend(environment.media.provenance)
        if environment.culture_format is not None:
            values.extend(environment.culture_format.provenance)
    return [sv for sv in values if sv.provenance.citation_key == u.CITATION_KEY]


def _l3_sourced_values(library_root: Path) -> LevelResult:
    """Every paper quote in its OCR; every environment and background value audited."""
    quoted = [
        SourcedValue(
            value="quote",
            provenance=Provenance(
                source_uri=u.PAPER_MD,
                citation_key=u.CITATION_KEY,
                sha256=u.PAPER_MD_SHA256,
            ),
            quote=quote,
        )
        for quote in u.PAPER_QUOTES
    ]
    failed: list[str] = []
    audited = [*quoted, *_environment_sourced_values()]
    for value in audited:
        audit = audit_sourced_value(value, library_root)
        if not audit.passed:
            failed.append(f"{value.quote[:50]!r}: {audit.message}")
    return _result(
        Level.L3,
        "sourced_values",
        not failed,
        f"{len(audited)} sourced values audited against the library mirror"
        if not failed
        else f"{len(failed)}/{len(audited)} sourced values failed audit",
        n_audited=len(audited),
        failures=failed[:20],
    )


def verify_dropseq_expression_streaming(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    raw_dir: str | Path,
    library_root: str | Path,
    sgd_genes: set[str],
    min_feature_containment: float,
) -> VerificationReport:
    """One streaming pass over the store against a fresh read of the release."""
    validate_experiment: Callable[[Any], object] = declared_member_validator(
        "DropSeqExpressionExperiment"
    )
    validate_reference: Callable[[Any], object] = declared_member_validator(
        "DropSeqExpressionExperimentReference", union="ExperimentReferenceType"
    )
    library_root = Path(library_root)
    release = u.read_release(raw_dir)
    samples = release.samples
    column_of = {
        (sample, barcode): column
        for column, (sample, barcode) in enumerate(
            zip(samples, release.barcodes, strict=True)
        )
    }
    sample_of_environment = expected_environments()
    shared = SharedRecordRules()

    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    references: dict[str, dict[str, Any]] = {}
    seen: Counter[tuple[str, str]] = Counter()
    n_multi_cell = 0
    n_perturbed = 0
    per_environment: Counter[str] = Counter()
    n_unmatched = 0
    release_mismatches: list[str] = []
    n_release_mismatch = 0
    measurement_types: set[str] = set()
    universes: Counter[tuple[int, str]] = Counter()
    stray_keys: set[str] = set()
    universe_keys = set(release.features)
    total_cells = 0
    total_umis = 0
    total_entries = 0
    cells_per_library: Counter[str] = Counter()
    umis_per_library: Counter[str] = Counter()
    features_per_library: Counter[str] = Counter()

    for i, rec in enumerate(records):
        n_records += 1
        exp = rec["experiment"]
        try:
            validate_experiment(exp)
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": i, "error": str(err)[:500]})
        shared.add(rec)
        references.setdefault(_environment_key(rec["reference"]), rec["reference"])
        n_perturbed += bool(exp["genotype"]["perturbations"])

        phenotype = exp["phenotype"]
        measurement_types.add(str(phenotype["measurement_type"]))
        universes[
            (int(phenotype["n_features"]), str(phenotype["feature_universe_sha256"]))
        ] += 1
        stray_keys.update(set(phenotype["dropseq_umi_count"]) - universe_keys)
        total_cells += int(phenotype["n_cells"])
        total_umis += int(phenotype["total_umis"])
        total_entries += len(phenotype["dropseq_umi_count"])

        sample = sample_of_environment.get(_environment_key(exp["environment"]))
        if sample is None:
            n_unmatched += 1
            per_environment[f"unmatched:{i}"] += 1
        else:
            per_environment[sample] += 1

        cells = list(
            zip(phenotype["cell_libraries"], phenotype["cell_barcodes"], strict=True)
        )
        if len(cells) != 1:
            n_multi_cell += 1
            n_release_mismatch += 1
            continue
        library, barcode = (str(cells[0][0]), str(cells[0][1]))
        seen[(library, barcode)] += 1
        cells_per_library[library] += 1
        umis_per_library[library] += int(phenotype["total_umis"])
        features_per_library[library] += len(phenotype["dropseq_umi_count"])
        column = column_of.get((library, barcode))
        if column is None:
            diff = ["absent from the release"]
        else:
            diff = _phenotype_mismatch(
                phenotype, u.cells_phenotype(release, [column]).model_dump()
            )
            if sample != library:
                diff.append("environment is not the cell's sample's")
        if diff:
            n_release_mismatch += 1
            if len(release_mismatches) < 20:
                release_mismatches.append(f"{library}/{barcode}: {diff}")

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    l0_reference_failures: list[str] = []
    for reference in references.values():
        try:
            validate_reference(reference)
        except (ValueError, TypeError) as err:
            l0_reference_failures.append(str(err)[:300])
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
    duplicated = sorted(f"{s}/{b}" for (s, b), n in seen.items() if n > 1)
    missing = sorted(f"{s}/{b}" for s, b in set(column_of) - set(seen))
    extra = sorted(f"{s}/{b}" for s, b in set(seen) - set(column_of))
    unique_ok = (
        not duplicated
        and not missing
        and not extra
        and n_multi_cell == 0
        and n_perturbed == 0
    )
    report.add(
        _result(
            Level.L1,
            "cell_uniqueness",
            unique_ok,
            f"{len(seen)} records, one per released (library, barcode) cell, exactly "
            f"the release's {len(column_of)} cells, each an unperturbed genotype"
            if unique_ok
            else f"{len(duplicated)} cells stored twice, {len(missing)} released cells "
            f"not stored, {len(extra)} stored cells not released, {n_multi_cell} "
            f"records of more than one cell, {n_perturbed} records with a gene "
            "perturbation",
            n_cells=len(seen),
            duplicated=duplicated[:10],
            missing=missing[:10],
            extra=extra[:10],
            n_multi_cell=n_multi_cell,
            n_perturbed=n_perturbed,
        )
    )
    release_ok = n_release_mismatch == 0 and unique_ok
    report.add(
        _result(
            Level.L2,
            "release_fidelity",
            release_ok,
            f"{n_records} records equal the released cell (counts, total, universe "
            "pin, barcode, library and per-cell total), each in its sample's culture"
            if release_ok
            else f"{n_release_mismatch} records differ from the released matrix",
            n_mismatched=n_release_mismatch,
            mismatches=release_mismatches,
        )
    )
    control_columns = release.columns_of(u.CONTROL_SAMPLE)
    expected_reference = u.cells_phenotype(release, control_columns).model_dump()
    control_environment = _environment_key(
        u.condition_environment(u.CONDITIONS[u.CONTROL_SAMPLE]).model_dump()
    )
    reference_mismatches: list[str] = []
    if len(references) != 1:
        reference_mismatches.append(f"{len(references)} distinct references, not 1")
    for reference in references.values():
        diff = _phenotype_mismatch(reference["phenotype_reference"], expected_reference)
        if _environment_key(reference["environment_reference"]) != control_environment:
            diff.append("environment_reference is not the control culture")
        if diff:
            reference_mismatches.append(str(diff))
    report.add(
        _result(
            Level.L2,
            "reference_fidelity",
            not reference_mismatches,
            f"one reference, the {len(control_columns)} {u.CONTROL_SAMPLE} cells "
            "summed, in the control culture"
            if not reference_mismatches
            else f"the reference differs from the pooled control: {reference_mismatches}",
            n_reference_cells=len(control_columns),
            mismatches=reference_mismatches[:20],
        )
    )
    released_umis = sum(release.cell_total(c) for c in range(len(release.cells)))
    released_entries = sum(len(cell) for cell in release.cells)
    totals_ok = (
        total_cells == len(release.barcodes) == u.PAPER_CELLS
        and total_umis == released_umis
        and total_entries == released_entries
    )
    report.add(
        _result(
            Level.L2,
            "release_totals",
            totals_ok,
            f"records sum to {total_cells} cells, {total_entries} nonzero entries and "
            f"{total_umis} UMIs, the release's; the cell count is the paper's "
            f"{u.PAPER_CELLS}"
            if totals_ok
            else f"records sum to {total_cells} cells / {total_entries} entries / "
            f"{total_umis} UMIs; release {len(release.barcodes)} / {released_entries} "
            f"/ {released_umis}; paper {u.PAPER_CELLS} cells",
            record_cells=total_cells,
            record_entries=total_entries,
            record_umis=total_umis,
            released_cells=len(release.barcodes),
            released_entries=released_entries,
            released_umis=released_umis,
        )
    )
    report.add(_measurement_type_result(measurement_types))
    reference_universes = {
        (
            int(r["phenotype_reference"]["n_features"]),
            str(r["phenotype_reference"]["feature_universe_sha256"]),
        )
        for r in references.values()
    }
    expected_universe = (len(release.features), release.universe_sha256)
    universe_ok = (
        set(universes) == {expected_universe}
        and reference_universes == {expected_universe}
        and not stray_keys
    )
    report.add(
        _result(
            Level.L3,
            "feature_universe",
            universe_ok,
            f"one universe of {expected_universe[0]} released features pinned by every "
            "record and the reference; every key inside it"
            if universe_ok
            else f"universes {sorted(universes)}; references "
            f"{sorted(reference_universes)}; {len(stray_keys)} keys outside the universe",
            expected=list(expected_universe),
            stray_keys=sorted(stray_keys)[:20],
        )
    )
    paper_md = library_root / u.CITATION_KEY / u.PAPER_MD
    integrity = sha256_file(paper_md) == u.PAPER_MD_SHA256
    conditions_ok = (
        integrity and n_unmatched == 0 and set(per_environment) == set(u.CONDITIONS)
    )
    report.add(
        _result(
            Level.L3,
            "conditions_documented",
            conditions_ok,
            f"{len(per_environment)} environments, each a loader condition of "
            f"{u.PAPER_MD} at its pin"
            if conditions_ok
            else f"{n_unmatched} records on no loader condition; environments "
            f"{sorted(per_environment)[:8]}; paper sha256 ok={integrity}",
            records_per_condition=dict(sorted(per_environment.items())),
            n_unmatched_records=n_unmatched,
            paper_sha256_ok=integrity,
        )
    )
    report.add(_l3_sourced_values(library_root))
    for result in shared.results():
        report.add(result)

    mean_umis = {
        s: round(umis_per_library[s] / cells_per_library[s], 2)
        for s in u.PAPER_MEAN_UMIS_PER_CELL
        if cells_per_library[s]
    }
    mean_features = {
        s: round(features_per_library[s] / cells_per_library[s])
        for s in u.PAPER_MEAN_FEATURES_PER_CELL
        if cells_per_library[s]
    }
    paper_ok = (
        dict(cells_per_library) == u.PAPER_CELLS_PER_SAMPLE
        and mean_umis == u.PAPER_MEAN_UMIS_PER_CELL
        and mean_features == u.PAPER_MEAN_FEATURES_PER_CELL
    )
    report.add(
        _result(
            Level.L4,
            "paper_statistics",
            paper_ok,
            "the stored records give the paper's cells per sample, mean UMIs per cell "
            "and mean detected features per cell"
            if paper_ok
            else f"cells per sample {dict(cells_per_library)} (paper "
            f"{u.PAPER_CELLS_PER_SAMPLE}); mean UMIs {mean_umis} (paper "
            f"{u.PAPER_MEAN_UMIS_PER_CELL}); mean features {mean_features} (paper "
            f"{u.PAPER_MEAN_FEATURES_PER_CELL})",
            cells_per_sample=dict(sorted(cells_per_library.items())),
            mean_umis_per_cell=mean_umis,
            mean_features_per_cell=mean_features,
        )
    )
    outside = sorted(f for f in release.features if f not in sgd_genes)
    overlap = 1.0 - len(outside) / len(release.features)
    report.add(
        _result(
            Level.L4,
            "feature_containment",
            overlap >= min_feature_containment,
            f"{overlap:.5f} of {len(release.features)} released feature names are SGD "
            f"systematic names (>= {min_feature_containment}); {len(outside)} are not "
            "(gene symbols and tRNA names, stored as released)",
            n_features=len(release.features),
            n_outside=len(outside),
            outside=outside[:50],
        )
    )
    return report


__all__ = ["expected_environments", "verify_dropseq_expression_streaming"]
