# torchcell/verification/single_cell_umi_count
# [[torchcell.verification.single_cell_umi_count]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/single_cell_umi_count
# Test file: tests/torchcell/verification/test_single_cell_umi_count.py
"""L0-L4 verifier for per-cell UMI-count datasets of one strain (Jariani 2020).

A record is one released cell: one column of one ``processed_counts`` table. The
strongest check there is is to re-read the released tables and compare every number. The
rules:

- L0 ``structural``: every experiment validates as ``PseudobulkUmiCountExperiment`` and
  every distinct reference as ``PseudobulkUmiCountExperimentReference``.
- L1 ``count``; ``cell_uniqueness``: one record per released (library, barcode), every
  released cell stored and no other; plus the shared census, uncertainty, compound and
  media rules of :class:`~torchcell.verification.common.SharedRecordRules`.
- L2 ``release_fidelity``: every record's counts, total, barcode, library and per-cell
  total equal the released column, and every total is exactly the sum of its stored
  counts (the release's every feature is stored); ``reference_fidelity``: each sample's
  reference equals the sum of that sample's cells; ``release_totals``: the cells and
  counts the records sum to per sample are the tables' and the paper's cell counts.
- L3 ``measurement_type_consistent``; ``feature_universe`` (one universe pin shared by
  every record and reference, equal to the released feature names, every key inside
  it); ``samples_documented`` (five environments, each a loader sample's, with the
  sample's cell count); ``sourced_values`` (every quote the loader states is in the
  pinned paper OCR).
- L4 ``feature_containment``: the share of the released feature names that are SGD
  systematic names. Report-class: the release keys most genes by standard name, which
  the loader stores verbatim, so the row is a statistic for modeling time and never a
  gate.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from torchcell.datasets.scerevisiae import jariani2020 as j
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
    "umi_count",
    "marker_umi_count",
    "total_umis",
    "n_features",
    "feature_universe_sha256",
    "n_cells",
    "cell_cycle_stage_counts",
    "library_cell_counts",
    "cell_barcodes",
    "cell_libraries",
    "cell_total_umis",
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
    """Canonical JSON of each loader sample's environment -> the sample label."""
    return {
        _environment_key(j.sample_environment(sample.label).model_dump()): sample.label
        for sample in j.SAMPLES
    }


def _phenotype_mismatch(stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Fields whose stored value differs from the re-derived one."""

    def plain(value: Any) -> Any:
        return dict(value) if isinstance(value, dict) else value

    return [
        name
        for name in _COMPARED_FIELDS
        if plain(stored[name]) != plain(expected[name])
    ]


def _l3_sourced_values(library_root: Path) -> LevelResult:
    """Every paper quote the loader states is in its pinned OCR."""
    failed: list[str] = []
    for quote in j.PAPER_QUOTES:
        audit = audit_sourced_value(
            SourcedValue(
                value="quote",
                provenance=Provenance(
                    source_uri=j.PAPER_MD,
                    citation_key=j.CITATION_KEY,
                    sha256=j.PAPER_MD_SHA256,
                ),
                quote=quote,
            ),
            library_root,
        )
        if not audit.passed:
            failed.append(f"{quote[:50]!r}: {audit.message}")
    n_audited = len(j.PAPER_QUOTES)
    return _result(
        Level.L3,
        "sourced_values",
        not failed,
        f"{n_audited} sourced quotes audited against the library mirror"
        if not failed
        else f"{len(failed)}/{n_audited} sourced quotes failed audit",
        n_audited=n_audited,
        failures=failed[:20],
    )


def verify_single_cell_umi_count_streaming(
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
        "PseudobulkUmiCountExperiment"
    )
    validate_reference: Callable[[Any], object] = declared_member_validator(
        "PseudobulkUmiCountExperimentReference", union="ExperimentReferenceType"
    )
    release = j.read_release(raw_dir)
    features = release[j.SAMPLES[0].label].features
    universe = (len(features), j.feature_universe_sha256(features))
    universe_keys = set(features)
    column_of = {
        (label, barcode): column
        for label, counts in release.items()
        for column, barcode in enumerate(counts.barcodes)
    }
    environment_of = expected_environments()
    shared = SharedRecordRules()

    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    references: dict[str, dict[str, Any]] = {}
    cells: Counter[tuple[str, str]] = Counter()
    per_sample: Counter[str] = Counter()
    umis_per_sample: Counter[str] = Counter()
    n_unmatched = 0
    n_perturbed = 0
    n_multi_cell = 0
    release_mismatches: list[str] = []
    n_release_mismatch = 0
    n_open_total = 0
    measurement_types: set[str] = set()
    universes: Counter[tuple[int, str]] = Counter()
    stray_keys: set[str] = set()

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
        label = environment_of.get(_environment_key(exp["environment"]))
        if label is None:
            n_unmatched += 1
            label = f"unmatched:{i}"
        per_sample[label] += 1
        umis_per_sample[label] += int(phenotype["total_umis"])
        references.setdefault(label, rec["reference"])
        measurement_types.add(str(phenotype["measurement_type"]))
        universes[
            (int(phenotype["n_features"]), str(phenotype["feature_universe_sha256"]))
        ] += 1
        stray_keys.update(set(phenotype["umi_count"]) - universe_keys)
        n_open_total += int(phenotype["total_umis"]) != sum(
            phenotype["umi_count"].values()
        )
        if int(phenotype["n_cells"]) != 1 or len(phenotype["cell_barcodes"]) != 1:
            n_multi_cell += 1
            continue
        cell = (str(phenotype["cell_libraries"][0]), str(phenotype["cell_barcodes"][0]))
        cells[cell] += 1
        if cell not in column_of or cell[0] != label:
            diff = ["not a released cell of the sample its environment names"]
        else:
            sample = j.SAMPLE_BY_LABEL[cell[0]]
            diff = _phenotype_mismatch(
                phenotype,
                j.cell_phenotype(
                    sample, release[cell[0]], column_of[cell]
                ).model_dump(),
            )
        if diff:
            n_release_mismatch += 1
            if len(release_mismatches) < 20:
                release_mismatches.append(f"{cell[0]}/{cell[1]}: {diff}")

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    l0_reference_failures: list[str] = []
    for label, reference in references.items():
        try:
            validate_reference(reference)
        except (ValueError, TypeError) as err:
            l0_reference_failures.append(f"{label}: {str(err)[:300]}")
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
    duplicated = sorted(f"{s}/{b}" for (s, b), n in cells.items() if n > 1)
    missing = sorted(f"{s}/{b}" for s, b in set(column_of) - set(cells))
    extra = sorted(f"{s}/{b}" for s, b in set(cells) - set(column_of))
    unique_ok = not (duplicated or missing or extra or n_multi_cell or n_perturbed)
    report.add(
        _result(
            Level.L1,
            "cell_uniqueness",
            unique_ok,
            f"{len(cells)} single-cell records, exactly the {len(column_of)} released "
            "(library, barcode) cells, none carrying a gene perturbation"
            if unique_ok
            else f"{len(duplicated)} cells stored twice, {len(missing)} released cells "
            f"not stored, {len(extra)} stored cells not released, {n_multi_cell} records "
            f"of more than one cell, {n_perturbed} records with a gene perturbation",
            n_cells=len(cells),
            n_released=len(column_of),
            duplicated=duplicated[:10],
            missing=missing[:10],
            extra=extra[:10],
            n_multi_cell=n_multi_cell,
            n_perturbed=n_perturbed,
        )
    )
    release_ok = n_release_mismatch == 0 and unique_ok and n_open_total == 0
    report.add(
        _result(
            Level.L2,
            "release_fidelity",
            release_ok,
            f"{n_records} records equal their released column (counts, total, barcode, "
            "library and per-cell total), each total exactly the sum of its stored "
            "counts"
            if release_ok
            else f"{n_release_mismatch} records differ from the released column; "
            f"{n_open_total} totals differ from their stored counts",
            n_mismatched=n_release_mismatch,
            n_open_total=n_open_total,
            mismatches=release_mismatches,
        )
    )
    reference_mismatches: list[str] = []
    for sample in j.SAMPLES:
        stored = references.get(sample.label)
        if stored is None:
            reference_mismatches.append(f"{sample.label}: no reference")
            continue
        diff = _phenotype_mismatch(
            stored["phenotype_reference"],
            j.sample_reference_phenotype(sample, release[sample.label]).model_dump(),
        )
        if diff:
            reference_mismatches.append(f"{sample.label}: {diff}")
    report.add(
        _result(
            Level.L2,
            "reference_fidelity",
            not reference_mismatches,
            f"{len(j.SAMPLES)} references, each the sum of its sample's released cells"
            if not reference_mismatches
            else f"{len(reference_mismatches)} references differ from the sample sums",
            mismatches=reference_mismatches[:20],
        )
    )
    released_cells = {label: len(c.barcodes) for label, c in release.items()}
    released_umis = {label: int(c.counts.sum()) for label, c in release.items()}
    paper_cells = {s.label: s.paper_cells for s in j.SAMPLES}
    totals_ok = (
        dict(per_sample) == released_cells == paper_cells
        and dict(umis_per_sample) == released_umis
        and sum(released_cells.values()) == j.N_RELEASED_CELLS
        and sum(released_umis.values()) == j.N_RELEASED_UMIS
    )
    report.add(
        _result(
            Level.L2,
            "release_totals",
            totals_ok,
            f"records sum to {sum(per_sample.values())} cells and "
            f"{sum(umis_per_sample.values())} UMIs, per sample the tables' counts and "
            "the paper's 1695, 1096, 1172, 1469 and 686 cells"
            if totals_ok
            else f"records per sample {dict(per_sample)} / UMIs {dict(umis_per_sample)}; "
            f"release {released_cells} / {released_umis}; paper {paper_cells}",
            record_cells=dict(per_sample),
            record_umis=dict(umis_per_sample),
            released_cells=released_cells,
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
    universe_ok = (
        set(universes) == {universe}
        and reference_universes == {universe}
        and universe == (j.N_RELEASED_FEATURES, j.FEATURE_UNIVERSE_SHA256)
        and not stray_keys
    )
    report.add(
        _result(
            Level.L3,
            "feature_universe",
            universe_ok,
            f"one universe of {universe[0]} released feature names pinned by every "
            "record and reference; every key inside it"
            if universe_ok
            else f"universes {sorted(universes)}; references "
            f"{sorted(reference_universes)}; {len(stray_keys)} keys outside the universe",
            expected=list(universe),
            stray_keys=sorted(stray_keys)[:20],
        )
    )
    samples_ok = n_unmatched == 0 and set(per_sample) == set(j.SAMPLE_BY_LABEL)
    report.add(
        _result(
            Level.L3,
            "samples_documented",
            samples_ok,
            f"{len(per_sample)} environments, each a loader sample's; "
            f"{per_sample[j.MIX_LABEL]} cells on the mix sample's unnamed medium"
            if samples_ok
            else f"{n_unmatched} records on no loader sample's environment; samples "
            f"seen {sorted(per_sample)}",
            records_per_sample=dict(sorted(per_sample.items())),
            n_unmatched_records=n_unmatched,
        )
    )
    report.add(_l3_sourced_values(Path(library_root)))
    for result in shared.results():
        report.add(result)

    systematic = sorted(name for name in features if name in sgd_genes)
    share = len(systematic) / len(features) if features else 0.0
    report.add(
        _result(
            Level.L4,
            "feature_containment",
            bool(features),
            f"{share:.5f} of the {len(features)} released feature names are SGD "
            f"systematic names ({len(systematic)}); the other "
            f"{len(features) - len(systematic)} are standard names or features the "
            "authors added, stored as released and resolved downstream",
            n_features=len(features),
            n_systematic=len(systematic),
            added_reference_feature=j.ADDED_REFERENCE_FEATURE,
        )
    )
    return report


__all__ = ["expected_environments", "verify_single_cell_umi_count_streaming"]
