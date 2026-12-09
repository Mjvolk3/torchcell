# torchcell/verification/splitseq_expression
# [[torchcell.verification.splitseq_expression]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/splitseq_expression
# Test file: tests/torchcell/verification/test_splitseq_expression.py
"""L0-L4 verifier for SPLiT-seq expression datasets (Brettner 2024).

A record is one released barcode combination of one sublibrary, so the verifier
re-reads the release (the GEO tar, Supporting Information Table 2, the round-1
whitelist and the analysis script), classifies every barcode column with the loader's
own rule, and compares every stored number with the released one. The rules:

- L0 ``structural``: every experiment validates as ``SplitSeqExpressionExperiment`` and
  every distinct reference as ``SplitSeqExpressionExperimentReference``.
- L1 ``count``; ``combination_uniqueness`` (one record per stored (sublibrary, barcode)
  combination, each record one combination, every combination the hold-out rules keep
  stored and no other, no gene perturbation); ``release_accounting`` (stored plus held
  out is every released column with a count, and the released total and the per-rule
  held-out counts are the spec's literals); plus the shared census, uncertainty,
  compound and media rules of
  :class:`~torchcell.verification.common.SharedRecordRules`.
- L2 ``raw_pins`` (the four raw files at their sha256); ``release_fidelity`` (every
  record's counts, total, feature-universe pin, barcode, sublibrary and round-1
  read-out equal the released column's; its culture is its sample's sampling time and
  its reference is its sample's strain); ``reference_fidelity`` (one reference per
  stored strain, the strain's reference-time combinations pooled, in the
  reference-time culture, on the strain's reference genome); ``release_totals`` (the
  nonzero entries and the UMIs the records sum to are those of the stored columns).
- L3 ``measurement_type_consistent``; ``feature_universe`` (one universe pin shared by
  every record and reference, equal to the released feature list of the stored
  sublibraries, every key inside it); ``conditions_documented`` (the environments are
  the loader's sampling times, the paper's bytes at their pin); ``sourced_values``
  (every paper quote in the pinned OCR, every script quote in the pinned script).
- L4 ``feature_containment``: the share of released feature names that are SGD
  systematic names, a ``report``-class finding (the release names rRNA, ncRNA and
  mitochondrial features by symbol, stored as released) that never gates the store.

The paper's 43,388 cells are the authors' filtered count; the filter is not released,
so no paper statistic is re-derived from the stored records.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from torchcell.datasets.scerevisiae import brettner2024 as b
from torchcell.verification.common import SharedRecordRules, declared_member_validator
from torchcell.verification.environment_response import _measurement_type_result
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
    sha256_file,
)

Record = dict[str, Any]
#: A stored combination of the release: its sublibrary, column position, primer, sample.
Stored = tuple[b.Library, int, b.Round1Primer, b.Sample]

_COMPARED_FIELDS = (
    "splitseq_umi_count",
    "total_umis",
    "n_features",
    "feature_universe_sha256",
    "n_barcodes",
    "library_barcode_counts",
    "barcodes",
    "barcode_libraries",
    "barcode_total_umis",
    "round1_primer_wells",
    "round1_primer_types",
    "rt_wells",
    "measurement_type",
)


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def _key(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _plain(value: Any) -> Any:
    return dict(value) if isinstance(value, dict) else value


def _phenotype_mismatch(stored: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Fields whose stored value differs from the re-derived one."""
    return [
        name
        for name in _COMPARED_FIELDS
        if _plain(stored[name]) != _plain(expected[name])
    ]


class Release:
    """The release re-read and classified with the loader's hold-out rule."""

    def __init__(self, raw_dir: Path) -> None:
        """Read every sublibrary; keep the matrices that hold a stored combination."""
        primer_of = b.round1_by_barcode(
            b.read_round1_primers(raw_dir / b.TABLE_2_NAME),
            b.read_whitelist(raw_dir / b.WHITELIST_NAME),
        )
        samples = b.read_samples(raw_dir / b.SCRIPT_NAME)
        sample_of_well = {w: s for s in samples.values() for w in s.wells}
        self.stored: dict[tuple[str, str], Stored] = {}
        self.held_out: Counter[str] = Counter()
        self.n_released = 0
        self.libraries: dict[str, b.Library] = {}
        for name in b.LIBRARY_STEMS:
            library = b.read_library(raw_dir / b.TAR_NAME, name)
            self.n_released += len(library.columns)
            for position, column in enumerate(library.columns):
                barcode = library.barcodes[int(column)]
                primer = primer_of[b.round1_barcode(barcode)]
                code, sample = b.classify(name, primer.rt_well, sample_of_well)
                if sample is None:
                    self.held_out[str(code)] += 1
                else:
                    self.stored[(name, barcode)] = (library, position, primer, sample)
                    self.libraries[name] = library

    def reference_phenotype(self, strain: str) -> dict[str, Any]:
        """The strain's reference-time combinations pooled, as the loader pools them."""
        return b.pooled_phenotype(
            [
                (
                    library,
                    [
                        (position, primer)
                        for lib, position, primer, sample in self.stored.values()
                        if lib is library
                        and sample.strain == strain
                        and sample.hours == b.REFERENCE_HOURS
                    ],
                )
                for library in self.libraries.values()
            ]
        ).model_dump()

    @property
    def strains(self) -> list[str]:
        """The strains of the stored combinations."""
        return sorted({str(s.strain) for _, _, _, s in self.stored.values()})

    @property
    def universes(self) -> set[tuple[int, str]]:
        """The feature-universe pins of the sublibraries that hold stored columns."""
        return {
            (len(library.features), library.universe_sha256)
            for library in self.libraries.values()
        }


def _l2_raw_pins(raw_dir: Path) -> LevelResult:
    """Every raw file the build read is at its pinned sha256."""
    drifted = sorted(
        name for name, sha in b.RAW_FILES.items() if sha256_file(raw_dir / name) != sha
    )
    return _result(
        Level.L2,
        "raw_pins",
        not drifted,
        f"{len(b.RAW_FILES)} raw files at their pinned sha256"
        if not drifted
        else f"raw files not at their pin: {drifted}",
        drifted=drifted,
    )


def _l3_sourced_values(raw_dir: Path, library_root: Path) -> LevelResult:
    """Every paper quote in the pinned OCR and every script quote in the pinned script."""
    sources = (
        (library_root / b.CITATION_KEY / b.PAPER_MD, b.PAPER_MD_SHA256, b.PAPER_QUOTES),
        (raw_dir / b.SCRIPT_NAME, b.RAW_FILES[b.SCRIPT_NAME], b.SCRIPT_QUOTES),
    )
    failed: list[str] = []
    n_audited = 0
    for path, sha, quotes in sources:
        if sha256_file(path) != sha:
            failed.append(f"{path.name}: sha256 drift")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for quote in quotes:
            n_audited += 1
            if quote not in text:
                failed.append(f"{path.name}: quote not found: {quote[:50]!r}")
    return _result(
        Level.L3,
        "sourced_values",
        not failed,
        f"{n_audited} quotes found verbatim in the pinned paper OCR and analysis script"
        if not failed
        else f"{len(failed)} sourced-value failures",
        n_audited=n_audited,
        failures=failed[:20],
    )


def verify_splitseq_expression_streaming(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    expected_released: int,
    expected_held_out: dict[str, int],
    raw_dir: str | Path,
    library_root: str | Path,
    sgd_genes: set[str],
    min_feature_containment: float,
) -> VerificationReport:
    """One streaming pass over the store against a fresh read of the release."""
    validate_experiment: Callable[[Any], object] = declared_member_validator(
        "SplitSeqExpressionExperiment"
    )
    validate_reference: Callable[[Any], object] = declared_member_validator(
        "SplitSeqExpressionExperimentReference", union="ExperimentReferenceType"
    )
    raw_dir = Path(raw_dir)
    library_root = Path(library_root)
    release = Release(raw_dir)
    hours_of_environment = {
        _key(b.sample_environment(hours).model_dump()): hours
        for hours in b.SAMPLING_HOURS
    }
    genome_of_strain = {
        strain: b.reference_genome(strain).model_dump() for strain in release.strains
    }
    shared = SharedRecordRules()

    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    references: dict[str, dict[str, Any]] = {}
    seen: Counter[tuple[str, str]] = Counter()
    n_multi = 0
    n_perturbed = 0
    per_hours: Counter[str] = Counter()
    n_unmatched = 0
    mismatches: list[str] = []
    n_mismatch = 0
    measurement_types: set[str] = set()
    universes: set[tuple[int, str]] = set()
    stray_keys: set[str] = set()
    universe_keys = {
        feature
        for library in release.libraries.values()
        for feature in library.features
    }
    n_entries = 0
    totals: list[float] = []

    for i, rec in enumerate(records):
        n_records += 1
        exp = rec["experiment"]
        try:
            validate_experiment(exp)
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": i, "error": str(err)[:500]})
        shared.add(rec)
        references.setdefault(_key(rec["reference"]), rec["reference"])
        n_perturbed += bool(exp["genotype"]["perturbations"])

        phenotype = exp["phenotype"]
        measurement_types.add(str(phenotype["measurement_type"]))
        universes.add(
            (int(phenotype["n_features"]), str(phenotype["feature_universe_sha256"]))
        )
        stray_keys.update(set(phenotype["splitseq_umi_count"]) - universe_keys)
        n_entries += len(phenotype["splitseq_umi_count"])
        totals.append(float(phenotype["total_umis"]))

        hours = hours_of_environment.get(_key(exp["environment"]))
        if hours is None:
            n_unmatched += 1
        else:
            per_hours[f"{hours:g}"] += 1

        barcodes = phenotype["barcodes"] or []
        libraries = phenotype["barcode_libraries"] or []
        if len(barcodes) != 1 or len(libraries) != 1:
            n_multi += 1
            n_mismatch += 1
            continue
        key = (str(libraries[0]), str(barcodes[0]))
        seen[key] += 1
        expected = release.stored.get(key)
        if expected is None:
            diff = ["not a stored combination of the release"]
        else:
            library, position, primer, sample = expected
            diff = _phenotype_mismatch(
                phenotype,
                b.combination_phenotype(library, position, primer).model_dump(),
            )
            if hours != sample.hours:
                diff.append("environment is not the sample's sampling time")
            if rec["reference"]["genome_reference"]["strain"] != sample.strain:
                diff.append("reference is not the sample's strain")
        if diff:
            n_mismatch += 1
            if len(mismatches) < 20:
                mismatches.append(f"{key[0]}/{key[1]}: {diff}")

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
    duplicated = sorted(f"{s}/{c}" for (s, c), n in seen.items() if n > 1)
    missing = sorted(f"{s}/{c}" for s, c in set(release.stored) - set(seen))
    extra = sorted(f"{s}/{c}" for s, c in set(seen) - set(release.stored))
    unique_ok = (
        not duplicated
        and not missing
        and not extra
        and n_multi == 0
        and n_perturbed == 0
    )
    report.add(
        _result(
            Level.L1,
            "combination_uniqueness",
            unique_ok,
            f"{len(seen)} records, one per stored (sublibrary, barcode) combination, "
            f"exactly the {len(release.stored)} the hold-out rules keep, each an "
            "unperturbed genotype"
            if unique_ok
            else f"{len(duplicated)} combinations stored twice, {len(missing)} kept "
            f"combinations not stored, {len(extra)} stored combinations the rules do "
            f"not keep, {n_multi} records of other than one combination, "
            f"{n_perturbed} records with a gene perturbation",
            n_combinations=len(seen),
            duplicated=duplicated[:10],
            missing=missing[:10],
            extra=extra[:10],
            n_multi=n_multi,
            n_perturbed=n_perturbed,
        )
    )
    held_out = dict(sorted(release.held_out.items()))
    n_held_out = sum(held_out.values())
    accounting_ok = (
        n_records + n_held_out == release.n_released == expected_released
        and held_out == dict(sorted(expected_held_out.items()))
    )
    report.add(
        _result(
            Level.L1,
            "release_accounting",
            accounting_ok,
            f"{release.n_released} released barcode combinations with a count: "
            f"{n_records} stored and {n_held_out} held out under "
            f"{len(held_out)} stated rules"
            if accounting_ok
            else f"released {release.n_released} (expected {expected_released}); "
            f"stored {n_records}; held out {held_out} (expected "
            f"{dict(sorted(expected_held_out.items()))})",
            n_released=release.n_released,
            n_stored=n_records,
            n_held_out=n_held_out,
            held_out=held_out,
        )
    )
    report.add(_l2_raw_pins(raw_dir))
    release_ok = n_mismatch == 0 and unique_ok
    report.add(
        _result(
            Level.L2,
            "release_fidelity",
            release_ok,
            f"{n_records} records equal the released column (counts, total, universe "
            "pin, barcode, sublibrary and round-1 read-out), each at its sample's "
            "sampling time on its sample's strain"
            if release_ok
            else f"{n_mismatch} records differ from the released matrices",
            n_mismatched=n_mismatch,
            mismatches=mismatches,
        )
    )
    reference_environment = _key(b.sample_environment(b.REFERENCE_HOURS).model_dump())
    reference_mismatches: list[str] = []
    stored_genomes = [_key(r["genome_reference"]) for r in references.values()]
    if sorted(stored_genomes) != sorted(_key(g) for g in genome_of_strain.values()):
        reference_mismatches.append(
            f"{len(references)} distinct references, not one per stored strain "
            f"{release.strains}"
        )
    for reference in references.values():
        strain = str(reference["genome_reference"]["strain"])
        if strain not in genome_of_strain:
            reference_mismatches.append(f"{strain}: not a stored strain")
            continue
        diff = _phenotype_mismatch(
            reference["phenotype_reference"], release.reference_phenotype(strain)
        )
        if _key(reference["environment_reference"]) != reference_environment:
            diff.append("environment_reference is not the reference-time culture")
        if diff:
            reference_mismatches.append(f"{strain}: {diff}")
    report.add(
        _result(
            Level.L2,
            "reference_fidelity",
            not reference_mismatches,
            f"{len(references)} references, one per strain, each the strain's "
            f"{b.REFERENCE_HOURS:g} h combinations pooled in the {b.REFERENCE_HOURS:g} "
            "h culture"
            if not reference_mismatches
            else f"references differ from the pooled release: {reference_mismatches}",
            n_references=len(references),
            mismatches=reference_mismatches[:20],
        )
    )
    released_entries = sum(
        int(library.starts[position + 1]) - int(library.starts[position])
        for library, position, _, _ in release.stored.values()
    )
    released_umis = math.fsum(
        b.column_total(library, position)
        for library, position, _, _ in release.stored.values()
    )
    record_umis = math.fsum(totals)
    totals_ok = n_entries == released_entries and math.isclose(
        record_umis, released_umis, rel_tol=1e-12, abs_tol=0.0
    )
    report.add(
        _result(
            Level.L2,
            "release_totals",
            totals_ok,
            f"records sum to {n_entries} nonzero entries and {record_umis:.6f} UMIs, "
            "those of the stored columns of the release"
            if totals_ok
            else f"records sum to {n_entries} entries / {record_umis!r} UMIs; the "
            f"stored columns hold {released_entries} / {released_umis!r}",
            record_entries=n_entries,
            record_umis=record_umis,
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
    universe_ok = (
        len(release.universes) == 1
        and universes == release.universes
        and reference_universes == release.universes
        and not stray_keys
    )
    report.add(
        _result(
            Level.L3,
            "feature_universe",
            universe_ok,
            f"one universe of {len(universe_keys)} released features pinned by every "
            "record and reference; every key inside it"
            if universe_ok
            else f"record universes {sorted(universes)}; reference universes "
            f"{sorted(reference_universes)}; release {sorted(release.universes)}; "
            f"{len(stray_keys)} keys outside the universe",
            expected=sorted(release.universes),
            stray_keys=sorted(stray_keys)[:20],
        )
    )
    paper_md = library_root / b.CITATION_KEY / b.PAPER_MD
    integrity = sha256_file(paper_md) == b.PAPER_MD_SHA256
    expected_hours = {f"{s.hours:g}" for _, _, _, s in release.stored.values()}
    conditions_ok = integrity and n_unmatched == 0 and set(per_hours) == expected_hours
    report.add(
        _result(
            Level.L3,
            "conditions_documented",
            conditions_ok,
            f"{len(per_hours)} environments, each a growth-curve sampling time of "
            f"{b.PAPER_MD} at its pin"
            if conditions_ok
            else f"{n_unmatched} records on no loader environment; sampling times "
            f"{sorted(per_hours)} (release {sorted(expected_hours)}); paper sha256 "
            f"ok={integrity}",
            records_per_hours=dict(sorted(per_hours.items())),
            n_unmatched_records=n_unmatched,
            paper_sha256_ok=integrity,
        )
    )
    report.add(_l3_sourced_values(raw_dir, library_root))
    for result in shared.results():
        report.add(result)

    features = sorted(universe_keys)
    outside = [f for f in features if f not in sgd_genes]
    overlap = 1.0 - len(outside) / len(features) if features else 0.0
    report.add(
        _result(
            Level.L4,
            "feature_containment",
            overlap >= min_feature_containment,
            f"{overlap:.5f} of {len(features)} released feature names are SGD "
            f"systematic names (>= {min_feature_containment}); {len(outside)} are not "
            "(rRNA, ncRNA and mitochondrial symbols, stored as released)",
            n_features=len(features),
            n_outside=len(outside),
            outside=outside[:50],
        )
    )
    return report


__all__ = ["Release", "verify_splitseq_expression_streaming"]
