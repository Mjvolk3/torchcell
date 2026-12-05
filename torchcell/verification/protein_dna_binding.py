# torchcell/verification/protein_dna_binding.py
# [[torchcell.verification.protein_dna_binding]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/protein_dna_binding.py
# Test file: tests/torchcell/verification/test_protein_dna_binding.py
"""L0-L4 record-level verifier for protein-DNA binding datasets (Rossi 2021, #1452).

For ``ProteinDnaBindingPhenotype`` datasets: one record is one immunoprecipitated
sample, and its label is the list of genomic locations a peak caller reported for the
sample's target. The schema validator already rejects a blank label and an interval
that is not a BED interval, so L0 subsumes those. What this verifier adds is about the
SET of records and their fidelity to the released archive, which no single record can
check:

1. L1 ``count`` -- the record count against the caller's oracle.
2. L1 ``sample_uniqueness`` -- one record per ``sample_accession``. Two replicates of
   one target are two samples, so the accession (not the target) is the identity.
3. L1 ``released_samples_accounted`` -- the stored accessions are exactly the release's
   peak-file members. The members that are not peak files (a coverage track only) are
   counted and listed: they are released samples the store does not hold, and the
   count belongs in the report rather than in silence.
4. L1 ``location_count`` -- the total of stored locations against the caller's oracle.
5. L2 ``released_peaks`` -- every record's locations equal its released file's rows, in
   file order and to the integer: the bit-for-bit check that the loader transformed
   nothing.
6. L3 ``labels_declared`` -- every record names its target, antibody, peak caller,
   genome build, sample id, accession and replicate, and its assay is one the caller
   allows.
7. L3 ``reference_is_the_empty_control`` -- the reference phenotype is the negative
   control of the same target, assay and antibody, with no location.
8. L3 ``tag_kind_is_stated_or_gapped`` -- a released-identifier perturbation either
   states what kind of edit it is or carries the typed gap on ``released_kind`` that
   says the source does not state the strain; never a silent ``None``.
9. L3 ``released_metadata_quotes_are_verbatim`` (caller) -- the values sourced from the
   release's own gzipped metadata file read verbatim from its sha256-pinned bytes.
10. L4 ``assembly_pin_chromosome_names`` -- the released chromosome names against the
   names of the genome build the records name. A genome-reference rule: it is
   reported with its census and never fails a store.

The verifier is STREAMING over a factory of records; the released rows are read once
from the archive by :func:`read_released_peaks`, which parses the BED text on its own
rather than through the loader's reader.
"""

from __future__ import annotations

import gzip
import hashlib
import tarfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from torchcell.verification.levels import l0_structural, l1_count, validate_by_type_tag
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)

Record = dict[str, Any]
#: One released BED row: chromosome, 0-based start, end-exclusive end, score.
PeakRow = tuple[str, int, int, int | None]

#: Chromosome names of a genome build, as the build's own files write them.
_ROMAN = (
    "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI".split()  # noqa: SIM905
)
BUILD_CHROMOSOMES: dict[str, frozenset[str]] = {
    "sacCer3": frozenset({f"chr{numeral}" for numeral in _ROMAN} | {"chrM"})
}

_LABELS = (
    "target",
    "antibody",
    "peak_caller",
    "genome_build",
    "sample_id",
    "sample_accession",
    "replicate_id",
)


def read_released_peaks(
    archive: str | Path, peak_suffix: str
) -> tuple[dict[str, list[PeakRow]], list[str]]:
    """The released rows per sample accession, and the members that are not peak files.

    A member is named ``<accession>_<rest>``; a peak file ends with ``peak_suffix`` and
    is gzipped BED text whose first three columns are the interval and whose last is
    the score. Every other member is returned by name, uninterpreted.
    """
    peaks: dict[str, list[PeakRow]] = {}
    others: list[str] = []
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.name.endswith(peak_suffix):
                others.append(member.name)
                continue
            handle = tar.extractfile(member)
            if handle is None:
                raise RuntimeError(f"{member.name} is not a regular file")
            accession = member.name.split("_", 1)[0]
            if accession in peaks:
                raise RuntimeError(f"{accession} has two peak files in {archive}")
            rows: list[PeakRow] = []
            for line in gzip.decompress(handle.read()).decode("ascii").splitlines():
                fields = line.split("\t")
                rows.append(
                    (fields[0], int(fields[1]), int(fields[2]), int(fields[-1]))
                )
            peaks[accession] = rows
    return peaks, sorted(others)


def _phenotype(record: Record) -> dict[str, Any]:
    phenotype: dict[str, Any] = record["experiment"]["phenotype"]
    return phenotype


def _rows(phenotype: Mapping[str, Any]) -> list[PeakRow]:
    return [
        (peak["chromosome"], peak["start"], peak["end"], peak.get("score"))
        for peak in phenotype["peaks"]
    ]


def _l1_sample_uniqueness(accessions: Iterable[str | None]) -> LevelResult:
    """L1: one record per sample accession."""
    seen: set[str | None] = set()
    duplicates: list[str | None] = []
    n = 0
    for accession in accessions:
        n += 1
        if accession in seen:
            if len(duplicates) < 20:
                duplicates.append(accession)
            continue
        seen.add(accession)
    return LevelResult(
        level=Level.L1,
        name="sample_uniqueness",
        passed=not duplicates,
        message=(
            f"{n} records over {len(seen)} distinct sample accessions"
            if not duplicates
            else f"{n - len(seen)} of {n} records repeat a sample accession"
        ),
        details={"n_records": n, "n_samples": len(seen), "duplicates": duplicates},
    )


def l1_released_samples_accounted(
    stored: Iterable[str | None], released: Iterable[str], other_members: list[str]
) -> LevelResult:
    """L1: the stored accessions are the release's peak-file members, no more, no fewer.

    ``other_members`` are the release's members that are not peak files. They are
    released samples the store does not hold; they do not fail the rule, and their
    count and names are what the report states about them.
    """
    stored_set = {str(accession) for accession in stored}
    released_set = set(released)
    missing = sorted(released_set - stored_set)
    extra = sorted(stored_set - released_set)
    passed = not missing and not extra
    return LevelResult(
        level=Level.L1,
        name="released_samples_accounted",
        passed=passed,
        message=(
            f"all {len(released_set)} released peak files are stored; "
            f"{len(other_members)} released members are not peak files and are not "
            "stored"
            if passed
            else f"{len(missing)} released peak files are not stored and "
            f"{len(extra)} stored samples have no released peak file"
        ),
        details={
            "n_released_members": len(released_set) + len(other_members),
            "n_released_peak_files": len(released_set),
            "n_stored": len(stored_set),
            "n_not_peak_files": len(other_members),
            "not_peak_files": other_members,
            "missing": missing[:20],
            "extra": extra[:20],
        },
    )


def l2_released_peaks(
    records: Iterable[Record], released: Mapping[str, list[PeakRow]]
) -> LevelResult:
    """L2: every record's locations are its released file's rows, in file order."""
    drifted: list[dict[str, Any]] = []
    n = 0
    n_locations = 0
    n_empty = 0
    for record in records:
        n += 1
        phenotype = _phenotype(record)
        accession = str(phenotype.get("sample_accession"))
        rows = _rows(phenotype)
        n_locations += len(rows)
        n_empty += not rows
        if accession not in released:
            why = "the release holds no peak file for this sample"
        elif rows != released[accession]:
            why = (
                f"{len(rows)} stored locations differ from the "
                f"{len(released[accession])} released rows"
            )
        else:
            continue
        if len(drifted) < 20:
            drifted.append({"sample_accession": accession, "why": why})
    return LevelResult(
        level=Level.L2,
        name="released_peaks",
        passed=not drifted,
        message=(
            f"the {n_locations} locations of all {n} records equal their released "
            f"rows ({n_empty} samples with no location)"
            if not drifted
            else f"{len(drifted)} of {n} records differ from their released file"
        ),
        details={
            "n_records": n,
            "n_locations": n_locations,
            "n_samples_without_location": n_empty,
            "drifted": drifted,
        },
    )


def _l3_labels_declared(
    records: Iterable[Record], assays: frozenset[str]
) -> LevelResult:
    """L3: every record names its sample and reagents, on an allowed assay."""
    problems: list[dict[str, Any]] = []
    n = 0
    census: dict[str, dict[str, int]] = {
        "assay": {},
        "peak_caller": {},
        "genome_build": {},
    }
    for record in records:
        n += 1
        phenotype = _phenotype(record)
        for field, counts in census.items():
            value = str(phenotype.get(field))
            counts[value] = counts.get(value, 0) + 1
        unset = [f for f in _LABELS if not str(phenotype.get(f) or "").strip()]
        why = None
        if unset:
            why = f"unset: {', '.join(unset)}"
        elif phenotype.get("assay") not in assays:
            why = f"assay {phenotype.get('assay')!r} is not an allowed one"
        if why is not None and len(problems) < 20:
            problems.append(
                {"sample_accession": phenotype.get("sample_accession"), "why": why}
            )
    return LevelResult(
        level=Level.L3,
        name="labels_declared",
        passed=not problems,
        message=(
            f"all {n} records name their sample, reagents, caller and build"
            if not problems
            else f"{len(problems)} of {n} records do not"
        ),
        details={"n_records": n, **census, "problems": problems},
    )


def _l3_reference_is_the_empty_control(records: Iterable[Record]) -> LevelResult:
    """L3: the reference is the same target's negative control, with no location."""
    problems: list[dict[str, Any]] = []
    n = 0
    for record in records:
        n += 1
        phenotype = _phenotype(record)
        reference = record["reference"]["phenotype_reference"]
        why = None
        if reference["peaks"]:
            why = f"the reference holds {len(reference['peaks'])} locations"
        else:
            differing = [
                field
                for field in ("target", "assay", "antibody", "genome_build")
                if reference.get(field) != phenotype.get(field)
            ]
            if differing:
                why = f"the reference differs in {', '.join(differing)}"
        if why is not None and len(problems) < 20:
            problems.append(
                {"sample_accession": phenotype.get("sample_accession"), "why": why}
            )
    return LevelResult(
        level=Level.L3,
        name="reference_is_the_empty_control",
        passed=not problems,
        message=(
            f"all {n} references are the empty control of the record's own target"
            if not problems
            else f"{len(problems)} of {n} references are not"
        ),
        details={"n_records": n, "problems": problems},
    )


def _l3_tag_kind_is_stated_or_gapped(records: Iterable[Record]) -> LevelResult:
    """L3: a released-identifier perturbation states its kind or carries the gap."""
    silent: list[str] = []
    n = 0
    n_unperturbed = 0
    kinds: dict[str, int] = {}
    n_gapped = 0
    for record in records:
        n += 1
        perturbations = record["experiment"]["genotype"]["perturbations"]
        if not perturbations:
            n_unperturbed += 1
        for perturbation in perturbations:
            if perturbation.get("perturbation_type") != "released_identifier":
                continue
            kind = perturbation.get("released_kind")
            if kind is not None:
                kinds[str(kind)] = kinds.get(str(kind), 0) + 1
                continue
            gapped = {
                str(gap.get("field"))
                for gap in perturbation.get("provenance_gaps") or []
            }
            if "released_kind" in gapped:
                n_gapped += 1
            elif len(silent) < 20:
                silent.append(str(_phenotype(record).get("sample_accession")))
    return LevelResult(
        level=Level.L3,
        name="tag_kind_is_stated_or_gapped",
        passed=not silent,
        message=(
            f"{sum(kinds.values())} perturbations state their kind, {n_gapped} carry "
            f"the typed gap and {n_unperturbed} records have no perturbation"
            if not silent
            else f"{len(silent)} perturbations leave the kind a silent None"
        ),
        details={
            "n_records": n,
            "kinds": kinds,
            "n_gapped": n_gapped,
            "n_unperturbed": n_unperturbed,
            "silent": silent,
        },
    )


def l4_assembly_pin_chromosome_names(records: Iterable[Record]) -> LevelResult:
    """L4 (report): the released chromosome names against the named build's own.

    A genome-reference rule (the ``assembly_pin`` prefix classes it ``report``): a
    released name the build does not carry is listed with its count, and the record
    that holds it stays stored under that name.
    """
    names: dict[str, int] = {}
    outside: dict[str, int] = {}
    unknown_builds: dict[str, int] = {}
    n_locations = 0
    for record in records:
        phenotype = _phenotype(record)
        build = str(phenotype.get("genome_build"))
        known = BUILD_CHROMOSOMES.get(build)
        if known is None:
            unknown_builds[build] = unknown_builds.get(build, 0) + 1
        for peak in phenotype["peaks"]:
            n_locations += 1
            name = str(peak["chromosome"])
            names[name] = names.get(name, 0) + 1
            if known is not None and name not in known:
                outside[name] = outside.get(name, 0) + 1
    passed = not outside and not unknown_builds
    return LevelResult(
        level=Level.L4,
        name="assembly_pin_chromosome_names",
        passed=passed,
        message=(
            f"all {n_locations} locations sit on {len(names)} chromosome names of "
            "the build the records name"
            if passed
            else f"{sum(outside.values())} of {n_locations} locations sit on "
            f"{len(outside)} names the named build does not carry; "
            f"{sum(unknown_builds.values())} records name a build with no name table"
        ),
        details={
            "n_locations": n_locations,
            "chromosome_names": dict(sorted(names.items())),
            "outside_build": dict(sorted(outside.items())),
            "unknown_builds": unknown_builds,
        },
    )


def l3_gzipped_source_quotes(
    path: str | Path, sha256: str, quotes: list[str]
) -> LevelResult:
    """L3: every quote is a verbatim substring of a sha256-pinned gzipped text file.

    For values sourced from a release's own metadata file (a GEO family SOFT file),
    which lives gzipped in the raw mirror rather than as OCR text in the library.
    """
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    text = gzip.decompress(data).decode("utf-8")
    absent = [quote for quote in quotes if quote not in text]
    passed = actual == sha256 and not absent
    return LevelResult(
        level=Level.L3,
        name="released_metadata_quotes_are_verbatim",
        passed=passed,
        message=(
            f"all {len(quotes)} quotes read verbatim from {Path(path).name}"
            if passed
            else f"sha256 drift on {Path(path).name}"
            if actual != sha256
            else f"{len(absent)} of {len(quotes)} quotes are not in {Path(path).name}"
        ),
        details={
            "expected_sha256": sha256,
            "actual_sha256": actual,
            "n_quotes": len(quotes),
            "absent": absent,
        },
    )


def verify_protein_dna_binding_records(
    records: Callable[[], Iterable[Record]],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    expected_locations: int,
    released: Mapping[str, list[PeakRow]],
    other_members: list[str],
    assays: frozenset[str],
) -> VerificationReport:
    """Run the L0-L4 gate for a protein-DNA binding dataset.

    ``records`` is a FACTORY, called once per pass. ``released`` and ``other_members``
    are :func:`read_released_peaks` over the archive the build consumed.
    """
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(
        l0_structural(
            (record["experiment"] for record in records()), validate_by_type_tag
        )
    )
    accessions = [_phenotype(record).get("sample_accession") for record in records()]
    report.add(l1_count(len(accessions), expected_count))
    report.add(_l1_sample_uniqueness(accessions))
    report.add(l1_released_samples_accounted(accessions, released, other_members))
    n_locations = sum(len(_phenotype(record)["peaks"]) for record in records())
    report.add(
        LevelResult(
            level=Level.L1,
            name="location_count",
            passed=n_locations == expected_locations,
            message=f"{n_locations} stored locations, expected {expected_locations}",
            details={"observed": n_locations, "expected": expected_locations},
        )
    )
    report.add(l2_released_peaks(records(), released))
    report.add(_l3_labels_declared(records(), assays))
    report.add(_l3_reference_is_the_empty_control(records()))
    report.add(_l3_tag_kind_is_stated_or_gapped(records()))
    report.add(l4_assembly_pin_chromosome_names(records()))
    return report
