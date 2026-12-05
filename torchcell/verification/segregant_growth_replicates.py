# torchcell/verification/segregant_growth_replicates
# [[torchcell.verification.segregant_growth_replicates]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/segregant_growth_replicates
"""L0-L4 record-level verifier for a segregant growth panel released per replicate.

Bloom 2013 releases one colony-size value per (segregant, trait, replicate slot) in
``pheno_raw.Rdata`` and the per-segregant mean of those slots in ``BYxRM_PhenoData.txt``.
The Bloom 2019 verifier (:mod:`torchcell.verification.segregant_growth`) reads a
segregant-by-column tsv with exactly one value per cell and sixteen crosses, so its
``column_counts``, ``value_fidelity`` and cross rules do not describe this release. This
module is one streaming pass over the stored records plus a pass over the raw files:

- L0 ``structural`` -- every experiment validates against ``ExperimentType``.
- L1 ``count``; ``pair_uniqueness`` on (segregant id, trait, replicate id);
  ``trait_counts`` (each trait holds exactly as many records as its released replicate
  slots hold a value); ``segregant_coverage`` (the stored segregants are exactly the
  genotyped segregants with at least one released value); and the shared rules of
  :mod:`torchcell.verification.common`.
- L2 ``value_fidelity`` (every stored value is finite and equals the released slot the
  record's ``replicate_id`` names, exactly); ``replicate_means`` (the mean of a
  segregant's stored replicates of a trait equals the released mean cell, and a mean
  exists exactly where a record does); ``mosaic_round_trip`` (every segregant's blocks
  re-expand to its released marker row); ``block_invariants`` (``n_markers`` sums to the
  marker count and every record of a segregant carries the same mosaic).
- L3 ``measurement_partition`` (the two control media are absolute colony sizes, every
  other trait a control-regression residual); ``reference_zero``;
  ``conditions_documented`` (every stored environment is one of the documented traits,
  all traits are seen, and exactly the control media carry no environmental edit);
  ``sourced_values`` (every quote is still in its pinned source: the paper OCR, the
  data page, the R code archive, and Supplementary Table 1 for each trait row).
- L4 (findings, never gates) ``parents_pinned`` (the RM parent's Peter id is in the
  assembly member index); ``marker_reference`` (the share of sampled markers whose
  released reference allele is the S288C base at the released position);
  ``gene_containment_sgd`` (the derived gene set against the SGD gene universe).
"""

from __future__ import annotations

import math
import os.path as osp
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from torchcell.datamodels.schema import HaplotypeBlock
from torchcell.datasets.scerevisiae import bloom2013 as b
from torchcell.datasets.scerevisiae.bloom2019 import expand_blocks
from torchcell.verification.common import SharedRecordRules
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
    sha256_file,
)
from torchcell.verification.segregant_growth import _condition_signature
from torchcell.verification.sourced import SourcedValue, audit_sourced_value

Record = dict[str, Any]


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def trait_signatures() -> dict[str, tuple[Any, ...]]:
    """Released trait column -> the environment signature its records carry."""
    environment = b.SegregantGrowthBloom2013Dataset._environment
    return {
        column: _condition_signature({"environment": environment(spec).model_dump()})
        for column, spec in b.build_traits().items()
    }


def verify_segregant_growth_replicates_streaming(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    raw_dir: str | Path,
    library_root: str | Path,
    raw_root: str | Path,
    assembly_index: dict[str, str],
    genome: Any,
    sgd_genes: set[str],
    gene_set: set[str],
    marker_sample: int = 2000,
    min_marker_reference: float = 0.95,
    skip_sourced_values: bool = False,
) -> VerificationReport:
    """Single-pass L0-L4 report for a per-replicate segregant growth store.

    ``raw_dir`` is the store's ``raw/``; ``library_root`` and ``raw_root`` are
    ``$DATA_ROOT/torchcell-library`` and ``$DATA_ROOT/torchcell-raw`` (the quoted
    sources); ``genome`` is the S288C genome object (``fasta_dna`` + ``chr_to_nc``).
    ``skip_sourced_values`` omits the L3 quote audit, which needs the real mirrors.
    """
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType, MeasurementType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    traits = b.build_traits()
    signature_of = trait_signatures()
    column_of = {signature: column for column, signature in signature_of.items()}
    control_columns = {
        column
        for column, spec in traits.items()
        if signature_of[column] == signature_of[spec.control_column]
    }
    absolute_columns = {
        column
        for column, spec in traits.items()
        if spec.measurement_type is MeasurementType.colony_size
    }
    replicates = b.read_replicates(osp.join(raw_dir, b.REPLICATES_NAME))
    means = b.read_means(osp.join(raw_dir, b.MEANS_NAME))
    markers, genotyped, calls = b.read_genotypes(osp.join(raw_dir, b.GENO_NAME))

    # ---- record pass -----------------------------------------------------------
    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    keys: set[tuple[str, tuple[Any, ...], str | None]] = set()
    n_dups = 0
    records_by_column: Counter[str] = Counter()
    unknown_env = 0
    bad_values: list[dict[str, Any]] = []
    n_mismatch = 0
    mismatch_examples: list[dict[str, Any]] = []
    stored_sum: dict[tuple[str, str], float] = {}
    stored_n: Counter[tuple[str, str]] = Counter()
    measurement_by_column: dict[str, set[str]] = {}
    ref_worst = 0.0
    n_ref = 0
    blocks_by_segregant: dict[str, list[dict[str, Any]]] = {}
    crosses: set[str] = set()
    invariant_failures: list[str] = []
    shared = SharedRecordRules()

    for i, rec in enumerate(records):
        exp = rec["experiment"]
        n_records += 1
        shared.add(rec)
        try:
            validate(exp)
        except (ValueError, TypeError) as err:
            l0_failures.append({"index": i, "error": str(err)[:500]})
        genotype = exp["genotype"]
        seg_id = str(genotype["segregant_id"])
        crosses.add(str(genotype["cross"]))
        first = blocks_by_segregant.setdefault(seg_id, genotype["blocks"])
        if first is not genotype["blocks"] and first != genotype["blocks"]:
            invariant_failures.append(f"{seg_id}: two different mosaics (record {i})")
        signature = _condition_signature(exp)
        replicate_id = exp["phenotype"].get("replicate_id")
        key = (seg_id, signature, replicate_id)
        if key in keys:
            n_dups += 1
        keys.add(key)
        column = column_of.get(signature)
        value = exp["phenotype"]["environment_response"]
        finite = value is not None and math.isfinite(value)
        if not finite:
            bad_values.append({"index": i, "value": repr(value)})
        if column is None:
            unknown_env += 1
        else:
            records_by_column[column] += 1
            measurement_by_column.setdefault(column, set()).add(
                str(exp["phenotype"]["measurement_type"])
            )
            slots = replicates[column].get(seg_id, [])
            slot = int(replicate_id) if str(replicate_id).isdigit() else 0
            released = slots[slot - 1] if 1 <= slot <= len(slots) else math.nan
            if finite:
                stored_sum[(seg_id, column)] = stored_sum.get(
                    (seg_id, column), 0.0
                ) + float(value)
                stored_n[(seg_id, column)] += 1
                if released != float(value):
                    n_mismatch += 1
                    if len(mismatch_examples) < 20:
                        mismatch_examples.append(
                            {
                                "segregant": seg_id,
                                "trait": column,
                                "replicate_id": replicate_id,
                                "stored": value,
                                "released": repr(released),
                            }
                        )
        ref_val = rec["reference"]["phenotype_reference"]["environment_response"]
        if ref_val is not None:
            n_ref += 1
            ref_worst = max(ref_worst, abs(float(ref_val)))

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(
        _result(
            Level.L0,
            "structural",
            not l0_failures,
            f"{n_records} records validated"
            if not l0_failures
            else f"{len(l0_failures)}/{n_records} records failed schema validation",
            n_records=n_records,
            n_failures=len(l0_failures),
            failures=l0_failures[:10],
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
    report.add(
        _result(
            Level.L1,
            "pair_uniqueness",
            n_dups == 0,
            f"{len(keys)} unique (segregant, trait, replicate) records, one each"
            if n_dups == 0
            else f"{n_dups} records duplicate an existing (segregant, trait, "
            "replicate) key",
            n_keys=len(keys),
            n_duplicated=n_dups,
        )
    )
    released_by_column = {
        column: sum(
            1 for values in by_segregant.values() for v in values if not math.isnan(v)
        )
        for column, by_segregant in replicates.items()
    }
    off_columns = {
        column: (records_by_column.get(column, 0), n)
        for column, n in released_by_column.items()
        if records_by_column.get(column, 0) != n
    }
    report.add(
        _result(
            Level.L1,
            "trait_counts",
            not off_columns and bool(n_records),
            f"each of the {len(released_by_column)} traits holds one record per "
            f"released replicate value ({sum(released_by_column.values())} values)"
            if not off_columns
            else f"{len(off_columns)} traits differ (stored, released): {off_columns}",
            n_released_values=sum(released_by_column.values()),
            n_released_slots=sum(
                len(values)
                for by_segregant in replicates.values()
                for values in by_segregant.values()
            ),
            records_by_trait=dict(sorted(records_by_column.items())),
            off_traits=off_columns,
        )
    )
    measured = {
        segregant
        for by_segregant in replicates.values()
        for segregant, values in by_segregant.items()
        if any(not math.isnan(v) for v in values)
    }
    stored_segregants = set(blocks_by_segregant)
    not_genotyped = sorted(stored_segregants - set(genotyped))
    report.add(
        _result(
            Level.L1,
            "segregant_coverage",
            stored_segregants == measured and not not_genotyped,
            f"{len(stored_segregants)} stored segregants; {len(measured)} of the "
            f"{len(genotyped)} genotyped segregants have a released value",
            n_stored_segregants=len(stored_segregants),
            n_measured_segregants=len(measured),
            n_genotyped_segregants=len(genotyped),
            genotyped_without_a_value=sorted(set(genotyped) - measured)[:20],
            missing_from_store=sorted(measured - stored_segregants)[:20],
            not_genotyped=not_genotyped[:20],
        )
    )
    for result in shared.results():
        report.add(result)
    report.add(
        _result(
            Level.L2,
            "value_fidelity",
            not bad_values and n_mismatch == 0,
            f"{n_records} values finite and equal to their released replicate slots"
            if not bad_values and n_mismatch == 0
            else f"{len(bad_values)} non-finite, {n_mismatch} differ from the "
            "released replicate slot",
            n_values=n_records,
            n_bad=len(bad_values),
            n_mismatch=n_mismatch,
            bad=bad_values[:20],
            mismatch=mismatch_examples,
        )
    )

    # ---- released means against the stored replicates ---------------------------
    mean_failures: list[str] = []
    n_means = 0
    worst_mean = 0.0
    for column in means.columns:
        cells = means[column]
        for segregant, cell in zip(means.index, cells.to_numpy(dtype=float)):
            pair = (str(segregant), str(column))
            if math.isnan(cell):
                if stored_n.get(pair, 0):
                    mean_failures.append(f"{pair}: records with no released mean")
                continue
            n_means += 1
            if not stored_n.get(pair, 0):
                mean_failures.append(f"{pair}: a released mean with no record")
                continue
            difference = abs(stored_sum[pair] / stored_n[pair] - float(cell))
            worst_mean = max(worst_mean, difference)
            if difference > 1e-9:
                mean_failures.append(f"{pair}: replicate mean differs by {difference}")
    report.add(
        _result(
            Level.L2,
            "replicate_means",
            not mean_failures and n_means == len(stored_n),
            f"{n_means} released means equal the mean of their stored replicates "
            f"(largest difference {worst_mean:.3g})"
            if not mean_failures and n_means == len(stored_n)
            else f"{len(mean_failures)} mean failures; {n_means} released means, "
            f"{len(stored_n)} stored (segregant, trait) pairs",
            n_means=n_means,
            n_stored_pairs=len(stored_n),
            worst_abs_difference=worst_mean,
            failures=mean_failures[:20],
        )
    )

    # ---- mosaics against the released marker matrix -----------------------------
    n_round_trip = 0
    round_trip_failures: list[str] = []
    block_counts: list[int] = []
    for segregant, row in zip(genotyped, calls):
        blocks = blocks_by_segregant.get(segregant)
        if blocks is None:
            continue
        block_counts.append(len(blocks))
        if sum(int(blk["n_markers"]) for blk in blocks) != len(markers):
            invariant_failures.append(
                f"{segregant}: n_markers does not sum to {len(markers)}"
            )
        n_round_trip += 1
        try:
            expanded = expand_blocks(
                [HaplotypeBlock.model_validate(blk) for blk in blocks], markers
            )
        except ValueError as err:
            round_trip_failures.append(f"{segregant}: {err}")
            continue
        if not np.array_equal(expanded, row):
            round_trip_failures.append(f"{segregant}: re-expanded calls differ")
    report.add(
        _result(
            Level.L2,
            "mosaic_round_trip",
            not round_trip_failures and n_round_trip == len(stored_segregants),
            f"{n_round_trip} mosaics re-expand to their released marker rows"
            if not round_trip_failures
            else f"{len(round_trip_failures)}/{n_round_trip} mosaics fail the round trip",
            n_checked=n_round_trip,
            failures=round_trip_failures[:20],
        )
    )
    report.add(
        _result(
            Level.L2,
            "block_invariants",
            not invariant_failures and crosses <= {b.CROSS_NAME},
            f"one mosaic per segregant, n_markers sums to {len(markers)}, cross "
            f"{sorted(crosses)}"
            if not invariant_failures
            else f"{len(invariant_failures)} block-invariant failures",
            failures=invariant_failures[:20],
            crosses=sorted(crosses),
            blocks_per_segregant={
                "min": int(min(block_counts)),
                "median": float(np.median(block_counts)),
                "max": int(max(block_counts)),
            }
            if block_counts
            else {},
        )
    )

    # ---- L3 ----------------------------------------------------------------------
    mixed = {c: sorted(t) for c, t in measurement_by_column.items() if len(t) != 1}
    residual_seen = {
        c
        for c, t in measurement_by_column.items()
        if t == {MeasurementType.control_regression_residual.value}
    }
    absolute_seen = {
        c
        for c, t in measurement_by_column.items()
        if t == {MeasurementType.colony_size.value}
    }
    report.add(
        _result(
            Level.L3,
            "measurement_partition",
            not mixed
            and absolute_seen == absolute_columns
            and residual_seen == set(traits) - absolute_columns,
            f"{len(residual_seen)} residual + {len(absolute_seen)} absolute traits "
            f"({sorted(absolute_seen)})",
            n_residual=len(residual_seen),
            n_absolute=len(absolute_seen),
            mixed=mixed,
        )
    )
    report.add(
        _result(
            Level.L3,
            "reference_zero",
            ref_worst == 0.0 and n_ref == n_records,
            f"reference response == 0 for all {n_ref} records"
            if ref_worst == 0.0
            else f"reference response not identically 0: max|v|={ref_worst:.3g}",
            n_values=n_ref,
            worst_abs=ref_worst,
        )
    )
    no_edit_seen = set(measurement_by_column) & control_columns
    report.add(
        _result(
            Level.L3,
            "conditions_documented",
            unknown_env == 0
            and set(measurement_by_column) == set(traits)
            and len(column_of) == len(traits)
            and control_columns == absolute_columns,
            f"{len(measurement_by_column)}/{len(traits)} documented traits seen; "
            f"{unknown_env} records with an undocumented environment; no-edit "
            f"traits = {sorted(no_edit_seen)}",
            n_unknown=unknown_env,
            missing_traits=sorted(set(traits) - set(measurement_by_column)),
            no_edit_traits=sorted(no_edit_seen),
        )
    )
    if not skip_sourced_values:
        report.add(_l3_sourced_values(raw_dir, library_root, raw_root))

    # ---- L4: findings about the genome reference, never gates --------------------
    pinned = b.RM_PETER_ID in assembly_index
    report.add(
        _result(
            Level.L4,
            "parents_pinned",
            pinned,
            f"RM parent (Peter id {b.RM_PETER_ID}) resolves in the 1011 assembly "
            "member index; BY is the S288C reference"
            if pinned
            else f"Peter id {b.RM_PETER_ID} is absent from the assembly member index",
            member=assembly_index.get(b.RM_PETER_ID),
        )
    )
    rng = np.random.default_rng(0)
    sample = rng.choice(len(markers), min(marker_sample, len(markers)), replace=False)
    marker_ok = 0
    for idx in sample:
        marker = markers[int(idx)]
        key = genome.chr_to_nc[int(marker.chromosome.removeprefix("chr"))]
        start = marker.position - 1
        base = str(genome.fasta_dna[key].seq[start : start + len(marker.ref)])
        marker_ok += base.upper() == marker.ref.upper()
    ratio = marker_ok / len(sample) if len(sample) else 0.0
    report.add(
        _result(
            Level.L4,
            "marker_reference",
            ratio >= min_marker_reference,
            f"{ratio:.4f} of {len(sample)} sampled markers carry the S288C reference "
            f"base as ref (>= {min_marker_reference})",
            n_checked=len(sample),
            n_match=int(marker_ok),
            ratio=ratio,
        )
    )
    overlap = len(gene_set & sgd_genes) / len(gene_set) if gene_set else 0.0
    report.add(
        _result(
            Level.L4,
            "gene_containment_sgd",
            overlap == 1.0 and bool(gene_set),
            f"{overlap:.3f} of {len(gene_set)} spanned genes are S288C reference genes",
            n_measured=len(gene_set),
            n_in_sgd=len(gene_set & sgd_genes),
            overlap=overlap,
            missing_examples=sorted(gene_set - sgd_genes)[:20],
        )
    )
    return report


def _audit_archive_quote(sv: SourcedValue, raw_root: str | Path) -> LevelResult:
    """A quote from the R code archive: the pinned zip is read, never extracted or run."""
    path = sv.source_path(raw_root)
    integrity = sha256_file(path) == sv.provenance.sha256
    present = False
    if integrity:
        with zipfile.ZipFile(path) as archive:
            present = any(
                sv.quote in archive.read(name).decode("utf-8", errors="replace")
                for name in archive.namelist()
                if name.endswith(".R")
            )
    return _result(
        Level.L3,
        "provenance_audit",
        integrity and present,
        f"quote {'found' if present else 'NOT found'} in an .R member of {path.name}"
        if integrity
        else f"sha256 drift on {path.name}",
        source=sv.provenance.source_uri,
        sha256_ok=integrity,
        quote_present=present,
    )


def _l3_sourced_values(
    raw_dir: str | Path, library_root: str | Path, raw_root: str | Path
) -> LevelResult:
    """Every ``SOURCED`` quote against its pinned source, and each trait's
    Supplementary Table 1 row against the pinned workbook in ``raw/``.
    """
    failed: list[str] = []
    n_audited = 0
    for name, sv in b.SOURCED.items():
        uri = sv.provenance.source_uri
        if uri == b.CODE_ZIP_REL:
            audit = _audit_archive_quote(sv, raw_root)
        elif uri == "paper.md":
            audit = audit_sourced_value(sv, library_root)
        else:
            audit = audit_sourced_value(sv, raw_root)
        n_audited += 1
        if not audit.passed:
            failed.append(f"{name}: {audit.message}")
    table = osp.join(raw_dir, b.TABLE_S1_NAME)
    rows = {
        f"{trait} | {dose} | {batch}"
        for trait, dose, batch, _, _ in b.read_table_s1(table)
    }
    workbook_ok = sha256_file(table) == b.TABLE_S1_SHA256
    for column, spec in b.build_traits().items():
        n_audited += 1
        if not workbook_ok or spec.table_s1_quote not in rows:
            failed.append(f"{column}: Supplementary Table 1 row {spec.table_s1_quote}")
    return _result(
        Level.L3,
        "sourced_values",
        not failed,
        f"{n_audited} sourced values audited against the pinned sources"
        if not failed
        else f"{len(failed)}/{n_audited} sourced values failed audit",
        n_audited=n_audited,
        failures=failed[:20],
    )


__all__ = ["Record", "trait_signatures", "verify_segregant_growth_replicates_streaming"]
