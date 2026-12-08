# torchcell/verification/segregant_barcode_fitness
# [[torchcell.verification.segregant_barcode_fitness]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/segregant_barcode_fitness
# Test file: tests/torchcell/verification/test_segregant_barcode_fitness.py
"""L0-L4 verifier for a barcoded segregant panel's pooled fitness (Nguyen Ba 2022).

The store is a ``SegregantGrowthExperiment`` family member, but its release is not the
Bloom 2019 layout :mod:`torchcell.verification.segregant_growth` re-reads (one
phenotype matrix, hard-call genotype matrices per cross): here one cross is released as
a genotype POSTERIOR per strain and one phenotype file per environment, each row a
fitness with its standard error or ``nan``. One streaming pass over the records
re-reads the release from ``raw/`` and compares:

- L0 ``structural``: every experiment validates as ``SegregantGrowthExperiment``.
- L1 ``count``; ``pair_uniqueness`` on (strain, condition); ``condition_counts`` (each
  condition holds exactly the rows of its file that carry a fitness, so a ``nan`` row
  has no record); ``strain_membership`` (every stored strain is a ``Number`` of
  ``segregant_info.txt``); the shared rules of :mod:`torchcell.verification.common`.
- L2 ``value_fidelity``: every stored fitness and standard error equals its released
  cell exactly; ``mosaic_invariants``: every strain's blocks span all released SNPs and
  its ``marker_matrix_sha256`` is a pinned geno file; ``mosaic_round_trip``: the first
  rows of each geno file re-expand from the stored blocks (called parent exact,
  posterior within half the grid step). The loader asserts the round trip for every
  strain at build time; this is the independent sampled re-read.
- L3 ``conditions_documented`` (every environment is one of the loader's conditions
  and all are seen); ``phenotype_statement`` (measurement type, assay, uncertainty
  type, sample count and units are the loader's sourced constants on every record);
  ``reference_zero``; ``sourced_values`` (paper quotes in the literature mirror,
  release quotes in the raw mirror).
- L4 ``parents_pinned``; ``marker_reference`` (sampled SNPs' BY allele is the S288C
  base); ``gene_containment_sgd``. These compare the release with the genome
  reference, so they are findings and never gate the store.
"""

from __future__ import annotations

import math
import os.path as osp
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from torchcell.datamodels.schema import HaplotypeBlock
from torchcell.datasets.scerevisiae import nguyenba2022 as nb
from torchcell.datasets.scerevisiae.boocock2025 import POSTERIOR_STEP
from torchcell.datasets.scerevisiae.nguessan2025 import (
    read_snp_markers,
    round_trip_error,
)
from torchcell.verification.common import SharedRecordRules, declared_member_validator
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.segregant_expression_reference_panel import (
    _l3_sourced,
    _l4_marker_reference,
)
from torchcell.verification.sourced import SourcedValue

Record = dict[str, Any]


def _result(
    level: Level, name: str, passed: bool, message: str, **details: Any
) -> LevelResult:
    return LevelResult(
        level=level, name=name, passed=passed, message=message, details=details
    )


def read_head_posteriors(
    raw_dir: str | Path, order: list[int], rows_per_file: int
) -> dict[int, np.ndarray[Any, Any]]:
    """The first ``rows_per_file`` strains of every geno file: P(RM) at sorted SNPs."""
    out: dict[int, np.ndarray[Any, Any]] = {}
    for geno_name in nb.GENO_NAMES:
        rows = nb.iter_genotype_rows(osp.join(raw_dir, geno_name), len(order))
        for n_read, (number, values) in enumerate(rows):
            if n_read >= rows_per_file:
                break
            out[number] = values[order]
    return out


def verify_segregant_barcode_fitness_streaming(
    records: Iterable[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
    raw_dir: str | Path,
    library_root: str | Path,
    raw_root: str | Path,
    expected_parents: list[dict[str, Any]],
    genome: Any,
    sgd_genes: set[str],
    gene_set: set[str],
    sourced: list[SourcedValue],
    release_sourced: list[SourcedValue],
    round_trip_rows_per_file: int = 20,
    marker_sample: int = 2000,
    min_marker_reference: float = 0.95,
) -> VerificationReport:
    """Single-pass L0-L4 gate for the store (see the module docstring).

    ``raw_dir`` is the dataset's ``raw/``; ``library_root`` and ``raw_root`` are the
    literature and raw mirrors the quotes are audited against; ``expected_parents`` is
    the two ``SegregantParent`` dumps built from the genomes tier.
    """
    validate = declared_member_validator("SegregantGrowthExperiment")
    conditions = nb.build_conditions()
    numbers = nb.read_segregant_numbers(osp.join(raw_dir, nb.SEGREGANT_INFO_NAME))
    row_of = {number: row for row, number in enumerate(numbers)}
    tables = {
        name: nb.read_phenotypes(osp.join(raw_dir, spec.file_name))
        for name, spec in conditions.items()
    }
    released_rows = sum(len(table.numbers) for table in tables.values())
    expected_by_condition = {
        name: table.n_with_phenotype for name, table in tables.items()
    }
    markers, order = read_snp_markers(osp.join(raw_dir, nb.SNP_LIST_NAME))
    head = read_head_posteriors(raw_dir, order, round_trip_rows_per_file)
    environment_of = {
        name: nb.SegregantFitnessNguyenBa2022Dataset.environment_for(spec).model_dump()
        for name, spec in conditions.items()
    }
    statement = nb.SegregantFitnessNguyenBa2022Dataset.phenotype_for(
        0.0, 0.0
    ).model_dump()
    value_fields = {
        "environment_response",
        "environment_response_uncertainty",
        "environment_response_se",
    }
    geno_pins = {nb.RAW_SHA256[name] for name in nb.GENO_NAMES}

    n_records = 0
    l0_failures: list[dict[str, Any]] = []
    # Interned sub-objects reach every record as the SAME object, so each is checked
    # once and held (a held object's id cannot be reused by another).
    env_memo: dict[int, tuple[Any, str | None]] = {}
    genotype_of: dict[int, Any] = {}
    pairs: set[tuple[int, str]] = set()
    n_dups = 0
    by_condition: Counter[str] = Counter()
    unknown_env = 0
    unknown_strains: set[int] = set()
    n_mismatch = 0
    mismatch_examples: list[dict[str, Any]] = []
    statement_failures = 0
    ref_worst = 0.0
    n_ref = 0
    invariant_failures: list[str] = []
    round_trip_failures: list[str] = []
    n_round_trip = 0
    worst_error = 0.0
    parents: list[dict[str, Any]] | None = None
    parent_drift = 0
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
        number = int(genotype["segregant_id"])
        held = genotype_of.get(number)
        if held is not None and held is not genotype and held != genotype:
            invariant_failures.append(f"{number}: two different genotypes")
        if held is None:
            genotype_of[number] = genotype
            if number not in row_of:
                unknown_strains.add(number)
            if sum(int(b["n_markers"]) for b in genotype["blocks"]) != len(markers):
                invariant_failures.append(f"{number}: blocks do not span every SNP")
            if genotype["marker_matrix_sha256"] not in geno_pins:
                invariant_failures.append(f"{number}: not a pinned geno file")
            stored_parents = [genotype["parent_1"], genotype["parent_2"]]
            if parents is None:
                parents = stored_parents
            elif stored_parents != parents:
                parent_drift += 1
            posterior = head.get(number)
            if posterior is not None:
                n_round_trip += 1
                blocks = [HaplotypeBlock.model_validate(b) for b in genotype["blocks"]]
                try:
                    parents_ok, error = round_trip_error(blocks, markers, posterior)
                except ValueError as err:
                    round_trip_failures.append(f"{number}: {err}")
                else:
                    worst_error = max(worst_error, error)
                    if not parents_ok or error > POSTERIOR_STEP / 2 + 1e-9:
                        round_trip_failures.append(str(number))
        environment = exp["environment"]
        known = env_memo.get(id(environment))
        if known is not None and known[0] is environment:
            condition = known[1]
        else:
            condition = next(
                (n for n, env in environment_of.items() if env == environment), None
            )
            if len(env_memo) < 4096:
                env_memo[id(environment)] = (environment, condition)
        if condition is None:
            unknown_env += 1
            continue
        by_condition[condition] += 1
        key = (number, condition)
        if key in pairs:
            n_dups += 1
        else:
            pairs.add(key)
        phenotype = exp["phenotype"]
        value = phenotype["environment_response"]
        error_value = phenotype["environment_response_uncertainty"]
        row = row_of.get(number)
        released = (
            (float("nan"), float("nan"))
            if row is None
            else (
                float(tables[condition].fitness[row]),
                float(tables[condition].std_error[row]),
            )
        )
        if (
            value is None
            or error_value is None
            or not math.isfinite(value)
            or (float(value), float(error_value)) != released
        ):
            n_mismatch += 1
            if len(mismatch_examples) < 20:
                mismatch_examples.append(
                    {
                        "strain": number,
                        "condition": condition,
                        "stored": [value, error_value],
                        "released": [repr(released[0]), repr(released[1])],
                    }
                )
        if any(
            phenotype.get(field) != expected
            for field, expected in statement.items()
            if field not in value_fields
        ):
            statement_failures += 1
        ref_val = rec["reference"]["phenotype_reference"]["environment_response"]
        if ref_val is not None:
            n_ref += 1
            ref_worst = max(ref_worst, abs(float(ref_val)))

    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(
        _result(
            Level.L0,
            "structural",
            n_records > 0 and not l0_failures,
            f"{n_records} records validated as SegregantGrowthExperiment"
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
            f"observed {n_records}, expected {expected_count}; the release holds "
            f"{released_rows} rows, {released_rows - sum(expected_by_condition.values())} "
            "of them nan (no fitness inferred, not stored)",
            observed=n_records,
            expected=expected_count,
            released_rows=released_rows,
        )
    )
    report.add(
        _result(
            Level.L1,
            "pair_uniqueness",
            n_dups == 0,
            f"{len(pairs)} unique (strain, condition) records, one each"
            if n_dups == 0
            else f"{n_dups} records duplicate an existing (strain, condition) key",
            n_pairs=len(pairs),
            n_duplicated=n_dups,
        )
    )
    off = {
        name: {"stored": by_condition.get(name, 0), "released": expected}
        for name, expected in expected_by_condition.items()
        if by_condition.get(name, 0) != expected
    }
    report.add(
        _result(
            Level.L1,
            "condition_counts",
            not off,
            f"each of the {len(conditions)} conditions holds one record per row of "
            "its file with a released fitness"
            if not off
            else f"{len(off)} conditions do not hold their file's measured rows",
            records_by_condition=dict(sorted(by_condition.items())),
            off_conditions=off,
        )
    )
    report.add(
        _result(
            Level.L1,
            "strain_membership",
            bool(genotype_of) and not unknown_strains,
            f"{len(genotype_of)} stored strains, all in {nb.SEGREGANT_INFO_NAME} "
            f"({len(numbers)} strains; {len(numbers) - len(genotype_of)} have no "
            "released fitness in any condition)"
            if not unknown_strains
            else f"{len(unknown_strains)} stored strains are not in "
            f"{nb.SEGREGANT_INFO_NAME}",
            n_stored_strains=len(genotype_of),
            n_released_strains=len(numbers),
            unknown=sorted(unknown_strains)[:20],
        )
    )
    for result in shared.results():
        report.add(result)
    report.add(
        _result(
            Level.L2,
            "value_fidelity",
            n_mismatch == 0 and n_records > 0,
            f"every stored fitness and standard error equals its released cell "
            f"({n_records} records)"
            if n_mismatch == 0
            else f"{n_mismatch} records differ from the released cell",
            n_mismatch=n_mismatch,
            examples=mismatch_examples,
        )
    )
    report.add(
        _result(
            Level.L2,
            "mosaic_invariants",
            bool(genotype_of) and not invariant_failures,
            f"every one of {len(genotype_of)} mosaics spans the {len(markers)} "
            "released SNPs and names a pinned geno file"
            if not invariant_failures
            else f"{len(invariant_failures)} mosaic invariant failures",
            failures=invariant_failures[:20],
        )
    )
    report.add(
        _result(
            Level.L2,
            "mosaic_round_trip",
            n_round_trip > 0 and not round_trip_failures,
            f"{n_round_trip} of {len(head)} re-read strains (the first "
            f"{round_trip_rows_per_file} rows of each geno file) are stored and "
            f"re-expand to their released posterior (worst error {worst_error:.4f}, "
            f"bound {POSTERIOR_STEP / 2})"
            if not round_trip_failures
            else f"{len(round_trip_failures)} mosaics fail the round trip",
            failures=round_trip_failures[:20],
            n_checked=n_round_trip,
            n_reread=len(head),
            worst_posterior_error=worst_error,
        )
    )
    unseen = sorted(set(conditions) - set(by_condition))
    report.add(
        _result(
            Level.L3,
            "conditions_documented",
            unknown_env == 0 and not unseen,
            f"all {len(conditions)} conditions seen; {unknown_env} records carry an "
            "environment that is not one of them",
            n_unknown_environment=unknown_env,
            unseen=unseen,
        )
    )
    report.add(
        _result(
            Level.L3,
            "phenotype_statement",
            statement_failures == 0 and n_records > 0,
            f"{statement_failures} records differ from the sourced measurement "
            "statement (type, assay, uncertainty type, n_samples, sample unit, units)",
            n_failures=statement_failures,
        )
    )
    report.add(
        _result(
            Level.L3,
            "reference_zero",
            n_ref == n_records and ref_worst == 0.0,
            f"{n_ref}/{n_records} references carry the reference lineage's fitness; "
            f"worst |value| {ref_worst}",
            n_reference=n_ref,
            worst=ref_worst,
        )
    )
    report.add(_l3_sourced(sourced, library_root, release_sourced, raw_root))
    parents_ok = (
        parents is not None and parents == expected_parents and not parent_drift
    )
    report.add(
        _result(
            Level.L4,
            "parents_pinned",
            parents_ok,
            f"parents {[p['name'] for p in parents or []]} equal the genomes-tier "
            f"pins: {parents_ok}; {parent_drift} strains carry other parents",
            n_drift=parent_drift,
        )
    )
    report.add(
        _l4_marker_reference(markers, genome, marker_sample, min_marker_reference)
    )
    outside = sorted(gene_set - sgd_genes)
    report.add(
        _result(
            Level.L4,
            "gene_containment_sgd",
            bool(gene_set) and not outside,
            f"{len(gene_set) - len(outside)}/{len(gene_set)} genes under the marker "
            "span are S288C reference genes",
            n_gene_set=len(gene_set),
            outside_reference=outside[:50],
        )
    )
    return report


__all__ = ["verify_segregant_barcode_fitness_streaming", "read_head_posteriors"]
