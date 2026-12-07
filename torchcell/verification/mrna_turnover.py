# torchcell/verification/mrna_turnover
# [[torchcell.verification.mrna_turnover]]
# https://github.com/Mjvolk3/torchcell/tree/main/torchcell/verification/mrna_turnover
# Test file: tests/torchcell/verification/test_mrna_turnover.py
"""L0-L3 record-level gate for mRNA-turnover datasets (#1323).

For ``MRNATurnoverPhenotype`` stores (one record per released sample, each carrying
per-gene degradation rates and, where the release has them, the total and labeled
levels the rates were estimated from) and for ``MRNATurnoverContrastPhenotype`` stores
(one record per released sample-versus-reference contrast, carrying the release's
statistics of the difference). The schema already refuses an empty rate
map, a negative or non-finite value, unordered bounds, an interval with no stated or
gapped level and method, and a missing or ungapped time unit, so L0 subsumes those.
The family rules are the ones only a store can break:

1. L1 ``one_record_per_contrast``: no two records share a genotype and an environment.
2. L1 ``provenance_gaps``: the census of typed gaps the records carry (informational).
3. L2 ``reference_side_carries_no_contrast``: a reference phenotype is one side of a
   contrast, so it holds no contrast statistics and no global fold summary (on a
   contrast store its blocks are typed gaps; a per-arm store has no such field).
4. L3 ``measurement_type_consistent``: one measurement_type across the store.
5. L3 ``reference_shares_measurement_basis``: each reference states the measurement
   type and rate time unit of the record it is the reference of.

Which genes carry a rate, a level or an interval is the release's own and is not a
family rule: a ragged key is stored as released. A release's own pins (its accounting
against the released design, a re-read of its cells, its sourced quotes and any
cross-table agreement) are its loader's
``verify_build``, which calls this gate.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from torchcell.verification.levels import l0_structural, l1_count
from torchcell.verification.protein import _l3_measurement_type_consistent
from torchcell.verification.report import (
    Level,
    LevelResult,
    Provenance,
    VerificationReport,
)
from torchcell.verification.sourced import l1_provenance_gaps

Record = dict[str, Any]

CONTRAST_FIELDS = (
    "mrna_degradation_rate_contrast",
    "total_level_contrast",
    "labeled_level_contrast",
    "global_fold_summary",
)
BASIS_FIELDS = ("measurement_type", "rate_time_unit")


def _sides(record: Record) -> tuple[tuple[str, Record], tuple[str, Record]]:
    """The two phenotypes of a record, labeled by the side they are."""
    return (
        ("experiment", record["experiment"]["phenotype"]),
        ("reference", record["reference"]["phenotype_reference"]),
    )


def _l1_one_record_per_contrast(records: Sequence[Record]) -> LevelResult:
    """L1: each genotype-and-environment pair names exactly one record."""
    keys = Counter(
        hashlib.sha256(
            json.dumps(
                [rec["experiment"]["genotype"], rec["experiment"]["environment"]],
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        for rec in records
    )
    repeated = sorted(key for key, n in keys.items() if n > 1)
    return LevelResult(
        level=Level.L1,
        name="one_record_per_contrast",
        passed=not repeated,
        message=(
            f"{len(keys)} genotype-environment pairs over {len(records)} records; "
            f"{len(repeated)} repeated"
        ),
        details={"n_pairs": len(keys), "repeated": repeated[:20]},
    )


def _l2_reference_side_carries_no_contrast(records: Sequence[Record]) -> LevelResult:
    """L2: no reference phenotype holds a contrast block or a global fold summary."""
    carrying = [
        {"index": index, "field": field}
        for index, rec in enumerate(records)
        for field in CONTRAST_FIELDS
        if rec["reference"]["phenotype_reference"].get(field) is not None
    ]
    return LevelResult(
        level=Level.L2,
        name="reference_side_carries_no_contrast",
        passed=not carrying,
        message=(
            f"{len(records)} reference phenotypes; {len(carrying)} contrast fields set"
        ),
        details={"n_references": len(records), "carrying": carrying[:20]},
    )


def _l3_reference_shares_measurement_basis(records: Sequence[Record]) -> LevelResult:
    """L3: a reference states its record's measurement type and rate time unit."""
    differing = [
        {"index": index, "field": field}
        for index, rec in enumerate(records)
        for field in BASIS_FIELDS
        if rec["experiment"]["phenotype"].get(field)
        != rec["reference"]["phenotype_reference"].get(field)
    ]
    return LevelResult(
        level=Level.L3,
        name="reference_shares_measurement_basis",
        passed=not differing,
        message=f"{len(records)} record-reference pairs; {len(differing)} differ",
        details={"n_pairs": len(records), "differing": differing[:20]},
    )


def verify_mrna_turnover_dataset(
    records: Sequence[Record],
    *,
    dataset_name: str,
    provenance: Provenance,
    expected_count: int,
) -> VerificationReport:
    """Run the L0-L3 family gate for an mRNA-turnover dataset."""
    from pydantic import TypeAdapter

    from torchcell.datamodels.schema import ExperimentType

    validate: Callable[[Any], object] = TypeAdapter(ExperimentType).validate_python
    report = VerificationReport(dataset_name=dataset_name, provenance=provenance)
    report.add(l0_structural((rec["experiment"] for rec in records), validate))
    report.add(l1_count(len(records), expected_count))
    report.add(_l1_one_record_per_contrast(records))
    report.add(
        l1_provenance_gaps(phenotype for rec in records for _, phenotype in _sides(rec))
    )
    report.add(_l2_reference_side_carries_no_contrast(records))
    report.add(_l3_measurement_type_consistent(records))
    report.add(_l3_reference_shares_measurement_basis(records))
    return report
