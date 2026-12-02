# tests/torchcell/verification/test_expression_ratio.py
# [[tests.torchcell.verification.test_expression_ratio]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/verification/test_expression_ratio.py
"""``torchcell.verification.expression_ratio``: the ratio-only microarray family gate.

Records are built from the schema through the Airoldi 2016 loader's own constructors
(the family's first member) and dumped the way a store holds them.
"""

from __future__ import annotations

from typing import Any

import torchcell.datasets.scerevisiae.airoldi2016 as a
from torchcell.datamodels.schema import (
    Genotype,
    MicroarrayExpressionRatioExperiment,
    MicroarrayExpressionRatioExperimentReference,
)
from torchcell.verification.expression_ratio import (
    column_key,
    l2_released_ratio_fidelity,
    verify_expression_ratio_dataset,
)
from torchcell.verification.report import Level, Provenance

PROVENANCE = Provenance(source_uri="synthetic")
PLATFORM = a.Platform(
    accession="GPL7293",
    title="synthetic",
    header=("ID",),
    rows=(("P1",), ("P2",), ("P3",)),
)
COLUMNS: list[dict[str, float]] = [
    {"P1": -0.31, "P2": 0.03, "P3": 0.57},
    {"P1": 1.57, "P2": 1.81, "P3": 1.82},
    {"P1": 1.57, "P2": 1.81, "P3": 1.82},
]


def _record(values: dict[str, float]) -> dict[str, Any]:
    sample = a.MatrixSample(
        gsm="GSM1",
        title="Proline D=0.06",
        platform="GPL7293",
        characteristics_ch1=("nutrient limitation or pulse: Proline",),
        source_name_ch2=a.Q_GEO_REFERENCE_SOURCE,
        characteristics_ch2=("nutrient limitation: ammonium",),
        values=values,
    )
    experiment = MicroarrayExpressionRatioExperiment(
        dataset_name="synthetic",
        genotype=Genotype(perturbations=[]),
        environment=a.environment(a.parse_title(sample.title)),
        phenotype=a.phenotype(sample, PLATFORM),
    )
    reference = MicroarrayExpressionRatioExperimentReference(
        dataset_name="synthetic",
        genome_reference=a.genome_reference(),
        environment_reference=a.reference_environment(sample),
        phenotype_reference=a.phenotype(sample, PLATFORM, reference=True),
    )
    return {
        "experiment": experiment.model_dump(),
        "reference": reference.model_dump(),
        "publication": a.publication().model_dump(),
    }


def _records() -> list[dict[str, Any]]:
    return [_record(column) for column in COLUMNS]


def _by_name(report: Any) -> dict[str, Any]:
    return {result.name: result for result in report.results}


def test_column_key_is_order_free_and_exact() -> None:
    assert column_key({"b": 1, "a": 0.5}) == (("a", 0.5), ("b", 1.0))
    assert column_key({"a": 0.5, "b": 1.0}) == column_key({"b": 1.0, "a": 0.5})
    assert column_key({"a": 0.5}) != column_key({"a": 0.5000001})


def test_a_store_as_released_passes_every_family_rule() -> None:
    report = verify_expression_ratio_dataset(
        _records(), dataset_name="synthetic", provenance=PROVENANCE, expected_count=3
    )
    results = _by_name(report)
    assert list(results) == [
        "structural",
        "count",
        "ratio_finite",
        "reference_keys_match_experiment",
        "reference_ratio_zero",
    ]
    assert report.passed
    assert results["reference_keys_match_experiment"].level == Level.L2
    assert results["reference_keys_match_experiment"].details == {
        "n_records": 3,
        "bad_indices": [],
    }
    assert results["reference_ratio_zero"].level == Level.L3
    assert "all 9 values" in results["reference_ratio_zero"].message


def test_each_family_rule_fails_on_its_own_defect() -> None:
    short = verify_expression_ratio_dataset(
        _records(), dataset_name="synthetic", provenance=PROVENANCE, expected_count=4
    )
    assert not _by_name(short)["count"].passed

    records = _records()
    records[1]["reference"]["phenotype_reference"]["expression_log2_ratio"]["P2"] = 0.25
    del records[2]["reference"]["phenotype_reference"]["expression_log2_ratio"]["P3"]
    records[0]["experiment"]["phenotype"]["expression_log2_ratio"]["P1"] = float("nan")
    results = _by_name(
        verify_expression_ratio_dataset(
            records, dataset_name="synthetic", provenance=PROVENANCE, expected_count=3
        )
    )
    assert not results["ratio_finite"].passed
    assert not results["reference_keys_match_experiment"].passed
    assert results["reference_keys_match_experiment"].details["bad_indices"] == [2]
    assert "1/3 references" in results["reference_keys_match_experiment"].message
    assert not results["reference_ratio_zero"].passed
    assert "0.25" in results["reference_ratio_zero"].message


def test_released_fidelity_counts_every_array_once() -> None:
    records = _records()
    exact = l2_released_ratio_fidelity(records, COLUMNS)
    assert exact.passed and exact.level == Level.L2
    assert exact.name == "released_ratio_fidelity"
    assert exact.details == {
        "n_released_arrays": 3,
        "n_released_values": 9,
        "n_stored_records": 3,
        "released_not_stored": 0,
        "stored_not_released": 0,
    }
    # reversed store order is the same multiset
    assert l2_released_ratio_fidelity(records[::-1], COLUMNS).passed

    # one of the two identical arrays missing from the store
    collapsed = l2_released_ratio_fidelity(records[:2], COLUMNS)
    assert not collapsed.passed
    assert (
        collapsed.details["released_not_stored"],
        collapsed.details["stored_not_released"],
    ) == (1, 0)

    # one value off by the last digit, one identifier renamed
    records[0]["experiment"]["phenotype"]["expression_log2_ratio"]["P1"] = -0.3100001
    values = records[1]["experiment"]["phenotype"]["expression_log2_ratio"]
    values["P9"] = values.pop("P3")
    drifted = l2_released_ratio_fidelity(records, COLUMNS)
    assert not drifted.passed
    assert (
        drifted.details["released_not_stored"],
        drifted.details["stored_not_released"],
    ) == (2, 2)
    assert "2 released arrays are not stored as released" in drifted.message
