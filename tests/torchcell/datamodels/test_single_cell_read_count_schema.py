# tests/torchcell/datamodels/test_single_cell_read_count_schema
# [[tests.torchcell.datamodels.test_single_cell_read_count_schema]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datamodels/test_single_cell_read_count_schema
"""``SingleCellReadCountPhenotype``: what the leaf stores and what it refuses."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    SingleCellExpressionPhenotype,
    SingleCellReadCountExperiment,
    SingleCellReadCountExperimentReference,
    SingleCellReadCountPhenotype,
)
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason


def _gap(field: str) -> ProvenanceGap:
    return ProvenanceGap(
        field=field, reason=ProvenanceGapReason.not_released_by_primary
    )


def _cell(**update: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "read_count": {"YAL003W": 124, "YAL001C": 0},
        "log2_normalized_count": {"YAL003W": 6.658364636},
        "n_cells": 1,
        "total_reads": 456915,
        "spike_in_reads": 199134,
        "n_genes_detected": 2089,
        "replicate_id": "A1",
    }
    fields.update(update)
    return fields


def test_a_cell_keeps_zeros_sorted_keys_and_its_released_totals() -> None:
    phenotype = SingleCellReadCountPhenotype(**_cell())
    assert list(phenotype.read_count.items()) == [("YAL001C", 0), ("YAL003W", 124)]
    assert phenotype.log2_normalized_count == {"YAL003W": 6.658364636}
    assert phenotype.measurement_type == "scrnaseq_read_count"
    assert phenotype.label_name == "read_count"
    assert repr(phenotype) == (
        "SingleCellReadCountPhenotype(features=2, n_cells=1, replicate_id='A1')"
    )
    restored = SingleCellReadCountPhenotype.model_validate(phenotype.model_dump())
    assert restored == phenotype


def test_an_aggregate_gaps_what_only_a_cell_has() -> None:
    phenotype = SingleCellReadCountPhenotype(
        **_cell(
            log2_normalized_count=None,
            n_genes_detected=None,
            n_cells=37,
            replicate_id=None,
            provenance_gaps=[_gap("log2_normalized_count"), _gap("n_genes_detected")],
        )
    )
    assert phenotype.n_cells == 37
    assert phenotype.gapped_fields() == {"log2_normalized_count", "n_genes_detected"}


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"read_count": [1, 2]}, "read_count must be a per-gene dict, got list"),
        ({"read_count": {}}, "read_count cannot be empty"),
        ({"read_count": {"YAL003W": -1}}, "must be a non-negative integer, got -1"),
        ({"read_count": {"YAL003W": 1.5}}, "must be a non-negative integer, got 1.5"),
        ({"read_count": {"YAL003W": True}}, "must be a non-negative integer, got True"),
        (
            {"log2_normalized_count": [1.0]},
            "log2_normalized_count must be a per-gene dict, got list",
        ),
        ({"log2_normalized_count": {}}, "log2_normalized_count cannot be empty"),
        (
            {"log2_normalized_count": {"YAL003W": float("nan")}},
            "log2_normalized_count for YAL003W must be finite",
        ),
        (
            {"log2_normalized_count": {"YZZ999W": 1.0}},
            "keys \\['YZZ999W'\\] are not read_count features",
        ),
        ({"n_cells": 0}, "n_cells must be a positive integer, got 0"),
        ({"n_cells": 2}, "an aggregate over 2 cells carries None"),
        ({"log2_normalized_count": None}, "log2_normalized_count"),
        ({"total_reads": None}, "total_reads"),
        ({"spike_in_reads": None}, "spike_in_reads"),
        ({"n_genes_detected": None}, "n_genes_detected"),
        ({"n_genes_detected": -1}, "n_genes_detected must be a non-negative integer"),
        ({"spike_in_reads": 456916}, "spike_in_reads 456916 exceeds total_reads"),
        ({"measurement_type": "scrnaseq_umi_count"}, "scrnaseq_read_count"),
    ],
)
def test_the_leaf_refuses(update: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        SingleCellReadCountPhenotype(**_cell(**update))


def test_the_pair_is_registered_and_is_not_the_umi_leaf() -> None:
    assert (
        EXPERIMENT_TYPE_MAP["single_cell_read_count"] is SingleCellReadCountExperiment
    )
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["single_cell_read_count"]
        is SingleCellReadCountExperimentReference
    )
    assert not issubclass(SingleCellReadCountPhenotype, SingleCellExpressionPhenotype)
    fields = SingleCellReadCountExperiment.model_fields
    assert fields["phenotype"].annotation is SingleCellReadCountPhenotype
    assert fields["experiment_type"].default == "single_cell_read_count"
