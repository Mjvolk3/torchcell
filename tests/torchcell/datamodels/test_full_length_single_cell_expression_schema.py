# tests/torchcell/datamodels/test_full_length_single_cell_expression_schema.py
# [[tests.torchcell.datamodels.test_full_length_single_cell_expression_schema]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datamodels/test_full_length_single_cell_expression_schema.py
"""``FullLengthSingleCellExpressionPhenotype`` and its experiment pair (#1294).

The leaf holds normalized read counts of full-length single-cell RNA-seq (Gasch 2017,
Fluidigm C1): every gene feature keyed with zeros included, spike-ins apart from the
genes, and the released names of the cells the values are summed over.
"""

from __future__ import annotations

import typing
from typing import Any

import pytest
from pydantic import ValidationError

from torchcell.datamodels import schema as s
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason


def _kwargs(**update: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        normalized_read_count={"YFL014W": 1545.08, "YAL001C": 0, "Q0045": 0.0},
        spike_in_normalized_read_count={"ERCC-00003": 0, "ERCC-00002": 2808.85},
        n_cells=1,
        cell_ids=["BY4741_Stressed_1784042160_C50_BY1"],
        normalization="scnorm",
    )
    base.update(update)
    return base


def test_the_leaf_keeps_zeros_sorts_its_keys_and_carries_one_tag() -> None:
    phenotype = s.FullLengthSingleCellExpressionPhenotype(**_kwargs())
    assert list(phenotype.normalized_read_count.items()) == [
        ("Q0045", 0.0),
        ("YAL001C", 0.0),
        ("YFL014W", 1545.08),
    ]
    assert list((phenotype.spike_in_normalized_read_count or {}).items()) == [
        ("ERCC-00002", 2808.85),
        ("ERCC-00003", 0.0),
    ]
    assert (phenotype.graph_level, phenotype.label_name) == (
        "node",
        "normalized_read_count",
    )
    assert phenotype.label_statistic_name is None
    assert phenotype.normalization is s.ReadCountNormalization.scnorm
    assert phenotype.measurement_type == "full_length_scrnaseq_normalized_read_count"
    assert phenotype["n_cells"] == 1
    dumped = phenotype.model_dump()
    assert s.FullLengthSingleCellExpressionPhenotype.model_validate(dumped) == phenotype
    assert [m.value for m in s.ReadCountNormalization] == ["scnorm"]


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"normalized_read_count": {}}, "normalized_read_count cannot be empty"),
        ({"normalized_read_count": [1.0]}, "must be a per-feature dict, got list"),
        (
            {"normalized_read_count": {"YAL001C": -0.5}},
            "normalized read count for YAL001C must be a finite non-negative number",
        ),
        (
            {"normalized_read_count": {"YAL001C": float("nan")}},
            "normalized read count for YAL001C must be a finite non-negative number",
        ),
        (
            {"normalized_read_count": {"YAL001C": True}},
            "normalized read count for YAL001C must be a finite non-negative number",
        ),
        (
            {"spike_in_normalized_read_count": {"ERCC-00002": float("inf")}},
            "normalized read count for ERCC-00002 must be a finite non-negative",
        ),
        (
            {"spike_in_normalized_read_count": {"YAL001C": 1.0}},
            "a feature is keyed as both a gene and a spike-in",
        ),
        ({"n_cells": 0, "cell_ids": []}, "n_cells must be a positive integer, got 0"),
        ({"n_cells": 2}, "cell_ids lists 1 cells for n_cells 2"),
        ({"n_cells": 2, "cell_ids": ["a", "a"]}, "a cell id repeats"),
        ({"cell_ids": [" "]}, "a cell id is empty"),
        ({"normalization": "tpm"}, "Input should be 'scnorm'"),
        (
            {"measurement_type": "scrnaseq_umi_count"},
            "Input should be 'full_length_scrnaseq_normalized_read_count'",
        ),
    ],
)
def test_the_leaf_refuses(update: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        s.FullLengthSingleCellExpressionPhenotype(**_kwargs(**update))


def test_absent_spike_ins_are_a_typed_gap_never_a_silent_none() -> None:
    with pytest.raises(
        ValidationError,
        match="spike_in_normalized_read_count is unset and carries no ProvenanceGap",
    ):
        s.FullLengthSingleCellExpressionPhenotype(
            **_kwargs(spike_in_normalized_read_count=None)
        )
    gapped = s.FullLengthSingleCellExpressionPhenotype(
        **_kwargs(
            spike_in_normalized_read_count=None,
            provenance_gaps=[
                ProvenanceGap(
                    field="spike_in_normalized_read_count",
                    reason=ProvenanceGapReason.not_reported_by_primary,
                )
            ],
        )
    )
    assert gapped.spike_in_normalized_read_count is None
    assert gapped.gapped_fields() == {"spike_in_normalized_read_count"}


def test_a_pool_sums_over_several_named_cells() -> None:
    pooled = s.FullLengthSingleCellExpressionPhenotype(
        **_kwargs(n_cells=2, cell_ids=["cell_1", "cell_2"])
    )
    assert (pooled.n_cells, pooled.cell_ids) == (2, ["cell_1", "cell_2"])


def test_the_family_is_registered_in_every_union_and_map() -> None:
    assert s.FullLengthSingleCellExpressionPhenotype in typing.get_args(s.PhenotypeType)
    assert s.FullLengthSingleCellExpressionExperiment in typing.get_args(
        s.ExperimentType
    )
    assert s.FullLengthSingleCellExpressionExperimentReference in typing.get_args(
        s.ExperimentReferenceType
    )
    tag = "full_length_single_cell_expression"
    assert s.EXPERIMENT_TYPE_MAP[tag] is s.FullLengthSingleCellExpressionExperiment
    assert (
        s.EXPERIMENT_REFERENCE_TYPE_MAP[tag]
        is s.FullLengthSingleCellExpressionExperimentReference
    )
    experiment = s.FullLengthSingleCellExpressionExperiment.model_fields
    reference = s.FullLengthSingleCellExpressionExperimentReference.model_fields
    assert experiment["experiment_type"].default == tag
    assert reference["experiment_reference_type"].default == tag
    assert experiment["environment"].annotation is s.CultureEnvironment
    assert experiment["phenotype"].annotation is (
        s.FullLengthSingleCellExpressionPhenotype
    )
    assert reference["genome_reference"].annotation is s.StrainReferenceGenome
    assert reference["environment_reference"].annotation is s.CultureEnvironment
    assert reference["phenotype_reference"].annotation is (
        s.FullLengthSingleCellExpressionPhenotype
    )
    # the UMI leaf and this leaf never validate as each other
    assert not issubclass(
        s.FullLengthSingleCellExpressionPhenotype, s.SingleCellExpressionPhenotype
    )
