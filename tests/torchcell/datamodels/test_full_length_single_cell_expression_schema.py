# tests/torchcell/datamodels/test_full_length_single_cell_expression_schema.py
# [[tests.torchcell.datamodels.test_full_length_single_cell_expression_schema]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datamodels/test_full_length_single_cell_expression_schema.py
"""``FullLengthSingleCellExpressionPhenotype`` and its experiment pair (#1294).

The one leaf of full-length, plate-based single-cell RNA-seq (owner ruling of
2026-12-07; Gasch 2017, Fluidigm C1, is its first release): raw integer read counts
and normalized values, each a value or a typed gap and at least one a value, one
normalization enum, every feature keyed with zeros included, spike-ins apart from the
genes, and the released names of the cells the values are taken over.
"""

from __future__ import annotations

import typing
from typing import Any

import pytest
from pydantic import ValidationError

from torchcell.datamodels import schema as s
from torchcell.verification.sourced import ProvenanceGap, ProvenanceGapReason


def _gap(field: str) -> ProvenanceGap:
    return ProvenanceGap(
        field=field, reason=ProvenanceGapReason.not_released_by_primary
    )


def _kwargs(**update: Any) -> dict[str, Any]:
    """A Gasch-shaped phenotype: normalized values, the raw counts a typed gap."""
    base: dict[str, Any] = dict(
        read_count=None,
        provenance_gaps=[_gap("read_count")],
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
    assert list((phenotype.normalized_read_count or {}).items()) == [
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
    assert phenotype.measurement_type == "full_length_scrnaseq_read_count"
    assert phenotype.read_count is None
    assert phenotype.gapped_fields() == {"read_count"}
    assert (
        phenotype.total_reads,
        phenotype.spike_in_reads,
        phenotype.n_genes_detected,
    ) == (None, None, None)
    assert repr(phenotype) == (
        "FullLengthSingleCellExpressionPhenotype(genes=3, n_cells=1, "
        "normalization=scnorm)"
    )
    assert phenotype["n_cells"] == 1
    dumped = phenotype.model_dump()
    assert s.FullLengthSingleCellExpressionPhenotype.model_validate(dumped) == phenotype
    assert [m.value for m in s.ReadCountNormalization] == [
        "none",
        "scnorm",
        "deseq2_median_ratio_size_factor",
        "deseq2_median_ratio_size_factor_log2p1",
    ]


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
        ({"normalization": "tpm"}, "Input should be 'none', 'scnorm'"),
        (
            {"measurement_type": "scrnaseq_umi_count"},
            "Input should be 'full_length_scrnaseq_read_count'",
        ),
        (
            {"normalization": "none"},
            "normalization is 'none' but normalized_read_count is stored",
        ),
        ({"label_name": "read_count"}, "label_name names read_count, which is a gap"),
        ({"label_name": "n_cells"}, "label_name 'n_cells' is neither read_count nor"),
        ({"total_reads": -1}, "total_reads must be non-negative, got -1"),
        ({"n_genes_detected": -2}, "n_genes_detected must be non-negative, got -2"),
        (
            {"read_count": {"YAL001C": 3}},
            "field 'read_count' has a ProvenanceGap but is not None",
        ),
        ({"provenance_gaps": []}, "read_count is unset and carries no ProvenanceGap"),
    ],
)
def test_the_leaf_refuses(update: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        s.FullLengthSingleCellExpressionPhenotype(**_kwargs(**update))


def _raw_kwargs(**update: Any) -> dict[str, Any]:
    """A raw-count phenotype (the Smart-seq2 shape): integers, statistics, no gap."""
    base: dict[str, Any] = dict(
        label_name="read_count",
        read_count={"YFL014W": 12, "YAL001C": 0, "ERCC-00002": 7},
        normalized_read_count={"YFL014W": 3.7, "YAL001C": 0.0},
        normalization="deseq2_median_ratio_size_factor_log2p1",
        n_cells=1,
        cell_ids=["cell_A1"],
        total_reads=19,
        spike_in_reads=7,
        n_genes_detected=1,
    )
    base.update(update)
    return base


def test_the_leaf_holds_raw_counts_and_normalized_values_together() -> None:
    phenotype = s.FullLengthSingleCellExpressionPhenotype(**_raw_kwargs())
    assert list((phenotype.read_count or {}).items()) == [
        ("ERCC-00002", 7),
        ("YAL001C", 0),
        ("YFL014W", 12),
    ]
    assert phenotype.normalized_read_count == {"YAL001C": 0.0, "YFL014W": 3.7}
    assert phenotype.normalization is (
        s.ReadCountNormalization.deseq2_median_ratio_size_factor_log2p1
    )
    assert phenotype.spike_in_normalized_read_count is None
    assert (
        phenotype.total_reads,
        phenotype.spike_in_reads,
        phenotype.n_genes_detected,
    ) == (19, 7, 1)
    assert phenotype.gapped_fields() == set()


def test_raw_counts_alone_carry_normalization_none_and_a_gap() -> None:
    raw_only = s.FullLengthSingleCellExpressionPhenotype(
        **_raw_kwargs(
            normalized_read_count=None,
            normalization="none",
            provenance_gaps=[_gap("normalized_read_count")],
        )
    )
    assert raw_only.normalized_read_count is None
    assert raw_only.normalization is s.ReadCountNormalization.none
    assert repr(raw_only) == (
        "FullLengthSingleCellExpressionPhenotype(genes=3, n_cells=1, "
        "normalization=none)"
    )


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"read_count": {"YAL001C": 1.5}}, "must be a non-negative integer, got 1.5"),
        ({"read_count": {"YAL001C": -1}}, "must be a non-negative integer, got -1"),
        ({"read_count": {"YAL001C": True}}, "must be a non-negative integer"),
        ({"read_count": [1]}, "read_count must be a per-feature dict, got list"),
        ({"read_count": {}}, "read_count cannot be empty"),
        (
            {"normalized_read_count": None},
            "normalized_read_count is unset and carries no ProvenanceGap",
        ),
        (
            {
                "normalized_read_count": None,
                "provenance_gaps": [_gap("normalized_read_count")],
            },
            "normalization is 'deseq2_median_ratio_size_factor_log2p1' but "
            "normalized_read_count is absent",
        ),
        (
            {
                "read_count": None,
                "normalized_read_count": None,
                "normalization": "none",
                "provenance_gaps": [_gap("read_count"), _gap("normalized_read_count")],
            },
            "read_count and normalized_read_count are both gaps",
        ),
        (
            {"spike_in_normalized_read_count": {"ERCC-00002": 1.0}},
            "a feature is keyed as both a gene and a spike-in",
        ),
        ({"spike_in_reads": -3}, "spike_in_reads must be non-negative, got -3"),
    ],
)
def test_the_raw_count_side_refuses(update: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        s.FullLengthSingleCellExpressionPhenotype(**_raw_kwargs(**update))


def test_absent_spike_ins_are_a_plain_none() -> None:
    bare = s.FullLengthSingleCellExpressionPhenotype(
        **_kwargs(spike_in_normalized_read_count=None)
    )
    assert bare.spike_in_normalized_read_count is None
    assert bare.gapped_fields() == {"read_count"}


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
