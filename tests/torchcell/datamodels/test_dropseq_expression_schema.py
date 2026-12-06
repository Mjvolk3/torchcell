# tests/torchcell/datamodels/test_dropseq_expression_schema.py
# [[tests.torchcell.datamodels.test_dropseq_expression_schema]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datamodels/test_dropseq_expression_schema.py
"""``DropSeqExpressionPhenotype`` and its experiment pair (Urbonaite 2021).

The leaf is the Drop-seq sibling of ``SingleCellExpressionPhenotype``: a direct
``Phenotype`` subclass with its own one-value tag, the shared field names, and none of
the 10x leaf's two value-or-gap fields; its label field is its own. These tests pin each validator's refusal, the
tag, the place of the three classes in the unions and type maps, and that neither leaf
validates as the other.
"""

from __future__ import annotations

import typing
from typing import Any

import pytest
from pydantic import ValidationError

from torchcell.datamodels import schema as s
from torchcell.datamodels.schema import (
    EXPERIMENT_REFERENCE_TYPE_MAP,
    EXPERIMENT_TYPE_MAP,
    CultureEnvironment,
    DropSeqExpressionExperiment,
    DropSeqExpressionExperimentReference,
    DropSeqExpressionPhenotype,
    Phenotype,
    SingleCellExpressionPhenotype,
    StrainReferenceGenome,
)

SHA = "ab" * 32


def _fields(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "dropseq_umi_count": {"YGR192C": 5, "LSR1": 2},
        "total_umis": 7,
        "n_features": 3,
        "feature_universe_sha256": SHA,
        "n_cells": 2,
        "library_cell_counts": {"DMSO": 1, "MPA": 1},
        "cell_barcodes": ["AAAC", "AAAC"],
        "cell_libraries": ["DMSO", "MPA"],
        "cell_total_umis": [4, 3],
    }
    fields.update(overrides)
    return fields


def _phenotype(**overrides: Any) -> DropSeqExpressionPhenotype:
    return DropSeqExpressionPhenotype(**_fields(**overrides))


def test_a_valid_phenotype_sorts_its_counts_and_carries_the_one_tag() -> None:
    phenotype = _phenotype()
    assert list(phenotype.dropseq_umi_count) == ["LSR1", "YGR192C"]
    assert (phenotype.graph_level, phenotype.label_name) == (
        "node",
        "dropseq_umi_count",
    )
    assert phenotype.label_statistic_name is None
    assert phenotype.measurement_type == "dropseq_umi_count"
    assert repr(phenotype) == (
        "DropSeqExpressionPhenotype(features=2, total_umis=7, n_cells=2)"
    )
    assert (
        DropSeqExpressionPhenotype.model_validate(phenotype.model_dump()) == phenotype
    )


def test_the_same_barcode_in_two_libraries_is_two_cells() -> None:
    assert _phenotype().n_cells == 2
    with pytest.raises(ValidationError, match=r"a \(library, barcode\) cell repeats"):
        _phenotype(cell_libraries=["DMSO", "DMSO"], library_cell_counts={"DMSO": 2})


def test_total_umis_may_exceed_the_stored_counts_but_never_fall_below() -> None:
    assert _phenotype(total_umis=9, cell_total_umis=[5, 4]).total_umis == 9
    with pytest.raises(
        ValidationError, match="total_umis 6 is smaller than the stored"
    ):
        _phenotype(total_umis=6, cell_total_umis=[3, 3])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dropseq_umi_count": {}}, "dropseq_umi_count cannot be empty"),
        ({"dropseq_umi_count": [("LSR1", 1)]}, "dropseq_umi_count must be a per-feature dict, got list"),
        ({"dropseq_umi_count": {"LSR1": 0}}, "dropseq_umi_count for LSR1 must be a positive integer"),
        ({"dropseq_umi_count": {"LSR1": True}}, "dropseq_umi_count for LSR1 must be a positive integer"),
        ({"dropseq_umi_count": {"LSR1": 1.5}}, "dropseq_umi_count for LSR1 must be a positive integer"),
        ({"n_features": 1}, "n_features 1 is smaller than the 2 keyed features"),
        ({"feature_universe_sha256": "AB" * 32}, "must be 64 lowercase hex digits"),
        ({"feature_universe_sha256": "ab" * 31}, "must be 64 lowercase hex digits"),
        (
            {"n_cells": 0, "cell_barcodes": [], "cell_libraries": [], "cell_total_umis": []},
            "n_cells must be a positive integer, got 0",
        ),
        (
            {"library_cell_counts": {"DMSO": 1, "MPA": 1, "Guanine": 0}},
            "library_cell_counts holds a non-positive count",
        ),
        ({"cell_barcodes": ["AAAC"]}, "cell_barcodes lists 1 cells for n_cells 2"),
        ({"cell_total_umis": [7]}, "cell_total_umis lists 1 cells for n_cells 2"),
        (
            {"library_cell_counts": {"DMSO": 2}},
            "library_cell_counts is not the count of cell_libraries",
        ),
        ({"cell_total_umis": [8, -1]}, "cell_total_umis holds a negative or boolean"),
        ({"cell_total_umis": [4, 4]}, "cell_total_umis sums to 8, not total_umis 7"),
        ({"measurement_type": "scrnaseq_umi_count"}, "dropseq_umi_count"),
    ],
)  # fmt: skip
def test_the_leaf_refuses_an_inconsistent_phenotype(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _phenotype(**overrides)


def test_the_leaf_is_a_sibling_of_the_10x_leaf_not_a_subclass() -> None:
    assert DropSeqExpressionPhenotype.__mro__[1] is Phenotype
    assert not issubclass(DropSeqExpressionPhenotype, SingleCellExpressionPhenotype)
    assert not issubclass(SingleCellExpressionPhenotype, DropSeqExpressionPhenotype)
    dropseq = set(DropSeqExpressionPhenotype.model_fields)
    tenx = set(SingleCellExpressionPhenotype.model_fields)
    assert tenx - dropseq == {
        "umi_count",
        "marker_umi_count",
        "cell_cycle_stage_counts",
    }
    assert dropseq - tenx == {"dropseq_umi_count"}
    assert typing.get_args(
        DropSeqExpressionPhenotype.model_fields["measurement_type"].annotation
    ) == ("dropseq_umi_count",)
    with pytest.raises(ValidationError):
        SingleCellExpressionPhenotype.model_validate(_phenotype().model_dump())
    with pytest.raises(ValidationError):
        SingleCellExpressionPhenotype.model_validate(
            {
                **_fields(),
                "marker_umi_count": {},
                "cell_cycle_stage_counts": {"G1": 2},
                "measurement_type": "dropseq_umi_count",
            }
        )


def test_the_three_classes_are_registered_in_the_unions_and_type_maps() -> None:
    assert DropSeqExpressionPhenotype in typing.get_args(s.PhenotypeType)
    assert DropSeqExpressionExperiment in typing.get_args(s.ExperimentType)
    assert DropSeqExpressionExperimentReference in typing.get_args(
        s.ExperimentReferenceType
    )
    assert EXPERIMENT_TYPE_MAP["dropseq_expression"] is DropSeqExpressionExperiment
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["dropseq_expression"]
        is DropSeqExpressionExperimentReference
    )
    assert (
        DropSeqExpressionExperiment.model_fields["experiment_type"].default
        == DropSeqExpressionExperimentReference.model_fields[
            "experiment_reference_type"
        ].default
        == "dropseq_expression"
    )


def test_the_pair_narrows_the_culture_the_background_and_the_phenotype() -> None:
    experiment = DropSeqExpressionExperiment.model_fields
    reference = DropSeqExpressionExperimentReference.model_fields
    assert experiment["phenotype"].annotation is DropSeqExpressionPhenotype
    assert experiment["environment"].annotation is CultureEnvironment
    assert experiment["genotype"].annotation is s.Genotype
    assert reference["phenotype_reference"].annotation is DropSeqExpressionPhenotype
    assert reference["environment_reference"].annotation is CultureEnvironment
    assert reference["genome_reference"].annotation is StrainReferenceGenome
