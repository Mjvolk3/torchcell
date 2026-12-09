# tests/torchcell/datamodels/test_splitseq_expression_schema
# [[tests.torchcell.datamodels.test_splitseq_expression_schema]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/datamodels/test_splitseq_expression_schema
"""The SPLiT-seq leaf (#1339): fractional UMI counts keyed by barcode combination.

``SplitSeqExpressionPhenotype`` is the sibling of the two droplet UMI leaves for
split-pool combinatorial barcoding. The tests pin what makes it a separate leaf (float
counts, barcode combinations rather than cells, the round-1 primer read-out) and every
consistency rule its validator states.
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
    DropSeqExpressionPhenotype,
    Phenotype,
    SingleCellExpressionPhenotype,
    SplitSeqExpressionExperiment,
    SplitSeqExpressionExperimentReference,
    SplitSeqExpressionPhenotype,
    StrainReferenceGenome,
)

SHA = "ab" * 32


def _fields(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "splitseq_umi_count": {"YGR192C": 5.0, "RDN25-1": 0.25, "RDN25-2": 0.25},
        "total_umis": 5.5,
        "n_features": 4,
        "feature_universe_sha256": SHA,
        "n_barcodes": 2,
        "library_barcode_counts": {"exp3s1": 1, "exp3s2": 1},
        "barcodes": ["AAAC_CCCA_GGGT", "AAAC_CCCA_GGGT"],
        "barcode_libraries": ["exp3s1", "exp3s2"],
        "barcode_total_umis": [5.0, 0.5],
        "round1_primer_wells": ["A1", "E1"],
        "round1_primer_types": ["dt(15)VN", "random hexamer"],
        "rt_wells": ["A1", "A1"],
    }
    fields.update(overrides)
    return fields


def _phenotype(**overrides: Any) -> SplitSeqExpressionPhenotype:
    return SplitSeqExpressionPhenotype(**_fields(**overrides))


def test_a_valid_phenotype_sorts_its_counts_and_carries_the_one_tag() -> None:
    phenotype = _phenotype()
    assert list(phenotype.splitseq_umi_count) == ["RDN25-1", "RDN25-2", "YGR192C"]
    assert phenotype.splitseq_umi_count["RDN25-1"] == 0.25
    assert (phenotype.graph_level, phenotype.label_name) == (
        "node",
        "splitseq_umi_count",
    )
    assert phenotype.label_statistic_name is None
    assert phenotype.measurement_type == "splitseq_umi_count"
    assert repr(phenotype) == (
        "SplitSeqExpressionPhenotype(features=3, total_umis=5.5, n_barcodes=2)"
    )
    again = SplitSeqExpressionPhenotype.model_validate(phenotype.model_dump())
    assert again == phenotype


def test_the_same_barcode_in_two_sublibraries_is_two_combinations() -> None:
    assert _phenotype().n_barcodes == 2
    with pytest.raises(ValidationError, match="combination repeats"):
        _phenotype(
            barcode_libraries=["exp3s1", "exp3s1"], library_barcode_counts={"exp3s1": 2}
        )


_LISTS = (
    "barcodes",
    "barcode_libraries",
    "barcode_total_umis",
    "round1_primer_wells",
    "round1_primer_types",
    "rt_wells",
)


def test_a_pool_may_leave_its_combinations_unlisted_and_a_single_one_may_not() -> None:
    assert s.SPLITSEQ_PER_BARCODE_FIELDS == _LISTS
    unlisted = dict.fromkeys(_LISTS)
    pool = _phenotype(**unlisted)
    assert (pool.n_barcodes, pool.barcodes, pool.rt_wells) == (2, None, None)
    assert pool.library_barcode_counts == {"exp3s1": 1, "exp3s2": 1}
    assert pool.provenance_gaps == []
    assert SplitSeqExpressionPhenotype.model_validate(pool.model_dump()) == pool
    with pytest.raises(ValidationError, match="given together or not at all"):
        _phenotype(rt_wells=None)
    with pytest.raises(ValidationError, match="given together or not at all"):
        _phenotype(**{**unlisted, "barcodes": ["AAAC_CCCA_GGGT", "AAAC_CCCA_GGGA"]})
    with pytest.raises(ValidationError, match="a single barcode combination lists"):
        _phenotype(**unlisted, n_barcodes=1, library_barcode_counts={"exp3s1": 1})
    with pytest.raises(ValidationError, match="sums to 2, not n_barcodes 3"):
        _phenotype(**unlisted, n_barcodes=3)
    one = _phenotype(
        n_barcodes=1,
        library_barcode_counts={"exp3s1": 1},
        barcodes=["AAAC_CCCA_GGGT"],
        barcode_libraries=["exp3s1"],
        barcode_total_umis=[5.5],
        round1_primer_wells=["A1"],
        round1_primer_types=["dt(15)VN"],
        rt_wells=["A1"],
    )
    assert one.barcodes == ["AAAC_CCCA_GGGT"]


def test_totals_are_floats_compared_within_the_printed_precision() -> None:
    assert s.SPLITSEQ_TOTAL_TOLERANCE == 1e-6
    drifted = _phenotype(total_umis=5.5000000001, barcode_total_umis=[5.0, 0.5])
    assert drifted.total_umis == 5.5000000001
    above = _phenotype(total_umis=9.0, barcode_total_umis=[8.0, 1.0])
    assert above.total_umis == 9.0
    with pytest.raises(ValidationError, match="smaller than the stored counts"):
        _phenotype(total_umis=5.4, barcode_total_umis=[5.0, 0.4])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"splitseq_umi_count": [1.0]}, "must be a per-feature dict, got list"),
        ({"splitseq_umi_count": {}}, "cannot be empty"),
        ({"splitseq_umi_count": {"A": 0.0}}, "must be a positive finite number"),
        ({"splitseq_umi_count": {"A": -1.0}}, "must be a positive finite number"),
        ({"splitseq_umi_count": {"A": True}}, "must be a positive finite number"),
        ({"splitseq_umi_count": {"A": "2"}}, "must be a positive finite number"),
        (
            {"splitseq_umi_count": {"A": float("inf")}},
            "must be a positive finite number",
        ),
        (
            {"splitseq_umi_count": {"A": float("nan")}},
            "must be a positive finite number",
        ),
        ({"n_barcodes": 0}, "n_barcodes must be a positive integer"),
        ({"n_features": 2}, "n_features 2 is smaller than the 3 keyed features"),
        ({"feature_universe_sha256": "AB" * 32}, "64 lowercase hex digits"),
        (
            {"library_barcode_counts": {"exp3s1": 2, "exp3s2": 0}},
            "holds a non-positive count",
        ),
        ({"barcodes": ["AAAC_CCCA_GGGT"]}, "barcodes lists 1 barcode combinations"),
        ({"rt_wells": ["A1"]}, "rt_wells lists 1 barcode combinations"),
        (
            {"round1_primer_types": ["dt(15)VN"]},
            "round1_primer_types lists 1 barcode combinations",
        ),
        (
            {"library_barcode_counts": {"exp3s1": 2}},
            "is not the count of barcode_libraries",
        ),
        ({"barcode_total_umis": [6.0, -0.5]}, "negative or non-finite total"),
        ({"barcode_total_umis": [5.0, float("nan")]}, "negative or non-finite total"),
        ({"barcode_total_umis": [5.0, 0.25]}, "sums to 5.25, not total_umis 5.5"),
        ({"measurement_type": "dropseq_umi_count"}, "splitseq_umi_count"),
    ],
)
def test_the_leaf_refuses_an_inconsistent_phenotype(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _phenotype(**overrides)


def test_the_leaf_is_a_sibling_of_the_droplet_leaves_not_a_subclass() -> None:
    assert SplitSeqExpressionPhenotype.__mro__[1] is Phenotype
    for droplet in (SingleCellExpressionPhenotype, DropSeqExpressionPhenotype):
        assert not issubclass(SplitSeqExpressionPhenotype, droplet)
        assert not issubclass(droplet, SplitSeqExpressionPhenotype)
    fields = SplitSeqExpressionPhenotype.model_fields
    assert fields["splitseq_umi_count"].annotation == dict[str, float]
    assert (
        DropSeqExpressionPhenotype.model_fields["dropseq_umi_count"].annotation
        == (dict[str, int])
    )
    shared = set(fields) & set(DropSeqExpressionPhenotype.model_fields)
    assert {"total_umis", "n_features", "feature_universe_sha256"} <= shared
    assert set(fields) - set(DropSeqExpressionPhenotype.model_fields) == {
        "splitseq_umi_count",
        "n_barcodes",
        "library_barcode_counts",
        "barcodes",
        "barcode_libraries",
        "barcode_total_umis",
        "round1_primer_wells",
        "round1_primer_types",
        "rt_wells",
    }
    assert typing.get_args(fields["measurement_type"].annotation) == (
        "splitseq_umi_count",
    )
    with pytest.raises(ValidationError):
        DropSeqExpressionPhenotype.model_validate(_phenotype().model_dump())


def test_the_three_classes_are_registered_in_the_unions_and_type_maps() -> None:
    assert SplitSeqExpressionPhenotype in typing.get_args(s.PhenotypeType)
    assert SplitSeqExpressionExperiment in typing.get_args(s.ExperimentType)
    assert SplitSeqExpressionExperimentReference in typing.get_args(
        s.ExperimentReferenceType
    )
    assert EXPERIMENT_TYPE_MAP["splitseq_expression"] is SplitSeqExpressionExperiment
    assert (
        EXPERIMENT_REFERENCE_TYPE_MAP["splitseq_expression"]
        is SplitSeqExpressionExperimentReference
    )
    assert (
        SplitSeqExpressionExperiment.model_fields["experiment_type"].default
        == SplitSeqExpressionExperimentReference.model_fields[
            "experiment_reference_type"
        ].default
        == "splitseq_expression"
    )


def test_the_pair_narrows_the_culture_the_background_and_the_phenotype() -> None:
    experiment = SplitSeqExpressionExperiment.model_fields
    reference = SplitSeqExpressionExperimentReference.model_fields
    assert experiment["environment"].annotation is CultureEnvironment
    assert experiment["phenotype"].annotation is SplitSeqExpressionPhenotype
    assert reference["genome_reference"].annotation is StrainReferenceGenome
    assert reference["environment_reference"].annotation is CultureEnvironment
    assert reference["phenotype_reference"].annotation is SplitSeqExpressionPhenotype
