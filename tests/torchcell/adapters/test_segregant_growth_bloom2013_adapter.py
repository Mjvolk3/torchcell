# tests/torchcell/adapters/test_segregant_growth_bloom2013_adapter.py
"""Bloom 2013 adapter: the conf it serves and the nodes one replicate record gives."""

from __future__ import annotations

import hashlib
import json

import pytest

import torchcell.adapters.segregant_growth_bloom2013_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.segregant_growth_bloom2013_adapter import (
    SegregantGrowthBloom2013Adapter,
)
from torchcell.datamodels.schema import (
    ArtifactRef,
    AssayType,
    EnvironmentResponsePhenotype,
    HaplotypeBlock,
    MeasurementType,
    SampleUnit,
    SegregantGenotype,
    SegregantParent,
)
from torchcell.datasets.scerevisiae import bloom2013
from torchcell.datasets.scerevisiae.bloom2013 import SegregantGrowthBloom2013Dataset


def _genotype() -> SegregantGenotype:
    by = SegregantParent(
        name="BY",
        peter_strain_id=None,
        assembly_ref=ArtifactRef(
            tier="genomes",
            key="sgd_S288C_R64-4-1_20230830",
            path="S288C_reference_sequence_R64-4-1_20230830.fsa",
            sha256="d" * 64,
        ),
        engineered_background=bloom2013.CROSS_QUOTE,
    )
    rm = SegregantParent(
        name="RM",
        peter_strain_id=bloom2013.RM_PETER_ID,
        assembly_ref=ArtifactRef(
            tier="genomes",
            key="peter2018_1011_assemblies",
            path="1011Assemblies.tar.gz",
            member="GENOMES_ASSEMBLED/AAA_6.re.fa",
            sha256="5" * 64,
        ),
        engineered_background=bloom2013.CROSS_QUOTE,
    )
    return SegregantGenotype(
        cross=bloom2013.CROSS_NAME,
        segregant_id="A01_01",
        parent_1=by,
        parent_2=rm,
        blocks=[
            HaplotypeBlock(
                chromosome="chr01", start=27915, end=67422, parent=2, n_markers=84
            ),
            HaplotypeBlock(
                chromosome="chr01", start=68000, end=200000, parent=1, n_markers=100
            ),
        ],
        call_method=bloom2013.CALL_METHOD,
        marker_matrix_sha256=bloom2013.GENO_SHA256,
    )


def test_segregant_genotype_node_keeps_the_released_cross_and_segregant_id() -> None:
    genotype = _genotype()
    node = CellAdapter._segregant_genotype_node_from(genotype)
    assert (
        node.get_id()
        == hashlib.sha256(json.dumps(genotype.model_dump()).encode("utf-8")).hexdigest()
    )
    assert node.get_label() == "segregant genotype"
    props = node.get_properties()
    assert (props["cross"], props["segregant_id"]) == ("BYxRM", "A01_01")
    assert (props["parent_1"], props["parent_2"]) == ("BY", "RM")
    assert props["n_blocks"] == 2


def test_replicate_phenotype_projects_value_type_and_assay() -> None:
    phenotype = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.control_regression_residual,
        assay_type=AssayType.colony_size_array,
        environment_response=-3.86181126,
        n_samples=1,
        sample_unit=SampleUnit.biological_replicate,
        screen_id="2",
        replicate_id="2",
    )
    props = CellAdapter._environment_response_properties(phenotype)
    assert props["environment_response"] == -3.86181126
    assert props["environment_response_se"] is None
    assert props["measurement_type"] == "control_regression_residual"
    assert props["assay_type"] == "colony_size_array"
    assert props["label_name"] == "environment_response"


_INIT_CASES = [
    AdapterCase(
        SegregantGrowthBloom2013Adapter,
        "segregant_growth_bloom2013_adapter.yaml",
        Shape(
            "environment response phenotype", perturbation=False, env_perturbation=True
        ),
        SegregantGrowthBloom2013Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``conf/segregant_growth_bloom2013_adapter.yaml``: 16 node and 14 edge methods
    (``environment response phenotype``; segregant genotype; no perturbation nodes;
    environment-perturbation nodes), paired with the Bloom 2013 dataset class.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
