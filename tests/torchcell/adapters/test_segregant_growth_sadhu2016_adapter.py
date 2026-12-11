# tests/torchcell/adapters/test_segregant_growth_sadhu2016_adapter.py
"""Sadhu 2016 segregant panel adapter: the conf it serves and the nodes one replicate record gives."""

from __future__ import annotations

import hashlib
import json

import pytest

import torchcell.adapters.segregant_growth_sadhu2016_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
    dataset_genotype_kind,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.segregant_growth_sadhu2016_adapter import (
    SegregantGrowthSadhu2016Adapter,
)
from torchcell.datamodels.schema import (
    ArtifactRef,
    HaplotypeBlock,
    SegregantGenotype,
    SegregantParent,
)
from torchcell.datasets.scerevisiae import sadhu2016
from torchcell.datasets.scerevisiae.sadhu2016 import SegregantGrowthSadhu2016Dataset


def _parents() -> tuple[SegregantParent, SegregantParent]:
    by = SegregantParent(
        name="BY",
        peter_strain_id=None,
        assembly_ref=ArtifactRef(
            tier="genomes",
            key="sgd_S288C_R64-4-1_20230830",
            path="S288C_reference_sequence_R64-4-1_20230830.fsa",
            sha256="d" * 64,
        ),
        engineered_background=sadhu2016.PARENT_QUOTE,
    )
    rm = SegregantParent(
        name="RM",
        peter_strain_id=sadhu2016.RM_PETER_ID,
        assembly_ref=ArtifactRef(
            tier="genomes",
            key="peter2018_1011_assemblies",
            path="1011Assemblies.tar.gz",
            member="GENOMES_ASSEMBLED/AAA_6.re.fa",
            sha256="5" * 64,
        ),
        engineered_background=sadhu2016.PARENT_QUOTE,
    )
    return by, rm


def _genotype() -> SegregantGenotype:
    by, rm = _parents()
    return SegregantGenotype(
        cross=sadhu2016.CROSS_NAME,
        segregant_id="A01_01",
        parent_1=by,
        parent_2=rm,
        blocks=[
            HaplotypeBlock(
                chromosome="chrI", start=33070, end=67422, parent=2, n_markers=84
            ),
            HaplotypeBlock(
                chromosome="chrI", start=68000, end=200000, parent=1, n_markers=100
            ),
        ],
        call_method=sadhu2016.SEGREGANT_CALL_METHOD,
        marker_matrix_sha256=sadhu2016.SEGREGANT_GENO_SHA256,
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


def test_the_dataset_types_its_genotype_as_a_segregant() -> None:
    assert dataset_genotype_kind(SegregantGrowthSadhu2016Dataset) == "segregant"


def test_replicate_radius_projects_value_type_and_assay() -> None:
    phenotype = sadhu2016._phenotype(23.5, "2")
    props = CellAdapter._environment_response_properties(phenotype)
    assert props["environment_response"] == 23.5
    assert props["environment_response_se"] is None
    assert props["measurement_type"] == "colony_size"
    assert props["assay_type"] == "colony_size_array"
    assert props["label_name"] == "environment_response"


_INIT_CASES = [
    AdapterCase(
        SegregantGrowthSadhu2016Adapter,
        "segregant_growth_sadhu2016_adapter.yaml",
        Shape(
            "environment response phenotype", perturbation=False, env_perturbation=True
        ),
        SegregantGrowthSadhu2016Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``conf/segregant_growth_sadhu2016_adapter.yaml``: 16 node and 14 edge methods
    (``environment response phenotype``; segregant genotype; no perturbation nodes;
    environment-perturbation nodes), paired with its Sadhu 2016 dataset class.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
