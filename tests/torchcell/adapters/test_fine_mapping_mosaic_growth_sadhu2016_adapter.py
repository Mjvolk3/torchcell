# tests/torchcell/adapters/test_fine_mapping_mosaic_growth_sadhu2016_adapter.py
"""Sadhu 2016 fine-mapping LOH panel adapter: the conf it serves and the nodes one replicate record gives."""

from __future__ import annotations

import hashlib
import json

import pytest

import torchcell.adapters.fine_mapping_mosaic_growth_sadhu2016_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
    dataset_genotype_kind,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.fine_mapping_mosaic_growth_sadhu2016_adapter import (
    FineMappingMosaicGrowthSadhu2016Adapter,
)
from torchcell.datamodels.schema import (
    ArtifactRef,
    DiploidMosaicBlock,
    DiploidMosaicGenotype,
    DirectedBreak,
    SegregantParent,
)
from torchcell.datasets.scerevisiae import sadhu2016
from torchcell.datasets.scerevisiae.sadhu2016 import (
    FineMappingMosaicGrowthSadhu2016Dataset,
)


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


def _genotype(with_cut: bool) -> DiploidMosaicGenotype:
    by, rm = _parents()
    return DiploidMosaicGenotype(
        cross=sadhu2016.CROSS_NAME,
        line_id="by-1-a3-1-10",
        parent_1=by,
        parent_2=rm,
        hybrid_background=sadhu2016.HYBRID_BACKGROUND,
        blocks=[
            DiploidMosaicBlock(
                chromosome="chrVII",
                start=610,
                end=187348,
                parent_2_copies=0,
                n_markers=40,
            ),
            DiploidMosaicBlock(
                chromosome="chrVII",
                start=190000,
                end=1090000,
                parent_2_copies=1,
                n_markers=900,
            ),
        ],
        call_method=sadhu2016.DIPLOID_CALL_METHOD,
        marker_matrix_sha256=sadhu2016.FINE_GENO_SHA256,
        directed_break=(
            DirectedBreak(chromosome="chrVII", position=188000, cut_parent=1)
            if with_cut
            else None
        ),
    )


def test_diploid_mosaic_node_keeps_the_line_and_its_designed_cut() -> None:
    genotype = _genotype(with_cut=True)
    node = CellAdapter._diploid_mosaic_genotype_node_from(genotype)
    assert (
        node.get_id()
        == hashlib.sha256(json.dumps(genotype.model_dump()).encode("utf-8")).hexdigest()
    )
    assert node.get_label() == "diploid mosaic genotype"
    assert node.get_properties() == {
        "id": node.get_id(),
        "preferred_id": "diploid mosaic genotype",
        "cross": "BYxRM",
        "line_id": "by-1-a3-1-10",
        "parent_1": "BY",
        "parent_2": "RM",
        "n_blocks": 2,
        "directed_break_chromosome": "chrVII",
        "directed_break_position": 188000,
        "directed_break_cut_parent": 1,
    }


def test_diploid_mosaic_node_without_a_stated_cut_has_null_cut_scalars() -> None:
    genotype = _genotype(with_cut=False)
    props = CellAdapter._diploid_mosaic_genotype_node_from(genotype).get_properties()
    assert (
        props["directed_break_chromosome"],
        props["directed_break_position"],
        props["directed_break_cut_parent"],
    ) == (None, None, None)
    assert (props["line_id"], props["n_blocks"]) == ("by-1-a3-1-10", 2)


def test_the_dataset_types_its_genotype_as_a_diploid_mosaic() -> None:
    assert (
        dataset_genotype_kind(FineMappingMosaicGrowthSadhu2016Dataset)
        == "diploid_mosaic"
    )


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
        FineMappingMosaicGrowthSadhu2016Adapter,
        "fine_mapping_mosaic_growth_sadhu2016_adapter.yaml",
        Shape(
            "environment response phenotype", perturbation=False, env_perturbation=True
        ),
        FineMappingMosaicGrowthSadhu2016Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``conf/fine_mapping_mosaic_growth_sadhu2016_adapter.yaml``: 16 node and 14 edge methods
    (``environment response phenotype``; diploid mosaic genotype; no perturbation nodes;
    environment-perturbation nodes), paired with its Sadhu 2016 dataset class.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
