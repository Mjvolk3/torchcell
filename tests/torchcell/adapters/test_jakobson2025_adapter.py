# tests/torchcell/adapters/test_jakobson2025_adapter.py
"""Unit tests for the Jakobson 2025 segregant proteome adapter."""

from __future__ import annotations

import hashlib
import json

import pytest

import torchcell.adapters.jakobson2025_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.jakobson2025_adapter import ProteomeSegregantJakobson2025Adapter
from torchcell.datamodels.schema import (
    ArtifactRef,
    HaplotypeBlock,
    SegregantGenotype,
    SegregantParent,
)
from torchcell.datasets.scerevisiae.jakobson2025 import (
    CROSS,
    ProteomeSegregantJakobson2025Dataset,
)


def _parent(name: str, peter: str) -> SegregantParent:
    return SegregantParent(
        name=name,
        peter_strain_id=peter,
        assembly_ref=ArtifactRef(
            tier="genomes",
            key="peter2018_1011_assemblies",
            path="1011Assemblies.tar.gz",
            member=f"GENOMES_ASSEMBLED/{peter}.re.fa",
            sha256="5" * 64,
        ),
        engineered_background=f"{name}, haploid parental isolate",
    )


def _genotype() -> SegregantGenotype:
    return SegregantGenotype(
        cross=CROSS,
        segregant_id="F6_haploid_1",
        parent_1=_parent("RM11", "AAA"),
        parent_2=_parent("YJM975", "YBA"),
        blocks=[
            HaplotypeBlock(chromosome="chrI", start=100, end=200, parent=1, n_markers=2)
        ],
        call_method="released phased genotype matrix",
        marker_matrix_sha256="a" * 64,
        site_conflict_blocks=[
            HaplotypeBlock(
                chromosome="chrI", start=300, end=300, parent=1, n_markers=1
            ),
            HaplotypeBlock(
                chromosome="chrI", start=300, end=300, parent=2, n_markers=1
            ),
        ],
    )


def test_segregant_node_id_covers_the_site_conflict_blocks() -> None:
    """Two mosaics that differ only in site-conflict markers are two nodes."""
    genotype = _genotype()
    node = CellAdapter._segregant_genotype_node_from(genotype)
    assert (
        node.get_id()
        == hashlib.sha256(json.dumps(genotype.model_dump()).encode()).hexdigest()
    )
    assert node.get_label() == "segregant genotype"
    assert node.get_properties() == {
        "id": node.get_id(),
        "preferred_id": "segregant genotype",
        "cross": "RM11 x YJM975",
        "segregant_id": "F6_haploid_1",
        "parent_1": "RM11",
        "parent_2": "YJM975",
        "n_blocks": 1,
    }
    without = genotype.model_copy(update={"site_conflict_blocks": []})
    assert CellAdapter._segregant_genotype_node_from(without).get_id() != node.get_id()


_INIT_CASES = [
    AdapterCase(
        ProteomeSegregantJakobson2025Adapter,
        "proteome_segregant_jakobson2025_adapter.yaml",
        Shape("protein abundance phenotype", perturbation=False),
        ProteomeSegregantJakobson2025Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``ProteomeSegregantJakobson2025Adapter`` loads
    ``conf/proteome_segregant_jakobson2025_adapter.yaml``: 14 node and 12 edge methods
    (``protein abundance phenotype``; segregant genotype; no perturbation and no
    environment-perturbation nodes; memory_reduction_factor 1.0 on every chunked
    method). The checks are in ``tests/torchcell/adapters/_adapter_init_harness.py``.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
