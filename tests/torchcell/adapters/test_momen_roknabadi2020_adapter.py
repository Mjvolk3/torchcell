# tests/torchcell/adapters/test_momen_roknabadi2020_adapter.py
"""The Momen-Roknabadi 2020 adapter conf enables only methods the CellAdapter has, and
serves the CRISPRi construct, the ATc environment edit and the environment-response
phenotype.

A method name in the conf that is not in ``CellAdapter``'s tables fails SILENTLY at KG
build time, so the enable-list is checked against the tables rather than eyeballed.
"""

from __future__ import annotations

import os.path as osp

import pytest

import torchcell.adapters.momen_roknabadi2020_adapter as adapter_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from tests.torchcell.adapters._crispr_adapter_conf import (
    adapter_method_names,
    conf_methods,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.momen_roknabadi2020_adapter import MomenRoknabadi2020Adapter
from torchcell.datamodels.schema import CrisprConstruct
from torchcell.datasets.scerevisiae.momen_roknabadi2020 import (
    CrispriDepletionMomenRoknabadi2020Dataset,
)
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

CONF_NAME = "crispri_depletion_momen_roknabadi2020_adapter.yaml"
CONF = osp.join(osp.dirname(osp.abspath(adapter_module.__file__)), "conf", CONF_NAME)


def test_the_adapter_map_pairs_the_dataset_with_this_adapter() -> None:
    assert (
        dataset_adapter_map[CrispriDepletionMomenRoknabadi2020Dataset]
        is MomenRoknabadi2020Adapter
    )


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names


def test_the_conf_serves_the_construct_the_edit_and_the_phenotype() -> None:
    conf_nodes, conf_edges = conf_methods(CONF)
    assert "crispr construct (chunked)" in conf_nodes
    assert "crispr construct to perturbation (chunked)" in conf_edges
    assert "environment perturbation (chunked)" in conf_nodes
    assert "environment perturbation to environment (chunked)" in conf_edges
    assert "environment response phenotype (chunked)" in conf_nodes
    assert "environment response phenotype reference" in conf_nodes


def test_a_gene_level_construct_without_a_spacer_is_a_queryable_node() -> None:
    """A gene score aggregates several gRNAs, so the construct names only the effector."""
    construct = CrisprConstruct(effector="dCas9-Mxi1")
    node = CellAdapter._crispr_construct_node_from(construct)
    assert node.get_label() == "crispr construct"
    assert node.get_properties()["effector"] == "dCas9-Mxi1"
    assert "serialized_data" not in node.get_properties()


_INIT_CASES = [
    AdapterCase(
        MomenRoknabadi2020Adapter,
        CONF_NAME,
        Shape("environment response phenotype", crispr=True, env_perturbation=True),
        CrispriDepletionMomenRoknabadi2020Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``MomenRoknabadi2020Adapter`` loads
    ``conf/crispri_depletion_momen_roknabadi2020_adapter.yaml``: the
    ``environment response phenotype`` shape with gene-keyed genotype, perturbation,
    CRISPR construct and environment-perturbation nodes, memory_reduction_factor 1.0 on
    every chunked method; the checks are in
    ``tests/torchcell/adapters/_adapter_init_harness.py``.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, adapter_module, monkeypatch)
