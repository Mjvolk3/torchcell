# tests/torchcell/adapters/test_mukherjee2021_adapter.py
# [[tests.torchcell.adapters.test_mukherjee2021_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_mukherjee2021_adapter.py
"""The seven Mukherjee 2021 adapters load exactly the conf their store's shape needs.

A method name in a conf that is not in ``CellAdapter``'s tables fails SILENTLY at KG
build time, so each enable-list is checked against the tables rather than eyeballed,
and the constructor is checked by the shared harness.
"""

from __future__ import annotations

import os.path as osp

import pytest

import torchcell.adapters.mukherjee2021_adapter as adapter_module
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
from torchcell.adapters.mukherjee2021_adapter import (
    BioscreenGenerationTimeMukherjee2021Adapter,
    BioscreenLagTimeMukherjee2021Adapter,
    BioscreenYieldMukherjee2021Adapter,
    CellYieldMukherjee2021Adapter,
    GenerationTimeMukherjee2021Adapter,
    LscCellYieldMukherjee2021Adapter,
    LscGenerationTimeMukherjee2021Adapter,
)
from torchcell.datasets.scerevisiae.mukherjee2021 import (
    BioscreenGenerationTimeMukherjee2021Dataset,
    BioscreenLagTimeMukherjee2021Dataset,
    BioscreenYieldMukherjee2021Dataset,
    CellYieldMukherjee2021Dataset,
    GenerationTimeMukherjee2021Dataset,
    LscCellYieldMukherjee2021Dataset,
    LscGenerationTimeMukherjee2021Dataset,
)
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

_SHAPE = Shape("environment response phenotype", crispr=True, env_perturbation=True)

# 2026.11.30: one case per store; every store serves one guide per strain (perturbation
# plus CRISPR construct nodes) and an environment carrying ATc, the pH 4.5 adjustment
# and acetic acid as environment-perturbation nodes.
_INIT_CASES = [
    AdapterCase(
        GenerationTimeMukherjee2021Adapter,
        "generation_time_mukherjee2021_adapter.yaml",
        _SHAPE,
        GenerationTimeMukherjee2021Dataset,
    ),
    AdapterCase(
        CellYieldMukherjee2021Adapter,
        "cell_yield_mukherjee2021_adapter.yaml",
        _SHAPE,
        CellYieldMukherjee2021Dataset,
    ),
    AdapterCase(
        LscGenerationTimeMukherjee2021Adapter,
        "lsc_generation_time_mukherjee2021_adapter.yaml",
        _SHAPE,
        LscGenerationTimeMukherjee2021Dataset,
    ),
    AdapterCase(
        LscCellYieldMukherjee2021Adapter,
        "lsc_cell_yield_mukherjee2021_adapter.yaml",
        _SHAPE,
        LscCellYieldMukherjee2021Dataset,
    ),
    AdapterCase(
        BioscreenGenerationTimeMukherjee2021Adapter,
        "bioscreen_generation_time_mukherjee2021_adapter.yaml",
        _SHAPE,
        BioscreenGenerationTimeMukherjee2021Dataset,
    ),
    AdapterCase(
        BioscreenLagTimeMukherjee2021Adapter,
        "bioscreen_lag_time_mukherjee2021_adapter.yaml",
        _SHAPE,
        BioscreenLagTimeMukherjee2021Dataset,
    ),
    AdapterCase(
        BioscreenYieldMukherjee2021Adapter,
        "bioscreen_yield_mukherjee2021_adapter.yaml",
        _SHAPE,
        BioscreenYieldMukherjee2021Dataset,
    ),
]


def _conf(case: AdapterCase) -> str:
    return osp.join(
        osp.dirname(osp.abspath(adapter_module.__file__)), "conf", case.conf_name
    )


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_every_configured_method_exists_in_the_adapter_tables(
    case: AdapterCase,
) -> None:
    """Each conf names only methods ``CellAdapter`` has."""
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(_conf(case))
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_the_conf_serves_the_guide_and_the_environment_axis(case: AdapterCase) -> None:
    """The guide's construct and the ATc / pH / acetic acid edits reach the graph."""
    conf_nodes, conf_edges = conf_methods(_conf(case))
    assert "crispr construct (chunked)" in conf_nodes
    assert "crispr construct to perturbation (chunked)" in conf_edges
    assert "environment response phenotype (chunked)" in conf_nodes
    assert "environment perturbation (chunked)" in conf_nodes
    assert "environment perturbation to environment (chunked)" in conf_edges


def test_the_adapter_map_pairs_each_store_with_its_own_adapter() -> None:
    """Seven stores, seven adapters, one conf each: no store borrows a sibling's conf."""
    assert {
        case.dataset_cls: dataset_adapter_map[case.dataset_cls] for case in _INIT_CASES
    } == {case.dataset_cls: case.adapter_cls for case in _INIT_CASES}
    assert len({case.conf_name for case in _INIT_CASES}) == 7


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    Each adapter loads ``conf/<store>_adapter.yaml``: 18 node and 16 edge methods
    (``environment response phenotype``; gene-keyed genotype; perturbation nodes; CRISPR
    construct nodes; environment-perturbation nodes; memory_reduction_factor 1.0 on
    every chunked method). The adapter is checked against the dataset
    ``dataset_adapter_map`` pairs it with. The conf lists its methods in the order the
    adapter runs them, no edge dangles, every chunked entity node is linked, and the
    phenotype method matches that dataset's ``experiment_class``. The adapter keeps the
    dataset and the worker / chunk sizes it was given (3, 2, 500, 50), calls
    ``wandb.init`` once and logs the method table then the dataset name and the pinned
    start time; nothing is printed.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, adapter_module, monkeypatch)
