# tests/torchcell/adapters/test_douglas2012_barflex_colony_size_adapter.py
"""The Douglas2012BarflexColonySizeAdapter conf enables only methods the CellAdapter has, the
environment-perturbation pair is not served, and a record built by the loader's own
builders projects its released values.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, cast

import pytest

import torchcell.adapters.douglas2012_barflex_colony_size_adapter as _init_module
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
from torchcell.adapters.douglas2012_barflex_colony_size_adapter import (
    Douglas2012BarflexColonySizeAdapter,
)
from torchcell.datasets.scerevisiae import douglas2012 as d
from torchcell.datasets.scerevisiae.douglas2012 import (
    Douglas2012BarflexColonySizeDataset,
)
from torchcell.knowledge_graphs.kg_manifest import adapter_conf_name

CONF_NAME = "barflex_colony_size_douglas2012_adapter.yaml"
CONF = osp.join(osp.dirname(osp.abspath(_init_module.__file__)), "conf", CONF_NAME)


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names


def test_the_environment_perturbation_pair_is_not_served() -> None:
    conf_nodes, conf_edges = conf_methods(CONF)
    assert ("environment perturbation (chunked)" in conf_nodes) is False
    assert ("environment perturbation to environment (chunked)" in conf_edges) is False
    assert "perturbation (chunked)" in conf_nodes
    assert "environment response phenotype (chunked)" in conf_nodes


def test_the_adapter_binds_its_own_conf() -> None:
    assert adapter_conf_name(Douglas2012BarflexColonySizeAdapter) == CONF_NAME


def test_a_colony_record_projects_the_released_difference_and_colony_count() -> None:
    (experiment,) = d.colony_experiments(
        [("YAL031C", "GIP4", "x", 0.546411, "4;3")], "barflex_colony_size_douglas2012"
    )
    assert experiment.environment.perturbations == []
    props = cast(Any, CellAdapter)._environment_response_properties(
        experiment.phenotype
    )
    assert props["environment_response"] == 0.546411
    assert props["measurement_type"] == "colony_size"
    assert props["assay_type"] == "colony_size_array"
    # the smaller of the two released "valid Spots" counts stays on the record
    assert experiment.phenotype.n_samples == 3
    assert "serialized_data" not in props


_INIT_CASES = [
    AdapterCase(
        Douglas2012BarflexColonySizeAdapter,
        CONF_NAME,
        Shape("environment response phenotype"),
        Douglas2012BarflexColonySizeDataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with.
    The conf lists its methods in the order the adapter runs them, no edge dangles,
    every chunked entity node is linked, and the phenotype method matches the
    dataset's ``experiment_class``; the adapter keeps the dataset and the sizes it was
    given, calls ``wandb.init`` once and prints nothing.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
