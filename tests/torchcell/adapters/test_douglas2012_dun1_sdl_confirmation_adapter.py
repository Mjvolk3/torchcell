# tests/torchcell/adapters/test_douglas2012_dun1_sdl_confirmation_adapter.py
"""The Douglas2012Dun1SdlConfirmationAdapter conf enables only methods the CellAdapter has, the
environment-perturbation pair is not served, and a record built by the loader's own
builders projects its released values.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, cast

import pytest

import torchcell.adapters.douglas2012_dun1_sdl_confirmation_adapter as _init_module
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
from torchcell.adapters.douglas2012_dun1_sdl_confirmation_adapter import (
    Douglas2012Dun1SdlConfirmationAdapter,
)
from torchcell.datasets.scerevisiae import douglas2012 as d
from torchcell.datasets.scerevisiae.douglas2012 import (
    Douglas2012Dun1SdlConfirmationDataset,
)
from torchcell.knowledge_graphs.kg_manifest import adapter_conf_name

CONF_NAME = "dun1_sdl_confirmation_douglas2012_adapter.yaml"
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
    assert adapter_conf_name(Douglas2012Dun1SdlConfirmationAdapter) == CONF_NAME


def test_the_confirmation_readouts_project_a_ratio_and_a_call() -> None:
    wrapped = cast(Any, CellAdapter)
    growth = wrapped._environment_response_properties(
        d.growth_curve_phenotype(0.62, 0.05, "yes")
    )
    assert growth["measurement_type"] == "relative_growth_rate"
    assert growth["environment_response"] == 0.62
    assert growth["category"] == "sensitive"
    assert growth["category_label"] == "yes"
    spot = wrapped._environment_response_properties(d.spot_phenotype("no"))
    assert spot["measurement_type"] == "categorical"
    assert spot["environment_response"] is None
    assert spot["category"] == "no_change"
    assert spot["category_label"] == "no"


_INIT_CASES = [
    AdapterCase(
        Douglas2012Dun1SdlConfirmationAdapter,
        CONF_NAME,
        Shape("environment response phenotype"),
        Douglas2012Dun1SdlConfirmationDataset,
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
