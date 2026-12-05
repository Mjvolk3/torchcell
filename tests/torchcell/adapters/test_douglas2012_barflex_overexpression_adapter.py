# tests/torchcell/adapters/test_douglas2012_barflex_overexpression_adapter.py
"""The Douglas2012BarflexOverexpressionAdapter conf enables only methods the CellAdapter has, the
environment-perturbation pair is served, and a record built by the loader's own
builders projects its released values.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, cast

import pytest

import torchcell.adapters.douglas2012_barflex_overexpression_adapter as _init_module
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
from torchcell.adapters.douglas2012_barflex_overexpression_adapter import (
    Douglas2012BarflexOverexpressionAdapter,
)
from torchcell.datamodels.schema import EnvironmentResponseExperiment
from torchcell.datasets.scerevisiae import douglas2012 as d
from torchcell.datasets.scerevisiae.douglas2012 import (
    Douglas2012BarflexOverexpressionDataset,
)
from torchcell.knowledge_graphs.kg_manifest import adapter_conf_name

CONF_NAME = "barflex_overexpression_douglas2012_adapter.yaml"
CONF = osp.join(osp.dirname(osp.abspath(_init_module.__file__)), "conf", CONF_NAME)


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names


def test_the_environment_perturbation_pair_is_served() -> None:
    conf_nodes, conf_edges = conf_methods(CONF)
    assert ("environment perturbation (chunked)" in conf_nodes) is True
    assert ("environment perturbation to environment (chunked)" in conf_edges) is True
    assert "perturbation (chunked)" in conf_nodes
    assert "environment response phenotype (chunked)" in conf_nodes


def test_the_adapter_binds_its_own_conf() -> None:
    assert adapter_conf_name(Douglas2012BarflexOverexpressionAdapter) == CONF_NAME


def _pooled_mms_record() -> EnvironmentResponseExperiment:
    """A dun1-pool MMS cell, built with the loader's own builders."""
    (column,) = [
        c
        for c in d.POOLED_COLUMNS
        if c.query == "dun1" and c.mms_percent is not None and c.table is d.S17
    ]
    return EnvironmentResponseExperiment(
        dataset_name="barflex_overexpression_douglas2012",
        genotype=d.genotype("YPL137C::BFLEX", "GIP3", column.query),
        environment=d.pool_environment("galactose", column.mms_percent),
        phenotype=d.pooled_phenotype(-1.5, column, False),
    )


def test_a_pooled_record_goes_through_the_node_builders_as_released() -> None:
    experiment = _pooled_mms_record()
    adapter = CellAdapter.__new__(CellAdapter)
    data = {"experiment": experiment}
    wrapped = cast(Any, CellAdapter)
    nodes = wrapped._perturbation_node.__wrapped__(
        adapter, data, "perturbation (chunked)"
    )
    properties = [node.get_properties() for node in nodes]
    # the genotype orders its perturbations itself; the node set is what is pinned
    assert {p["systematic_gene_name"]: p["perturbation_type"] for p in properties} == {
        "YPL137C": "gene_addition",
        "ho": "released_identifier",
        "dun1": "released_identifier",
    }
    (mms,) = [
        CellAdapter._environment_perturbation_node_from(perturbation)
        for perturbation in experiment.environment.perturbations
    ]
    assert mms.get_properties()["perturbation_type"] == "small_molecule"
    phenotype = wrapped._environment_response_properties(experiment.phenotype)
    assert phenotype["environment_response"] == -1.5
    assert phenotype["measurement_type"] == "log2_ratio"
    assert phenotype["assay_type"] == "pooled_competitive_growth_barcode"
    assert phenotype["screen_id"] == experiment.phenotype.screen_id


_INIT_CASES = [
    AdapterCase(
        Douglas2012BarflexOverexpressionAdapter,
        CONF_NAME,
        Shape("environment response phenotype", env_perturbation=True),
        Douglas2012BarflexOverexpressionDataset,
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
