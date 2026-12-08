# tests/torchcell/adapters/test_xiao2014_adapter.py
"""The Xiao 2014 adapter conf enables only methods the CellAdapter has, and this
dataset's furfural dose, released knockdown and no-growth call reach the graph.
"""

from __future__ import annotations

import os.path as osp
from typing import Any, cast

import pytest

import torchcell.adapters.xiao2014_adapter as _init_module
import torchcell.adapters.xiao2014_adapter as adapter_module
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
from torchcell.adapters.xiao2014_adapter import FurfuralToleranceXiao2014Adapter
from torchcell.datasets.scerevisiae import xiao2014 as x
from torchcell.datasets.scerevisiae.xiao2014 import FurfuralToleranceXiao2014Dataset

CONF = osp.join(
    osp.dirname(osp.abspath(adapter_module.__file__)),
    "conf",
    "furfural_tolerance_xiao2014_adapter.yaml",
)


def _row(strain: str, table: str) -> x.ReleasedRow:
    (row,) = [r for r in x.RELEASED_ROWS if r.strain == strain and r.table == table]
    return row


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names


def test_the_conf_serves_the_environment_perturbation_pair_and_no_crispr() -> None:
    conf_nodes, conf_edges = conf_methods(CONF)
    assert "environment perturbation (chunked)" in conf_nodes
    assert "environment perturbation to environment (chunked)" in conf_edges
    assert "crispr construct (chunked)" not in conf_nodes
    assert "crispr construct to perturbation (chunked)" not in conf_edges


def test_the_three_furfural_doses_are_three_environment_perturbation_nodes() -> None:
    rows = [
        _row("BAD", "Table 1"),
        _row("BAD", "Table S4 (1.2 g/L furfural)"),
        _row("BAD", "Table S4 (2.0 g/L furfural)"),
    ]
    nodes = [
        CellAdapter._environment_perturbation_node_from(perturbation)
        for row in rows
        for perturbation in x.environment_for(row).perturbations
    ]
    assert len(nodes) == 3
    assert len({node.get_id() for node in nodes}) == 3
    assert {node.get_properties()["perturbation_type"] for node in nodes} == {
        "small_molecule"
    }


def test_the_control_condition_yields_no_environment_perturbation_node() -> None:
    (table_s3,) = {r.table for r in x.RELEASED_ROWS if r.furfural_g_per_l is None}
    assert x.environment_for(_row("BAD", table_s3)).perturbations == []


def test_a_numeric_rate_projects_its_value_and_no_category() -> None:
    row = _row("BAD", "Table 1")
    props = cast(Any, CellAdapter)._environment_response_properties(
        x.phenotype_for(row)
    )
    assert props["environment_response"] == 0.15
    assert props["measurement_type"] == "growth_rate"
    assert props["assay_type"] == "liquid_od_growth"
    assert props["category"] is None
    assert props["screen_id"] == "Table 1"


def test_a_no_growth_dash_projects_its_typed_call_and_source_symbol() -> None:
    row = _row("BAD", "Table S4 (2.0 g/L furfural)")
    assert row.no_growth
    props = cast(Any, CellAdapter)._environment_response_properties(
        x.phenotype_for(row)
    )
    assert props["environment_response"] is None
    assert props["category"] == "severely_reduced"
    assert props["category_label"] == "-"
    assert props["measurement_type"] == "growth_rate"


_INIT_CASES = [
    AdapterCase(
        FurfuralToleranceXiao2014Adapter,
        "furfural_tolerance_xiao2014_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        FurfuralToleranceXiao2014Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    * ``FurfuralToleranceXiao2014Adapter`` loads
      ``conf/furfural_tolerance_xiao2014_adapter.yaml``: 17 node and 15 edge methods
      (``environment response phenotype``; gene-keyed genotype; perturbation nodes;
      environment-perturbation nodes; memory_reduction_factor 1.0 on every chunked
      method).

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with
    (asserted to be the class above). The conf lists its methods in the order the
    adapter runs them, no edge dangles, every chunked entity node is linked, and the
    phenotype method matches that dataset's ``experiment_class``.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
