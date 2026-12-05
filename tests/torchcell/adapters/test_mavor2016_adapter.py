# tests/torchcell/adapters/test_mavor2016_adapter.py
# [[tests.torchcell.adapters.test_mavor2016_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_mavor2016_adapter.py
"""Mavor 2016 adapter: the conf enables only methods CellAdapter has, and the nodes
this dataset depends on carry the properties it depends on.
"""

from __future__ import annotations

import inspect
import os.path as osp
import re
from typing import Any

import pytest
import yaml

import torchcell.adapters.mavor2016_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.mavor2016_adapter import DmsUbiquitinMavor2016Adapter
from torchcell.datasets.scerevisiae import mavor2016 as m
from torchcell.datasets.scerevisiae.mavor2016 import DmsUbiquitinMavor2016Dataset

_CONF_NAME = "dms_ubiquitin_mavor2016_adapter.yaml"
_CONF_DIR = osp.join(osp.dirname(inspect.getfile(CellAdapter)), "conf")
_METHOD_NAME_RE = re.compile(r'\(\s*"([^"]+)",\s*self\._', re.MULTILINE)


def _available_method_names() -> set[str]:
    """Every method name ``CellAdapter.__init__`` registers in its two tables."""
    return set(_METHOD_NAME_RE.findall(inspect.getsource(CellAdapter.__init__)))


def _conf() -> dict[str, Any]:
    with open(osp.join(_CONF_DIR, _CONF_NAME)) as handle:
        loaded: dict[str, Any] = yaml.safe_load(handle)["cell_adapter"]
    return loaded


def test_conf_enables_only_methods_the_cell_adapter_has() -> None:
    conf = _conf()
    nodes = [entry["method_name"] for entry in conf["node_methods"]]
    edges = [entry["method_name"] for entry in conf["edge_methods"]]
    missing = (set(nodes) | set(edges)) - _available_method_names()
    assert not missing, missing
    # gene-keyed genotype: the library ubiquitin is one perturbation node per record
    assert "genotype (chunked)" in nodes and "perturbation (chunked)" in nodes
    assert "segregant genotype (chunked)" not in nodes
    assert "crispr construct (chunked)" not in nodes
    assert "perturbation to genotype (chunked)" in edges
    for name in (
        "environment (chunked)",
        "media (chunked)",
        "environment perturbation (chunked)",
        "environment perturbation reference",
        "environment response phenotype (chunked)",
        "environment response phenotype reference",
    ):
        assert name in nodes, name
    for name in (
        "media to environment (chunked)",
        "environment perturbation to environment (chunked)",
        "environment perturbation to environment reference",
        "phenotype to experiment (chunked)",
    ):
        assert name in edges, name


def test_adapter_class_reads_its_own_conf() -> None:
    assert osp.exists(osp.join(_CONF_DIR, _CONF_NAME))
    assert DmsUbiquitinMavor2016Adapter.__mro__[1] is CellAdapter
    assert _CONF_NAME in inspect.getsource(DmsUbiquitinMavor2016Adapter.__init__)


def test_two_substitutions_are_two_perturbation_nodes() -> None:
    """The ``perturbation`` node id hashes the whole leaf, so the released ``variant``
    label separates two substitutions of one gene though the node has no such column.
    """
    g75e = m.ubiquitin_variant("G75E")
    stop = m.ubiquitin_variant("Q2STOP")
    assert g75e.variant == "G75E" and stop.variant == "Q2STOP"
    assert g75e.systematic_gene_name == stop.systematic_gene_name == "ubiquitin"
    assert g75e.perturbation_type == stop.perturbation_type == "gene_addition"
    assert g75e.model_dump() != stop.model_dump()


def test_each_condition_compound_becomes_an_environment_perturbation_node() -> None:
    nodes = {}
    for condition in m.CONDITIONS:
        (perturbation,) = m.environment(condition).perturbations
        node = CellAdapter._environment_perturbation_node_from(perturbation)
        props = node.get_properties()
        assert props["concentration_value"] == condition.dose
        assert "serialized_data" not in props
        nodes[node.get_id()] = props["compound_name"]
    assert len(nodes) == len(m.CONDITIONS) == 5


def test_the_released_score_and_its_types_are_projected() -> None:
    condition = m.CONDITIONS[0]
    props = CellAdapter._environment_response_properties(m.phenotype(condition, -0.5))
    assert props["environment_response"] == -0.5
    assert props["measurement_type"] == "relative_fitness"


_INIT_CASES = [
    AdapterCase(
        DmsUbiquitinMavor2016Adapter,
        _CONF_NAME,
        Shape("environment response phenotype", env_perturbation=True),
        DmsUbiquitinMavor2016Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs:
    17 node and 15 edge methods (``environment response phenotype``; gene-keyed
    genotype; perturbation nodes; environment-perturbation nodes;
    memory_reduction_factor 1.0 on every chunked method).
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
