# tests/torchcell/adapters/test_sousa2013b_adapter.py
"""Sousa 2013 adapter: the conf enables only methods CellAdapter has, and
the nodes this dataset depends on carry the properties it depends on.
"""

from __future__ import annotations

import inspect
import os.path as osp
import re
from typing import Any

import pytest
import yaml

import torchcell.adapters.sousa2013b_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.sousa2013b_adapter import EnvChemgenSousa2013bAdapter
from torchcell.datamodels.media import YPD_LIQUID
from torchcell.datamodels.schema import ResponseCategory
from torchcell.datasets.scerevisiae import sousa2013b as s
from torchcell.datasets.scerevisiae.sousa2013b import EnvChemgenSousa2013bDataset

_CONF_DIR = osp.join(osp.dirname(inspect.getfile(CellAdapter)), "conf")
_METHOD_NAME_RE = re.compile(r'\(\s*"([^"]+)",\s*self\._', re.MULTILINE)


def _available_method_names() -> set[str]:
    """Every method name ``CellAdapter.__init__`` registers in its two tables."""
    return set(_METHOD_NAME_RE.findall(inspect.getsource(CellAdapter.__init__)))


def _conf() -> dict[str, Any]:
    with open(osp.join(_CONF_DIR, "sousa2013b_adapter.yaml")) as handle:
        loaded: dict[str, Any] = yaml.safe_load(handle)["cell_adapter"]
    return loaded


def test_conf_enables_only_methods_the_cell_adapter_has() -> None:
    conf = _conf()
    nodes = [entry["method_name"] for entry in conf["node_methods"]]
    edges = [entry["method_name"] for entry in conf["edge_methods"]]
    missing = (set(nodes) | set(edges)) - _available_method_names()
    assert not missing, missing
    assert "genotype (chunked)" in nodes and "perturbation (chunked)" in nodes
    assert "segregant genotype (chunked)" not in nodes
    assert "perturbation to genotype (chunked)" in edges
    for name in (
        "environment (chunked)",
        "media (chunked)",
        "temperature (chunked)",
        "environment perturbation (chunked)",
        "environment perturbation reference",
        "environment response phenotype (chunked)",
        "environment response phenotype reference",
    ):
        assert name in nodes, name
    for name in (
        "media to environment (chunked)",
        "temperature to environment (chunked)",
        "environment perturbation to environment (chunked)",
        "environment perturbation to environment reference",
        "phenotype to experiment (chunked)",
    ):
        assert name in edges, name


def test_adapter_class_reads_its_own_conf() -> None:
    assert osp.exists(osp.join(_CONF_DIR, "sousa2013b_adapter.yaml"))
    assert EnvChemgenSousa2013bAdapter.__mro__[1] is CellAdapter


def test_media_node_is_the_shared_liquid_ypd_node() -> None:
    expected = CellAdapter._media_node_id(YPD_LIQUID)
    for environment in (
        s.screen_environment("+"),
        s.screen_environment("-"),
        s.individual_environment(),
    ):
        assert CellAdapter._media_node_id(environment.media) == expected


def test_the_three_environments_are_three_nodes_with_two_perturbations_each() -> None:
    resistant = s.screen_environment("+")
    sensitive = s.screen_environment("-")
    individual = s.individual_environment()
    assert resistant.duration_hours == 350.0 / 60.0
    assert sensitive.duration_hours == 100.0 / 60.0
    assert individual.duration_hours == 100.0 / 60.0
    assert resistant.temperature is None and sensitive.temperature is None
    assert individual.temperature is not None
    assert individual.temperature.value == 30.0
    for environment in (resistant, sensitive, individual):
        assert len(environment.perturbations) == 2
    assert len({e.model_dump_json() for e in (resistant, sensitive, individual)}) == 3


def test_the_typed_call_is_projected_on_the_phenotype_node() -> None:
    props = CellAdapter._environment_response_properties(
        s.screen_phenotype(ResponseCategory.resistant, "+")
    )
    assert props["category"] == "resistant"
    assert props["category_label"] == "+"
    assert props["assay_type"] == "other"
    props = CellAdapter._environment_response_properties(
        s.individual_phenotype(ResponseCategory.sensitive, "-")
    )
    assert props["category"] == "sensitive"
    assert props["category_label"] == "-"


def test_the_reference_call_is_the_baseline_category() -> None:
    props = CellAdapter._environment_response_properties(
        s.screen_phenotype(ResponseCategory.no_change, "no longer viable")
    )
    assert props["category"] == "no_change"
    assert props["category_label"] == "no longer viable"


_INIT_CASES = [
    AdapterCase(
        EnvChemgenSousa2013bAdapter,
        "sousa2013b_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        EnvChemgenSousa2013bDataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    * ``EnvChemgenSousa2013bAdapter`` loads ``conf/sousa2013b_adapter.yaml``: 17 node and 15 edge methods (``environment response phenotype``; gene-keyed genotype; perturbation nodes; environment-perturbation nodes; memory_reduction_factor 1.0 on every chunked method).

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with
    (asserted to be the class above), keeps the dataset and the worker / chunk sizes it
    was given, calls ``wandb.init`` once and logs the method table.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
