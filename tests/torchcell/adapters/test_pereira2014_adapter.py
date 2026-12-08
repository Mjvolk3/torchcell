# tests/torchcell/adapters/test_pereira2014_adapter.py
"""Pereira 2014 adapter: the conf enables only methods CellAdapter has, and
the nodes this dataset depends on carry the properties it depends on.
"""

from __future__ import annotations

import inspect
import json
import os.path as osp
import re
from typing import Any

import pytest
import yaml

import torchcell.adapters.pereira2014_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.pereira2014_adapter import EnvChemgenPereira2014Adapter
from torchcell.datasets.scerevisiae import pereira2014 as m
from torchcell.datasets.scerevisiae.pereira2014 import EnvChemgenPereira2014Dataset

_CONF_DIR = osp.join(osp.dirname(inspect.getfile(CellAdapter)), "conf")
_METHOD_NAME_RE = re.compile(r'\(\s*"([^"]+)",\s*self\._', re.MULTILINE)


def _available_method_names() -> set[str]:
    """Every method name ``CellAdapter.__init__`` registers in its two tables."""
    return set(_METHOD_NAME_RE.findall(inspect.getsource(CellAdapter.__init__)))


def _conf(slug: str) -> dict[str, Any]:
    with open(osp.join(_CONF_DIR, f"{slug}_adapter.yaml")) as handle:
        loaded: dict[str, Any] = yaml.safe_load(handle)["cell_adapter"]
    return loaded


def _check_conf(slug: str) -> None:
    conf = _conf(slug)
    nodes = [entry["method_name"] for entry in conf["node_methods"]]
    edges = [entry["method_name"] for entry in conf["edge_methods"]]
    missing = (set(nodes) | set(edges)) - _available_method_names()
    assert not missing, missing
    # gene-keyed genotype, not the segregant node Bloom 2019 uses
    assert "genotype (chunked)" in nodes and "perturbation (chunked)" in nodes
    assert "segregant genotype (chunked)" not in nodes
    assert "perturbation to genotype (chunked)" in edges
    for name in (
        "environment (chunked)",
        "media (chunked)",
        "temperature (chunked)",
        "environment perturbation (chunked)",
        "environment response phenotype (chunked)",
        "environment response phenotype reference",
    ):
        assert name in nodes, name
    for name in (
        "media to environment (chunked)",
        "temperature to environment (chunked)",
        "environment perturbation to environment (chunked)",
        "phenotype to experiment (chunked)",
    ):
        assert name in edges, name


def test_conf_enables_only_methods_the_cell_adapter_has() -> None:
    _check_conf("env_chemgen_pereira2014")


def test_adapter_class_reads_its_own_conf() -> None:
    assert osp.exists(osp.join(_CONF_DIR, "env_chemgen_pereira2014_adapter.yaml"))
    assert EnvChemgenPereira2014Adapter.__mro__[1] is CellAdapter


def test_the_wsh_ph_edit_is_one_physical_perturbation_node() -> None:
    dataset = m.EnvChemgenPereira2014Dataset.__new__(m.EnvChemgenPereira2014Dataset)
    (ph,) = dataset._environment("WSH").perturbations
    props = CellAdapter._environment_perturbation_node_from(ph).get_properties()
    # a physical factor projects its factor, its magnitude and the agent that set
    # it onto the same columns a small molecule uses, so pH 4.5 is queryable
    assert props["perturbation_type"] == "environment_physical"
    assert props["factor"] == "pH"
    assert props["compound_name"] == "sodium hydroxide"
    assert props["concentration_value"] == 4.5
    serialized = json.loads(json.dumps(ph.model_dump()))
    assert serialized["factor"] == "pH"
    assert serialized["magnitude"]["value"] == 4.5
    assert serialized["agent"]["name"] == "sodium hydroxide"


def test_the_three_sh_inhibitors_become_distinct_perturbation_nodes() -> None:
    dataset = m.EnvChemgenPereira2014Dataset.__new__(m.EnvChemgenPereira2014Dataset)
    nodes = [
        CellAdapter._environment_perturbation_node_from(perturbation)
        for perturbation in dataset._environment("SH").perturbations
    ]
    assert len({node.get_id() for node in nodes}) == 3
    doses = {
        node.get_properties()["compound_name"]: node.get_properties()[
            "concentration_value"
        ]
        for node in nodes
    }
    assert doses == {
        "acetic acid": 30.0,
        "furfural": 4.5,
        "5-(hydroxymethyl)furfural": 0.67,
    }
    assert all(node.get_properties()["factor"] is None for node in nodes)


def test_the_two_plates_are_two_media_nodes() -> None:
    assert CellAdapter._media_node_id(m.PEREIRA_WSH_AGAR) != CellAdapter._media_node_id(
        m.PEREIRA_MM4_AGAR
    )


def test_the_ordinal_rank_and_its_label_are_both_projected() -> None:
    dataset = m.EnvChemgenPereira2014Dataset.__new__(m.EnvChemgenPereira2014Dataset)
    props = CellAdapter._environment_response_properties(dataset._phenotype("--"))
    assert props["environment_response"] == 2.0
    assert props["category"] == "severely_reduced"
    assert props["category_label"] == "--"
    assert props["measurement_type"] == "ordinal"
    reference = CellAdapter._environment_response_properties(dataset._phenotype("n.i"))
    assert reference["environment_response"] == 0.0
    assert reference["category"] == "no_change"
    assert reference["category_label"] == "n.i"


# 2026.10.06, Phase 21: the constructor (exact conf content, wiring, refusal); the
# checks are in tests/torchcell/adapters/_adapter_init_harness.py.
_INIT_CASES = [
    AdapterCase(
        EnvChemgenPereira2014Adapter,
        "env_chemgen_pereira2014_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        EnvChemgenPereira2014Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    * ``EnvChemgenPereira2014Adapter`` loads ``conf/env_chemgen_pereira2014_adapter.yaml``: 17 node and 15 edge methods (``environment response phenotype``; gene-keyed genotype; perturbation nodes; environment-perturbation nodes; memory_reduction_factor 1.0 on every chunked method).

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with
    (asserted to be the class above). The conf lists its methods in the order the
    adapter runs them, no edge dangles, every chunked entity node is linked, and the
    phenotype method matches that dataset's ``experiment_class``. The adapter keeps the dataset and the worker / chunk sizes
    it was given (3, 2, 500, 50), calls ``wandb.init`` once and logs the method table
    (event number, name, node/edge, factor or NaN for a non-chunked method) then the
    dataset name and the pinned start time; nothing is printed.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
