# tests/torchcell/adapters/test_crook2016_adapter.py
# [[tests.torchcell.adapters.test_crook2016_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_crook2016_adapter.py
"""``torchcell.adapters.crook2016_adapter``: the conf it loads and the constructor.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The constructor tests
run on a name-only fake dataset through ``_adapter_init_harness``, which rebuilds the
expected conf from the dataset's graph shape. The projection tests build the loader's
own perturbation and environment objects, so nothing touches ``DATA_ROOT``.
"""

from __future__ import annotations

import inspect
import os.path as osp
import re
from typing import Any

import pytest
import yaml

import torchcell.adapters.crook2016_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.crook2016_adapter import RnaiToleranceCrook2016Adapter
from torchcell.datasets.scerevisiae import crook2016 as c
from torchcell.datasets.scerevisiae.crook2016 import RnaiToleranceCrook2016Dataset
from torchcell.knowledge_graphs.dataset_adapter_map import dataset_adapter_map

_CONF_NAME = "rnai_tolerance_crook2016_adapter.yaml"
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
    """Every enabled name is registered, and the environment-response shape is on."""
    conf = _conf()
    nodes = [entry["method_name"] for entry in conf["node_methods"]]
    edges = [entry["method_name"] for entry in conf["edge_methods"]]
    assert not (set(nodes) | set(edges)) - _available_method_names()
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


def test_adapter_is_the_one_the_build_pairs_with_the_dataset() -> None:
    """``dataset_adapter_map`` serves the dataset through this adapter and its conf."""
    assert dataset_adapter_map[RnaiToleranceCrook2016Dataset] is (
        RnaiToleranceCrook2016Adapter
    )
    assert osp.exists(osp.join(_CONF_DIR, _CONF_NAME))
    assert RnaiToleranceCrook2016Adapter.__mro__[1] is CellAdapter


def test_each_table_serves_its_alcohol_as_an_environment_perturbation() -> None:
    """One environment-perturbation node per table, distinct across the three tables."""
    tables = sorted({row.table for row in c.RELEASED_ROWS})
    assert len(tables) == 3
    ids = set()
    for table in tables:
        perturbations = c.environment_for(table).perturbations
        assert len(perturbations) == 1
        node = CellAdapter._environment_perturbation_node_from(perturbations[0])
        assert "butanol" in node.get_properties()["compound_name"].lower()
        ids.add(node.get_id())
    assert len(ids) == 3


def test_every_released_row_keeps_all_its_perturbations() -> None:
    """The genotype a row serves holds one target per released 'Maps to' entry."""
    assert len(c.RELEASED_ROWS) == 11
    for row in c.RELEASED_ROWS:
        genotype = c.genotype_for(row)
        targets = c.knockdown_targets(row)
        assert len(targets) == len(row.targets)
        assert len(genotype.perturbations) > len(targets)


# The constructor (exact conf content, wiring, refusal); the checks are in
# tests/torchcell/adapters/_adapter_init_harness.py.
_INIT_CASES = [
    AdapterCase(
        RnaiToleranceCrook2016Adapter,
        _CONF_NAME,
        Shape("environment response phenotype", env_perturbation=True),
        RnaiToleranceCrook2016Dataset,
    )
]


@pytest.mark.parametrize(
    "case", _INIT_CASES, ids=lambda case: case.adapter_cls.__name__
)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    * ``RnaiToleranceCrook2016Adapter`` loads ``conf/rnai_tolerance_crook2016_adapter.yaml``: 17 node and 15 edge methods (``environment response phenotype``; gene-keyed genotype; perturbation nodes; environment-perturbation nodes; memory_reduction_factor 1.0 on every chunked method).

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with
    (asserted to be the class above). The conf lists its methods in the order the
    adapter runs them, no edge dangles, every chunked entity node is linked, and the
    phenotype method matches that dataset's ``experiment_class``. The adapter keeps the
    dataset and the worker / chunk sizes it was given (3, 2, 500, 50), calls
    ``wandb.init`` once and logs the method table then the dataset name and the pinned
    start time; nothing is printed.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize(
    "case", _INIT_CASES, ids=lambda case: case.adapter_cls.__name__
)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
