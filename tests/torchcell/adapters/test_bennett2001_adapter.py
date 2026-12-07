# tests/torchcell/adapters/test_bennett2001_adapter.py
"""Bennett 2001 adapter: the conf enables only methods CellAdapter has, and
the nodes this dataset depends on carry the properties it depends on.
"""

from __future__ import annotations

import inspect
import os.path as osp
import re
from typing import Any

import pytest
import yaml

import torchcell.adapters.bennett2001_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.bennett2001_adapter import (
    DnaDamageSensitivityBennett2001Adapter,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.datamodels.media import YPD_AGAR
from torchcell.datamodels.schema import (
    EnvironmentResponsePhenotype,
    MeasurementType,
    Media,
)
from torchcell.datasets.scerevisiae import bennett2001 as b
from torchcell.datasets.scerevisiae.bennett2001 import (
    DnaDamageSensitivityBennett2001Dataset,
)

_CONF_DIR = osp.join(osp.dirname(inspect.getfile(CellAdapter)), "conf")
_METHOD_NAME_RE = re.compile(r'\(\s*"([^"]+)",\s*self\._', re.MULTILINE)
_AGENTS = ("gamma_ray", "bleomycin", "mms", "hydroxyurea", "camptothecin", "uv")


def _available_method_names() -> set[str]:
    """Every method name ``CellAdapter.__init__`` registers in its two tables."""
    return set(_METHOD_NAME_RE.findall(inspect.getsource(CellAdapter.__init__)))


def _conf(slug: str) -> dict[str, Any]:
    with open(osp.join(_CONF_DIR, f"{slug}_adapter.yaml")) as handle:
        loaded: dict[str, Any] = yaml.safe_load(handle)["cell_adapter"]
    return loaded


def _media_node_id(media: Media) -> str:
    """The adapter's media node id: identity by COMPOSITION (cell_adapter)."""
    return CellAdapter._media_node_id(media)


def test_conf_enables_only_methods_the_cell_adapter_has() -> None:
    conf = _conf("bennett2001")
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
    assert osp.exists(osp.join(_CONF_DIR, "bennett2001_adapter.yaml"))
    assert DnaDamageSensitivityBennett2001Adapter.__mro__[1] is CellAdapter


def test_every_agent_plate_is_the_shared_solid_ypd_node() -> None:
    assert [spec["agent"] for spec in b.AGENT_SPECS] == list(_AGENTS)
    for agent in _AGENTS:
        assert _media_node_id(b.agent_environment(agent).media) == _media_node_id(
            YPD_AGAR
        )


def test_perturbation_nodes_per_agent() -> None:
    """One environment edit per agent, two for camptothecin (drug + buffered pH)."""
    counts = {agent: len(b.agent_perturbations(agent)) for agent in _AGENTS}
    assert counts == {
        "gamma_ray": 1,
        "bleomycin": 1,
        "mms": 1,
        "hydroxyurea": 1,
        "camptothecin": 2,
        "uv": 1,
    }


def test_temperature_is_stated_for_the_gamma_plates_only() -> None:
    assert b.agent_environment("gamma_ray").temperature is not None
    for agent in _AGENTS[1:]:
        environment = b.agent_environment(agent)
        assert environment.temperature is None
        assert "temperature" in {gap.field for gap in environment.provenance_gaps}


@pytest.mark.parametrize(
    ("symbol", "rank"), [("=", 0.0), ("S", 1.0), ("SS", 2.0), ("SSS", 3.0)]
)
def test_the_released_grade_is_projected_on_the_phenotype_node(
    symbol: str, rank: float
) -> None:
    phenotype = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.ordinal,
        assay_type=b._ASSAY.value,
        environment_response=b.RANK[symbol],
        category=b._SCALE.value[symbol],
        category_label=symbol,
        units=b.MEASUREMENT_UNITS,
    )
    props = CellAdapter._environment_response_properties(phenotype)
    assert props["category_label"] == symbol
    assert props["environment_response"] == rank
    assert props["measurement_type"] == "ordinal"


_INIT_CASES = [
    AdapterCase(
        DnaDamageSensitivityBennett2001Adapter,
        "bennett2001_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        DnaDamageSensitivityBennett2001Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The constructor loads ``conf/bennett2001_adapter.yaml`` (17 node and 15 edge
    methods), keeps the dataset and the sizes it was given, and prints nothing.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
