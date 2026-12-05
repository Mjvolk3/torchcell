# tests/torchcell/adapters/test_gameiro2025_adapter.py
"""Gameiro 2025 adapter: the conf enables only methods CellAdapter has, and
the nodes this dataset depends on carry the properties it depends on.
"""

from __future__ import annotations

import inspect
import os.path as osp
import re
from typing import Any

import pytest
import yaml

import torchcell.adapters.gameiro2025_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.gameiro2025_adapter import (
    DegronChemicalInteractionGameiro2025Adapter,
)
from torchcell.datasets.scerevisiae import gameiro2025 as g
from torchcell.datasets.scerevisiae.gameiro2025 import (
    DegronChemicalInteractionGameiro2025Dataset,
)

_CONF_DIR = osp.join(osp.dirname(inspect.getfile(CellAdapter)), "conf")
_METHOD_NAME_RE = re.compile(r'\(\s*"([^"]+)",\s*self\._', re.MULTILINE)


def _available_method_names() -> set[str]:
    """Every method name ``CellAdapter.__init__`` registers in its two tables."""
    return set(_METHOD_NAME_RE.findall(inspect.getsource(CellAdapter.__init__)))


def _conf() -> dict[str, Any]:
    with open(osp.join(_CONF_DIR, "gameiro2025_adapter.yaml")) as handle:
        loaded: dict[str, Any] = yaml.safe_load(handle)["cell_adapter"]
    return loaded


def test_conf_enables_only_methods_the_cell_adapter_has() -> None:
    conf = _conf()
    nodes = [entry["method_name"] for entry in conf["node_methods"]]
    edges = [entry["method_name"] for entry in conf["edge_methods"]]
    missing = (set(nodes) | set(edges)) - _available_method_names()
    assert not missing, missing
    # gene-keyed genotype: the degron is a perturbation node on a plain genotype
    assert "genotype (chunked)" in nodes and "perturbation (chunked)" in nodes
    assert "segregant genotype (chunked)" not in nodes
    assert "perturbation to genotype (chunked)" in edges
    for name in (
        "environment (chunked)",
        "media (chunked)",
        "temperature (chunked)",
        "environment perturbation (chunked)",
        "environment perturbation reference",
        "gene interaction phenotype (chunked)",
        "gene interaction phenotype reference",
    ):
        assert name in nodes, name
    assert not any("environment response" in name for name in nodes)
    for name in (
        "media to environment (chunked)",
        "temperature to environment (chunked)",
        "environment perturbation to environment (chunked)",
        "environment perturbation to environment reference",
        "phenotype to experiment (chunked)",
    ):
        assert name in edges, name


def test_adapter_class_reads_its_own_conf() -> None:
    assert osp.exists(osp.join(_CONF_DIR, "gameiro2025_adapter.yaml"))
    assert DegronChemicalInteractionGameiro2025Adapter.__mro__[1] is CellAdapter


def test_inducer_and_agent_become_distinct_environment_perturbation_nodes() -> None:
    hu = next(a for a in g.GENOTOXIC_AGENTS if a.label == "HU")
    cpt = next(a for a in g.GENOTOXIC_AGENTS if a.label == "CPT")
    iaa, agent = g.environment(hu).perturbations
    iaa_node = CellAdapter._environment_perturbation_node_from(iaa)
    agent_node = CellAdapter._environment_perturbation_node_from(agent)
    assert iaa_node.get_id() != agent_node.get_id()
    agent_props = agent_node.get_properties()
    assert agent_props["compound_name"] == "hydroxyurea"
    assert agent_props["concentration_value"] == 150.0
    assert iaa_node.get_properties()["concentration_value"] == 1.0
    # the inducer is one node shared by every screen; the agent differs per screen
    iaa_cpt, agent_cpt = g.environment(cpt).perturbations
    assert CellAdapter._environment_perturbation_node_from(iaa_cpt).get_id() == (
        iaa_node.get_id()
    )
    assert CellAdapter._environment_perturbation_node_from(agent_cpt).get_id() != (
        agent_node.get_id()
    )


def test_the_degron_is_the_genotype_perturbation_under_its_released_orf() -> None:
    row = g.ReleaseRow(
        systematic_name="YAL016C-b",
        standard_name=None,
        scores={"MMS": -0.25, "HU": 0.0, "CPT": 0.5},
        p_values={"MMS": 0.01, "HU": None, "CPT": 1.0},
    )
    (degron,) = g.genotype(row).perturbations
    assert degron.perturbation_type == "degron"
    assert degron.systematic_gene_name == "YAL016C-B"
    assert degron.perturbed_gene_name == "YAL016C-B"
    hu = next(a for a in g.GENOTOXIC_AGENTS if a.label == "HU")
    phenotype = g.phenotype(hu, row)
    assert phenotype.gene_interaction == 0.0
    assert phenotype.gene_interaction_p_value is None
    assert [gap.field for gap in phenotype.provenance_gaps] == [
        "gene_interaction_p_value"
    ]


_INIT_CASES = [
    AdapterCase(
        DegronChemicalInteractionGameiro2025Adapter,
        "gameiro2025_adapter.yaml",
        Shape("gene interaction phenotype", env_perturbation=True),
        DegronChemicalInteractionGameiro2025Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``DegronChemicalInteractionGameiro2025Adapter`` loads
    ``conf/gameiro2025_adapter.yaml``: 17 node and 15 edge methods (``gene interaction
    phenotype``; gene-keyed genotype; perturbation nodes; environment-perturbation
    nodes; memory_reduction_factor 1.0 on every chunked method), paired with the
    dataset ``dataset_adapter_map`` names for it.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
