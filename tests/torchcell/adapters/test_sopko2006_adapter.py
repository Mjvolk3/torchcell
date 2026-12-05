# tests/torchcell/adapters/test_sopko2006_adapter.py
# [[tests.torchcell.adapters.test_sopko2006_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_sopko2006_adapter.py
"""The Sopko 2006 adapter conf enables only methods the CellAdapter actually has, and
this dataset's ordinal spot-dilution records project onto the typed node properties.

A method name in the conf that is not in ``CellAdapter``'s tables fails SILENTLY at KG
build time (the method is simply never called), so the enable-list is checked against
the tables rather than eyeballed. The constructor cases run on a name-only fake
dataset through ``_adapter_init_harness``.
"""

from __future__ import annotations

import inspect
import os.path as osp
import re
from typing import Any, cast

import pytest
import yaml

import torchcell.adapters.sopko2006_adapter as _init_module
import torchcell.datasets.scerevisiae.sopko2006 as loader
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.sopko2006_adapter import OverexpressionToxicitySopko2006Adapter
from torchcell.datamodels.compound_identity import resolved_compound
from torchcell.datamodels.schema import (
    AssayType,
    Concentration,
    ConcentrationUnit,
    EnvironmentResponsePhenotype,
    MeasurementType,
    ResponseCategory,
    SmallMoleculePerturbation,
)
from torchcell.datasets.scerevisiae.sopko2006 import (
    OverexpressionToxicitySopko2006Dataset,
)

CONF_NAME = "overexpression_toxicity_sopko2006_adapter.yaml"
CONF = osp.join(osp.dirname(osp.abspath(_init_module.__file__)), "conf", CONF_NAME)


def adapter_method_names() -> tuple[set[str], set[str]]:
    """Every node and edge method name ``CellAdapter.__init__`` registers."""
    source = inspect.getsource(CellAdapter.__init__)
    node_block, edge_block = source.split("self.edge_methods = [", 1)
    node_block = node_block.split("self.node_methods = [", 1)[1]
    pattern = r'"([^"]+)",\s*\n?\s*self\._'
    return set(re.findall(pattern, node_block)), set(re.findall(pattern, edge_block))


def conf_methods(path: str) -> tuple[list[str], list[str]]:
    """The node and edge method names an adapter conf enables."""
    with open(path) as handle:
        conf = yaml.safe_load(handle)["cell_adapter"]
    return (
        [method["method_name"] for method in conf["node_methods"]],
        [method["method_name"] for method in conf["edge_methods"]],
    )


def test_every_configured_method_exists_in_the_adapter_tables() -> None:
    node_names, edge_names = adapter_method_names()
    assert len(node_names) > 20 and len(edge_names) > 10
    conf_nodes, conf_edges = conf_methods(CONF)
    assert set(conf_nodes) <= node_names, set(conf_nodes) - node_names
    assert set(conf_edges) <= edge_names, set(conf_edges) - edge_names


def test_the_conf_serves_the_inducer_and_the_response_phenotype() -> None:
    conf_nodes, conf_edges = conf_methods(CONF)
    assert "environment perturbation (chunked)" in conf_nodes
    assert "environment perturbation reference" in conf_nodes
    assert "environment response phenotype (chunked)" in conf_nodes
    assert "environment response phenotype reference" in conf_nodes
    assert "perturbation (chunked)" in conf_nodes
    assert "environment perturbation to environment (chunked)" in conf_edges
    assert "perturbation to genotype (chunked)" in conf_edges


def test_the_conf_has_no_crispr_construct_pair() -> None:
    """The genotypes are plasmid gene additions; a CRISPR construct node would be empty."""
    conf_nodes, conf_edges = conf_methods(CONF)
    assert "crispr construct (chunked)" not in conf_nodes
    assert "crispr construct to perturbation (chunked)" not in conf_edges


def test_the_galactose_inducer_becomes_an_environment_perturbation_node() -> None:
    inducer = SmallMoleculePerturbation(
        compound=resolved_compound("D-galactose"),
        concentration=Concentration(
            value=loader.GALACTOSE_PERCENT, unit=ConcentrationUnit.percent_w_v
        ),
    )
    node = CellAdapter._environment_perturbation_node_from(inducer)
    assert node.get_label() == "environment perturbation"
    props = node.get_properties()
    assert props["perturbation_type"] == inducer.perturbation_type
    assert "serialized_data" not in props


@pytest.mark.parametrize(
    ("score", "category", "label"),
    [
        (1.0, ResponseCategory.severely_reduced, "1"),
        (2.5, ResponseCategory.reduced, "2.5"),
        (4.0, ResponseCategory.reduced, "4"),
    ],
)
def test_the_ordinal_score_projects_its_typed_call(
    score: float, category: ResponseCategory, label: str
) -> None:
    """The phenotype is built the way the loader builds it, half steps included."""
    assert loader.category_of(score) == category
    phenotype = EnvironmentResponsePhenotype(
        measurement_type=MeasurementType.ordinal,
        assay_type=AssayType.spot_dilution,
        environment_response=score,
        category=loader.category_of(score),
        category_label=f"{score:g}",
        units=loader.MEASUREMENT_UNITS,
        screen_id="Table S6",
    )
    props = cast(Any, CellAdapter)._environment_response_properties(phenotype)
    assert props["category"] == category.value
    assert props["category_label"] == label
    assert props["environment_response"] == score
    assert props["assay_type"] == AssayType.spot_dilution.value
    assert props["measurement_type"] == MeasurementType.ordinal.value


_INIT_CASES = [
    AdapterCase(
        OverexpressionToxicitySopko2006Adapter,
        CONF_NAME,
        Shape("environment response phenotype", env_perturbation=True),
        OverexpressionToxicitySopko2006Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The constructor loads the conf its dataset's graph shape needs, and no other.

    ``OverexpressionToxicitySopko2006Adapter`` loads
    ``conf/overexpression_toxicity_sopko2006_adapter.yaml``: gene-keyed genotype,
    perturbation nodes, environment-perturbation nodes, the environment response
    phenotype, and memory_reduction_factor 1.0 on every chunked method. The adapter is
    checked against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
