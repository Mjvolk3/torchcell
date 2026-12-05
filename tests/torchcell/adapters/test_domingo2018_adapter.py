# tests/torchcell/adapters/test_domingo2018_adapter.py
"""Domingo 2018 adapter: the conf enables only methods CellAdapter has, and
the nodes this dataset depends on carry the properties it depends on.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os.path as osp
import re
from typing import Any

import pytest
import yaml

import torchcell.adapters.domingo2018_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.domingo2018_adapter import TrnaFitnessDomingo2018Adapter
from torchcell.datamodels.media import SC
from torchcell.datasets.scerevisiae import domingo2018 as d
from torchcell.datasets.scerevisiae.domingo2018 import TrnaFitnessDomingo2018Dataset

_CONF_DIR = osp.join(osp.dirname(inspect.getfile(CellAdapter)), "conf")
_METHOD_NAME_RE = re.compile(r'\(\s*"([^"]+)",\s*self\._', re.MULTILINE)


def _available_method_names() -> set[str]:
    """Every method name ``CellAdapter.__init__`` registers in its two tables."""
    return set(_METHOD_NAME_RE.findall(inspect.getsource(CellAdapter.__init__)))


def _conf() -> dict[str, Any]:
    with open(osp.join(_CONF_DIR, "domingo2018_adapter.yaml")) as handle:
        loaded: dict[str, Any] = yaml.safe_load(handle)["cell_adapter"]
    return loaded


def _perturbation_node_id(perturbation: Any) -> str:
    """The adapter's perturbation node id: sha256 of the leaf's ``model_dump``."""
    return hashlib.sha256(
        json.dumps(perturbation.model_dump()).encode("utf-8")
    ).hexdigest()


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


def test_adapter_class_reads_its_own_conf() -> None:
    assert osp.exists(osp.join(_CONF_DIR, "domingo2018_adapter.yaml"))
    assert TrnaFitnessDomingo2018Adapter.__mro__[1] is CellAdapter


def test_the_host_deletion_is_one_node_and_each_variant_its_own() -> None:
    """The deletion hashes the same for every record; the plasmid copy hashes by its
    released substitution string, the wild-type copy (``variant`` None) included.
    """
    assert _perturbation_node_id(d.host_deletion()) == _perturbation_node_id(
        d.host_deletion()
    )
    ids = {
        _perturbation_node_id(d.plasmid_allele(variant))
        for variant in (None, "G1A", "U2G", "G1A,U2G")
    }
    assert len(ids) == 4
    assert _perturbation_node_id(d.host_deletion()) not in ids


def test_the_dropout_medium_is_not_the_shared_sc_node() -> None:
    """SC minus histidine is a different composition from SC, so a different node."""
    media = d.environment().media
    assert media == d.SC_HIS
    assert CellAdapter._media_node_id(media) != CellAdapter._media_node_id(SC)


def test_sodium_chloride_is_projected_on_the_environment_perturbation_node() -> None:
    (perturbation,) = d.environment().perturbations
    props = CellAdapter._environment_perturbation_node_from(
        perturbation
    ).get_properties()
    assert props["compound_name"] == "sodium chloride"
    assert props["inchikey"] == "FAPWRFPIFSIZLT-UHFFFAOYSA-M"


_INIT_CASES = [
    AdapterCase(
        TrnaFitnessDomingo2018Adapter,
        "domingo2018_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        TrnaFitnessDomingo2018Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    * ``TrnaFitnessDomingo2018Adapter`` loads ``conf/domingo2018_adapter.yaml``: 17
      node and 15 edge methods (``environment response phenotype``; gene-keyed
      genotype; perturbation nodes; environment-perturbation nodes;
      memory_reduction_factor 1.0 on every chunked method).

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with
    (asserted to be the class above); the checks are in
    ``tests/torchcell/adapters/_adapter_init_harness.py``.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
