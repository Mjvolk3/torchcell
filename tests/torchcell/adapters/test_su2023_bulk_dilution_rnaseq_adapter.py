# tests/torchcell/adapters/test_su2023_bulk_dilution_rnaseq_adapter.py
# [[tests.torchcell.adapters.test_su2023_bulk_dilution_rnaseq_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_su2023_bulk_dilution_rnaseq_adapter.py
"""``torchcell.adapters.su2023_bulk_dilution_rnaseq_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: the
RNA-seq expression phenotype on a wild-type genotype, so neither ``perturbation`` nor
``perturbation to genotype`` is enabled, and the treatments are whole media, so the
environment-perturbation pair is not enabled either.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import torchcell.adapters.su2023_bulk_dilution_rnaseq_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.su2023_bulk_dilution_rnaseq_adapter import (
    BulkDilutionRnaseqSu2023Adapter,
)
from torchcell.datasets.scerevisiae.su2023 import BulkDilutionRnaseqSu2023Dataset

CONF_NAME = "bulk_dilution_rnaseq_su2023_adapter.yaml"
CASE = AdapterCase(
    BulkDilutionRnaseqSu2023Adapter,
    CONF_NAME,
    Shape("rnaseq expression phenotype", perturbation=False),
    BulkDilutionRnaseqSu2023Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs,
    checked against the dataset ``dataset_adapter_map`` pairs the adapter with.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, _init_module, monkeypatch)


def test_the_conf_enables_fourteen_nodes_and_twelve_edges_and_no_perturbation() -> None:
    """Every record is wild type in a whole medium: no perturbation method of any kind."""
    conf = yaml.safe_load(
        (Path(_init_module.__file__).parent / "conf" / CONF_NAME).read_text()
    )["cell_adapter"]
    nodes = [m["method_name"] for m in conf["node_methods"]]
    edges = [m["method_name"] for m in conf["edge_methods"]]
    assert (len(nodes), len(edges)) == (14, 12)
    assert "rnaseq expression phenotype (chunked)" in nodes
    assert [m for m in nodes + edges if "perturbation" in m] == []
