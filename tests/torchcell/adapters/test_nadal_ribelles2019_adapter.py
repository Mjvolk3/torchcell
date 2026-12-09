# tests/torchcell/adapters/test_nadal_ribelles2019_adapter.py
# [[tests.torchcell.adapters.test_nadal_ribelles2019_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_nadal_ribelles2019_adapter.py
"""``torchcell.adapters.nadal_ribelles2019_adapter`` constructor tests on a name-only
fake dataset, and the phenotype node the adapter's method builds from one record.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
single cell normalized expression phenotype, the perturbation pair enabled as in every
gene-keyed conf, and no environment perturbation (one medium).
"""

from __future__ import annotations

import json

import pytest

import torchcell.adapters.nadal_ribelles2019_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.cell_adapter import CellAdapter
from torchcell.adapters.nadal_ribelles2019_adapter import (
    SingleCellExpressionNadalRibelles2019Adapter,
)
from torchcell.datasets.scerevisiae import nadal_ribelles2019 as n

_INIT_CASES = [
    AdapterCase(
        SingleCellExpressionNadalRibelles2019Adapter,
        "single_cell_expression_nadal_ribelles2019_adapter.yaml",
        Shape("single cell normalized expression phenotype"),
        n.SingleCellExpressionNadalRibelles2019Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``conf/single_cell_expression_nadal_ribelles2019_adapter.yaml``: 15 node and 13
    edge methods (``single cell normalized expression phenotype``; the perturbation
    pair enabled though every genotype is empty; no environment perturbation;
    memory_reduction_factor 1.0 on every chunked method), checked against the dataset
    ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)


def test_phenotype_properties_serialize_the_rows_and_keep_the_scalars_typed() -> None:
    leaf = n.phenotype({"YAL002W": [0.0, 0.5], "SUT001": [2.5]}, ["iA1"])
    properties = CellAdapter._single_cell_normalized_expression_properties(leaf)
    assert properties == {
        "graph_level": "node",
        "label_name": "normalized_expression",
        "label_statistic_name": None,
        "normalized_expression": '{"SUT001": [2.5], "YAL002W": [0.0, 0.5]}',
        "n_cells": 1,
        "cell_ids": '["iA1"]',
        "normalization": "deseq2_median_ratio_size_factor",
        "measurement_type": "yscrnaseq_normalized_umi_count",
    }
    assert json.loads(properties["normalized_expression"])["YAL002W"] == [0.0, 0.5]
