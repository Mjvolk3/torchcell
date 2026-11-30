# tests/torchcell/adapters/test_gasch2017_adapter.py
# [[tests.torchcell.adapters.test_gasch2017_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_gasch2017_adapter.py
"""``torchcell.adapters.gasch2017_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: a
full-length single-cell expression phenotype, a wild-type genotype with no
perturbation node, and environment-perturbation nodes for the stressed culture's
sodium chloride.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.gasch2017_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.gasch2017_adapter import SingleCellNaClGasch2017Adapter
from torchcell.datasets.scerevisiae.gasch2017 import SingleCellNaClGasch2017Dataset

_INIT_CASES = [
    AdapterCase(
        SingleCellNaClGasch2017Adapter,
        "single_cell_nacl_gasch2017_adapter.yaml",
        Shape(
            "full length single cell expression phenotype",
            perturbation=False,
            env_perturbation=True,
        ),
        SingleCellNaClGasch2017Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``SingleCellNaClGasch2017Adapter`` loads
    ``conf/single_cell_nacl_gasch2017_adapter.yaml`` (``full length single cell
    expression phenotype``; no perturbation nodes; environment perturbations;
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
