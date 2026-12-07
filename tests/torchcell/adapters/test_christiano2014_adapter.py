# tests/torchcell/adapters/test_christiano2014_adapter.py
# [[tests.torchcell.adapters.test_christiano2014_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_christiano2014_adapter.py
"""``torchcell.adapters.christiano2014_adapter`` constructor tests on a name-only dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The one record is the
unperturbed wild type, so the conf serves no per-perturbation node or edge. The expected
conf is rebuilt from that shape by ``_adapter_init_harness.expected_conf``.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.christiano2014_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.christiano2014_adapter import (
    ProteinTurnoverChristiano2014Adapter,
)
from torchcell.datasets.scerevisiae.christiano2014 import (
    ProteinTurnoverChristiano2014Dataset,
)

CASE = AdapterCase(
    ProteinTurnoverChristiano2014Adapter,
    "protein_turnover_christiano2014_adapter.yaml",
    Shape("protein turnover phenotype", perturbation=False),
    ProteinTurnoverChristiano2014Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf the constructor loads is exactly the one the dataset's shape needs.

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with; the
    conf lists its methods in run order, no edge dangles, every chunked entity node is
    linked, and the phenotype method matches the dataset's ``experiment_class``. The
    adapter keeps the dataset and the worker / chunk sizes it was given, calls
    ``wandb.init`` once and logs the method table; nothing is printed.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, _init_module, monkeypatch)
