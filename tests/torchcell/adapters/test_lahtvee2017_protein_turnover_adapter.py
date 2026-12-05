# tests/torchcell/adapters/test_lahtvee2017_protein_turnover_adapter.py
# [[tests.torchcell.adapters.test_lahtvee2017_protein_turnover_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_lahtvee2017_protein_turnover_adapter.py
"""``torchcell.adapters.lahtvee2017_protein_turnover_adapter`` constructor tests on a name-only dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``:
a protein-turnover phenotype, one gene perturbation (the LYS1 deletion), and no
environment perturbation.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.lahtvee2017_protein_turnover_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.lahtvee2017_protein_turnover_adapter import (
    ProteinTurnoverLahtvee2017Adapter,
)
from torchcell.datasets.scerevisiae.lahtvee2017 import ProteinTurnoverLahtvee2017Dataset

CASE = AdapterCase(
    ProteinTurnoverLahtvee2017Adapter,
    "protein_turnover_lahtvee2017_adapter.yaml",
    Shape("protein turnover phenotype", perturbation=True),
    ProteinTurnoverLahtvee2017Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf the constructor loads is exactly the one the dataset's shape needs.

    The conf lists its methods in run order, no edge dangles, and the phenotype method
    matches the dataset's ``experiment_class``. The adapter keeps the dataset and the
    worker / chunk sizes it was given, calls ``wandb.init`` once and logs the method
    table; nothing is printed.
    """
    assert_construction(CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(CASE, _init_module, monkeypatch)
