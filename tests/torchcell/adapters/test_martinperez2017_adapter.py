# tests/torchcell/adapters/test_martinperez2017_adapter.py
# [[tests.torchcell.adapters.test_martinperez2017_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_martinperez2017_adapter.py
"""``torchcell.adapters.martinperez2017_adapter`` constructor tests on a name-only dataset.

The three adapters add no node or edge builder of their own; what they add is the conf they
load (the knowledge-graph enable-list) and the ``CellAdapter`` wiring. Every record is the
unperturbed strain, so no conf enables a per-perturbation node or edge; the turnover and
relative-intensity stores hold the 500 mM NaCl cultures and enable the environment
perturbation, the time course does not. The expected conf is rebuilt from that shape by
``_adapter_init_harness.expected_conf``.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.martinperez2017_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.martinperez2017_adapter import (
    ProteinTurnoverMartinPerez2017Adapter,
    ProteomeMartinPerez2017Adapter,
    ProteomeTimecourseMartinPerez2017Adapter,
)
from torchcell.datasets.scerevisiae.martinperez2017 import (
    ProteinTurnoverMartinPerez2017Dataset,
    ProteomeMartinPerez2017Dataset,
    ProteomeTimecourseMartinPerez2017Dataset,
)

_INIT_CASES = [
    AdapterCase(
        ProteomeMartinPerez2017Adapter,
        "proteome_martinperez2017_adapter.yaml",
        Shape("protein abundance phenotype", perturbation=False, env_perturbation=True),
        ProteomeMartinPerez2017Dataset,
    ),
    AdapterCase(
        ProteinTurnoverMartinPerez2017Adapter,
        "protein_turnover_martinperez2017_adapter.yaml",
        Shape("protein turnover phenotype", perturbation=False, env_perturbation=True),
        ProteinTurnoverMartinPerez2017Dataset,
    ),
    AdapterCase(
        ProteomeTimecourseMartinPerez2017Adapter,
        "proteome_timecourse_martinperez2017_adapter.yaml",
        Shape("protein abundance phenotype", perturbation=False),
        ProteomeTimecourseMartinPerez2017Dataset,
    ),
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf each constructor loads is exactly the one its dataset's shape needs.

    The adapter is checked against the dataset ``dataset_adapter_map`` pairs it with; the
    conf lists its methods in run order, no edge dangles, every chunked entity node is
    linked, and the phenotype method matches the dataset's ``experiment_class``. The
    adapter keeps the dataset and the worker / chunk sizes it was given, calls
    ``wandb.init`` once and logs the method table; nothing is printed.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
