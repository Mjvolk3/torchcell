# tests/torchcell/adapters/test_gasch2001_adapter.py
# [[tests.torchcell.adapters.test_gasch2001_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_gasch2001_adapter.py
"""``torchcell.adapters.gasch2001_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.gasch2001_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.gasch2001_adapter import MicroarrayRatioGasch2001Adapter
from torchcell.datasets.scerevisiae.gasch2001 import MicroarrayRatioGasch2001Dataset

_INIT_CASES = [
    AdapterCase(
        MicroarrayRatioGasch2001Adapter,
        "microarray_ratio_gasch2001_adapter.yaml",
        Shape("microarray expression ratio phenotype", env_perturbation=True),
        MicroarrayRatioGasch2001Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    17 node and 15 edge methods: ``microarray expression ratio phenotype``, the
    perturbation nodes of the mutant strains and the environment perturbation pair of
    the MMS and radiation series.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
