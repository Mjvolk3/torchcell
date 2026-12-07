# tests/torchcell/adapters/test_sun2013_contrast_adapter.py
# [[tests.torchcell.adapters.test_sun2013_contrast_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_sun2013_contrast_adapter.py
"""``torchcell.adapters.sun2013_contrast_adapter``: the conf it loads and its wiring.

The adapter adds no node or edge builder of its own. The expected conf is rebuilt from
the dataset's graph shape by ``_adapter_init_harness.expected_conf``: an mRNA turnover
contrast phenotype, perturbation nodes for the 46 kanMX deletions and the
environment-perturbation pair for the four drug time points. The node class's
``CellAdapter`` methods are tested in ``test_sun2013_adapter``.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.sun2013_contrast_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.sun2013_contrast_adapter import (
    MrnaTurnoverContrastSun2013Adapter,
)
from torchcell.datasets.scerevisiae.sun2013 import MrnaTurnoverContrastSun2013Dataset

_CASE = AdapterCase(
    MrnaTurnoverContrastSun2013Adapter,
    "mrna_turnover_contrast_sun2013_adapter.yaml",
    Shape("mrna turnover contrast phenotype", perturbation=True, env_perturbation=True),
    MrnaTurnoverContrastSun2013Dataset,
)


def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``conf/mrna_turnover_contrast_sun2013_adapter.yaml``: the contrast phenotype and
    its reference, perturbation nodes, the environment-perturbation pair and
    ``memory_reduction_factor`` 1.0 on every chunked method, checked against the
    dataset ``dataset_adapter_map`` pairs the adapter with.
    """
    assert_construction(_CASE, monkeypatch, capsys)


def test_init_refuses_a_missing_conf_before_wandb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(_CASE, _init_module, monkeypatch)
