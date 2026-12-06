# tests/torchcell/adapters/test_valenti2025_growth_adapter.py
# [[tests.torchcell.adapters.test_valenti2025_growth_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_valenti2025_growth_adapter.py
"""``torchcell.adapters.valenti2025_growth_adapter`` constructor tests on a name-only
fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: an
environment response phenotype, a gene-keyed genotype with its perturbation nodes (the
degron fusion and the integrated OsTIR1), and the inducer 5-Ph-IAA as an environment
perturbation node.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.valenti2025_growth_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.valenti2025_growth_adapter import DegronGrowthValenti2025Adapter
from torchcell.datasets.scerevisiae.valenti2025 import DegronGrowthValenti2025Dataset

_INIT_CASES = [
    AdapterCase(
        DegronGrowthValenti2025Adapter,
        "degron_growth_valenti2025_adapter.yaml",
        Shape("environment response phenotype", env_perturbation=True),
        DegronGrowthValenti2025Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``DegronGrowthValenti2025Adapter`` loads
    ``conf/degron_growth_valenti2025_adapter.yaml``: the environment response phenotype
    and its reference, perturbation nodes, the environment perturbation lane, and
    ``memory_reduction_factor`` 1.0 on every chunked method, checked against the
    dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
