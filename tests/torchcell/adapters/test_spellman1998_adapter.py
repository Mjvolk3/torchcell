# tests/torchcell/adapters/test_spellman1998_adapter.py
# [[tests.torchcell.adapters.test_spellman1998_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_spellman1998_adapter.py
"""``torchcell.adapters.spellman1998_adapter`` constructor tests on a name-only fake dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The expected conf is
rebuilt from the dataset's graph shape by ``_adapter_init_harness.expected_conf``: the
ratio-only microarray phenotype, perturbation nodes (the cdc15-2 allele and the bar1
deletion) and the alpha-factor culture's stated pH as an environment perturbation.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.spellman1998_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.spellman1998_adapter import MicroarrayRatioSpellman1998Adapter
from torchcell.datasets.scerevisiae.spellman1998 import (
    MicroarrayRatioSpellman1998Dataset,
)

_INIT_CASES = [
    AdapterCase(
        MicroarrayRatioSpellman1998Adapter,
        "microarray_ratio_spellman1998_adapter.yaml",
        Shape(
            "microarray expression ratio phenotype",
            perturbation=True,
            env_perturbation=True,
        ),
        MicroarrayRatioSpellman1998Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``MicroarrayRatioSpellman1998Adapter`` loads
    ``conf/microarray_ratio_spellman1998_adapter.yaml``: 17 node and 15 edge methods
    (``microarray expression ratio phenotype``; a plain genotype with perturbation
    nodes; environment perturbations; memory_reduction_factor 1.0 on every chunked
    method), checked against the dataset ``dataset_adapter_map`` pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
