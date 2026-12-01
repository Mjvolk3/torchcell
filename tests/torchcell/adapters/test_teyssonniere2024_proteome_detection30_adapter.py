# tests/torchcell/adapters/test_teyssonniere2024_proteome_detection30_adapter.py
# [[tests.torchcell.adapters.test_teyssonniere2024_proteome_detection30_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_teyssonniere2024_proteome_detection30_adapter.py
"""``torchcell.adapters.teyssonniere2024_proteome_detection30_adapter`` constructor tests on a name-only dataset.

The adapter adds no node or edge builder of its own; what it adds is the conf it loads
(the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The conf is the
compact-genotype shape Caudal 2024 uses (no per-perturbation node or edge), since every
natural isolate carries thousands of perturbations held on its genotype node. The
expected conf is rebuilt from that shape by ``_adapter_init_harness.expected_conf``.
"""

from __future__ import annotations

import pytest

import torchcell.adapters.teyssonniere2024_proteome_detection30_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.teyssonniere2024_proteome_detection30_adapter import (
    ProteomeDetection30Teyssonniere2024Adapter,
)
from torchcell.datasets.scerevisiae.teyssonniere2024 import (
    ProteomeDetection30Teyssonniere2024Dataset,
)

_INIT_CASES = [
    AdapterCase(
        ProteomeDetection30Teyssonniere2024Adapter,
        "proteome_detection30_teyssonniere2024_adapter.yaml",
        Shape("protein abundance phenotype", perturbation=False),
        ProteomeDetection30Teyssonniere2024Dataset,
    )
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
