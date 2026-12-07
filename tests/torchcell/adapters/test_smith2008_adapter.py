# tests/torchcell/adapters/test_smith2008_adapter.py
# [[tests.torchcell.adapters.test_smith2008_adapter]]
# https://github.com/Mjvolk3/torchcell/tree/main/tests/torchcell/adapters/test_smith2008_adapter.py
"""``torchcell.adapters.smith2008_adapter`` constructor tests on a name-only fake dataset.

2026.12.07. The adapter adds no node or edge builder of its own; what it adds is the
conf it loads (the knowledge-graph enable-list) and the ``CellAdapter`` wiring. The
expected conf is rebuilt from the dataset's graph shape by
``_adapter_init_harness.expected_conf``: the ratio-only microarray phenotype and the
compact genotype of the Caudal 2024 conf (no perturbation nodes).
"""

from __future__ import annotations

import pytest

import torchcell.adapters.smith2008_adapter as _init_module
from tests.torchcell.adapters._adapter_init_harness import (
    AdapterCase,
    Shape,
    assert_construction,
    assert_missing_conf,
)
from torchcell.adapters.smith2008_adapter import MicroarrayRatioSmith2008Adapter
from torchcell.datasets.scerevisiae.smith2008 import MicroarrayRatioSmith2008Dataset

_INIT_CASES = [
    AdapterCase(
        MicroarrayRatioSmith2008Adapter,
        "microarray_ratio_smith2008_adapter.yaml",
        Shape("microarray expression ratio phenotype", perturbation=False),
        MicroarrayRatioSmith2008Dataset,
    )
]


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_serves_the_exact_conf_and_wires_the_base_adapter(
    case: AdapterCase,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The conf the constructor loads is exactly the one its dataset's shape needs.

    ``MicroarrayRatioSmith2008Adapter`` loads ``conf/microarray_ratio_smith2008_adapter.yaml``:
    14 node and 12 edge methods (``microarray expression ratio phenotype``; gene-keyed
    genotype; NO perturbation nodes; memory_reduction_factor 1.0 on every chunked
    method), checked against the dataset ``dataset_adapter_map``
    pairs it with.
    """
    assert_construction(case, monkeypatch, capsys)


@pytest.mark.parametrize("case", _INIT_CASES, ids=lambda c: c.adapter_cls.__name__)
def test_init_refuses_a_missing_conf_before_wandb(
    case: AdapterCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the conf absent the error names ``<adapters dir>/conf/<conf name>``."""
    assert_missing_conf(case, _init_module, monkeypatch)
